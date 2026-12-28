from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from beartype import beartype

from experionml.plots.baseplot import BasePlot
from experionml.utils.types import (
    Bool,
    FloatLargerZero,
    IntLargerZero,
    Legend,
    ModelsSelector,
    RowSelector,
    Sequence,
    TargetSelector,
)
from experionml.utils.utils import crash


@beartype
class ScorecardPlot(BasePlot):
    """Métodos de visualização para risco de crédito e scorecards."""

    @crash
    def plot_score_distribution(
        self,
        models: ModelsSelector = None,
        rows: str | Sequence[str] | dict[str, RowSelector] = "test",
        target: TargetSelector = 0,
        *,
        base_score: IntLargerZero = 600,
        base_odds: FloatLargerZero = 50,
        pdo: IntLargerZero = 20,
        bins: IntLargerZero = 20,
        title: str | dict[str, Any] | None = None,
        legend: Legend | dict[str, Any] | None = "upper right",
        figsize: tuple[IntLargerZero, IntLargerZero] = (900, 600),
        filename: str | Path | None = None,
        display: Bool | None = True,
    ) -> go.Figure | None:
        """Plota a distribuição das pontuações por classe.

        Converte as probabilidades do modelo em pontuações de crédito e
        exibe um histograma sobreposto de bons e maus pagadores. A
        separação entre as distribuições é uma leitura visual do KS.

        Apenas para tarefas de classificação binária.

        Parâmetros
        ----------
        models: int, str, Model, segment, sequence or None, default=None
            Modelos a plotar. Se None, todos os modelos são selecionados.

        rows: str, sequence or dict, default="test"
            Seleção de linhas na qual calcular as pontuações.

        target: int or str, default=0
            Coluna alvo a considerar. Apenas para tarefas multilabel.

        base_score: int, default=600
            Pontuação de referência do scorecard.

        base_odds: float, default=50
            Razão bons/maus na pontuação de referência.

        pdo: int, default=20
            Pontos necessários para dobrar as chances.

        bins: int, default=20
            Número de bins do histograma.

        title: str, dict or None, default=None
            Título do gráfico.

        legend: str, dict or None, default="upper right"
            Legenda do gráfico.

        figsize: tuple, default=(900, 600)
            Tamanho da figura em pixels.

        filename: str, Path or None, default=None
            Salva o gráfico com este nome.

        display: bool or None, default=True
            Se deve renderizar o gráfico. Se None, retorna a figura.

        Retorna
        -------
        go.Figure or None
            Objeto do gráfico. Só é retornado se `display=None`.

        """
        from experionml.scorecard import Scorecard

        models_c = self._get_plot_models(models, max_one=True)
        scorecard = Scorecard(base_score=base_score, base_odds=base_odds, pdo=pdo)

        self._get_figure()
        xaxis, yaxis = BasePlot._fig.get_axes()

        for m in models_c:
            for child, ds in self._get_set(rows):
                y_true, y_proba = m._get_pred(
                    ds,
                    target,
                    method=("predict_proba", "decision_function"),
                )
                scores = scorecard.score_from_proba(np.asarray(y_proba))

                for label, name, color in (
                    (0, "good", BasePlot._fig.get_elem("good")),
                    (1, "bad", BasePlot._fig.get_elem("bad")),
                ):
                    values = scores[np.asarray(y_true) == label]
                    if len(values) == 0:
                        continue

                    BasePlot._fig.figure.add_histogram(
                        x=values,
                        name=f"{m.name} - {name}",
                        opacity=0.6,
                        marker_color=color,
                        nbinsx=int(bins),
                        legendgroup=f"{m.name}-{child}",
                        legendgrouptitle={"text": m.name, "font_size": self.label_fontsize},
                        showlegend=BasePlot._fig.showlegend(f"{m.name}-{child}-{name}", legend),
                    )

        BasePlot._fig.used_models.extend(models_c)
        return self._plot(
            ax=(f"xaxis{xaxis[1:]}", f"yaxis{yaxis[1:]}"),
            xlabel="Score",
            ylabel="Count",
            title=title,
            legend=legend,
            figsize=figsize,
            plotname="plot_score_distribution",
            filename=filename,
            display=display,
        )

    @crash
    def plot_scorecard_points(
        self,
        woe: dict[str, dict[Any, float]],
        *,
        coefficients: dict[str, float] | None = None,
        intercept: float | None = None,
        base_score: IntLargerZero = 600,
        base_odds: FloatLargerZero = 50,
        pdo: IntLargerZero = 20,
        title: str | dict[str, Any] | None = None,
        legend: Legend | dict[str, Any] | None = "upper right",
        figsize: tuple[IntLargerZero, IntLargerZero] = (900, 600),
        filename: str | Path | None = None,
        display: Bool | None = True,
    ) -> go.Figure | None:
        """Plota a tabela de pontos do scorecard por categoria.

        Cada barra representa a pontuação parcial de uma categoria. A
        soma das pontuações parciais mais o intercepto produz a
        pontuação final do cliente.

        Parâmetros
        ----------
        woe: dict
            Mapeamento `coluna -> {categoria: woe}` produzido pelo
            [WeightOfEvidenceEncoder][experionml.cleaning.WeightOfEvidenceEncoder].

        coefficients: dict or None, default=None
            Coeficiente da regressão logística para cada variável.

        intercept: float or None, default=None
            Intercepto do modelo.

        base_score: int, default=600
            Pontuação de referência.

        base_odds: float, default=50
            Razão bons/maus na pontuação de referência.

        pdo: int, default=20
            Pontos necessários para dobrar as chances.

        title: str, dict or None, default=None
            Título do gráfico.

        legend: str, dict or None, default="upper right"
            Legenda do gráfico.

        figsize: tuple, default=(900, 600)
            Tamanho da figura em pixels.

        filename: str, Path or None, default=None
            Salva o gráfico com este nome.

        display: bool or None, default=True
            Se deve renderizar o gráfico. Se None, retorna a figura.

        Retorna
        -------
        go.Figure or None
            Objeto do gráfico. Só é retornado se `display=None`.

        """
        from experionml.scorecard import Scorecard

        scorecard = Scorecard(base_score=base_score, base_odds=base_odds, pdo=pdo)
        table = scorecard.points_table(woe, coefficients=coefficients, intercept=intercept)
        table = table[table["variable"] != "base"]

        self._get_figure()
        xaxis, yaxis = BasePlot._fig.get_axes()

        for variable, group in table.groupby("variable", sort=False):
            labels = [f"{variable}<br>{cat}" for cat in group["category"]]
            BasePlot._fig.figure.add_bar(
                x=labels,
                y=group["points"],
                name=str(variable),
                marker_color=BasePlot._fig.get_elem(str(variable)),
                legendgroup=str(variable),
                showlegend=BasePlot._fig.showlegend(f"points-{variable}", legend),
            )

        return self._plot(
            ax=(f"xaxis{xaxis[1:]}", f"yaxis{yaxis[1:]}"),
            xlabel="Category",
            ylabel="Points",
            title=title,
            legend=legend,
            figsize=figsize,
            plotname="plot_scorecard_points",
            filename=filename,
            display=display,
        )
