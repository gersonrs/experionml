from __future__ import annotations

from collections.abc import Hashable
from typing import Any

import numpy as np
import pandas as pd
from beartype import beartype
from numpy.typing import NDArray
from typing_extensions import Self

from experionml.cleaning.base import TransformerMixin
from experionml.utils.types import (
    Engine,
    FloatLargerEqualZero,
    IntLargerEqualZero,
    IntLargerZero,
    Scalar,
    Verbose,
    XConstructor,
    XReturn,
    YConstructor,
)
from experionml.utils.utils import check_is_fitted, to_df, to_tabular


@beartype
class WeightOfEvidenceEncoder(TransformerMixin):
    """Codifica variáveis categóricas com Weight of Evidence (WOE).

    O WOE mede a força da relação entre uma categoria e a ocorrência do
    evento (por exemplo, inadimplência) e é a transformação padrão em
    modelos de crédito e scorecards, pois permite que uma regressão
    logística trate variáveis categóricas de forma monotônica e estável.

    A transformação calcula, para cada categoria:

    ```
    WOE = ln( P(X = categoria | não-evento) / P(X = categoria | evento) )
    ```

    Onde o evento é a classe positiva da coluna alvo (por padrão, `1`).
    Valores altos de WOE indicam categorias associadas a não-eventos
    (menor risco).

    O Information Value (IV) da variável é a soma, sobre as categorias:

    ```
    IV = sum( (P(X | não-evento) - P(X | evento)) * WOE )
    ```

    Uma regra prática de interpretação do IV é:

    - IV < 0.02: variável sem poder preditivo.
    - 0.02 <= IV < 0.1: poder preditivo fraco.
    - 0.1 <= IV < 0.3: poder preditivo médio.
    - 0.3 <= IV < 0.5: poder preditivo forte.
    - IV >= 0.5: poder preditivo suspeito (possível vazamento de dados).

    Esta classe pode ser acessada pelo experionml através do método
    [woe][experionmlclassifier-woe].

    !!! tip
        Variáveis numéricas devem ser previamente discretizadas com o
        [Binner][] ou o [Discretizer][]. O parâmetro `max_categories`
        protege contra a codificação acidental de variáveis contínuas.

    Parâmetros
    ----------
    alpha: float, default=0.5
        Suavização de Laplace aplicada às contagens de eventos e
        não-eventos, evitando divisão por zero em categorias com apenas
        uma das classes. Use 0 para desativar.

    event_label: int, float, str or None, default=None
        Valor da coluna alvo considerado o evento. Se None, usa `1` quando
        presente; caso contrário, usa a maior classe.

    max_categories: int or None, default=50
        Número máximo de categorias permitido em uma coluna numérica.
        Levanta um erro quando excedido, pois o resultado tende a
        sobreajustar. Use None para desativar a verificação.

    missing: str, default="missing"
        Valor usado para representar categorias ausentes. Se None, as
        linhas ausentes recebem WOE igual a 0.

    device: str, default="cpu"
        Dispositivo no qual executar os estimadores.

    engine: str or None, default=None
        Engine de execução a usar para os estimadores. Se None, usa o
        valor padrão.

    verbose: int, default=0
        Nível de verbosidade da classe. Escolha entre:

        - 0 para não exibir nada.
        - 1 para exibir informações básicas.
        - 2 para exibir informações detalhadas.

    random_state: int or None, default=None
        Semente usada pelo gerador de números aleatórios.

    Atributos
    ---------
    woe_: dict
        Mapeamento `coluna -> {categoria: woe}` calculado no `fit`.

    iv_: pd.Series
        Information Value de cada coluna, ordenado de forma decrescente.

    mapping_: dict
        Mapeamento de categorias para WOE. Disponível para integração com
        o atributo [mapping][experionmlclassifier-mapping] do experionml.

    feature_names_in_: np.ndarray
        Nomes das variáveis observadas durante o `fit`.

    n_features_in_: int
        Número de variáveis observadas durante o `fit`.

    Veja também
    --------
    experionml.cleaning:Binner
    experionml.cleaning:Encoder
    experionml.feature_engineering:FeatureSelector

    Exemplos
    --------
    ```pycon
    from experionml.cleaning import Binner, WeightOfEvidenceEncoder
    from sklearn.datasets import load_breast_cancer

    X, y = load_breast_cancer(return_X_y=True, as_frame=True)

    binner = Binner(strategy="quantile", bins=4)
    X_binned = binner.fit_transform(X[["mean radius", "mean texture"]])

    encoder = WeightOfEvidenceEncoder(verbose=2)
    X_woe = encoder.fit_transform(X_binned, y)

    print(encoder.iv_)
    print(X_woe)
    ```

    """

    def __init__(
        self,
        *,
        alpha: FloatLargerEqualZero = 0.5,
        event_label: Scalar | str | None = None,
        max_categories: IntLargerZero | None = 50,
        missing: str | None = "missing",
        device: str = "cpu",
        engine: Engine = None,
        verbose: Verbose = 0,
        random_state: IntLargerEqualZero | None = None,
    ):
        super().__init__(
            device=device,
            engine=engine,
            verbose=verbose,
            random_state=random_state,
        )
        self.alpha = alpha
        self.event_label = event_label
        self.max_categories = max_categories
        self.missing = missing

    def _get_event_mask(self, y: pd.Series) -> NDArray[np.bool_]:
        """Converte a coluna alvo binária em uma máscara de eventos."""
        classes = list(pd.unique(y.dropna()))

        if len(classes) != 2:
            raise ValueError(
                "Valor inválido para a coluna alvo. O WeightOfEvidenceEncoder "
                f"requer exatamente duas classes, mas encontrou {len(classes)}."
            )

        if self.event_label is not None:
            if self.event_label not in classes:
                raise ValueError(
                    "Valor inválido para o parâmetro event_label. O valor "
                    f"{self.event_label} não está presente na coluna alvo."
                )
            event = self.event_label
        elif 1 in classes:
            event = 1
        else:
            event = max(classes)

        self.event_label_ = event

        return (y == event).to_numpy()

    def _prepare_column(self, x: pd.Series) -> pd.Series:
        """Normaliza categorias e trata valores ausentes."""
        if self.missing is None:
            return x.astype("object")

        return x.astype("object").where(x.notna(), self.missing)

    def fit(self, X: XConstructor, y: YConstructor) -> Self:
        """Ajusta o encoder aos dados.

        Parâmetros
        ----------
        X: dataframe-like
            Conjunto de variáveis com shape=(n_amostras, n_variáveis).

        y: sequence or dataframe-like
            Coluna alvo binária correspondente a `X`.

        Retorna
        -------
        Self
            Instância do estimador.

        """
        Xt = to_df(X)
        yt = to_tabular(y, index=Xt.index)

        if isinstance(yt, pd.DataFrame):
            raise ValueError("O WeightOfEvidenceEncoder não suporta tarefas multioutput.")

        self._check_feature_names(Xt, reset=True)
        self._check_n_features(Xt, reset=True)

        event_mask = self._get_event_mask(yt)
        n_event = event_mask.sum()
        n_non_event = len(event_mask) - n_event

        if n_event == 0 or n_non_event == 0:
            raise ValueError("A coluna alvo precisa conter as duas classes para calcular o WOE.")

        self.woe_: dict[Hashable, dict[Any, float]] = {}
        self._default_woe: dict[Hashable, float] = {}
        ivs: dict[Hashable, float] = {}

        self._log("Ajustando WeightOfEvidenceEncoder...", 1)

        for col in Xt:
            if self.max_categories is not None:
                n_categories = Xt[col].nunique(dropna=False)
                if n_categories > self.max_categories:
                    raise ValueError(
                        f"A variável {col} tem {n_categories} categorias, acima do "
                        f"limite max_categories={self.max_categories}. Discretize-a "
                        "com o Binner antes de aplicar o WOE."
                    )

            values = self._prepare_column(Xt[col])
            counts = pd.crosstab(values, event_mask)
            counts = counts.reindex(columns=[False, True], fill_value=0)
            counts.columns = ["non_event", "event"]

            non_event = counts["non_event"].to_numpy(dtype=float) + self.alpha
            event = counts["event"].to_numpy(dtype=float) + self.alpha

            dist_non_event = non_event / non_event.sum()
            dist_event = event / event.sum()

            with np.errstate(divide="ignore", invalid="ignore"):
                woe = np.log(dist_non_event / dist_event)

            woe = np.nan_to_num(woe, nan=0.0, posinf=0.0, neginf=0.0)

            self.woe_[col] = dict(zip(counts.index.tolist(), woe.tolist(), strict=True))
            self._default_woe[col] = 0.0
            ivs[col] = float(np.sum((dist_non_event - dist_event) * woe))

            self._log(
                f" --> A variável {col} tem IV={ivs[col]:.4f} "
                f"em {len(self.woe_[col])} categorias.",
                2,
            )

        self.iv_ = pd.Series(ivs, name="iv").sort_values(ascending=False)
        self.mapping_ = self.woe_

        return self

    def transform(self, X: XConstructor, y: YConstructor | None = None) -> XReturn:
        """Substitui as categorias pelos valores de WOE.

        Categorias não vistas no `fit` recebem WOE igual a 0 (neutro).

        Parâmetros
        ----------
        X: dataframe-like
            Conjunto de variáveis com shape=(n_amostras, n_variáveis).

        y: sequence, dataframe-like or None, default=None
            Não faz nada. Implementado para manter a continuidade da API.

        Retorna
        -------
        dataframe
            Conjunto de variáveis codificado em WOE.

        """
        check_is_fitted(self)

        Xt = to_df(X, columns=self.feature_names_in_)

        self._log("Aplicando Weight of Evidence...", 1)

        for col, mapping in self.woe_.items():
            values = self._prepare_column(Xt[col])

            unseen = set(values.dropna().unique()) - set(mapping)
            if unseen:
                self._log(
                    f" --> {len(unseen)} categoria(s) não vistas em {col} receberam WOE=0.",
                    2,
                )

            Xt[col] = values.map(mapping).fillna(self._default_woe[col]).astype(float)

        return self._convert(Xt)

    def get_feature_names_out(self, input_features: Any = None) -> NDArray[np.object_]:
        """Retorna os nomes das variáveis de saída.

        Parâmetros
        ----------
        input_features: sequence or None, default=None
            Ignorado. Presente para compatibilidade com a API do sklearn.

        Retorna
        -------
        np.ndarray
            Nomes das variáveis transformadas.

        """
        check_is_fitted(self, attributes="feature_names_in_")
        return np.asarray(self.feature_names_in_, dtype=object)
