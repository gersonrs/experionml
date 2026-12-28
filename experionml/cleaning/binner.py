from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from beartype import beartype
from numpy.typing import NDArray
from sklearn.tree import DecisionTreeClassifier
from typing_extensions import Self

from experionml.cleaning.base import TransformerMixin
from experionml.utils.types import (
    Engine,
    IntLargerEqualZero,
    IntLargerOne,
    Scalar,
    Verbose,
    XConstructor,
    XReturn,
    YConstructor,
)
from experionml.utils.utils import check_is_fitted, to_df, to_tabular


@beartype
class Binner(TransformerMixin):
    """Agrupa variáveis numéricas em intervalos discretos.

    Diferente do [Discretizer][], o Binner oferece uma estratégia
    **supervisionada** (`strategy="cart"`) que escolhe as bordas dos bins
    de forma a maximizar a separação da coluna alvo. Este comportamento é
    essencial na construção de tabelas de WOE (Weight of Evidence) e de
    scorecards de crédito.

    A saída do Binner é categórica: cada coluna numérica é substituída
    pelo rótulo do intervalo ao qual o valor pertence, no formato
    `(a, b]`. Valores ausentes são preservados como `NaN` para que o
    [WeightOfEvidenceEncoder][] os trate como um bin próprio.

    Esta classe pode ser acessada pelo experionml através do método
    [bin][experionmlclassifier-bin].

    Parâmetros
    ----------
    strategy: str, default="quantile"
        Estratégia usada para calcular as bordas dos bins. Escolha entre:

        - "uniform": Todos os bins têm larguras idênticas.
        - "quantile": Todos os bins têm o mesmo número de pontos.
        - "kmeans": Os valores de cada bin têm o mesmo centro mais próximo.
        - "cart": Árvore de decisão supervisionada que maximiza a
          separação da coluna alvo. Requer `y` no `fit`.
        - "custom": Usa as bordas fornecidas em `custom_bins`.

    bins: int, default=5
        Número máximo de bins a criar por coluna.

    custom_bins: dict or None, default=None
        Bordas personalizadas por coluna, usado apenas quando
        `strategy="custom"`. A chave é o nome da coluna e o valor é a
        sequência de bordas internas, por exemplo
        `{"age": [25, 35, 50]}`. Os limites `-inf` e `inf` são
        adicionados automaticamente.

    min_samples_bin: int, default=1
        Número mínimo de amostras em cada bin. Apenas para
        `strategy="cart"`.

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
    bins_: dict
        Bordas dos bins calculadas para cada coluna.

    labels_: dict
        Rótulos dos bins de cada coluna.

    feature_names_in_: np.ndarray
        Nomes das variáveis observadas durante o `fit`.

    n_features_in_: int
        Número de variáveis observadas durante o `fit`.

    Veja também
    --------
    experionml.cleaning:Discretizer
    experionml.cleaning:WeightOfEvidenceEncoder

    Exemplos
    --------
    ```pycon
    from experionml.cleaning import Binner
    from sklearn.datasets import load_breast_cancer

    X, y = load_breast_cancer(return_X_y=True, as_frame=True)

    binner = Binner(strategy="cart", bins=5, verbose=2)
    X_binned = binner.fit_transform(X[["mean radius"]], y)

    print(X_binned)
    ```

    """

    def __init__(
        self,
        strategy: Literal["uniform", "quantile", "kmeans", "cart", "custom"] = "quantile",
        *,
        bins: IntLargerOne = 5,
        custom_bins: dict[str, Sequence[Scalar]] | None = None,
        min_samples_bin: IntLargerEqualZero = 1,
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
        self.strategy = strategy
        self.bins = bins
        self.custom_bins = custom_bins
        self.min_samples_bin = min_samples_bin

    @staticmethod
    def _format_edge(edge: float) -> str:
        """Formata uma borda de bin para exibição."""
        edge = float(edge)
        if np.isinf(edge):
            return "-inf" if edge < 0 else "inf"
        return str(np.round(edge, 2))

    def _make_labels(self, edges: NDArray[np.float64]) -> list[str]:
        """Cria os rótulos dos intervalos a partir das bordas."""
        return [
            f"({self._format_edge(edges[i])}, {self._format_edge(edges[i + 1])}]"
            for i in range(len(edges) - 1)
        ]

    def _cart_edges(self, x: pd.Series, y: pd.Series) -> NDArray[np.float64]:
        """Calcula as bordas dos bins com uma árvore de decisão."""
        mask = x.notna() & y.notna()
        if not mask.any():
            return np.array([-np.inf, np.inf])

        tree = DecisionTreeClassifier(
            max_leaf_nodes=int(self.bins),
            min_samples_leaf=int(self.min_samples_bin),
            random_state=self.random_state,
        )
        tree.fit(x[mask].to_numpy().reshape(-1, 1), y[mask])

        thresholds = tree.tree_.threshold
        features = tree.tree_.feature
        edges = np.unique(thresholds[features >= 0])

        return np.array([-np.inf, *edges, np.inf], dtype=float)

    def _sklearn_edges(self, x: pd.Series, n_bins: int) -> NDArray[np.float64]:
        """Calcula as bordas dos bins com o KBinsDiscretizer do sklearn."""
        values = x.dropna().to_numpy().reshape(-1, 1)
        if values.size == 0:
            return np.array([-np.inf, np.inf])

        estimator = self._get_est_class("KBinsDiscretizer", "preprocessing")
        kwargs: dict[str, Any] = {}
        if "subsample" in estimator().get_params():
            kwargs["subsample"] = 200000
            kwargs["random_state"] = self.random_state

        est = estimator(
            n_bins=min(n_bins, max(2, len(np.unique(values)))),
            encode="ordinal",
            strategy=self.strategy,
            **kwargs,
        ).fit(values)

        return np.asarray(est.bin_edges_[0], dtype=float)

    def fit(self, X: XConstructor, y: YConstructor | None = None) -> Self:
        """Ajusta o binner aos dados.

        Parâmetros
        ----------
        X: dataframe-like
            Conjunto de variáveis com shape=(n_amostras, n_variáveis).

        y: sequence, dataframe-like or None, default=None
            Coluna alvo correspondente a `X`. Obrigatória apenas para
            `strategy="cart"`.

        Retorna
        -------
        Self
            Instância do estimador.

        """
        Xt = to_df(X)
        yt = to_tabular(y, index=Xt.index)

        self._check_feature_names(Xt, reset=True)
        self._check_n_features(Xt, reset=True)

        if self.strategy == "cart" and yt is None:
            raise ValueError(
                "Valor inválido para o parâmetro y. O valor não pode ser "
                "None quando strategy='cart'."
            )
        if self.strategy == "custom" and not self.custom_bins:
            raise ValueError(
                "Valor inválido para o parâmetro custom_bins. O valor não "
                "pode ser None quando strategy='custom'."
            )

        self.bins_: dict[Hashable, NDArray[np.float64]] = {}
        self.labels_: dict[Hashable, list[str]] = {}

        self._log("Ajustando Binner...", 1)

        for col in Xt.select_dtypes(include="number"):
            x = Xt[col]

            if self.strategy == "custom":
                if col not in (self.custom_bins or {}):
                    continue
                inner = list((self.custom_bins or {})[col])
                edges = np.array([-np.inf, *inner, np.inf], dtype=float)
            elif self.strategy == "cart":
                edges = self._cart_edges(x, yt)
            else:
                edges = self._sklearn_edges(x, int(self.bins))

            edges = np.unique(edges)
            if len(edges) < 2:
                continue

            self.bins_[col] = edges
            self.labels_[col] = self._make_labels(edges)

            self._log(
                f" --> A variável {col} foi dividida em {len(edges) - 1} bins.",
                2,
            )

        return self

    def transform(self, X: XConstructor, y: YConstructor | None = None) -> XReturn:
        """Agrupa os valores nos intervalos aprendidos.

        Parâmetros
        ----------
        X: dataframe-like
            Conjunto de variáveis com shape=(n_amostras, n_variáveis).

        y: sequence, dataframe-like or None, default=None
            Não faz nada. Implementado para manter a continuidade da API.

        Retorna
        -------
        dataframe
            Conjunto de variáveis com as colunas numéricas discretizadas.

        """
        check_is_fitted(self)

        Xt = to_df(X, columns=self.feature_names_in_)

        self._log("Agrupando as variáveis em intervalos...", 1)

        for col, edges in self.bins_.items():
            codes = pd.cut(
                Xt[col],
                bins=edges,
                labels=False,
                include_lowest=True,
            )
            labels = dict(enumerate(self.labels_[col]))
            Xt[col] = codes.map(labels)

        return self._convert(Xt)
