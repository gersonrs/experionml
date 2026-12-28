"""Motor de scorecard de crédito para o ExperionML.

Converte as probabilidades de um modelo de classificação binária em uma
pontuação inteira seguindo a convenção do mercado de crédito:

```
Score = offset + factor * ln(odds_bom)
factor = pdo / ln(2)
offset = base_score - factor * ln(base_odds)
```

Onde `odds_bom = P(bom) / P(mau)`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from experionml.utils.types import Scalar


@dataclass
class Scorecard:
    """Converte probabilidades em pontos de crédito.

    O scorecard segue a convenção de que pontuações mais altas indicam
    maior qualidade de crédito (menor risco). O mapeamento é definido por
    três parâmetros:

    - `base_score`: pontuação associada a `base_odds`.
    - `base_odds`: razão de chances bons/maus na pontuação base.
    - `pdo`: pontos necessários para dobrar as chances.

    Parâmetros
    ----------
    base_score: int, default=600
        Pontuação de referência.

    base_odds: float, default=50
        Razão `P(bom) / P(mau)` na pontuação de referência.

    pdo: int, default=20
        Points to Double the Odds: quantos pontos dobram as chances.

    event_label: int, float or str, default=1
        Valor da coluna alvo que representa o evento (mau pagador).

    """

    base_score: int = 600
    base_odds: float = 50.0
    pdo: int = 20
    event_label: Scalar | str = 1
    _factor: float = field(init=False, repr=False)
    _offset: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Valida os parâmetros e calcula o fator e o offset."""
        if self.pdo <= 0:
            raise ValueError("O parâmetro pdo deve ser maior que zero.")
        if self.base_odds <= 0:
            raise ValueError("O parâmetro base_odds deve ser maior que zero.")

        self._factor = self.pdo / np.log(2)
        self._offset = self.base_score - self._factor * np.log(self.base_odds)

    @property
    def factor(self) -> float:
        """Fator de escala da pontuação."""
        return self._factor

    @property
    def offset(self) -> float:
        """Deslocamento da pontuação."""
        return self._offset

    def score_from_proba(self, proba: Sequence[Scalar]) -> NDArray[np.int_]:
        """Converte a probabilidade do evento em pontuação.

        Parâmetros
        ----------
        proba: sequence
            Probabilidade de o evento (mau pagador) ocorrer.

        Retorna
        -------
        np.ndarray
            Pontuações inteiras. Quanto maior, menor o risco.

        """
        p = np.clip(np.asarray(proba, dtype=float).ravel(), 1e-12, 1 - 1e-12)
        odds_bad = p / (1 - p)
        odds_good = 1 / odds_bad

        return np.round(self._offset + self._factor * np.log(odds_good)).astype(int)

    def score_from_odds(self, odds_good: Sequence[Scalar]) -> NDArray[np.int_]:
        """Converte chances bons/maus diretamente em pontuação.

        Parâmetros
        ----------
        odds_good: sequence
            Razão `P(bom) / P(mau)`.

        Retorna
        -------
        np.ndarray
            Pontuações inteiras.

        """
        odds = np.clip(np.asarray(odds_good, dtype=float).ravel(), 1e-12, None)
        return np.round(self._offset + self._factor * np.log(odds)).astype(int)

    def probability_from_score(self, score: Sequence[Scalar]) -> NDArray[np.float64]:
        """Converte pontuações de volta em probabilidade do evento.

        Parâmetros
        ----------
        score: sequence
            Pontuações de crédito.

        Retorna
        -------
        np.ndarray
            Probabilidade do evento (mau pagador).

        """
        score_c = np.asarray(score, dtype=float).ravel()
        odds_good = np.exp((score_c - self._offset) / self._factor)
        odds_bad = 1 / odds_good

        return odds_bad / (1 + odds_bad)

    def cutoff_from_bad_rate(
        self,
        proba: Sequence[Scalar],
        target_bad_rate: float,
    ) -> int:
        """Obtém a pontuação de corte para uma taxa de maus desejada.

        A política de concessão aceita clientes com pontuação maior ou
        igual ao corte, o que corresponde a rejeitar aproximadamente
        `target_bad_rate` da população.

        Parâmetros
        ----------
        proba: sequence
            Probabilidades do evento para a população de referência.

        target_bad_rate: float
            Fração desejada de eventos rejeitados, entre 0 e 1.

        Retorna
        -------
        int
            Pontuação de corte.

        """
        if not 0 <= target_bad_rate <= 1:
            raise ValueError(
                "Valor inválido para o parâmetro target_bad_rate. Esperado um valor entre 0 e 1."
            )

        scores = self.score_from_proba(proba)
        return int(np.quantile(scores, target_bad_rate))

    def decision(self, proba: Sequence[Scalar], cutoff: int) -> NDArray[np.bool_]:
        """Aplica a política de concessão.

        Parâmetros
        ----------
        proba: sequence
            Probabilidades do evento.

        cutoff: int
            Pontuação mínima para aprovação.

        Retorna
        -------
        np.ndarray
            Array booleano em que True significa crédito aprovado.

        """
        return self.score_from_proba(proba) >= cutoff

    def points_table(
        self,
        woe: dict[str, dict[Any, float]],
        coefficients: dict[str, float] | None = None,
        intercept: float | None = None,
    ) -> pd.DataFrame:
        """Monta a tabela de pontos por variável e categoria.

        A tabela de pontos é o artefato de negócio do scorecard: para cada
        variável, cada categoria recebe uma pontuação parcial. A soma das
        pontuações parciais mais a pontuação base resulta na pontuação
        final do cliente.

        Parâmetros
        ----------
        woe: dict
            Mapeamento `coluna -> {categoria: woe}` produzido pelo
            [WeightOfEvidenceEncoder][experionml.cleaning.WeightOfEvidenceEncoder].

        coefficients: dict or None, default=None
            Coeficiente da regressão logística para cada variável. Se
            None, assume 1 para todas.

        intercept: float or None, default=None
            Intercepto do modelo. Se None, assume 0.

        Retorna
        -------
        pd.DataFrame
            Tabela com as colunas variable, category, woe, coefficient e points.

        """
        coefficients = coefficients or {}
        intercept = intercept or 0.0

        rows: list[dict[str, Any]] = [
            {
                "variable": "base",
                "category": "intercept",
                "woe": np.nan,
                "coefficient": np.nan,
                "points": int(np.round(self._offset + self._factor * intercept)),
            }
        ]

        for variable, categories in woe.items():
            coef = float(coefficients.get(variable, 1.0))
            for category, value in categories.items():
                rows.append(
                    {
                        "variable": variable,
                        "category": category,
                        "woe": float(value),
                        "coefficient": coef,
                        "points": int(np.round(self._factor * coef * float(value))),
                    }
                )

        return pd.DataFrame(
            rows,
            columns=["variable", "category", "woe", "coefficient", "points"],
        )

    def summary(self) -> pd.DataFrame:
        """Resume os parâmetros do scorecard.

        Retorna
        -------
        pd.DataFrame
            Parâmetros de configuração e os valores derivados.

        """
        return pd.DataFrame(
            {
                "parameter": [
                    "base_score",
                    "base_odds",
                    "pdo",
                    "event_label",
                    "factor",
                    "offset",
                ],
                "value": [
                    self.base_score,
                    self.base_odds,
                    self.pdo,
                    self.event_label,
                    round(self._factor, 6),
                    round(self._offset, 6),
                ],
            }
        )
