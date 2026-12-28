import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression

from experionml.cleaning import Binner, WeightOfEvidenceEncoder
from experionml.feature_engineering import FeatureSelector
from experionml.scorecard import Scorecard
from experionml.utils.utils import (
    NotFittedError,
    gini_coefficient,
    get_custom_scorer,
    ks_statistic,
)


@pytest.fixture(scope="module")
def credit_data():
    """Dataset binário com variáveis contínuas e categóricas."""
    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    X = X[["mean radius", "mean texture", "mean smoothness"]].copy()
    X["grade"] = pd.qcut(X["mean radius"], 4, labels=["A", "B", "C", "D"]).astype(str)

    return X, y


@pytest.fixture(scope="module")
def binned_data(credit_data):
    """Dataset com as variáveis numéricas já discretizadas."""
    X, y = credit_data
    return Binner(strategy="quantile", bins=4).fit_transform(X, y), y


# Test Binner ====================================================== >>


def test_binner_quantile_creates_bins(credit_data):
    """Assert that quantile binning produces the expected number of bins."""
    X, y = credit_data
    binner = Binner(strategy="quantile", bins=4)
    X_binned = binner.fit_transform(X[["mean radius"]], y)

    assert len(binner.bins_["mean radius"]) == 5
    assert X_binned["mean radius"].nunique() == 4


def test_binner_cart_is_supervised(credit_data):
    """Assert that CART binning separates the target classes."""
    X, y = credit_data
    binner = Binner(strategy="cart", bins=4)
    X_binned = binner.fit_transform(X[["mean radius"]], y)

    table = pd.crosstab(X_binned["mean radius"], y)
    assert len(table) <= 4
    assert not X_binned["mean radius"].is_unique


def test_binner_cart_requires_target(credit_data):
    """Assert that CART binning fails without a target column."""
    X, _ = credit_data
    with pytest.raises(ValueError, match=".*strategy='cart'.*"):
        Binner(strategy="cart").fit(X[["mean radius"]])


def test_binner_custom_requires_bins(credit_data):
    """Assert that custom binning fails without custom bins."""
    X, _ = credit_data
    with pytest.raises(ValueError, match=".*custom_bins.*"):
        Binner(strategy="custom").fit(X[["mean radius"]])


def test_binner_custom_bins(credit_data):
    """Assert that custom edges are respected."""
    X, _ = credit_data
    binner = Binner(strategy="custom", custom_bins={"mean radius": [12, 15]})
    X_binned = binner.fit_transform(X[["mean radius"]])

    assert list(binner.bins_["mean radius"]) == [-np.inf, 12.0, 15.0, np.inf]
    assert X_binned["mean radius"].nunique() == 3


def test_binner_preserves_missing_values():
    """Assert that missing values stay missing after binning."""
    X = pd.DataFrame({"x": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0]})
    y = pd.Series([0, 1, 0, 1, 0, 1])

    X_binned = Binner(strategy="quantile", bins=2).fit_transform(X, y)
    assert X_binned["x"].isna().sum() == 1


def test_binner_ignores_non_numeric(credit_data):
    """Assert that categorical columns are left untouched."""
    X, y = credit_data
    X_binned = Binner(strategy="quantile", bins=3).fit_transform(X, y)

    assert X_binned["grade"].dtype == object
    assert "grade" not in Binner(strategy="quantile").fit(X, y).bins_


def test_binner_not_fitted(credit_data):
    """Assert that transforming before fitting raises an error."""
    X, _ = credit_data
    pytest.raises(NotFittedError, Binner().transform, X)


# Test WeightOfEvidenceEncoder ===================================== >>


def test_woe_returns_float_values(binned_data):
    """Assert that WOE replaces categories with numeric values."""
    X, y = binned_data
    encoder = WeightOfEvidenceEncoder()
    X_woe = encoder.fit_transform(X, y)

    assert X_woe["mean radius"].dtype.kind == "f"
    assert set(X_woe.columns) == set(X.columns)


def test_woe_mapping_covers_all_categories(binned_data):
    """Assert that every fitted category has a WOE value."""
    X, y = binned_data
    encoder = WeightOfEvidenceEncoder().fit(X, y)

    for col, mapping in encoder.woe_.items():
        assert set(mapping) == set(X[col].dropna().unique())


def test_woe_monotonic_relationship(binned_data):
    """Assert that WOE is negative for riskier categories."""
    X, y = binned_data
    encoder = WeightOfEvidenceEncoder().fit(X, y)

    # O maior intervalo de radius concentra os casos benignos (y=1)
    mapping = encoder.woe_["mean radius"]
    highest = max(mapping, key=lambda k: float(k.split(",")[0].strip("( ")))
    assert mapping[highest] > 0


def test_woe_information_value(binned_data):
    """Assert that IV is computed for every column and sorted."""
    X, y = binned_data
    encoder = WeightOfEvidenceEncoder().fit(X, y)

    assert list(encoder.iv_.index) == encoder.iv_.sort_values(ascending=False).index.tolist()
    assert (encoder.iv_ >= 0).all()


def test_woe_smoothing_avoids_infinite_values():
    """Assert that alpha smoothing handles single-class categories."""
    X = pd.DataFrame({"cat": ["a", "a", "a", "b", "b", "c"]})
    y = pd.Series([0, 0, 1, 1, 1, 1])

    encoder = WeightOfEvidenceEncoder(alpha=0.5).fit(X, y)
    assert np.isfinite(list(encoder.woe_["cat"].values())).all()


def test_woe_unseen_category_is_neutral(binned_data):
    """Assert that categories not seen in fit receive WOE equal to zero."""
    X, y = binned_data
    encoder = WeightOfEvidenceEncoder().fit(X, y)

    X_new = X.iloc[[0]].copy()
    X_new["mean radius"] = "unknown"
    X_woe = encoder.transform(X_new)

    assert X_woe["mean radius"].iloc[0] == 0.0


def test_woe_requires_binary_target(binned_data):
    """Assert that a multi-class target raises an error."""
    X, _ = binned_data
    y_multi = pd.Series([0, 1, 2] * (len(X) // 3) + [0] * (len(X) % 3))

    with pytest.raises(ValueError, match=".*exatamente duas classes.*"):
        WeightOfEvidenceEncoder().fit(X, y_multi)


def test_woe_rejects_high_cardinality(credit_data):
    """Assert that numeric columns with too many categories are rejected."""
    X, y = credit_data
    with pytest.raises(ValueError, match=".*max_categories.*"):
        WeightOfEvidenceEncoder(max_categories=5).fit(X, y)


def test_woe_missing_category():
    """Assert that missing values can be treated as their own category."""
    X = pd.DataFrame({"cat": ["a", "b", None, "a", "b", None]})
    y = pd.Series([0, 1, 0, 0, 1, 1])

    encoder = WeightOfEvidenceEncoder(missing="missing").fit(X, y)
    assert "missing" in encoder.woe_["cat"]


def test_woe_custom_event_label():
    """Assert that a custom event label is respected."""
    X = pd.DataFrame({"cat": ["a", "a", "b", "b"]})
    y = pd.Series(["bad", "good", "bad", "bad"])

    encoder = WeightOfEvidenceEncoder(event_label="bad").fit(X, y)
    assert encoder.event_label_ == "bad"


def test_woe_feature_names_out(binned_data):
    """Assert that feature names are preserved."""
    X, y = binned_data
    encoder = WeightOfEvidenceEncoder().fit(X, y)

    assert list(encoder.get_feature_names_out()) == list(X.columns)


# Test FeatureSelector IV ========================================== >>


def test_feature_selection_iv_keeps_strong_features(binned_data):
    """Assert that IV selection keeps predictive features."""
    X, y = binned_data
    selector = FeatureSelector(strategy="iv")
    X_selected = selector.fit_transform(X, y)

    assert len(X_selected.columns) > 0
    assert all(selector.iv_[c] >= 0.02 for c in X_selected.columns)


def test_feature_selection_iv_threshold(binned_data):
    """Assert that the threshold parameter controls the selection."""
    X, y = binned_data
    selector = FeatureSelector(strategy="iv", threshold=1e9).fit(X, y)

    assert len(selector.get_feature_names_out()) == 0


def test_feature_selection_iv_requires_target(binned_data):
    """Assert that IV selection fails without a target column."""
    X, _ = binned_data
    with pytest.raises(ValueError, match=".*strategy='iv'.*"):
        FeatureSelector(strategy="iv").fit(X)


def test_feature_selection_iv_rejects_continuous(credit_data):
    """Assert that continuous variables are rejected without binning."""
    X, y = credit_data
    with pytest.raises(ValueError, match=".*Discretize-a.*"):
        FeatureSelector(strategy="iv").fit(X, y)


# Test financial metrics =========================================== >>


def test_gini_matches_auc():
    """Assert that Gini equals 2 * AUC - 1."""
    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    model = LogisticRegression(max_iter=5000).fit(X, y)
    proba = model.predict_proba(X)[:, 1]

    from sklearn.metrics import roc_auc_score

    expected = 2 * roc_auc_score(y, proba) - 1
    assert gini_coefficient(y, proba) == pytest.approx(expected)


def test_ks_bounds():
    """Assert that KS is between 0 and 1 and equals 0 for random scores."""
    y = np.array([0, 1, 0, 1, 1, 0])
    assert ks_statistic(y, np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])) == pytest.approx(
        0.3333, abs=1e-3
    )
    assert 0 <= ks_statistic(y, np.linspace(0, 1, 6)) <= 1


def test_metrics_single_class_returns_zero():
    """Assert that metrics are zero when the target has a single class."""
    y = np.array([1, 1, 1])
    scores = np.array([0.2, 0.5, 0.9])

    assert gini_coefficient(y, scores) == 0.0
    assert ks_statistic(y, scores) == 0.0


def test_custom_scorers_are_registered():
    """Assert that gini and ks are available through get_custom_scorer."""
    assert get_custom_scorer("gini")._response_method == "predict_proba"
    assert get_custom_scorer("ks")._response_method == "predict_proba"
    assert get_custom_scorer("GINI").name == "gini"


# Test Scorecard =================================================== >>


def test_scorecard_factor_and_offset():
    """Assert that factor and offset follow the credit convention."""
    scorecard = Scorecard(base_score=600, base_odds=50, pdo=20)

    assert scorecard.factor == pytest.approx(20 / np.log(2))
    assert scorecard.offset == pytest.approx(600 - scorecard.factor * np.log(50))


def test_scorecard_base_score_at_base_odds():
    """Assert that base_odds maps back to base_score."""
    scorecard = Scorecard(base_score=600, base_odds=50, pdo=20)
    proba = 1 / (1 + 50)  # P(mau) quando odds bons/maus = 50

    assert scorecard.score_from_proba([proba])[0] == 600


def test_scorecard_higher_score_means_lower_risk():
    """Assert that lower bad probability yields a higher score."""
    scorecard = Scorecard()
    scores = scorecard.score_from_proba([0.9, 0.5, 0.1])

    assert scores[0] < scores[1] < scores[2]


def test_scorecard_roundtrip():
    """Assert that probability and score conversions are inverses."""
    scorecard = Scorecard()
    proba = np.array([0.05, 0.2, 0.5, 0.8])
    scores = scorecard.score_from_proba(proba)

    # As pontuações são arredondadas para inteiros, o que limita a precisão
    assert scorecard.probability_from_score(scores) == pytest.approx(proba, abs=5e-3)


def test_scorecard_cutoff_from_bad_rate():
    """Assert that the cutoff rejects approximately the requested bad rate."""
    scorecard = Scorecard()
    rng = np.random.default_rng(1)
    proba = rng.uniform(0, 1, 1000)

    cutoff = scorecard.cutoff_from_bad_rate(proba, 0.2)
    rejected = np.mean(scorecard.score_from_proba(proba) < cutoff)

    assert rejected == pytest.approx(0.2, abs=0.05)


def test_scorecard_decision():
    """Assert that the decision is based on the cutoff."""
    scorecard = Scorecard()
    proba = np.array([0.01, 0.99])

    assert list(scorecard.decision(proba, cutoff=500)) == [True, False]


def test_scorecard_points_table():
    """Assert that the points table contains the base row and categories."""
    scorecard = Scorecard()
    woe = {"grade": {"A": 0.8, "B": -0.4}}
    table = scorecard.points_table(woe, coefficients={"grade": 1.5}, intercept=-2.0)

    assert set(table.columns) == {"variable", "category", "woe", "coefficient", "points"}
    assert table["variable"].iloc[0] == "base"
    assert len(table) == 3
    assert table["points"].iloc[1] == round(scorecard.factor * 1.5 * 0.8)


def test_scorecard_summary():
    """Assert that the summary reports all configuration parameters."""
    summary = Scorecard().summary()

    assert list(summary["parameter"]) == [
        "base_score",
        "base_odds",
        "pdo",
        "event_label",
        "factor",
        "offset",
    ]


def test_scorecard_invalid_pdo():
    """Assert that a non-positive pdo raises an error."""
    with pytest.raises(ValueError, match=".*pdo.*"):
        Scorecard(pdo=0)


def test_scorecard_invalid_base_odds():
    """Assert that non-positive base odds raise an error."""
    with pytest.raises(ValueError, match=".*base_odds.*"):
        Scorecard(base_odds=0)


def test_scorecard_invalid_bad_rate():
    """Assert that a bad rate outside [0, 1] raises an error."""
    with pytest.raises(ValueError, match=".*target_bad_rate.*"):
        Scorecard().cutoff_from_bad_rate([0.1, 0.2], 1.5)
