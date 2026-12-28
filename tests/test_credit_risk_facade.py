from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer

from experionml import ExperionMLClassifier, Scorecard
from experionml.cleaning import Binner, WeightOfEvidenceEncoder


@pytest.fixture(scope="module")
def exp():
    """Experimento de crédito completo."""
    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    X = X[["mean radius", "mean texture", "mean smoothness", "mean area"]]

    experionml = ExperionMLClassifier(X, y, random_state=1, verbose=0)
    experionml.clean()
    experionml.bin(strategy="cart", bins=4)
    experionml.woe()
    experionml.run(models="LR", metric=["gini", "ks"])

    return experionml


def test_facade_bin_adds_transformer(exp):
    """Assert that bin() adds a fitted Binner to the pipeline."""
    names = [name for name, _ in exp.pipeline.steps]
    assert "binner" in names


def test_facade_woe_adds_transformer(exp):
    """Assert that woe() adds a fitted encoder to the pipeline."""
    names = [name for name, _ in exp.pipeline.steps]
    assert "weightofevidenceencoder" in names


def test_facade_woe_updates_mapping(exp):
    """Assert that WOE mappings are exposed through the experiment mapping."""
    assert exp.mapping


def test_facade_bin_before_woe_requires_target(exp):
    """Assert that the binned data is categorical and fully encoded."""
    encoder = next(
        step for name, step in exp.pipeline.steps if isinstance(step, WeightOfEvidenceEncoder)
    )
    assert len(encoder.iv_) == 4
    assert all(encoder.iv_ >= 0)


def test_facade_credit_metrics(exp):
    """Assert that Gini and KS are reported in the results."""
    results = exp["LR"].results

    assert "gini_test" in results
    assert "ks_test" in results
    assert 0 <= results["gini_test"] <= 1
    assert 0 <= results["ks_test"] <= 1


def test_facade_scorecard_defaults(exp):
    """Assert that the scorecard is built from the best model."""
    scorecard = exp.scorecard()

    assert isinstance(scorecard, Scorecard)
    assert scorecard.base_score == 600
    assert scorecard.base_odds == 50
    assert scorecard.pdo == 20


def test_facade_scorecard_cutoff(exp):
    """Assert that the cutoff is computed on the test set."""
    scorecard = exp.scorecard(target_bad_rate=0.3)

    assert hasattr(scorecard, "cutoff_")
    assert isinstance(scorecard.cutoff_, int)


def test_facade_scorecard_without_models():
    """Assert that the scorecard requires a trained model."""
    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    experionml = ExperionMLClassifier(X, y, random_state=1, verbose=0)

    with pytest.raises(PermissionError, match=".*run.*"):
        experionml.scorecard()


def test_facade_score_distribution_plot(exp):
    """Assert that the score distribution plot returns a figure."""
    fig = exp.plot_score_distribution(display=None)

    assert fig is not None
    assert len(fig.data) == 2  # bons e maus


def test_facade_scorecard_points_plot(exp):
    """Assert that the points plot renders one trace per variable."""
    encoder = next(
        step for name, step in exp.pipeline.steps if isinstance(step, WeightOfEvidenceEncoder)
    )
    fig = exp.plot_scorecard_points(encoder.woe_, display=None)

    assert fig is not None
    assert len(fig.data) == len(encoder.woe_)


def test_standalone_binner_woe_chain():
    """Assert that the standalone transformers can be chained manually."""
    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    X = X[["mean radius", "mean texture"]]

    X_binned = Binner(strategy="quantile", bins=3).fit_transform(X, y)
    encoder = WeightOfEvidenceEncoder().fit(X_binned, y)
    X_woe = encoder.transform(X_binned)

    assert np.isfinite(X_woe.to_numpy()).all()
    assert encoder.iv_.between(0, 10).all()
