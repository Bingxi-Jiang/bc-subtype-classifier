import numpy as np
import pandas as pd
import pytest
from scipy import stats

from bc_subtype.compare import paired_test


def scores(panel, values, train_samples=80, test_samples=20):
    """Toy metrics for one panel: two repeats of len(values) // 2 folds."""
    folds = len(values) // 2
    return pd.DataFrame(
        {
            "repeat": np.repeat([0, 1], folds),
            "fold": np.tile(np.arange(folds), 2),
            "panel": panel,
            "classifier": "logistic_regression",
            "train_samples": train_samples,
            "test_samples": test_samples,
            "macro_f1": values,
        }
    )


def test_corrected_interval_follows_formula_and_is_wider_than_plain():
    rng = np.random.default_rng(0)
    reference = rng.uniform(0.8, 0.9, 10)
    diff = rng.normal(0.01, 0.02, 10)
    metrics = pd.concat([scores("full", reference), scores("small", reference + diff)])

    result = paired_test(metrics, "small", "full", "logistic_regression")

    se = np.sqrt(np.var(diff, ddof=1) * (1 / 10 + 20 / 80))
    half_width = stats.t.ppf(0.975, df=9) * se
    assert result["mean_diff"] == pytest.approx(diff.mean())
    assert result["ci_high"] - result["ci_low"] == pytest.approx(2 * half_width)
    assert result["p_plain"] == pytest.approx(stats.ttest_rel(reference + diff, reference).pvalue)
    assert result["p_value"] > result["p_plain"]
    assert result["wins"] == int((diff > 0).sum())


def test_panels_must_share_splits():
    metrics = pd.concat([scores("full", [0.8, 0.9, 0.85, 0.88]), scores("small", [0.8, 0.9])])
    with pytest.raises(ValueError):
        paired_test(metrics, "small", "full", "logistic_regression")
