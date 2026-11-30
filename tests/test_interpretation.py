import numpy as np
import pandas as pd
import pytest

from bc_subtype.data import CLASSES
from bc_subtype.interpretation import erbb2_high, plot_stability, spearman, subtype_profile


def test_subtype_profile_finds_highest_and_lowest_subtype():
    subtypes = np.repeat(CLASSES, 5)
    up_in_basal = (subtypes == "Basal-like") * 4.0 + np.tile([0.1, -0.1, 0.2, -0.2, 0.0], 4)
    down_in_luminal_a = -3.0 * (subtypes == "Luminal A") + np.tile([0.0, 0.1, -0.1, 0.2, -0.2], 4)
    X = np.column_stack([up_in_basal, down_in_luminal_a])
    profile = subtype_profile(X, subtypes, ["g1", "g2"])
    assert list(profile.columns[:4]) == CLASSES
    assert profile.loc["g1", "highest"] == "Basal-like"
    assert profile.loc["g2", "lowest"] == "Luminal A"
    # z-scores are centred over all samples, so subtype means weighted by size sum to 0
    np.testing.assert_allclose(profile[CLASSES].sum(axis=1), 0, atol=1e-12)


def test_erbb2_high_uses_reference_percentile_and_reports_shares():
    subtypes = np.array(
        ["Luminal A"] * 100 + ["HER2-enriched"] * 10 + ["Luminal B"] * 10 + ["Basal-like"] * 10
    )
    erbb2 = np.concatenate(
        [np.arange(100.0), np.full(10, 500.0), [500.0] * 2 + [0.0] * 8, np.zeros(10)]
    )
    result = erbb2_high(erbb2, subtypes)
    assert result["cutoff_log2"] == pytest.approx(np.percentile(np.arange(100.0), 95))
    assert result["fraction_high"]["HER2-enriched"] == 1.0
    assert result["fraction_high"]["Luminal B"] == pytest.approx(0.2)
    assert result["fraction_high"]["Luminal A"] == pytest.approx(
        0.05
    )  # 95..99 exceed the 94.05 cutoff
    assert result["n_high"] == 17
    assert result["share_of_high_that_are_her2_enriched"] == pytest.approx(10 / 17)


def test_spearman_and_figure_files(tmp_path):
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    summary = pd.DataFrame(
        [
            {"method": m, "k": k, "mean_pairwise_jaccard": v}
            for m, base in [("anova", 0.8), ("l1", 0.6)]
            for k, v in zip([10, 25], [base, base])
        ]
    )
    paths = plot_stability(summary, tmp_path / "figs" / "fig5")
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
    assert {p.suffix for p in paths} == {".png", ".pdf"}
