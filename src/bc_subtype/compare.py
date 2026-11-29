"""
Paired comparisons between gene panels with the corrected resampled t-test.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from bc_subtype.figures import CLASSIFIERS, LINES, MARGIN, SIZES, load_metrics


def paired_test(metrics, panel, reference, classifier, metric="macro_f1"):
    """Mean of (panel - reference) over the shared splits, with corrected 95% CI and p-value."""
    rows = metrics[metrics["classifier"] == classifier]
    a = rows[rows["panel"] == panel].set_index(["repeat", "fold"]).sort_index()
    b = rows[rows["panel"] == reference].set_index(["repeat", "fold"]).sort_index()
    if len(a) < 2 or not a.index.equals(b.index):
        raise ValueError(f"{panel} and {reference} were not scored on the same splits")
    diff = a[metric] - b[metric]
    n_splits = len(diff)
    test_to_train = (a["test_samples"] / a["train_samples"]).mean()

    # Plain paired t-test treats the splits as independent: Var(mean) = s^2 / J.
    # Corrected: Var(mean) = (1/J + n_test/n_train) * s^2, because the training sets overlap.
    plain_se = np.sqrt(diff.var(ddof=1) / n_splits)
    se = np.sqrt(diff.var(ddof=1) * (1 / n_splits + test_to_train))
    half_width = stats.t.ppf(0.975, df=n_splits - 1) * se
    return {
        "panel": panel,
        "reference": reference,
        "classifier": classifier,
        "mean_diff": diff.mean(),
        "ci_low": diff.mean() - half_width,
        "ci_high": diff.mean() + half_width,
        "p_value": 2 * stats.t.sf(abs(diff.mean() / se), df=n_splits - 1),
        "p_plain": 2 * stats.t.sf(abs(diff.mean() / plain_se), df=n_splits - 1),
        "wins": int((diff > 0).sum()),
        "splits": n_splits,
    }


def comparisons(metrics):
    """Each panel against all genes, then L1 against ANOVA at every panel size."""
    present = set(metrics["panel"])
    panels = ["pam50"] + [f"{prefix}_{size}" for prefix, *_ in LINES for size in SIZES]
    pairs = [(panel, "full") for panel in panels if panel in present]
    pairs += [
        (f"l1_{size}", f"anova_{size}")
        for size in SIZES
        if {f"l1_{size}", f"anova_{size}"} <= present
    ]
    table = pd.DataFrame(
        [
            paired_test(metrics, panel, reference, classifier)
            for classifier, _ in CLASSIFIERS
            for panel, reference in pairs
        ]
    )
    # Non-inferior: even the low end of the 95% CI is less than MARGIN below the reference
    table["non_inferior"] = table["ci_low"] > -MARGIN
    return table


def main():
    parser = argparse.ArgumentParser(description="Paired comparisons of gene panels")
    parser.add_argument("--results", default="results/final", help="Folder with metrics.tsv")
    args = parser.parse_args()
    table = comparisons(load_metrics(args.results))
    path = Path(args.results) / "paired_tests.tsv"
    table.to_csv(path, sep="\t", index=False)

    shown = table.drop(columns="splits").round(4)
    for classifier, group in shown.groupby("classifier", sort=False):
        print(f"\n{classifier} (95% CI and p-value corrected for overlapping training sets)")
        print(group.drop(columns="classifier").to_string(index=False))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
