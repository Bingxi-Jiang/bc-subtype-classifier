"""
Check how much the logistic-regression results depend on the regularization strength C.
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from threadpoolctl import threadpool_limits

from bc_subtype.baselines import gene_panels, make_pipeline
from bc_subtype.compare import paired_test
from bc_subtype.data import CLASSES, load_dataset, make_folds
from bc_subtype.evaluate import selected_panels
from bc_subtype.figures import MARGIN

C_GRID = [0.001, 0.01, 0.1, 1, 10]
PANELS = ["full", "pam50", "l1_25", "l1_50", "anova_25", "anova_100"]
# The comparisons behind the main conclusions, re-tested with C tuned for both panels
KEY_COMPARISONS = [
    ("pam50", "full"),
    ("l1_25", "full"),
    ("l1_50", "full"),
    ("anova_100", "full"),
    ("l1_25", "anova_25"),
]


def tuned_model(seed, inner_splits=3):
    """Logistic regression whose C is picked by inner CV on the training data it is given."""
    return GridSearchCV(
        make_pipeline("logistic_regression", seed),
        {"classifier__C": C_GRID},
        scoring="f1_macro",
        cv=StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed),
        error_score="raise",
    )


def run_tuning(data_dir, config_path, rankings_path, reference_dir, max_splits=None):
    config = json.loads(Path(config_path).read_text())
    X, samples, genes = load_dataset(data_dir)
    y = samples["subtype"].to_numpy()
    folds = make_folds(samples, config["n_splits"], config["n_repeats"], config["seed"])
    # The tuned scores are paired with the reference run's fixed-C scores, so splits must match
    keys = ["repeat", "fold", "row_index"]
    reference = pd.read_csv(Path(reference_dir) / "folds.tsv", sep="\t")
    if not np.array_equal(folds[keys].to_numpy(), reference[keys].to_numpy()):
        raise ValueError(f"Splits differ from {reference_dir}; results could not be paired")
    fixed = gene_panels(genes, tuple(config["random_gene_sizes"]), config["random_seed"])
    sizes = tuple(config.get("selection_sizes", config["random_gene_sizes"]))
    selected = selected_panels(rankings_path, genes, folds, sizes)

    rows, start = [], time.perf_counter()
    splits = list(folds.groupby(["repeat", "fold"], sort=True))[:max_splits]
    for (repeat, fold), group in splits:
        test = group["row_index"].to_numpy()
        train = np.setdiff1d(np.arange(len(samples)), test)
        split_panels = {**fixed, **selected[(repeat, fold)]}
        for panel in PANELS:
            columns = split_panels[panel]
            search = tuned_model(config["seed"])
            with threadpool_limits(limits=config.get("threads", 2)), warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                search.fit(X[np.ix_(train, columns)], y[train])
                predicted = search.predict(X[np.ix_(test, columns)])
            rows.append(
                {
                    "repeat": int(repeat),
                    "fold": int(fold),
                    "panel": f"{panel}_tuned",
                    "classifier": "logistic_regression",
                    "best_C": search.best_params_["classifier__C"],
                    "train_samples": len(train),
                    "test_samples": len(test),
                    "macro_f1": f1_score(
                        y[test], predicted, labels=CLASSES, average="macro", zero_division=0
                    ),
                }
            )
        minutes = (time.perf_counter() - start) / 60
        print(f"repeat={repeat} fold={fold} done ({minutes:.1f} min)", flush=True)
    return pd.DataFrame(rows)


def summarize_tuning(tuned, reference, margin=MARGIN):
    """Tuned minus fixed C for each panel, then the key comparisons with tuned C on both sides."""
    splits = tuned[["repeat", "fold"]].drop_duplicates()
    fixed = reference[reference["classifier"] == "logistic_regression"].merge(splits)
    both = pd.concat([fixed, tuned])
    effect = []
    # If tuning picks C = 1 on every split, tuned and fixed scores are identical and the
    # t statistic is 0/0; skip numpy's warning here and report p = 1 (no difference) below
    with np.errstate(divide="ignore", invalid="ignore"):
        for panel in PANELS:
            test = paired_test(both, f"{panel}_tuned", panel, "logistic_regression")
            chosen = tuned.loc[tuned["panel"] == f"{panel}_tuned", "best_C"].value_counts()
            effect.append(
                {
                    "panel": panel,
                    "fixed_C": fixed.loc[fixed["panel"] == panel, "macro_f1"].mean(),
                    "tuned_C": tuned.loc[tuned["panel"] == f"{panel}_tuned", "macro_f1"].mean(),
                    "difference": test["mean_diff"],
                    "ci_low": test["ci_low"],
                    "ci_high": test["ci_high"],
                    "p_value": test["p_value"],
                    "chosen_C": ", ".join(f"{c:g} ({n})" for c, n in chosen.sort_index().items()),
                }
            )
    effect = pd.DataFrame(effect)
    effect["p_value"] = effect["p_value"].fillna(1.0)
    key = pd.DataFrame(
        [
            paired_test(both, f"{panel}_tuned", f"{other}_tuned", "logistic_regression")
            for panel, other in KEY_COMPARISONS
        ]
    )
    key["non_inferior"] = key["ci_low"] > -margin
    return effect, key


def main():
    parser = argparse.ArgumentParser(description="Nested-CV tuning of logistic regression's C")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--config", default="configs/baselines.json")
    parser.add_argument("--rankings", default="docs/validation/selection-rankings.tsv")
    parser.add_argument("--reference", default="results/final", help="Run with fixed-C scores")
    parser.add_argument("--output-dir", default="results/tuning")
    parser.add_argument("--splits", type=int, help="Only the first N outer splits (quick test)")
    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tuned = run_tuning(args.data_dir, args.config, args.rankings, args.reference, args.splits)
    tuned.to_csv(out_dir / "metrics.tsv", sep="\t", index=False)
    reference = pd.read_csv(Path(args.reference) / "metrics.tsv", sep="\t")
    effect, key = summarize_tuning(tuned, reference)
    effect.to_csv(out_dir / "effect.tsv", sep="\t", index=False)
    key.to_csv(out_dir / "comparisons.tsv", sep="\t", index=False)
    print("\nTuned C minus fixed C = 1, per panel (logistic regression):")
    print(effect.round(4).to_string(index=False))
    print("\nKey comparisons with C tuned for both panels:")
    print(key.drop(columns=["classifier", "p_plain", "splits"]).round(4).to_string(index=False))
    print(f"\nSaved {out_dir}")


if __name__ == "__main__":
    main()
