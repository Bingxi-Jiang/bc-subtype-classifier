"""
Repeat the random-gene control with many independent draws of random genes.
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
from threadpoolctl import threadpool_limits

from bc_subtype.baselines import gene_panels, make_pipeline
from bc_subtype.compare import paired_test
from bc_subtype.data import CLASSES, load_dataset, make_folds
from bc_subtype.figures import MARGIN


def random_draws(genes, sizes, base_seed, n_draws):
    """{(draw, "random_<k>"): column indices}; draw d is gene_panels() with seed base_seed + d."""
    panels = {}
    for draw in range(n_draws):
        drawn = gene_panels(genes, tuple(sizes), base_seed + draw)
        for size in sizes:
            panels[(draw, f"random_{size}")] = drawn[f"random_{size}"]
    return panels


def macro_f1(X, y, train, test, columns, classifier, config):
    """Fit one model exactly like evaluate.py and return its macro-F1 on the held-out split."""
    model = make_pipeline(classifier, config["seed"], config["n_estimators"])
    with threadpool_limits(limits=config.get("threads", 2)), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(X[np.ix_(train, columns)], y[train])
        predicted = model.predict(X[np.ix_(test, columns)])
    return f1_score(y[test], predicted, labels=CLASSES, average="macro", zero_division=0)


def run_draws(data_dir, config_path, reference_dir, n_draws):
    config = json.loads(Path(config_path).read_text())
    X, samples, genes = load_dataset(data_dir)
    y = samples["subtype"].to_numpy()
    folds = make_folds(samples, config["n_splits"], config["n_repeats"], config["seed"])
    # The draws are paired with the reference run's all-gene scores, so the splits must match
    keys = ["repeat", "fold", "row_index"]
    reference = pd.read_csv(Path(reference_dir) / "folds.tsv", sep="\t")
    if not np.array_equal(folds[keys].to_numpy(), reference[keys].to_numpy()):
        raise ValueError(f"Splits differ from {reference_dir}; the draws could not be paired")
    panels = random_draws(genes, config["random_gene_sizes"], config["random_seed"], n_draws)

    rows, start = [], time.perf_counter()
    for (repeat, fold), group in folds.groupby(["repeat", "fold"], sort=True):
        test = group["row_index"].to_numpy()
        train = np.setdiff1d(np.arange(len(samples)), test)
        for (draw, panel), columns in panels.items():
            for classifier in config["classifiers"]:
                rows.append(
                    {
                        "draw": draw,
                        "repeat": int(repeat),
                        "fold": int(fold),
                        "panel": panel,
                        "classifier": classifier,
                        "input_genes": len(columns),
                        "train_samples": len(train),
                        "test_samples": len(test),
                        "macro_f1": macro_f1(X, y, train, test, columns, classifier, config),
                    }
                )
        minutes = (time.perf_counter() - start) / 60
        print(f"repeat={repeat} fold={fold} done ({minutes:.1f} min)", flush=True)
    return pd.DataFrame(rows)


def first_draw_difference(draws, reference):
    """Largest |difference| between draw 0 and the reference run's random_* scores (expect 0)."""
    keys = ["repeat", "fold", "panel", "classifier"]
    first = draws[draws["draw"] == 0].set_index(keys)["macro_f1"]
    original = reference.set_index(keys)["macro_f1"].reindex(first.index)
    return float((first - original).abs().max())


def summarize_draws(draws, reference, margin=MARGIN):
    """Per classifier and panel size: spread of the draw means and how many draws pass each rule."""
    full = reference[reference["panel"] == "full"]
    rows = []
    for (classifier, size), group in draws.groupby(["classifier", "input_genes"]):
        panel = f"random_{size}"
        full_mean = full.loc[full["classifier"] == classifier, "macro_f1"].mean()
        means = group.groupby("draw")["macro_f1"].mean()
        ci_lows = np.array(
            [
                paired_test(pd.concat([full, one]), panel, "full", classifier)["ci_low"]
                for _, one in group.groupby("draw")
            ]
        )
        rows.append(
            {
                "classifier": classifier,
                "panel": panel,
                "draws": len(means),
                "original": means.loc[0],
                "mean": means.mean(),
                "min": means.min(),
                "max": means.max(),
                "within_margin": int((means >= full_mean - margin).sum()),
                "non_inferior": int((ci_lows > -margin).sum()),
            }
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Score independent draws of random genes")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--config", default="configs/baselines.json")
    parser.add_argument("--reference", default="results/final", help="Run with all-gene scores")
    parser.add_argument("--output-dir", default="results/random_draws")
    parser.add_argument("--draws", type=int, default=20)
    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    draws = run_draws(args.data_dir, args.config, args.reference, args.draws)
    draws.to_csv(out_dir / "metrics.tsv", sep="\t", index=False)
    reference = pd.read_csv(Path(args.reference) / "metrics.tsv", sep="\t")
    difference = first_draw_difference(draws, reference)
    print(f"\nDraw 0 vs the reference run's random_* scores: max |difference| = {difference:.2g}")
    summary = summarize_draws(draws, reference)
    summary.to_csv(out_dir / "summary.tsv", sep="\t", index=False)
    print(summary.round(4).to_string(index=False))
    print(f"\nSaved {out_dir / 'metrics.tsv'} and {out_dir / 'summary.tsv'}")


if __name__ == "__main__":
    main()
