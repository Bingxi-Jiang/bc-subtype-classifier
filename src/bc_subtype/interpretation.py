"""Gene-level interpretation of the fold-wise selections (Kary's part).

Reproduces the numbers in docs/GENE_INTERPRETATION.md and the report's selection
sections that are not already in the stability tables: per-subtype expression
profiles of consistently selected genes, correlations with ERBB2 and with one
anchor gene per group, the ERBB2-high fraction per subtype, and Figure 5.

These are descriptive statistics over the whole cohort, used only to interpret
genes that were already selected inside training folds. Every output is a
gene-level aggregate; no patient-level data is written.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from bc_subtype.data import CLASSES, load_dataset, write_json

# One gene per functional group, each selected by L1 in all 25 splits at k = 25.
ANCHORS = {"luminal": "FOXA1", "basal": "FOXC1", "proliferation": "CENPA", "her2": "ERBB2"}
# Same colors as fig1-fig4 in figures.py.
COLORS = {"l1": "#257de0", "anova": "#f47230"}
LABELS = {"l1": "L1", "anova": "ANOVA"}


def subtype_profile(X, subtypes, names):
    """Mean z-score of each column within each subtype, plus the highest and lowest subtype."""
    X = np.asarray(X, dtype=float)
    z = (X - np.nanmean(X, axis=0)) / np.nanstd(X, axis=0)
    means = pd.DataFrame(z, columns=list(names)).groupby(np.asarray(subtypes)).mean().T
    means = means[[c for c in CLASSES if c in means.columns]]
    means["highest"] = means.idxmax(axis=1)
    means["lowest"] = means.drop(columns="highest").idxmin(axis=1)
    return means


def spearman(a, b):
    return float(spearmanr(a, b).statistic)


def erbb2_high(erbb2, subtypes, reference="Luminal A", percentile=95):
    """Share of each subtype above a high-ERBB2 cutoff set within the reference subtype."""
    erbb2, subtypes = np.asarray(erbb2, dtype=float), np.asarray(subtypes)
    cutoff = float(np.percentile(erbb2[subtypes == reference], percentile))
    high = erbb2 > cutoff
    return {
        "cutoff_log2": cutoff,
        "definition": f"ERBB2 above the {percentile}th percentile of {reference}",
        "fraction_high": {c: float(high[subtypes == c].mean()) for c in CLASSES},
        "n_high": int(high.sum()),
        "share_of_high_that_are_her2_enriched": float((subtypes[high] == "HER2-enriched").mean()),
    }


def plot_stability(summary, out_prefix):
    """Figure 5: mean pairwise Jaccard of the top-k sets versus k, one line per method."""
    sizes = sorted(summary["k"].unique())
    x = np.arange(len(sizes))
    fig, ax = plt.subplots(figsize=(6.5, 3.4), dpi=200)
    for method, dy in [("anova", 10), ("l1", -14)]:
        values = summary.set_index(["method", "k"]).loc[method].loc[sizes, "mean_pairwise_jaccard"]
        ax.plot(x, values, marker="o", lw=2, color=COLORS[method], label=LABELS[method])
        for xi, v in zip(x, values):
            ax.annotate(
                f"{v:.2f}",
                (xi, v),
                textcoords="offset points",
                xytext=(0, dy),
                ha="center",
                fontsize=8,
            )
    ax.set_xticks(x, [str(k) for k in sizes])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Genes kept (k)")
    ax.set_ylabel("Mean pairwise Jaccard")
    ax.set_title("Selection stability across 25 training splits", fontsize=11, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    paths = [out_prefix.with_suffix(".png"), out_prefix.with_suffix(".pdf")]
    for path in paths:
        fig.savefig(path)
    plt.close(fig)
    return paths


def interpret(data_dir, validation_dir, output_dir, l1_min_splits=20, rotate_min_splits=4):
    """Write the interpretation tables, the ERBB2 summary and Figure 5 to output_dir."""
    validation_dir, output_dir = Path(validation_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    X, samples, genes = load_dataset(data_dir)
    subtypes = samples["subtype"].to_numpy()
    column = {g: i for i, g in enumerate(genes["gene_id"])}
    by_symbol = dict(zip(genes["symbol"], genes["gene_id"]))
    freq = pd.read_csv(validation_dir / "selection-frequency.tsv", sep="\t", dtype={"gene_id": str})
    summary = pd.read_csv(validation_dir / "stability-summary.tsv", sep="\t")

    def values(gene_id):
        return X[:, column[gene_id]]

    def profile(table):
        ids = table["gene_id"].tolist()
        prof = subtype_profile(X[:, [column[g] for g in ids]], subtypes, ids)
        return table.merge(prof.round(3), left_on="gene_id", right_index=True)

    def splits(method, k):
        sub = freq[(freq["method"] == method) & (freq["k"] == k)]
        return sub.set_index("gene_id")["splits_selected"]

    l1_25, anova_10 = splits("l1", 25), splits("anova", 10)
    symbols = freq.drop_duplicates("gene_id").set_index("gene_id")[["symbol", "in_pam50"]]

    # 1. Consistently selected genes: L1 top 25 in >= l1_min_splits splits, or ANOVA top 10 always.
    ids = sorted(set(l1_25[l1_25 >= l1_min_splits].index) | set(anova_10[anova_10 == 25].index))
    consistent = symbols.loc[ids].reset_index()
    consistent["l1_top25_splits"] = consistent["gene_id"].map(l1_25).fillna(0).astype(int)
    consistent["anova_top10_splits"] = consistent["gene_id"].map(anova_10).fillna(0).astype(int)
    consistent = profile(consistent).sort_values(["highest", "l1_top25_splits"], ascending=False)
    consistent.to_csv(output_dir / "consistent-genes.tsv", sep="\t", index=False)

    # 2. Every gene that ever appears in ANOVA's top 10.
    anova_any = symbols.loc[anova_10.index].reset_index()
    anova_any["anova_top10_splits"] = anova_any["gene_id"].map(anova_10)
    profile(anova_any).to_csv(output_dir / "anova-top10-profile.tsv", sep="\t", index=False)

    # 3. HER2-enriched genes (and GRB7) against ERBB2: all patients, HER2-E only, the rest.
    erbb2_id = by_symbol["ERBB2"]
    her2 = subtypes == "HER2-enriched"
    her2_ids = consistent.loc[consistent["highest"] == "HER2-enriched", "gene_id"].tolist()
    her2_ids = [g for g in her2_ids if g != erbb2_id] + [by_symbol["GRB7"]]
    rows = []
    for g in her2_ids:
        rows.append(
            {
                "gene_id": g,
                "symbol": genes.loc[genes["gene_id"] == g, "symbol"].item(),
                "spearman_all": spearman(values(g), values(erbb2_id)),
                "spearman_her2_enriched": spearman(values(g)[her2], values(erbb2_id)[her2]),
                "spearman_other_subtypes": spearman(values(g)[~her2], values(erbb2_id)[~her2]),
            }
        )
    pd.DataFrame(rows).round(3).to_csv(output_dir / "her2-correlations.tsv", sep="\t", index=False)

    # 4. Genes that rotate in and out of L1's top 25: closest group anchor by |Spearman|.
    rotating = l1_25[(l1_25 >= rotate_min_splits) & (l1_25 < l1_min_splits)]
    rows = []
    for g, n in rotating.items():
        corr = {grp: abs(spearman(values(g), values(by_symbol[a]))) for grp, a in ANCHORS.items()}
        best = max(corr, key=corr.get)
        rows.append(
            {
                "gene_id": g,
                "symbol": symbols.loc[g, "symbol"],
                "l1_top25_splits": int(n),
                "closest_group": best,
                "closest_anchor": ANCHORS[best],
                "abs_spearman": corr[best],
            }
        )
    rot = pd.DataFrame(rows).round(3).sort_values("l1_top25_splits", ascending=False)
    rot.to_csv(output_dir / "rotating-genes.tsv", sep="\t", index=False)

    # 5. How many HER2-enriched tumors ERBB2 alone would flag.
    erbb2 = erbb2_high(values(erbb2_id), subtypes)
    write_json(output_dir / "erbb2-high.json", erbb2)

    # 6. Figure 5.
    plot_stability(summary, output_dir / "fig5_selection_stability")
    return {"consistent": consistent, "rotating": rot, "erbb2": erbb2}
