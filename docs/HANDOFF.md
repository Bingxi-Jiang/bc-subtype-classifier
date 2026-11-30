# Team integration handoff

## Responsibilities from the project proposal

| Team member | Ownership | Initial setup status |
| --- | --- | --- |
| Paul Jiang | Acquire/prepare TCGA-BRCA, barcode/label matching, full/PAM50/random baselines; interpretation/report support | Implemented here, with validation evidence |
| Kary Zheng | ANOVA and L1 feature selection; subset-size comparison; selection stability and PAM50 overlap | Selectors, fold-wise rankings, stability/PAM50 analysis and a first evaluation committed (see below); literature review pending |
| Alan He | Logistic Regression/Random Forest, repeated CV, metrics, visualizations | Baseline reference runner supplied for integration; final evaluation remains with Alan |
| All | Experimental design, integration, interpretation, final report | Shared decisions required as the project develops |

Names identify code ownership only. The proposal's student IDs, email addresses, and PDF are not needed to reproduce this repository.

## Feature selection handoff (Kary → Alan)

**Use the committed gene rankings; do not rerun `bc-subtype rank`.** `docs/validation/selection-rankings.tsv` holds the top 500 ANOVA and L1 genes for each of the 25 shared training splits (gene IDs only, no patient data). The stability analysis, selection frequencies and PAM50 overlap in `docs/validation/` were all computed from this one file, so every evaluation must use it for the gene lists to agree. Rerunning L1 on another platform can change a few selected genes and takes about 40 minutes single-process.

Evaluate the selected panels next to the fixed baselines, on the same splits:

```bash
bc-subtype baseline --config configs/baselines.json \
  --rankings docs/validation/selection-rankings.tsv --output-dir results/selected-eval
```

This adds `anova_<k>` and `l1_<k>` panels for k = 10/25/50/100/500 (override with `"selection_sizes"` in the config). In Python, each split's top-k genes are `rankings.query("method == 'l1' and repeat == r and fold == f and rank <= k")`. `evaluate.selected_panels` maps them to matrix columns and checks that the rankings cover exactly the fold design.

**Platform differences.** Kary's reference run (`docs/validation/selected-*`) was made on macOS; Paul's baselines on Windows, with identical package versions. Compared split by split with Alan's Windows run, Logistic Regression differs in 33 of 425 splits (panel means by at most 0.0013 macro-F1) and Random Forest in 132 (panel means by at most 0.0021); no `within_0_02_of_full` conclusion changes. Report final numbers from a single machine's run. Treat the macOS run as a cross-check: mean differences much above ~0.003 for the same panel and classifier indicate a real discrepancy worth investigating.

`bc-subtype stability` regenerates the stability tables from the rankings without expression data.

## Consume Paul's data

```python
from bc_subtype.data import load_dataset

X, samples, genes = load_dataset("data/processed")
y = samples["subtype"].to_numpy()
# X[i, j] corresponds to samples.iloc[i] and genes.iloc[j].
# X is already log2(RSEM + 1), but has not been imputed or standardized.
```

```python
from bc_subtype.baselines import gene_panels, make_pipeline

panels = gene_panels(genes, sizes=(10, 25, 50, 100, 500), seed=184)
columns = panels["pam50"]
model = make_pipeline("logistic_regression", seed=184)
# Fit model only with an outer training fold, never with all X before CV.
```

Use gene IDs for saved selections and biological joins. Human-readable symbols can be looked up in `genes.tsv` or `pam50_coverage.tsv`. Store the exact gene universe/cohort provenance with experiments.

## Reuse the paired fold assignments

```python
import numpy as np
import pandas as pd

folds = pd.read_csv("data/processed/folds.tsv", sep="\t")
for (repeat, fold), held_out in folds.groupby(["repeat", "fold"]):
    test = held_out["row_index"].to_numpy()
    train = np.setdiff1d(np.arange(len(samples)), test)
    model = make_pipeline("logistic_regression")
    model.fit(X[train][:, columns], y[train])
    predicted = model.predict(X[test][:, columns])
```

The manifest contains each test assignment once per repeat. Every other patient in that repeat is a training patient. Never randomly split individual predictions or mix fold manifests from different cohort fingerprints.

## Add a training-only selector

For an ANOVA extension, insert `SelectKBest(f_classif, k=...)` before the classifier (after scaling for this pipeline). Keep `full`, `pam50`, and `random_*` runs as controls. The example is an integration sketch, not the project's final ANOVA implementation.

```python
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline

base = make_pipeline("logistic_regression")
selected = Pipeline(base.steps[:-1] + [("select", SelectKBest(f_classif, k=25))] + base.steps[-1:])
```

Recover original IDs by applying the fitted variance mask to the input panel's genes, then applying the selector's mask. Do not interpret selector offsets directly against the unfiltered full gene table. L1 selection also belongs inside each training fold. Prespecify how to obtain exact subset sizes from coefficient rankings and how to resolve ties; these are Kary's design choices.

For stability analysis, save selected Entrez sets for each repeat/fold and calculate selection frequencies and Jaccard overlap using those sets. Retain per-fold selections rather than only a final model. PAM50 overlap uses the packaged 50-ID list. Interpret consistently selected genes with primary biological literature; no biological enrichment or stability conclusions have been fabricated in the setup.

## Commands for contributors

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pytest -q
```

Commit code/configs/docs and concise aggregate evidence. Keep source data, patient-level artifacts, generated predictions, virtual environments, and large experiment files in the ignored local directories. The downloader provides reproducible access without committing a 155 MB source file. If the source snapshot must change, update its commit/checksums and regenerate QC, fold manifests, panels, and validation evidence together.

## Building the Canvas submission (project.zip)

`bc-subtype submission` builds `results/submission/project.zip`: the demo notebook (executed, runs in a few seconds) and its HTML export, a 128-gene data sample of all 945 tumors, two saved logistic regression models (top 50 L1 and top 50 ANOVA genes, stored as plain arrays), the final aggregate results and figures, all source code under `src/`, and a one-line-per-file README. It reads the committed results in `docs/`, so every machine produces the same tables and figures. The zip is a generated file, so it is not committed (`results/` is ignored).

Windows, in a clone that already has `.venv` and prepared data:

```powershell
git pull
.\.venv\Scripts\python.exe -m pip install -e ".[dev,submission]"
.\.venv\Scripts\bc-subtype.exe submission
```

A fresh clone needs `.\scripts\setup.ps1 -Python <python.exe>` first (environment, download and prepare). On macOS or Linux, use `.venv/bin/python -m pip install -e '.[dev,submission]'` and `.venv/bin/bc-subtype submission`.

Only one team member submits FinalReport.pdf and project.zip to Canvas. Rebuild the zip if any committed result changes before submission.
