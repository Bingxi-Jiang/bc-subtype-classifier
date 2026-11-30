"""Build the Canvas submission folder (project/) and project.zip.

Offline steps (the slow part): fit two demo models on one shared split (repeat 0,
fold 0) from the committed fold-wise rankings: the top 50 L1 genes and the top 50
ANOVA genes, each with the same logistic regression pipeline used in the
experiments. Each model is saved as plain arrays (no pickle). A small expression
sample, the final aggregate results and figures are copied in. Then project.ipynb
is generated, executed (well under a minute) and exported to project.html, the
package source is copied to src/, README.md is written and everything is zipped.
"""

import json
import shutil
import time
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from nbclient import NotebookClient
from nbconvert import HTMLExporter

from bc_subtype.baselines import make_pipeline
from bc_subtype.data import load_dataset, make_folds, panel_reference

SPLIT = (0, 0)
DEMO_K = 50
METHODS = {"l1": "L1", "anova": "ANOVA"}
REPO = Path(__file__).resolve().parents[2]


def export_logistic(pipeline, gene_ids, symbols):
    """Plain arrays that reproduce a fitted impute/variance/scale/logistic pipeline."""
    keep = pipeline.named_steps["variance"].get_support()
    scaler = pipeline.named_steps["scale"]
    clf = pipeline.named_steps["classifier"]
    return {
        "gene_id": np.asarray(gene_ids)[keep].astype(str),
        "symbol": np.asarray(symbols)[keep].astype(str),
        "median": pipeline.named_steps["impute"].statistics_[keep],
        "mean": scaler.mean_,
        "scale": scaler.scale_,
        "coef": clf.coef_,
        "intercept": clf.intercept_,
        "classes": clf.classes_.astype(str),
    }


def predict_proba_exported(model, X):
    """Class probabilities from exported arrays; X columns follow model['gene_id']."""
    X = np.where(np.isnan(X), model["median"], X)
    logits = ((X - model["mean"]) / model["scale"]) @ model["coef"].T + model["intercept"]
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=1, keepdims=True)


def fit_demo_models(X, y, genes, rankings, train):
    """Fit the L1-50 and ANOVA-50 logistic regression models on one training split."""
    column = {g: i for i, g in enumerate(genes["gene_id"])}
    symbol = dict(zip(genes["gene_id"], genes["symbol"]))
    models = {}
    for method in METHODS:
        top = rankings[
            (rankings["method"] == method)
            & (rankings["repeat"] == SPLIT[0])
            & (rankings["fold"] == SPLIT[1])
            & (rankings["rank"] <= DEMO_K)
        ].sort_values("rank")["gene_id"]
        ids = top.astype(str).tolist()
        cols = [column[g] for g in ids]
        pipeline = make_pipeline("logistic_regression")
        pipeline.fit(X[np.ix_(train, cols)], y[train])
        models[method] = export_logistic(pipeline, ids, [symbol[g] for g in ids])
        models[method]["_pipeline"] = pipeline
        models[method]["_columns"] = cols
    return models


def notebook_cells():
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    return [
        md(
            "# How few genes do we need to classify breast cancer subtypes?\n\n"
            "CS 184A final project by Paul Jiang, Kary Zheng and Alan He.\n\n"
            "We predict the PAM50 subtype of a breast tumor (Luminal A, Luminal B, "
            "HER2-enriched or Basal-like) from RNA-seq gene expression, and ask how few "
            "genes are enough. This notebook runs in a few seconds. It loads a small "
            "sample of our data and two models we trained offline, makes predictions on "
            "patients the models never saw, and then shows the full results of our "
            "experiments, which were run offline over 25 cross-validation splits."
        ),
        code(
            "import time\n"
            "start = time.time()\n\n"
            "import json\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "from IPython.display import Image, display\n"
            "from sklearn.linear_model import LogisticRegression\n"
            "from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score\n"
            "from sklearn.pipeline import make_pipeline\n"
            "from sklearn.preprocessing import StandardScaler\n\n"
            "pd.set_option('display.precision', 3)\n"
            "CLASSES = ['Luminal A', 'Luminal B', 'Basal-like', 'HER2-enriched']"
        ),
        md(
            "## 1. The data sample\n\n"
            "The full dataset is 945 tumors from the TCGA PanCancer Atlas, each with "
            "log2(RSEM + 1) expression for 20,505 genes. To stay under the 5 MB limit, "
            "this sample keeps all 945 tumors but only the genes our two demo models use, "
            "plus the 50 PAM50 genes. The `split` column marks the training and test "
            "patients of the cross-validation split we use for the demo."
        ),
        code(
            "data = pd.read_csv('data/sample_expression.csv.gz', dtype={'sample_id': str})\n"
            "genes = pd.read_csv('data/genes.csv', dtype={'gene_id': str})\n"
            "print(data.shape[0], 'tumors and', data.shape[1] - 3, 'genes in the sample')\n"
            "pd.crosstab(data['subtype'], data['split']).loc[CLASSES]"
        ),
        md(
            "## 2. Two saved models\n\n"
            "Both models were trained offline on the training patients of this split. "
            "Each keeps 50 genes, chosen on the training patients only: one by an ANOVA "
            "F-test, which scores each gene on its own, and one by L1-regularized logistic "
            "regression, which picks genes jointly and skips redundant ones. A logistic "
            "regression classifier is then fitted on those 50 genes. Each model is stored "
            "as plain arrays (gene list, imputation medians, scaling, coefficients), so "
            "prediction below is a few lines of numpy."
        ),
        code(
            "def load_model(path):\n"
            "    with np.load(path, allow_pickle=False) as f:\n"
            "        return {k: f[k] for k in f.files}\n\n"
            "def predict_proba(model, frame):\n"
            "    X = frame[list(model['gene_id'])].to_numpy(dtype=float)\n"
            "    X = np.where(np.isnan(X), model['median'], X)\n"
            "    logits = ((X - model['mean']) / model['scale']) @ model['coef'].T"
            " + model['intercept']\n"
            "    logits -= logits.max(axis=1, keepdims=True)\n"
            "    p = np.exp(logits)\n"
            "    return p / p.sum(axis=1, keepdims=True)\n\n"
            "models = {'L1': load_model('models/l1_50_logreg.npz'),\n"
            "          'ANOVA': load_model('models/anova_50_logreg.npz')}\n"
            "pam50 = set(genes.loc[genes['in_pam50'], 'gene_id'])\n"
            "for name, m in models.items():\n"
            "    n_pam = sum(g in pam50 for g in m['gene_id'])\n"
            "    print(f\"{name}: {len(m['gene_id'])} genes, {n_pam} of them in PAM50. \"\n"
            "          f\"First ten: {', '.join(m['symbol'][:10])}\")"
        ),
        md(
            "## 3. Predictions on held-out patients\n\n"
            "We score both models on the test patients of this split. Macro-F1 is our main "
            "metric because the classes are imbalanced: it averages the F1 score of the "
            "four subtypes with equal weight."
        ),
        code(
            "test = data[data['split'] == 'test'].reset_index(drop=True)\n"
            "rows, predictions = [], {}\n"
            "for name, m in models.items():\n"
            "    proba = predict_proba(m, test)\n"
            "    pred = m['classes'][proba.argmax(axis=1)]\n"
            "    predictions[name] = (pred, proba)\n"
            "    per_class = f1_score(test['subtype'], pred, labels=CLASSES, average=None)\n"
            "    rows.append({'model': f'{name}, 50 genes',\n"
            "                 'macro-F1': f1_score(test['subtype'], pred, labels=CLASSES,"
            " average='macro'),\n"
            "                 'balanced accuracy':"
            " balanced_accuracy_score(test['subtype'], pred),\n"
            "                 **{f'F1 {c}': v for c, v in zip(CLASSES, per_class)}})\n"
            "pd.DataFrame(rows).set_index('model')"
        ),
        md(
            "On this one split, L1 with 50 genes scores higher than ANOVA with 50 genes. "
            "ANOVA is worse on Luminal A, Luminal B and HER2-enriched, with the largest gap "
            "on Luminal B. The L1 score matches what our full experiment recorded for this "
            "split. One split is noisy; Section 5 shows the averages over all 25 splits. "
            "The confusion matrix below shows that most of L1's errors are between "
            "Luminal A and Luminal B."
        ),
        code(
            "pred, proba = predictions['L1']\n"
            "cm = confusion_matrix(test['subtype'], pred, labels=CLASSES)\n"
            "fig, ax = plt.subplots(figsize=(5, 4))\n"
            "ax.imshow(cm, cmap='Blues')\n"
            "ax.set_xticks(range(4), CLASSES, rotation=30, ha='right')\n"
            "ax.set_yticks(range(4), CLASSES)\n"
            "for i in range(4):\n"
            "    for j in range(4):\n"
            "        ax.text(j, i, cm[i, j], ha='center', va='center',\n"
            "                color='white' if cm[i, j] > cm.max() / 2 else 'black')\n"
            "ax.set_xlabel('Predicted'); ax.set_ylabel('True')\n"
            "ax.set_title('L1, 50 genes: held-out patients')\n"
            "plt.tight_layout(); plt.show()"
        ),
        md(
            "### Where the model works well and where it does not\n\n"
            "Confident correct predictions, then the wrong predictions with the "
            "probability the model gave to the true subtype."
        ),
        code(
            "classes = list(models['L1']['classes'])\n"
            "ex = pd.DataFrame({'sample_id': test['sample_id'], 'true': test['subtype'],\n"
            "                   'predicted': pred, 'confidence': proba.max(axis=1),\n"
            "                   'p(true subtype)': [proba[i, classes.index(t)]\n"
            "                                       for i, t in enumerate(test['subtype'])]})\n"
            "print('Most confident correct predictions')\n"
            "display(ex[ex['true'] == ex['predicted']].nlargest(5, 'confidence'))\n"
            "wrong = ex[ex['true'] != ex['predicted']].sort_values('confidence', ascending=False)\n"
            "print(f'{len(wrong)} wrong predictions out of {len(ex)}')\n"
            "display(wrong.head(8))\n"
            "wrong.groupby(['true', 'predicted']).size().rename('count').to_frame()"
        ),
        md(
            "## 4. Training a model live\n\n"
            "Gene selection with L1 takes over a minute per split, so we did it offline. "
            "Fitting the classifier on the 50 chosen genes is fast, so we refit it here "
            "from the training patients and check that it matches the saved model."
        ),
        code(
            "train = data[data['split'] == 'train']\n"
            "cols = list(models['L1']['gene_id'])\n"
            "t0 = time.time()\n"
            "live = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000,"
            " class_weight='balanced', random_state=184))\n"
            "live.fit(train[cols].fillna(train[cols].median()), train['subtype'])\n"
            "live_pred = live.predict(test[cols].fillna(train[cols].median()))\n"
            "print(f'Trained in {time.time() - t0:.2f} s')\n"
            "print('Macro-F1 of the live model:',"
            " round(f1_score(test['subtype'], live_pred, average='macro'), 3))\n"
            "print('Same predictions as the saved model:',"
            " f\"{(live_pred == predictions['L1'][0]).mean():.0%}\")"
        ),
        md(
            "## 5. Full results over 25 splits\n\n"
            "These were computed offline: 5-fold cross-validation repeated 5 times, with "
            "gene selection redone inside every training split. Each panel is compared "
            "with the all-gene model using a t-test corrected for overlapping splits "
            "(Nadeau and Bengio 2003). A panel is non-inferior when the lower end of the "
            "95% confidence interval of its difference from all genes is above -0.02."
        ),
        code(
            "summary = pd.read_csv('results/summary.tsv', sep='\\t')\n"
            "panels = ['full', 'pam50', 'l1_10', 'l1_25', 'l1_50', 'anova_25', 'anova_50',"
            " 'anova_100', 'anova_500', 'random_50', 'random_500']\n"
            "table = summary.pivot(index='panel', columns='classifier',"
            " values='macro_f1_mean').loc[panels]\n"
            "table.columns = ['Logistic regression', 'Random forest']\n"
            "print('Mean macro-F1 over 25 splits')\n"
            "display(table)\n"
            "tests = pd.read_csv('results/paired_tests.tsv', sep='\\t')\n"
            "key = tests[(tests['reference'] == 'full')"
            " & tests['panel'].isin(['l1_25', 'l1_50', 'anova_100', 'anova_500', 'pam50'])]\n"
            "key[['panel', 'classifier', 'mean_diff', 'ci_low', 'ci_high', 'non_inferior']]"
        ),
        code("display(Image('results/fig1_macro_f1_vs_genes.png', width=900))"),
        md(
            "L1 with 50 genes is non-inferior to all 20,505 genes for both classifiers; "
            "with 25 genes it matches on average but the confidence interval is too wide "
            "to guarantee it. ANOVA needs far more genes, and every selection beats all 20 "
            "random gene sets. The PAM50 genes score highest because the labels were "
            "made from them."
        ),
        md(
            "## 6. Which genes, and how stable\n\n"
            "Selection frequency across the 25 training splits. ANOVA picks nearly the same "
            "genes every time; L1 varies more, but each subtype keeps a core gene that L1 "
            "picks in every split."
        ),
        code(
            "stab = pd.read_csv('results/stability-summary.tsv', sep='\\t')\n"
            "display(stab.pivot(index='k', columns='method', values='mean_pairwise_jaccard')\n"
            "        .rename(columns={'anova': 'ANOVA Jaccard', 'l1': 'L1 Jaccard'}))\n"
            "display(Image('results/fig5_selection_stability.png', width=600))\n"
            "core = pd.read_csv('results/consistent-genes.tsv', sep='\\t')\n"
            "core[core['l1_top25_splits'] >= 20][['symbol', 'in_pam50', 'l1_top25_splits',"
            " 'highest', 'lowest']]"
        ),
        md(
            "## 7. Running the full pipeline\n\n"
            "The code in `src/` reproduces everything above from the public data: "
            "`bc-subtype download` and `bc-subtype prepare` build the cohort, "
            "`bc-subtype rank` selects genes in every split, `bc-subtype baseline "
            "--rankings ...` evaluates all panels, and `bc-subtype stability` and "
            "`bc-subtype interpret` produce the stability and gene tables. The full run "
            "takes about half an hour, which is why this notebook uses saved results."
        ),
        code("print(f'Notebook ran in {time.time() - start:.1f} seconds')"),
    ]


README_LINES = {
    "README.md": "This file: a one-line description of every file in project/.",
    "project.ipynb": "Demo notebook (runs in seconds): loads the data sample and two saved "
    "models, predicts held-out patients, and shows the full 25-split results.",
    "project.html": "The executed notebook with all cell outputs, as HTML.",
    "data/sample_expression.csv.gz": "All 945 TCGA-BRCA tumors with their PAM50 subtype, demo "
    "split (train or test) and log2(RSEM+1) expression of the genes used in the notebook.",
    "data/genes.csv": "Entrez ID, symbol and PAM50 membership of each gene in the sample.",
    "models/l1_50_logreg.npz": "Saved model: top 50 L1-selected genes plus logistic "
    "regression, trained on the demo split's training patients (plain arrays, no pickle).",
    "models/anova_50_logreg.npz": "Saved model: top 50 ANOVA-selected genes plus logistic "
    "regression, trained on the same patients.",
    "models/model_info.json": "How the two models were trained (split, genes, settings).",
    "results/summary.tsv": "Mean and SD of macro-F1 and balanced accuracy over 25 splits for "
    "every gene panel and classifier.",
    "results/paired_tests.tsv": "Corrected paired t-tests: each panel vs all genes, and L1 vs "
    "ANOVA at each size.",
    "results/random_draws_summary.tsv": "Spread of 20 random gene sets per size.",
    "results/stability-summary.tsv": "Jaccard stability and PAM50 overlap of selected genes "
    "per method and size.",
    "results/consistent-genes.tsv": "Consistently selected genes with their mean expression "
    "z-score in each subtype.",
    "results/fig1_macro_f1_vs_genes.png": "Macro-F1 versus number of genes for L1, ANOVA, "
    "random genes, PAM50 and all genes.",
    "results/fig5_selection_stability.png": "Mean pairwise Jaccard similarity of selected "
    "genes versus number of genes.",
    "src/pyproject.toml": "Package definition and dependencies for the code in src/.",
    "src/configs/baselines.json": "Configuration of the 25-split experiment.",
    "src/configs/smoke.json": "Small 2-split configuration for a quick integration check.",
    "src/bc_subtype/__init__.py": "Package marker.",
    "src/bc_subtype/cli.py": "Command-line entry point (bc-subtype) for every step.",
    "src/bc_subtype/download.py": "Downloads and checksum-verifies the public TCGA files.",
    "src/bc_subtype/data.py": "Builds the cohort: barcode matching, labels, log transform, "
    "fold design.",
    "src/bc_subtype/baselines.py": "All-gene, PAM50 and random gene panels plus the fold-local "
    "classifier pipelines.",
    "src/bc_subtype/selection.py": "ANOVA and L1-path gene rankers and the fold-wise ranking "
    "command.",
    "src/bc_subtype/stability.py": "Selection frequency, Jaccard and PAM50 overlap of the "
    "rankings.",
    "src/bc_subtype/interpretation.py": "Expression profiles of selected genes, ERBB2 checks "
    "and the stability figure.",
    "src/bc_subtype/evaluate.py": "Runs every panel and classifier over the shared splits and "
    "records metrics.",
    "src/bc_subtype/compare.py": "Corrected paired t-tests between panels.",
    "src/bc_subtype/random_draws.py": "Evaluates 20 independent random gene sets per size.",
    "src/bc_subtype/tuning.py": "Nested cross-validation check of the logistic regression C.",
    "src/bc_subtype/figures.py": "Draws the evaluation figures.",
    "src/bc_subtype/submission.py": "Builds this submission folder, the models and the notebook.",
    "src/bc_subtype/resources/pam50.tsv": "The 50 PAM50 genes with Entrez IDs.",
    "src/bc_subtype/resources/sources.json": "Pinned URLs and checksums of the data files.",
}


def write_readme(project):
    files = sorted(str(p.relative_to(project)) for p in project.rglob("*") if p.is_file()) + [
        "README.md"
    ]
    lines = ["# project/ contents", ""]
    for name in sorted(set(files)):
        desc = README_LINES.get(name)
        if desc is None and name.startswith("src/tests/"):
            desc = "Automated test for the package (pytest)."
        if desc is None:
            raise ValueError(f"No README description for {name}")
        lines.append(f"- `{name}`: {desc}")
    (project / "README.md").write_text("\n".join(lines) + "\n")


def build(data_dir, output_dir, timeout=60):
    output_dir = Path(output_dir)
    project = output_dir / "project"
    if project.exists():
        shutil.rmtree(project)
    for sub in ("data", "models", "results", "src"):
        (project / sub).mkdir(parents=True)

    X, samples, genes = load_dataset(data_dir)
    y = samples["subtype"].to_numpy()
    folds = make_folds(samples)
    test = folds.loc[
        (folds["repeat"] == SPLIT[0]) & (folds["fold"] == SPLIT[1]), "row_index"
    ].to_numpy()
    train = np.setdiff1d(np.arange(len(samples)), test)
    rankings = pd.read_csv(
        REPO / "docs/validation/selection-rankings.tsv", sep="\t", dtype={"gene_id": str}
    )

    # Models, checked against the fitted scikit-learn pipelines.
    # X is float32, so probabilities agree to about 1e-6; predicted labels must agree exactly.
    models = fit_demo_models(X, y, genes, rankings, train)
    expected = {}
    for method, m in models.items():
        cols, pipeline = m.pop("_columns"), m.pop("_pipeline")
        proba = predict_proba_exported(m, X[np.ix_(test, cols)])
        reference = pipeline.predict_proba(X[np.ix_(test, cols)])
        np.testing.assert_allclose(proba, reference, atol=1e-5)
        expected[method] = pipeline.predict(X[np.ix_(test, cols)])
        assert (m["classes"][proba.argmax(axis=1)] == expected[method]).all()
        np.savez_compressed(project / f"models/{method}_50_logreg.npz", **m)
    (project / "models/model_info.json").write_text(
        json.dumps(
            {
                "split": {
                    "repeat": SPLIT[0],
                    "fold": SPLIT[1],
                    "train": int(len(train)),
                    "test": int(len(test)),
                },
                "genes_per_model": DEMO_K,
                "classifier": "standardize, then LogisticRegression(C=1, lbfgs, class_weight="
                "'balanced'), as in the experiments",
                "gene_selection": "top 50 of the committed fold-wise rankings "
                "(docs/validation/selection-rankings.tsv)",
            },
            indent=2,
        )
        + "\n"
    )

    # Data sample: every tumor, only the genes the notebook needs.
    pam50 = set(panel_reference()["gene_id"].astype(str))
    keep = sorted(set().union(*[set(m["gene_id"]) for m in models.values()]) | pam50, key=int)
    column = {g: i for i, g in enumerate(genes["gene_id"])}
    split = np.where(np.isin(np.arange(len(samples)), test), "test", "train")
    frame = pd.DataFrame(X[:, [column[g] for g in keep]], columns=keep).round(4)
    frame.insert(0, "split", split)
    frame.insert(0, "subtype", y)
    frame.insert(0, "sample_id", samples["sample_id"].to_numpy())
    frame.to_csv(project / "data/sample_expression.csv.gz", index=False)
    # The sample is rounded to 4 decimals; it must give the same test predictions.
    saved = pd.read_csv(project / "data/sample_expression.csv.gz", dtype={"sample_id": str})
    saved_test = saved[saved["split"] == "test"]
    for method, m in models.items():
        proba = predict_proba_exported(m, saved_test[list(m["gene_id"])].to_numpy(float))
        if not (m["classes"][proba.argmax(axis=1)] == expected[method]).all():
            raise AssertionError(f"Rounded sample changes {method} test predictions")
    sub = genes[genes["gene_id"].isin(keep)].copy()
    sub["in_pam50"] = sub["gene_id"].isin(pam50)
    sub.to_csv(project / "data/genes.csv", index=False)

    # Final aggregate results and figures.
    copies = {
        "docs/evaluation/final/summary.tsv": "summary.tsv",
        "docs/evaluation/final/paired_tests.tsv": "paired_tests.tsv",
        "docs/evaluation/random_draws/summary.tsv": "random_draws_summary.tsv",
        "docs/validation/stability-summary.tsv": "stability-summary.tsv",
        "docs/validation/interpretation/consistent-genes.tsv": "consistent-genes.tsv",
        "docs/evaluation/figures/fig1_macro_f1_vs_genes.png": "fig1_macro_f1_vs_genes.png",
        "docs/validation/interpretation/fig5_selection_stability.png": (
            "fig5_selection_stability.png"
        ),
    }
    for source, name in copies.items():
        shutil.copy(REPO / source, project / "results" / name)

    # Source code the team wrote.
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(REPO / "src/bc_subtype", project / "src/bc_subtype", ignore=ignore)
    shutil.copytree(REPO / "tests", project / "src/tests", ignore=ignore)
    shutil.copytree(REPO / "configs", project / "src/configs", ignore=ignore)
    shutil.copy(REPO / "pyproject.toml", project / "src/pyproject.toml")

    # Notebook: generate, execute, export.
    nb = nbformat.v4.new_notebook(cells=notebook_cells())
    nb.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    started = time.time()
    NotebookClient(
        nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": str(project)}}
    ).execute()
    runtime = time.time() - started
    nbformat.write(nb, project / "project.ipynb")
    html, _ = HTMLExporter().from_notebook_node(nb)
    (project / "project.html").write_text(html)

    write_readme(project)
    data_bytes = sum(p.stat().st_size for p in (project / "data").rglob("*") if p.is_file())
    zip_path = shutil.make_archive(str(output_dir / "project"), "zip", output_dir, "project")
    return {
        "project": str(project),
        "zip": zip_path,
        "notebook_seconds": runtime,
        "data_bytes": data_bytes,
        "zip_bytes": Path(zip_path).stat().st_size,
    }
