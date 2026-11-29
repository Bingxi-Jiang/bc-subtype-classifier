# Evaluation

Statistics, controls and figures for the gene panels (Alan's part). Everything reuses the shared fold design (repeated stratified 5-fold CV, 5 repeats, seed 184), Kary's fold-wise rankings in `docs/validation/selection-rankings.tsv`, and the pipelines in `baselines.py`. The primary metric is macro-F1 over the four subtypes.

## Reproduce

Run from the repository root after `download` and `prepare` (see the README), with the project's virtual environment (on Windows, `.\.venv\Scripts\python.exe` and `.\.venv\Scripts\bc-subtype.exe`). Times are for one Windows laptop with the configured 2 threads.

| Step | Command | Time | Output |
| --- | --- | --- | --- |
| 1. All panels, fixed hyperparameters | `bc-subtype baseline --rankings docs/validation/selection-rankings.tsv --output-dir results/final` | ~6 min | `results/final/` |
| 2. Paired tests | `python -m bc_subtype.compare --results results/final` | seconds | `results/final/paired_tests.tsv` |
| 3. 20 random gene draws | `python -m bc_subtype.random_draws --draws 20` | ~21 min | `results/random_draws/` |
| 4. Tuning check (logistic regression) | `python -m bc_subtype.tuning` | ~14 min | `results/tuning/` |
| 5. Figures | `python -m bc_subtype.figures --results results/final --out figures` | seconds | `figures/` |

Steps 3 and 4 check that their splits match `results/final` before pairing with it. Draw 0 of step 3 reuses seed 184 and reproduced step 1's random panels exactly.

`docs/evaluation/` holds the aggregate outputs of exactly these runs (Python 3.13.1, scikit-learn 1.9.1; see `final/run.json`). Tables and figures can be regenerated from them without refitting any model:

```bash
python -m bc_subtype.compare --results docs/evaluation/final
python -m bc_subtype.figures --results docs/evaluation/final --random-draws docs/evaluation/random_draws --out docs/evaluation/figures
```

## Methods

- **Paired comparison.** Every panel is scored on the same 25 splits, so two panels are compared split by split. The 25 differences are correlated, because any two training sets share 75-82% of their patients. The variance of their mean therefore uses the corrected resampled t-test (Nadeau & Bengio 2003; Bouckaert & Frank 2004): (1/J + n_test/n_train) s^2, with J = 25 and n_test/n_train = 189/756, instead of s^2/J. Confidence intervals are about 2.7 times wider than a plain paired t-test's.
- **Non-inferiority.** A panel is non-inferior to the all-gene model when the lower end of the corrected 95% CI of (panel − all genes) is above −0.02, the margin set in the proposal.
- **Random control.** There are 20 independent nested random draws per size, using seeds 184 to 203. They are scored with the same pipelines and splits.
- **Tuning check.** The logistic regression C is chosen from {0.001, 0.01, 0.1, 1, 10} by inner stratified 3-fold CV on each outer training split (nested CV), for the six panels behind the main conclusions. Random forest hyperparameters were not tuned.

## Main results

These are for logistic regression unless noted. Full tables are in `docs/evaluation/`.

- **All genes.** All 20,505 genes reach macro-F1 0.893 (random forest 0.892).
- **L1 at 25 and 50 genes.** L1 with 25 genes matches the all-gene model on average (difference −0.001, corrected 95% CI −0.032 to 0.031), but it is not shown to be non-inferior. L1 with 50 genes is non-inferior for both classifiers.
- **ANOVA and random genes.** ANOVA reaches non-inferiority only at 500 genes, and only for random forest. Random genes never reach it.
- **L1 vs ANOVA.** At 25 genes, L1 beats ANOVA by 0.072 (CI 0.038 to 0.105, p = 0.0002) and is better in all 25 splits. The gap is no longer significant at 100 genes (p = 0.28; with random forest it is borderline, p = 0.050).
- **PAM50 genes.** The PAM50 genes beat all genes by 0.043 (CI 0.006 to 0.080, p = 0.024). The labels are defined by these genes.
- **Selection vs random draws.** Both selection methods beat all 20 random draws at every size, for both classifiers.
- **The baseline's random draw.** The single random draw in the baseline run was lucky: it ranked in the top 5 of 20 everywhere. "Random 500 genes within 0.02 of all genes" held for 5 of 20 draws with logistic regression and 0 of 20 with random forest.
- **Tuning.** Tuning C by nested CV changed each panel's mean macro-F1 by at most about 0.005, and every 95% CI included 0. All five key comparisons reached the same conclusions as with C = 1. The all-gene model chose C anywhere from 0.001 to 10, so its accuracy is flat in C.

## Caveats

- **Label circularity.** The labels are PAM50 calls, so the PAM50 panel is favoured by construction.
- **Resolution.** With 945 patients and 5×5 CV, differences smaller than about ±0.03 macro-F1 cannot be resolved.
- **Random draws in the figures.** fig1 shows the mean and range of all 20 random draws. fig3 and fig4 show only the baseline run's single draw.
- **Platform differences.** Results differ slightly between operating systems. Against the macOS reference run (`docs/validation/selected-metrics.tsv`), panel means in this Windows run differ by at most 0.0021 macro-F1 and single splits by up to 0.029, for both classifiers. The run matches the Windows baseline run (`docs/validation/baselines-metrics.tsv`) exactly. All numbers here come from one machine.
- **Single cohort.** The analysis uses one cohort (TCGA-BRCA) with no external validation.

## Files in `docs/evaluation/`

| Path | Contents |
| --- | --- |
| `final/metrics.tsv` | Macro-F1, balanced accuracy and per-class F1 for every split, panel and classifier |
| `final/summary.tsv` | Mean and SD per panel and classifier |
| `final/confusion_matrices.json` | Confusion matrices summed over the 25 splits |
| `final/paired_tests.tsv` | Corrected paired tests: each panel vs all genes, and L1 vs ANOVA at each size |
| `final/run.json` | Configuration, package versions and file hashes of the run |
| `random_draws/metrics.tsv` | Macro-F1 for 20 draws × 5 sizes × 2 classifiers × 25 splits |
| `random_draws/summary.tsv` | Spread over draws, and how many draws pass each rule |
| `tuning/metrics.tsv` | Chosen C and macro-F1 for each split and panel |
| `tuning/effect.tsv` | Tuned minus fixed C, per panel |
| `tuning/comparisons.tsv` | Key comparisons with C tuned for both panels |
| `figures/` | fig1 to fig4 as PNG (200 dpi) and PDF |