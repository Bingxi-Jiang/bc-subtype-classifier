import numpy as np
import pandas as pd

from bc_subtype.tuning import C_GRID, KEY_COMPARISONS, PANELS, summarize_tuning, tuned_model


def test_tuned_model_picks_c_from_the_grid():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 5))
    y = np.repeat(["a", "b", "c"], 20)
    X[y == "b", 0] += 3

    search = tuned_model(seed=0).fit(X, y)

    assert search.best_params_["classifier__C"] in C_GRID
    assert len(search.predict(X)) == 60


def test_summary_pairs_tuned_and_fixed_scores_on_the_tuned_splits_only():
    # The reference run has one more split than the tuned run (as after a --splits test)
    fixed_splits = {"repeat": [0, 0, 1, 1], "fold": [0, 1, 0, 1]}
    tuned_splits = {"repeat": [0, 0, 1], "fold": [0, 1, 0]}
    reference, tuned = [], []
    for i, panel in enumerate(PANELS):
        # Panels differ by a split-dependent amount, so paired differences are not constant
        scores = np.array([0.80, 0.85, 0.82, 0.90]) + np.array([1, 3, 2, 4]) * i / 100
        # pam50: tuning picked C = 1 on every split, so tuned and fixed scores are identical
        same = panel == "pam50"
        reference.append(
            pd.DataFrame(
                {
                    **fixed_splits,
                    "panel": panel,
                    "classifier": "logistic_regression",
                    "train_samples": 80,
                    "test_samples": 20,
                    "macro_f1": scores,
                }
            )
        )
        tuned.append(
            pd.DataFrame(
                {
                    **tuned_splits,
                    "panel": f"{panel}_tuned",
                    "classifier": "logistic_regression",
                    "best_C": [1, 1, 1] if same else [0.1, 0.1, 1],
                    "train_samples": 80,
                    "test_samples": 20,
                    "macro_f1": scores[:3] + (0 if same else np.array([0.01, 0.02, 0.03])),
                }
            )
        )

    effect, key = summarize_tuning(pd.concat(tuned), pd.concat(reference))

    effect = effect.set_index("panel")
    assert effect.loc["pam50", "difference"] == 0
    assert effect.loc["pam50", "p_value"] == 1
    assert effect.loc["pam50", "chosen_C"] == "1 (3)"
    assert np.allclose(effect.drop(index="pam50")["difference"], 0.02)
    assert effect.loc["full", "chosen_C"] == "0.1 (2), 1 (1)"
    assert len(key) == len(KEY_COMPARISONS)
