import numpy as np
import pandas as pd
import pytest

from bc_subtype.baselines import gene_panels
from bc_subtype.data import panel_reference
from bc_subtype.random_draws import random_draws, summarize_draws


def test_draw_zero_is_the_baseline_panel_and_draws_differ():
    genes = pd.DataFrame({"gene_id": panel_reference()["gene_id"].tolist() + ["999999"]})
    panels = random_draws(genes, [10, 25], base_seed=184, n_draws=3)

    baseline = gene_panels(genes, (10, 25), seed=184)
    np.testing.assert_array_equal(panels[(0, "random_10")], baseline["random_10"])
    assert set(panels[(1, "random_10")]) <= set(panels[(1, "random_25")])
    assert not np.array_equal(panels[(0, "random_10")], panels[(1, "random_10")])


def test_summary_counts_the_draws_that_pass_each_rule():
    splits = {"repeat": [0, 0, 1, 1], "fold": [0, 1, 0, 1], "train_samples": 80, "test_samples": 20}
    full = np.array([0.90, 0.92, 0.88, 0.91])
    reference = pd.DataFrame({**splits, "panel": "full", "classifier": "lr", "macro_f1": full})
    close = full - [0.010, 0.012, 0.008, 0.010]
    far = full - [0.05, 0.06, 0.04, 0.05]
    rows = []
    for draw, values in enumerate([close, far]):
        rows.append(
            pd.DataFrame(
                {
                    **splits,
                    "draw": draw,
                    "panel": "random_10",
                    "classifier": "lr",
                    "input_genes": 10,
                    "macro_f1": values,
                }
            )
        )
    draws = pd.concat(rows)

    row = summarize_draws(draws, reference).iloc[0]
    assert row["draws"] == 2
    assert row["original"] == pytest.approx(close.mean())
    assert row["within_margin"] == 1
    assert row["non_inferior"] == 1
