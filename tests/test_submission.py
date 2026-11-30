import numpy as np
import pytest

pytest.importorskip("nbformat")  # optional "submission" extra

from bc_subtype.baselines import make_pipeline  # noqa: E402
from bc_subtype.submission import (  # noqa: E402
    export_logistic,
    predict_proba_exported,
    write_readme,
)


def test_exported_arrays_reproduce_the_fitted_pipeline():
    rng = np.random.default_rng(0)
    y = np.repeat(["a", "b", "c"], 20)
    X = rng.normal(size=(60, 5)) + (y == "a")[:, None] * 2.0
    X[:, 3] = 1.0  # constant column: dropped by the variance filter
    X[0, 1] = np.nan  # missing value: filled with the training median
    pipeline = make_pipeline("logistic_regression").fit(X, y)
    model = export_logistic(pipeline, ["g0", "g1", "g2", "g3", "g4"], list("ABCDE"))
    assert model["gene_id"].tolist() == ["g0", "g1", "g2", "g4"]
    kept = X[:, [0, 1, 2, 4]]
    np.testing.assert_allclose(
        predict_proba_exported(model, kept), pipeline.predict_proba(X), atol=1e-10
    )


def test_readme_needs_a_description_for_every_file(tmp_path):
    (tmp_path / "project.ipynb").write_text("{}")
    write_readme(tmp_path)
    assert "`project.ipynb`" in (tmp_path / "README.md").read_text()
    (tmp_path / "mystery.bin").write_text("?")
    with pytest.raises(ValueError, match="mystery.bin"):
        write_readme(tmp_path)
