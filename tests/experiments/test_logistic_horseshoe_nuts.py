"""Posterior reference generation, subset selection and marginal quantiles."""

import json

import numpy as np
import pytest

from experiments import logistic_horseshoe_nuts as nuts
from experiments.densities import LogisticHorseshoe, build_logistic_design


def test_disjoint_fitting_subsets_and_full_pool_quantiles(tmp_path):
    target = nuts.make_target()
    path = tmp_path / "reference.npz"
    pool = np.arange(30 * target.dimension, dtype=float).reshape(30, target.dimension)
    np.savez(path, fingerprint=nuts._reference_fingerprint(target), pool=pool)
    (train, validation), quantiles = nuts.load_reference(path, target, 8)
    assert (len(train), len(validation)) == (8, 2)
    selected = np.concatenate([train, validation])
    assert len(np.unique(selected[:, 0])) == len(selected)
    assert np.isin(selected[:, 0], pool[:, 0]).all()
    np.testing.assert_array_equal(train, nuts.load_reference(path, target, 8)[0][0])
    np.testing.assert_array_equal(
        quantiles.values, np.quantile(pool, nuts.PROBABILITIES, axis=0)
    )
    with pytest.raises(ValueError, match="too few"):
        nuts.load_reference(path, target, 26)
    with pytest.raises(ValueError, match="does not match"):
        nuts.load_reference(
            path, LogisticHorseshoe(*build_logistic_design(data_seed=2)), 8
        )


def test_nuts_pools_all_chains_and_reuses_matching_settings(tmp_path, monkeypatch):
    args = [
        "--reference-chains",
        "2",
        "--reference-draws-per-chain",
        "5",
        "--reference-warmup",
        "8",
        "--no-progress",
        "--output-dir",
        str(tmp_path),
    ]
    nuts.main(args)
    with np.load(tmp_path / "reference.npz") as saved:
        assert saved["pool"].shape == (10, 41)
        assert np.isfinite(saved["pool"]).all()
        metadata = json.loads(str(saved["metadata"]))
        assert len(metadata["divergences"]) == 2
        assert metadata["warmup"] == 8
    monkeypatch.setattr(
        nuts, "MCMC", lambda *a, **kw: pytest.fail("resampled matching reference")
    )
    nuts.main(args)
