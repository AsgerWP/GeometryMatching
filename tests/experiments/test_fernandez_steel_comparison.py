"""Calibration, probability-scale diagnostics and uncertainty for the appendix grid."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import t

from adaptive_scs import dcs
from experiments import fernandez_steel_comparison as experiment
from experiments import skew_t_comparison
from experiments.densities import FernandezSteelSkewT


@pytest.mark.parametrize("dof", [0.5, 1, 3, 10, 100])
@pytest.mark.parametrize("skewness", [0.5, 1, 1.5])
def test_fernandez_steel_cdf_against_quadrature_and_quantiles(dof, skewness):
    target = FernandezSteelSkewT(3, dof, skewness, location=1, scale=2)
    probabilities = np.array([0.001, 0.05, 0.5, 0.95, 0.999])
    quantiles = np.array([target.marginal_quantile(p) for p in probabilities])
    np.testing.assert_allclose(
        target.marginal_cdf(quantiles), probabilities, atol=2e-11
    )

    def density(x):
        z = (x - 1) / 2
        return t.pdf(z * skewness if z <= 0 else z / skewness, dof) / (
            skewness + 1 / skewness
        )

    for x in [-2, 1, 4]:
        expected = quad(density, -np.inf, min(x, 1), epsabs=1e-10)[0]
        if x > 1:
            expected += quad(density, 1, x, epsabs=1e-10)[0]
        assert target.marginal_cdf(x) == pytest.approx(expected, abs=1e-9)
    endpoints = target.marginal_cdf([-np.inf, np.inf, np.nan], coordinate=1)
    np.testing.assert_array_equal(endpoints[:2], [0, 1])
    assert np.isnan(endpoints[2])


def test_chunked_statistics_match_direct_cdf_counts_and_jumps():
    target = FernandezSteelSkewT(2, 1, 1)
    u = np.array([[0.1, 0.9], [0.1, 0.9], [0.5, 0.5], [0.8, 0.2]])
    initial = np.array([0.4, 0.6])
    positions = t.ppf(u, 1)
    thresholds = np.array([1, 3, 6])
    stats = experiment.ProbabilityStatistics(target, t.ppf(initial, 1), thresholds)
    stats.update(positions[:2])
    stats.update(positions[2:])
    metrics = stats.estimates()
    assert metrics["probability_esjd"] == pytest.approx(
        np.sum(np.diff(np.vstack([initial, u]), axis=0) ** 2) / len(u)
    )
    probs = np.array(experiment.PROBABILITIES)
    marginal_cdf = np.array([(positions <= t.ppf(p, 1)).mean(axis=0) for p in probs])
    assert metrics["coordinate_cdf_mse"] == pytest.approx(
        np.mean((marginal_cdf - probs[:, None]) ** 2)
    )
    norm_cdf = (np.linalg.norm(positions, axis=1)[:, None] <= thresholds).mean(axis=0)
    assert metrics["norm_cdf_mse"] == pytest.approx(np.mean((norm_cdf - probs) ** 2))


@pytest.mark.parametrize(
    "acceptance_rate, expected", [(0.5, 100), (0.1, 1e-6), (None, 1 / 0.234 - 1)]
)
def test_bisection_uses_fixed_states_and_keys(acceptance_rate, expected):
    config = experiment.Config()
    key = jax.random.key(10)
    target = config.make_target(3, 3)
    positions = target.sample(key, 10)
    p = dcs.Parameters(jnp.zeros(3), jnp.array(1.0), jnp.zeros(3), jnp.array(1.0))
    proposal_keys = []

    def acceptance(states, keys, parameters, h):
        assert states is positions
        proposal_keys.append(jax.random.key_data(keys))
        return jnp.asarray(1 / (1 + h) if acceptance_rate is None else acceptance_rate)

    step = experiment.calibrate_step_size(
        config, "dcs_rwm", p, key, positions, acceptance
    )
    assert step == pytest.approx(expected, rel=2e-5)
    for keys in proposal_keys:
        np.testing.assert_array_equal(keys, proposal_keys[0])


def test_gaussian_intervals_use_chain_se_and_rmse_delta_method():
    chains = [
        dict(probability_esjd=2, coordinate_cdf_mse=0.03, norm_cdf_mse=0),
        dict(probability_esjd=4, coordinate_cdf_mse=0.05, norm_cdf_mse=0),
    ]
    cell = dict(dimension=3, dof=1, methods={"iid": chains})
    record = experiment.aggregate([cell])["cells"][0]["methods"]["iid"]
    z = 1.959963984540054
    np.testing.assert_allclose(
        experiment._gaussian_metric_interval(record, "probability_esjd"),
        [3, 3 - z, 3 + z],
    )
    np.testing.assert_allclose(
        experiment._gaussian_metric_interval(record, "coordinate_cdf_mse"),
        [0.2, 0.2 - z * 0.025, 0.2 + z * 0.025],
    )
    estimate, low, high = experiment._gaussian_metric_interval(record, "norm_cdf_mse")
    assert estimate == 0 and np.isnan(low) and np.isnan(high)


@pytest.mark.parametrize("module", [experiment, skew_t_comparison])
def test_grid_saves_and_resumes_each_target(module, tmp_path, monkeypatch):
    options = [
        "--dimensions",
        "2",
        "--dofs",
        "1",
        "--chains",
        "2",
        "--num-steps",
        "8",
        "--chunk-size",
        "3",
        "--fit-steps",
        "2",
        "--reference-samples",
        "12",
        "--validation-samples",
        "4",
        "--fit-batch-size",
        "3",
        "--norm-reference-samples",
        "20",
        "--step-size-reference-samples",
        "6",
        "--step-size-bisection-steps",
        "2",
        "--no-progress",
        "--output-dir",
        str(tmp_path),
    ]
    module.main(options)
    cell = json.loads((tmp_path / "cells" / "d2_dof1.json").read_text())
    assert set(cell["methods"]) == set(experiment.METHODS)
    assert all(len(chains) == 2 for chains in cell["methods"].values())
    png = tmp_path / "performance_vs_dof.png"
    figure = png.read_bytes()
    monkeypatch.setattr(
        experiment, "run_cell", lambda *args: pytest.fail("repeated a completed cell")
    )
    module.main([*options, "--resume"])
    module.main(["--plot-only", "--output-dir", str(tmp_path)])
    assert png.read_bytes() == figure
    with pytest.raises(ValueError, match="matching experiment settings"):
        module.main([*options, "--chains", "3", "--resume"])
