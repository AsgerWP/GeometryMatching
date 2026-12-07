"""Rolling empirical probabilities against scalar and coordinate-specific quantiles."""

import numpy as np
import pytest

from experiments import scs_comparison as experiment
from experiments.densities import FernandezSteelSkewT
from experiments.logistic_horseshoe_nuts import PosteriorQuantiles


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("window", [1, 4, 11, 12])
def test_cdf_errors_match_direct_window_counts_without_reordering_samples(
    dtype, window
):
    target = PosteriorQuantiles(
        3, np.array([[-2, -1, 0], [0, 1, 2], [2, 3, 4]], dtype=float)
    )
    positions = np.random.default_rng(9).normal(size=(2, 13, 3)).astype(dtype)
    positions[:, 4:7] = positions[:, 3:4]
    positions[0, 7] = target.values[1]
    positions[1, 8] = target.values[0]
    original = positions.copy()
    positions.flags.writeable = False
    steps, errors = experiment.rolling_cdf_errors(
        positions, target, window=window, num_checkpoints=5
    )
    assert steps.size == min(5, max(0, 13 - window + 1))
    for percentile in (5, 50, 95):
        probability = percentile / 100
        reference = target.marginal_quantile(probability)
        values = errors[f"percentile_{percentile}"]
        assert values.shape == (2, steps.size)
        assert values.dtype == np.float64
        for index, step in enumerate(steps):
            observed = (positions[:, step - window : step] <= reference).mean(axis=1)
            expected = np.sqrt(np.mean((observed - probability) ** 2, axis=1))
            np.testing.assert_allclose(values[:, index], expected, atol=1e-15)
    np.testing.assert_array_equal(positions, original)


def test_cdf_errors_include_equalities_and_rejections_without_pooling_chains():
    target = PosteriorQuantiles(1, np.zeros((3, 1)))
    positions = np.array([[[0], [0], [0]], [[1], [1], [1]]], dtype=float)
    steps, errors = experiment.rolling_cdf_errors(positions, target, window=2)
    np.testing.assert_array_equal(steps, [2, 3])
    for percentile in (5, 50, 95):
        probability = percentile / 100
        np.testing.assert_allclose(
            errors[f"percentile_{percentile}"],
            [[1 - probability, 1 - probability], [probability, probability]],
        )


def test_cdf_errors_keep_exact_zeros_for_a_cauchy_target():
    target = FernandezSteelSkewT(1, 1, 1)
    draws = np.array([target.marginal_quantile(p) for p in (np.arange(20) + 0.5) / 20])
    steps, errors = experiment.rolling_cdf_errors(
        draws.reshape(1, -1, 1), target, window=20
    )
    np.testing.assert_array_equal(steps, [20])
    for values in errors.values():
        np.testing.assert_array_equal(values, [[0]])
