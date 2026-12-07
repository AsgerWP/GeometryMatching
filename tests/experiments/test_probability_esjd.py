"""Target marginal CDFs and probability-scale jump diagnostics."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import t

from experiments import scs_comparison as experiment
from experiments.densities import SkewMultivariateStudentT


@pytest.mark.parametrize("df", [0.5, 1, 2.5, 5, 30])
@pytest.mark.parametrize("alpha", [-100, -2, 0, 3, 100])
def test_marginal_cdf_matches_integrated_skew_t_density(df, alpha):
    target = SkewMultivariateStudentT([1.0], [[2.0]], df, [alpha])
    points = np.array([-10, -0.2, 0, 0.2, 3, 10.0])

    def pdf(z):
        return (
            2
            * t.pdf(z, df)
            * t.cdf(alpha * z * np.sqrt((df + 1) / (df + z * z)), df + 1)
        )

    expected = []
    left_mass = quad(pdf, -np.inf, 0, epsabs=1e-12, epsrel=1e-12)[0]
    for point in points:
        if point <= 0:
            value = quad(pdf, -np.inf, point, epsabs=1e-12, epsrel=1e-12)[0]
        else:
            value = left_mass + quad(pdf, 0, point, epsabs=1e-12, epsrel=1e-12)[0]
        expected.append(value)
    actual = target.marginal_cdf(1 + 2 * points, coordinate=0)
    np.testing.assert_allclose(actual, expected, atol=2e-11, rtol=1e-10)
    endpoints = target.marginal_cdf(np.array([-np.inf, np.inf, np.nan]), coordinate=0)
    np.testing.assert_array_equal(endpoints[:2], [0, 1])
    assert np.isnan(endpoints[2])


@pytest.mark.parametrize("df", [1, 5])
def test_correlated_skew_t_marginal_cdf_inverts_coordinate_specific_quantiles(df):
    target = SkewMultivariateStudentT(
        [1, -2, 0.5], [[2, 0, 0], [0.7, 1, 0], [-0.4, 0.6, 0.8]], df, [3, -2, 0.5]
    )
    probabilities = np.array([0.01, 0.05, 0.5, 0.95, 0.99])
    quantiles = np.array([target.marginal_quantile(p) for p in probabilities])
    original = quantiles.copy()
    quantiles.flags.writeable = False
    actual = target.marginal_cdf(quantiles)
    np.testing.assert_allclose(
        actual, np.broadcast_to(probabilities[:, None], actual.shape), atol=2e-10
    )
    for coordinate in range(target.dimension):
        np.testing.assert_allclose(
            target.marginal_cdf(quantiles[:, coordinate], coordinate=coordinate),
            probabilities,
            atol=2e-10,
        )
    np.testing.assert_array_equal(quantiles, original)
    assert target.marginal_cdf(quantiles[:0]).shape == (0, 3)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("window", [1, 3, 100])
def test_probability_esjd_counts_first_jump_and_rejections(dtype, window):
    target = SkewMultivariateStudentT([1, -2], [[2, 0], [0, 0.5]], 1, [0, 0])
    probabilities = np.array(
        [
            [[0.1, 0.9], [0.1, 0.9], [0.5, 0.5], [0.8, 0.2]],
            [[0.6, 0.1], [0.2, 0.3], [0.2, 0.3], [0.9, 0.9]],
        ]
    )
    initial_probabilities = np.array([[0.4, 0.6], [0.5, 0.5]])

    def to_positions(u):
        return (
            np.array([1, -2]) + np.array([2, 0.5]) * np.tan(np.pi * (u - 0.5))
        ).astype(dtype)

    positions = to_positions(probabilities)
    initial = to_positions(initial_probabilities)
    positions.flags.writeable = initial.flags.writeable = False
    jumps = np.diff(
        np.concatenate([initial_probabilities[:, None], probabilities], axis=1), axis=1
    )
    squared = np.sum(jumps**2, axis=2)
    effective_window = min(window, squared.shape[1])
    expected = np.array(
        [
            squared[:, index : index + effective_window].mean(axis=1)
            for index in range(squared.shape[1] - effective_window + 1)
        ]
    ).T
    actual = experiment.rolling_esjd(
        positions, initial, window, marginal_cdf=target.marginal_cdf
    )
    np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=1e-7)
    assert np.all((actual >= 0) & (actual <= target.dimension))


def test_euclidean_esjd_includes_initial_positions_and_rejections():
    initial = np.array([[0, 0], [10, 10]])
    positions = np.array([[[3, 4], [3, 4], [6, 8]], [[10, 10], [11, 10], [11, 12]]])
    np.testing.assert_allclose(
        experiment.rolling_esjd(positions, initial, 2), [[12.5, 12.5], [0.5, 2.5]]
    )
