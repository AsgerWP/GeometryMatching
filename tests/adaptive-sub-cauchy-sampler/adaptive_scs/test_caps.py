"""Surface-area identities, derivatives and distributions for bright caps."""

from math import exp, lgamma, log, pi

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from adaptive_scs import ProjectionParameters
from adaptive_scs.geometry import (
    inverse_project_with_log_jacobian,
    log_cap_area,
    sample_uniform_cap,
)


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_cap_area_matches_low_dimensional_formulas(dimension):
    latitudes = jnp.array([1.0, 1.1, 1.5, 1.9, 1.999998])
    boundary = np.asarray(latitudes) - 1
    if dimension == 1:
        area = pi + 2 * np.arcsin(boundary)
    elif dimension == 2:
        area = 2 * pi * np.asarray(latitudes)
    else:
        area = (
            2
            * pi
            * (pi / 2 + np.arcsin(boundary) + boundary * np.sqrt(1 - boundary**2))
        )
    actual = jax.jit(jax.vmap(lambda latitude: log_cap_area(latitude, dimension)))(
        latitudes
    )
    np.testing.assert_allclose(actual, np.log(area), atol=2e-13, rtol=2e-13)


@pytest.mark.parametrize("dimension", [5, 8, 24])
def test_cap_area_matches_independent_angular_quadrature(dimension):
    nodes, weights = np.polynomial.legendre.leggauss(128)
    log_cross_section = log(2) + dimension / 2 * log(pi) - lgamma(dimension / 2)
    area = jax.jit(lambda latitude: log_cap_area(latitude, dimension))
    for latitude in [1.0, 1.2, 1.8, 1.99]:
        extent = np.arccos(1 - latitude)
        angles = (nodes + 1) * extent / 2
        integral = extent / 2 * np.sum(weights * np.sin(angles) ** (dimension - 1))
        expected = log_cross_section + np.log(integral)
        np.testing.assert_allclose(
            area(jnp.array(latitude)), expected, atol=2e-13, rtol=2e-13
        )


@pytest.mark.parametrize("dimension", [1, 2, 8, 1000])
@pytest.mark.parametrize("latitude", [1.0, 1.4, 1.99])
def test_latitude_gradient_matches_cross_section_area(dimension, latitude):
    value, gradient = jax.jit(
        jax.value_and_grad(lambda ell: log_cap_area(ell, dimension))
    )(jnp.array(latitude))
    # dA/dell = area(S^{d-1}) * (1 - (ell - 1)^2)^((d - 2)/2).
    log_derivative = log(2) + dimension / 2 * log(pi) - lgamma(dimension / 2)
    log_derivative += (dimension - 2) / 2 * np.log(latitude * (2 - latitude))
    expected = exp(log_derivative - float(value))
    assert np.isfinite(value) and np.isfinite(gradient)
    np.testing.assert_allclose(gradient, expected, rtol=2e-11, atol=2e-12)
    if latitude == 1:
        log_hemisphere = (dimension + 1) / 2 * log(pi) - lgamma((dimension + 1) / 2)
        np.testing.assert_allclose(value, log_hemisphere, atol=2e-12)
        assert gradient > 0
    else:
        step = 1e-5
        difference = (
            log_cap_area(jnp.array(latitude + step), dimension)
            - log_cap_area(jnp.array(latitude - step), dimension)
        ) / (2 * step)
        np.testing.assert_allclose(gradient, difference, rtol=3e-7, atol=3e-8)


@pytest.mark.parametrize("dimension", [1, 2, 7])
def test_cap_normalization_and_jacobian_recover_affine_cauchy_density(dimension):
    p = ProjectionParameters(
        location=jnp.linspace(-0.3, 0.5, dimension),
        shape=jnp.diag(jnp.linspace(0.7, 1.8, dimension))
        + jnp.tril(jnp.full((dimension, dimension), 0.1), -1),
        observer_horizontal=jnp.zeros(dimension),
        observer_latitude=jnp.array(1.0),
    )
    unscaled = np.linspace(-2, 3, dimension)
    position = p.location + p.shape @ unscaled
    _, log_j = inverse_project_with_log_jacobian(position, p)
    actual = -log_cap_area(p.observer_latitude, dimension) - log_j
    expected = lgamma((dimension + 1) / 2) - (dimension + 1) / 2 * log(pi)
    expected -= np.linalg.slogdet(p.shape)[1] + (dimension + 1) / 2 * np.log1p(
        unscaled @ unscaled
    )
    np.testing.assert_allclose(actual, expected, atol=2e-13)


@pytest.mark.parametrize("dimension", [1, 2])
@pytest.mark.parametrize("latitude", [1.0, 1.4, 1.99])
def test_uniform_cap_draws_match_low_dimensional_distributions(dimension, latitude):
    draw = jax.jit(
        lambda key, ell: sample_uniform_cap(
            key, ell, num_samples=8192, dimension=dimension
        )
    )
    samples, _ = draw(jax.random.key(37), jnp.array(latitude))
    samples = np.asarray(samples)
    np.testing.assert_allclose(np.linalg.norm(samples, axis=1), 1, atol=2e-15)
    assert np.all(samples[:, -1] < latitude - 1)
    if dimension == 1:
        extent = np.arccos(1 - latitude)
        angle = np.arctan2(samples[:, 0], -samples[:, -1])
        uniform = (angle + extent) / (2 * extent)
    else:
        # On the two-dimensional sphere the height is uniform on [-1, ell-1].
        uniform = (samples[:, -1] + 1) / latitude
        np.testing.assert_allclose(samples[:, :2].mean(axis=0), 0, atol=0.025)
        assert abs(np.mean(samples[:, 0] * samples[:, 1])) < 0.025
    ordered = np.sort(uniform)
    ranks = np.arange(1, len(samples) + 1) / len(samples)
    assert np.max(np.abs(ordered - ranks)) < 0.025
    assert np.max(np.abs(ordered - (ranks - 1 / len(samples)))) < 0.025


def test_hemisphere_moments_in_higher_dimension():
    dimension = 7
    samples, _ = jax.jit(
        lambda key: sample_uniform_cap(
            key, jnp.array(1.0), num_samples=8192, dimension=dimension
        )
    )(jax.random.key(11))
    expected_mean = np.zeros(dimension + 1)
    expected_mean[-1] = -exp(
        lgamma((dimension + 1) / 2) - 0.5 * log(pi) - lgamma((dimension + 2) / 2)
    )
    np.testing.assert_allclose(np.mean(samples, axis=0), expected_mean, atol=0.02)
    np.testing.assert_allclose(
        np.asarray(samples).T @ samples / len(samples),
        np.eye(dimension + 1) / (dimension + 1),
        atol=0.015,
    )


def test_buffer_preserves_accepted_draws_in_order_across_batches():
    key = jax.random.key(6)
    latitude = jnp.array(1.0)
    samples, next_key = jax.jit(
        lambda k: sample_uniform_cap(k, latitude, num_samples=17, dimension=3)
    )(key)
    expected_key, work_key = jax.random.split(key)
    accepted = []
    batches = 0
    while len(accepted) < 17:
        work_key, draw_key = jax.random.split(work_key)
        normals = np.asarray(jax.random.normal(draw_key, (17, 4), dtype=jnp.float64))
        proposals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
        accepted.extend(proposals[proposals[:, -1] < 0])
        batches += 1
    assert batches > 1
    np.testing.assert_allclose(samples, accepted[:17], atol=2e-15)
    np.testing.assert_array_equal(
        jax.random.key_data(next_key), jax.random.key_data(expected_key)
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_cap_functions_preserve_precision_and_batch_independently(dtype):
    latitudes = jnp.array([1.0, 1.3, 1.999998], dtype=dtype)
    keys = jax.random.split(jax.random.key(54), 3)
    draw = jax.jit(
        lambda key, ell: sample_uniform_cap(key, ell, num_samples=63, dimension=4)
    )
    batch, batch_keys = jax.jit(jax.vmap(draw))(keys, latitudes)
    areas = jax.jit(jax.vmap(lambda ell: log_cap_area(ell, 4)))(latitudes)
    assert batch.dtype == areas.dtype == dtype
    for i in range(3):
        single, next_key = draw(keys[i], latitudes[i])
        repeated, _ = draw(keys[i], latitudes[i])
        tolerance = 3e-7 if dtype == jnp.float32 else 2e-15
        np.testing.assert_allclose(batch[i], single, atol=tolerance, rtol=tolerance)
        np.testing.assert_array_equal(single, repeated)
        np.testing.assert_array_equal(
            jax.random.key_data(next_key), jax.random.key_data(batch_keys[i])
        )
        continued, _ = draw(next_key, latitudes[i])
        assert not np.array_equal(single, continued)
        np.testing.assert_allclose(np.linalg.norm(single, axis=1), 1, atol=tolerance)
        assert np.all(single[:, -1] < latitudes[i] - 1)


def test_invalid_latitudes_return_nan_without_hanging_batched_sampling():
    latitudes = jnp.array([-1.0, 0.9, 1.0, 2.0, jnp.nan, jnp.inf])
    keys = jax.random.split(jax.random.key(3), len(latitudes))
    draw = jax.jit(
        jax.vmap(
            lambda key, ell: sample_uniform_cap(key, ell, num_samples=3, dimension=2)
        )
    )
    samples, _ = draw(keys, latitudes)
    areas = jax.jit(jax.vmap(lambda ell: log_cap_area(ell, 2)))(latitudes)
    valid = np.array([False, False, True, False, False, False])
    assert np.isfinite(samples[valid]).all() and np.isfinite(areas[valid]).all()
    assert np.isnan(samples[~valid]).all() and np.isnan(areas[~valid]).all()


@pytest.mark.parametrize(
    "value, error",
    [(0, ValueError), (-1, ValueError), (True, TypeError), (1.5, TypeError)],
)
def test_cap_sizes_must_be_positive_integers(value, error):
    with pytest.raises(error):
        log_cap_area(jnp.array(1.3), value)
    with pytest.raises(error):
        sample_uniform_cap(
            jax.random.key(0), jnp.array(1.3), num_samples=value, dimension=2
        )


@pytest.mark.parametrize(
    "latitude", [jnp.array([1.3]), jnp.array(1), jnp.array(1.3 + 0j)]
)
def test_cap_latitude_must_be_a_real_floating_scalar(latitude):
    with pytest.raises(TypeError, match="scalar"):
        log_cap_area(latitude, 2)
    with pytest.raises(TypeError, match="scalar"):
        sample_uniform_cap(jax.random.key(0), latitude, num_samples=3, dimension=2)
