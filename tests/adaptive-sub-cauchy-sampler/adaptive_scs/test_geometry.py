"""Independent geometric identities and precision checks for the projection."""

from decimal import Decimal, localcontext

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from adaptive_scs import ProjectionParameters, validate_projection
from adaptive_scs.geometry import (
    inverse_project,
    inverse_project_with_log_jacobian,
    log_jacobian,
    project,
    project_with_log_jacobian,
)


def parameters(dimension=2, latitude=1.3, dtype=jnp.float64):
    shape = np.diag(np.linspace(0.7, 1.9, dimension))
    shape += np.tril(np.full((dimension, dimension), 0.15), k=-1)
    return ProjectionParameters(
        location=jnp.asarray(np.linspace(-0.4, 0.7, dimension), dtype=dtype),
        shape=jnp.asarray(shape, dtype=dtype),
        observer_horizontal=jnp.full(dimension, 0.2 / np.sqrt(dimension), dtype=dtype),
        observer_latitude=jnp.asarray(latitude, dtype=dtype),
    )


def decimal_reference(position, p):
    """Evaluate the paper's M and J formulas independently at high precision."""
    with localcontext() as context:
        context.prec = 80

        def convert(value):
            return Decimal.from_float(float(value))

        ell = convert(p.observer_latitude)
        h = list(map(convert, p.observer_horizontal))
        # Forward substitution without a numerical linear-algebra dependency.
        x = []
        for i, value in enumerate(position):
            residual = convert(value) - convert(p.location[i])
            residual -= sum(convert(p.shape[i, j]) * x[j] for j in range(i))
            x.append(residual / convert(p.shape[i, i]))
        delta = 1 - sum(v * v for v in h) - (ell - 1) ** 2
        inner = sum(a * b for a, b in zip(x, h, strict=True))
        root = ((ell - inner) ** 2 + delta * sum(v * v for v in x)).sqrt()
        m = delta / (delta - ell + inner + root)
        z = [m * a + (1 - m) * b for a, b in zip(x, h, strict=True)]
        z.append((1 - m) * ell - 1)
        normal = 1 - sum(a * b for a, b in zip(z[:-1], h, strict=True))
        normal -= z[-1] * (ell - 1)
        log_det = sum(convert(p.shape[i, i]).ln() for i in range(len(x)))
        log_j = log_det + normal.ln() - ell.ln() - (len(x) + 1) * m.ln()
        return np.array(list(map(float, z))), float(log_j)


@pytest.mark.parametrize("dimension", [1, 2, 7])
@pytest.mark.parametrize("latitude", [1.0, 1.3, 1.95])
def test_round_trip_and_paper_formulas(dimension, latitude):
    p = parameters(dimension, latitude)
    validate_projection(p)
    positions = np.random.default_rng(723).normal(size=(8, dimension)) * 3
    positions[0] = p.location
    inverse = jax.jit(jax.vmap(inverse_project_with_log_jacobian, in_axes=(0, None)))
    sphere, log_j = inverse(jnp.asarray(positions), p)
    np.testing.assert_allclose(jnp.linalg.norm(sphere, axis=1), 1, atol=2e-14)
    assert np.all(sphere[:, -1] < latitude - 1)
    mapped, sphere_log_j = jax.jit(
        jax.vmap(project_with_log_jacobian, in_axes=(0, None))
    )(sphere, p)
    np.testing.assert_allclose(mapped, positions, rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(sphere_log_j, log_j, rtol=2e-12, atol=2e-12)
    for i, position in enumerate(positions):
        expected_sphere, expected_log_j = decimal_reference(position, p)
        np.testing.assert_allclose(sphere[i], expected_sphere, atol=2e-14)
        np.testing.assert_allclose(log_j[i], expected_log_j, atol=2e-12)


@pytest.mark.parametrize("dimension", [1, 2, 7])
def test_latitude_one_matches_cauchy_geometry(dimension):
    p = parameters(dimension, latitude=1.0)._replace(
        observer_horizontal=jnp.zeros(dimension)
    )
    unscaled = np.linspace(-2, 3, dimension)
    position = p.location + p.shape @ unscaled
    sphere, log_j = inverse_project_with_log_jacobian(position, p)
    squared_norm = unscaled @ unscaled
    expected = np.append(unscaled, -1) / np.sqrt(1 + squared_norm)
    np.testing.assert_allclose(sphere, expected, atol=1e-14)
    expected_log_j = np.linalg.slogdet(p.shape)[1]
    expected_log_j += (dimension + 1) / 2 * np.log1p(squared_norm)
    np.testing.assert_allclose(log_j, expected_log_j, atol=1e-13)


@pytest.mark.parametrize("dimension", [1, 2, 7])
def test_full_jacobian_matches_autodiff_on_tangent_coordinates(dimension):
    p = parameters(dimension)
    # Select a sphere point directly, independently of inverse_project.
    sphere = np.append(np.linspace(-0.3, 0.4, dimension), -0.7)
    sphere /= np.linalg.norm(sphere)
    tangent_basis = np.linalg.svd(sphere[None, :], full_matrices=True)[2][1:].T

    def chart(local):
        point = sphere + tangent_basis @ local
        return point / jnp.linalg.norm(point)

    derivative = jax.jacfwd(lambda local: project(chart(local), p))(
        jnp.zeros(dimension)
    )
    expected_log_j = np.linalg.slogdet(derivative)[1]
    np.testing.assert_allclose(
        log_jacobian(jnp.asarray(sphere), p), expected_log_j, atol=1e-13
    )
    # The inverse's surface-volume factor must be the reciprocal of J.
    position = project(jnp.asarray(sphere), p)
    np.testing.assert_allclose(inverse_project(position, p), sphere, atol=2e-14)
    inverse_derivative = jax.jacfwd(inverse_project)(position, p)
    inverse_log_j = np.linalg.slogdet(inverse_derivative.T @ inverse_derivative)[1] / 2
    np.testing.assert_allclose(inverse_log_j, -expected_log_j, atol=2e-13)


def test_affine_scale_changes_full_jacobian_by_dimension_times_log_scale():
    p = parameters(3)
    sphere = jnp.array([0.0, 0.0, 0.0, -1.0])
    scaled = p._replace(shape=4 * p.shape, location=p.location + 2)
    np.testing.assert_allclose(
        log_jacobian(sphere, scaled) - log_jacobian(sphere, p),
        3 * np.log(4),
        atol=1e-14,
    )
    np.testing.assert_array_equal(project(sphere, scaled), scaled.location)


def from_coordinates(values):
    """Two-dimensional physical parameters for finite differences."""
    return ProjectionParameters(
        location=values[:2],
        shape=jnp.array([[values[2], 0.0], [values[3], values[4]]]),
        observer_horizontal=values[5:7],
        observer_latitude=values[7],
    )


@pytest.mark.parametrize("position", [[0.6, -0.2], [1e200, -2e200]])
def test_parameter_gradients_match_finite_differences(position):
    values = jnp.array([0.3, -0.4, 1.3, 0.2, 0.8, 0.2, -0.1, 1.3])
    point = jnp.asarray(position)

    def objective(v):
        return inverse_project_with_log_jacobian(point, from_coordinates(v))[1]

    objective_jit = jax.jit(objective)
    actual = jax.jit(jax.grad(objective))(values)
    step = 1e-4 if np.max(np.abs(position)) > 1e100 else 1e-5
    finite_difference = []
    for coordinate in range(len(values)):
        shift = jnp.zeros_like(values).at[coordinate].set(step)
        finite_difference.append(
            (objective_jit(values + shift) - objective_jit(values - shift)) / (2 * step)
        )
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, finite_difference, rtol=2e-6, atol=2e-8)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize(
    "dtype, magnitude, tolerance",
    [(jnp.float32, 1e20, 3e-6), (jnp.float64, 1e200, 2e-13)],
)
def test_tail_log_jacobian_avoids_squared_norm_overflow(
    sign, dtype, magnitude, tolerance
):
    p = parameters(dtype=dtype)
    point = jnp.asarray([sign * magnitude, -0.4 * magnitude], dtype=dtype)
    sphere, log_j = jax.jit(inverse_project_with_log_jacobian)(point, p)
    reference_sphere, reference_log_j = decimal_reference(point, p)
    assert np.isfinite(sphere).all() and np.isfinite(log_j)
    assert sphere.dtype == dtype and log_j.dtype == dtype
    np.testing.assert_allclose(sphere, reference_sphere, rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(log_j, reference_log_j, rtol=tolerance)
    # The Jacobian remains usable even after latitude rounding loses the gap.
    assert sphere[-1] == p.observer_latitude - 1
    assert not np.isfinite(log_jacobian(sphere, p))


def test_float32_and_batched_projections_preserve_precision():
    p = parameters(dtype=jnp.float32)
    other = p._replace(shape=2 * p.shape, location=p.location + 1)
    batch = jax.tree.map(lambda a, b: jnp.stack([a, b]), p, other)
    positions = jnp.array([[0.4, -1.2], [2.3, 0.6]], dtype=jnp.float32)
    sphere = jax.jit(jax.vmap(inverse_project))(positions, batch)
    recovered, log_j = jax.jit(jax.vmap(project_with_log_jacobian))(sphere, batch)
    assert recovered.dtype == log_j.dtype == sphere.dtype == jnp.float32
    np.testing.assert_allclose(recovered, positions, rtol=3e-6, atol=1e-6)


@pytest.mark.parametrize("horizontal, latitude", [(0.999998, 1.0), (0.0, 1.999998)])
def test_observer_near_sphere_boundary(horizontal, latitude):
    p = parameters(latitude=latitude)._replace(
        observer_horizontal=jnp.array([horizontal, 0.0])
    )
    validate_projection(p)
    for position in [jnp.array([-3.0, 0.5]), jnp.array([3.0, 0.5]), p.location]:
        sphere, log_j = jax.jit(inverse_project_with_log_jacobian)(position, p)
        reference_sphere, reference_log_j = decimal_reference(position, p)
        np.testing.assert_allclose(sphere, reference_sphere, rtol=2e-10, atol=2e-10)
        np.testing.assert_allclose(log_j, reference_log_j, rtol=2e-10, atol=2e-10)
        assert sphere[-1] < latitude - 1


def test_cauchy_center_has_finite_correct_parameter_gradients():
    # The quadratic's linear term is exactly zero here. This also tests the
    # derivative at the boundary between the two stable root formulas.
    values = jnp.array([0.3, -0.4, 1.3, 0.2, 0.8, 0.0, 0.0, 1.0])
    position = values[:2]

    def objective(v):
        return inverse_project_with_log_jacobian(position, from_coordinates(v))[1]

    gradient = jax.jit(jax.grad(objective))(values)
    expected = np.array([0.0, 0.0, 1 / 1.3, 0.0, 1 / 0.8, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(gradient, expected, atol=2e-14)


def test_no_clipping_turns_dark_side_into_a_valid_log_jacobian():
    p = parameters()
    north_pole = jnp.array([0.0, 0.0, 1.0])
    assert np.isnan(log_jacobian(north_pole, p))
