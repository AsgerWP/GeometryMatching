"""KL values, parameter gradients, fixed references and padded AIR blocks."""

from math import lgamma, log, pi

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.linalg import solve_triangular

from adaptive_scs import ProjectionParameters
from adaptive_scs.geometry import project, sample_uniform_cap
from adaptive_scs.kl import forward_kl_loss, reverse_kl_loss


def from_coordinates(values):
    return ProjectionParameters(
        location=values[:2],
        shape=jnp.array([[values[2], 0.0], [values[3], values[4]]]),
        observer_horizontal=values[5:7],
        observer_latitude=values[7],
    )


def coordinates(dtype=jnp.float64):
    return jnp.array([0.2, -0.3, 1.2, 0.4, 0.7, 0.15, -0.1, 1.3], dtype=dtype)


def positions(dtype=jnp.float64):
    # Repeated observations must retain their weight in the empirical objective.
    return jnp.array([[0.2, -0.3], [0.5, 0.8], [4.0, -2.0], [4.0, -2.0]], dtype=dtype)


def sphere_positions(dtype=jnp.float64):
    points = jnp.array(
        [[0.1, 0.3, -1.0], [-1.0, 0.5, -0.1], [0.9, -0.2, 0.1]], dtype=dtype
    )
    return points / jnp.linalg.norm(points, axis=1, keepdims=True)


def normal(position):
    return -0.5 * jnp.dot(position, position)


def paper_loss(parameters, data, reverse):
    """NumPy reference using the paper's direct M, projection and J formulas."""
    mu, shape, horizontal, latitude = map(np.asarray, parameters)
    ell = float(latitude)
    observer = np.append(horizontal, ell - 1)
    if reverse:
        sphere = np.asarray(data)
        gap = ell - 1 - sphere[:, -1]
        unscaled = (ell * sphere[:, :-1] - (sphere[:, -1:] + 1) * horizontal) / gap[
            :, None
        ]
        points = unscaled @ shape.T + mu
    else:
        points = np.asarray(data)
        unscaled = np.linalg.solve(shape, (points - mu).T).T
        delta = 1 - observer @ observer
        inner = unscaled @ horizontal
        m = delta / (
            delta
            - ell
            + inner
            + np.sqrt((ell - inner) ** 2 + delta * np.sum(unscaled**2, axis=1))
        )
        sphere = np.column_stack(
            (m[:, None] * unscaled + (1 - m[:, None]) * horizontal, (1 - m) * ell - 1)
        )
        gap = m * ell
    jacobian = np.linalg.det(shape) * ell**2 * (1 - sphere @ observer) / gap**3
    log_area = np.log(2 * pi * ell)  # Exact area on S^2.
    if reverse:
        return -log_area - np.mean(-0.5 * np.sum(points**2, axis=1) + np.log(jacobian))
    return log_area + np.mean(np.log(jacobian))


@pytest.mark.parametrize("reverse", [False, True])
def test_losses_match_independent_paper_formulas(reverse):
    p = from_coordinates(coordinates())
    data = sphere_positions() if reverse else positions()
    if reverse:
        actual = jax.jit(lambda p, z: reverse_kl_loss(p, z, normal))(p, data)
    else:
        actual = jax.jit(forward_kl_loss)(p, data)
    np.testing.assert_allclose(actual, paper_loss(p, data, reverse), atol=2e-13)


@pytest.mark.parametrize("reverse", [False, True])
def test_parameter_gradients_match_independent_finite_differences(reverse):
    values = coordinates()
    data = sphere_positions() if reverse else positions()

    def objective(v):
        p = from_coordinates(v)
        return reverse_kl_loss(p, data, normal) if reverse else forward_kl_loss(p, data)

    gradient = jax.jit(jax.grad(objective))(values)
    expected = []
    for coordinate in range(7 if reverse else 8):
        shift = np.zeros(8)
        shift[coordinate] = 1e-5
        plus = paper_loss(from_coordinates(values + shift), data, reverse)
        minus = paper_loss(from_coordinates(values - shift), data, reverse)
        expected.append((plus - minus) / 2e-5)
    if reverse:
        expected.append(0.0)  # Latitude is fixed in the reverse estimator.
    np.testing.assert_allclose(gradient, expected, rtol=3e-8, atol=3e-9)


@pytest.mark.parametrize("dimension", [1, 2, 5])
def test_cauchy_forward_cross_entropy_and_zero_reverse_kl(dimension):
    p = ProjectionParameters(
        location=jnp.linspace(-0.3, 0.5, dimension),
        shape=jnp.diag(jnp.linspace(0.7, 1.8, dimension))
        + jnp.tril(jnp.full((dimension, dimension), 0.1), -1),
        observer_horizontal=jnp.zeros(dimension),
        observer_latitude=jnp.array(1.0),
    )
    constant = (
        lgamma((dimension + 1) / 2)
        - (dimension + 1) / 2 * log(pi)
        - np.linalg.slogdet(p.shape)[1]
    )

    def cauchy(position):
        unscaled = solve_triangular(p.shape, position - p.location, lower=True)
        return constant - (dimension + 1) / 2 * jnp.log1p(jnp.dot(unscaled, unscaled))

    sphere, _ = sample_uniform_cap(
        jax.random.key(14), p.observer_latitude, num_samples=64, dimension=dimension
    )
    points = jax.vmap(project, in_axes=(0, None))(sphere, p)
    np.testing.assert_allclose(
        forward_kl_loss(p, points), -np.mean(jax.vmap(cauchy)(points)), atol=2e-12
    )
    np.testing.assert_allclose(reverse_kl_loss(p, sphere, cauchy), 0, atol=2e-12)


@pytest.mark.parametrize("reverse", [False, True])
def test_reference_datasets_are_not_differentiated(reverse):
    p = from_coordinates(coordinates())
    data = sphere_positions() if reverse else positions()

    def objective(x):
        return reverse_kl_loss(p, x, normal) if reverse else forward_kl_loss(p, x)

    gradient = jax.jit(jax.grad(objective))(data)
    np.testing.assert_array_equal(gradient, np.zeros_like(data))


def test_forward_latitude_gradient_includes_area_at_the_hemisphere():
    p = from_coordinates(coordinates())._replace(
        observer_horizontal=jnp.zeros(2), observer_latitude=jnp.array(1.0)
    )
    # At the south pole J = det(shape), independent of latitude; on S^2,
    # A = 2*pi*latitude, so the entire latitude derivative here is 1.
    gradient = jax.jit(jax.grad(forward_kl_loss))(p, p.location[None, :])
    np.testing.assert_allclose(gradient.observer_latitude, 1, atol=2e-14)


@pytest.mark.parametrize("count", [1, 4])
def test_unused_padding_cannot_change_forward_value_or_gradients(count):
    p = from_coordinates(coordinates())
    data = positions()
    padded = jnp.concatenate((data, jnp.array([[jnp.nan, jnp.inf], [1e200, -1e200]])))
    value_and_grad = jax.jit(jax.value_and_grad(forward_kl_loss))
    actual_value, actual_gradient = value_and_grad(p, padded, count=jnp.array(count))
    expected_value, expected_gradient = value_and_grad(p, data[:count])
    np.testing.assert_allclose(actual_value, expected_value, atol=2e-13)
    for actual, expected in zip(actual_gradient, expected_gradient, strict=True):
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual, expected, atol=2e-13)
    assert not np.isfinite(forward_kl_loss(p, padded))


@pytest.mark.parametrize("count", [0, -1, 5])
def test_invalid_prefix_counts_return_nan(count):
    p = from_coordinates(coordinates())
    assert np.isnan(jax.jit(forward_kl_loss)(p, positions(), count=jnp.array(count)))


@pytest.mark.parametrize("count", [1.5, True, [1]])
def test_prefix_count_must_be_a_scalar_integer(count):
    with pytest.raises(TypeError, match="integer scalar"):
        forward_kl_loss(from_coordinates(coordinates()), positions(), count=count)


@pytest.mark.parametrize(
    "dtype, magnitude", [(jnp.float32, 1e20), (jnp.float64, 1e200)]
)
def test_tail_forward_loss_and_gradients_remain_finite(dtype, magnitude):
    p = from_coordinates(coordinates(dtype))
    data = jnp.array([[magnitude, -magnitude], [-magnitude, magnitude]], dtype=dtype)
    value, gradient = jax.jit(jax.value_and_grad(forward_kl_loss))(p, data)
    assert np.isfinite(value) and value.dtype == dtype
    assert all(np.isfinite(leaf).all() and leaf.dtype == dtype for leaf in gradient)


def test_reverse_loss_uses_actual_projected_points_and_target_derivatives():
    p = from_coordinates(coordinates())
    # An exact binary gap isolates target differentiation from rounding in the
    # small latitude difference used to produce a large projected point.
    height = float(p.observer_latitude) - 1 - 2**-16
    sphere = jnp.array([[np.sqrt(1 - height**2), 0.0, height]])
    value, gradient = jax.jit(
        jax.value_and_grad(lambda p: reverse_kl_loss(p, sphere, normal))
    )(p)
    np.testing.assert_allclose(value, paper_loss(p, sphere, True), rtol=2e-12)
    assert value > 1e8
    np.testing.assert_allclose(gradient.location, project(sphere[0], p), rtol=2e-12)
    assert gradient.observer_latitude == 0


@pytest.mark.parametrize("target_value", [-jnp.inf, jnp.inf, jnp.nan])
def test_nonfinite_reverse_target_is_not_replaced_with_a_finite_loss(target_value):
    p = from_coordinates(coordinates())
    loss = reverse_kl_loss(p, sphere_positions(), lambda _: jnp.array(target_value))
    if np.isnan(target_value):
        assert np.isnan(loss)
    else:
        assert loss == -target_value


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_losses_batch_independently_and_preserve_precision(dtype):
    first = from_coordinates(coordinates(dtype))
    second = first._replace(location=first.location + 1, shape=1.4 * first.shape)
    batch = jax.tree.map(lambda a, b: jnp.stack([a, b]), first, second)
    data = jnp.stack((positions(dtype), positions(dtype) + 0.3))
    caps = jnp.stack((sphere_positions(dtype), sphere_positions(dtype)[::-1]))
    forward = jax.jit(jax.vmap(forward_kl_loss))(batch, data)
    reverse = jax.jit(jax.vmap(lambda p, z: reverse_kl_loss(p, z, normal)))(batch, caps)
    assert forward.dtype == reverse.dtype == dtype
    for i, p in enumerate((first, second)):
        tolerance = 3e-6 if dtype == jnp.float32 else 2e-13
        np.testing.assert_allclose(
            forward[i], forward_kl_loss(p, data[i]), rtol=tolerance, atol=tolerance
        )
        np.testing.assert_allclose(
            reverse[i],
            reverse_kl_loss(p, caps[i], normal),
            rtol=tolerance,
            atol=tolerance,
        )


@pytest.mark.parametrize("reverse", [False, True])
def test_sample_contracts_reject_empty_wrong_shape_and_mixed_precision(reverse):
    p = from_coordinates(coordinates())
    width = 3 if reverse else 2

    def objective(samples):
        return (
            reverse_kl_loss(p, samples, normal)
            if reverse
            else forward_kl_loss(p, samples)
        )

    for shape in [(0, width), (width,), (3, width + 1)]:
        with pytest.raises(ValueError, match="nonempty shape"):
            objective(jnp.empty(shape))
    with pytest.raises(TypeError, match="same dtype"):
        objective(jnp.ones((3, width), dtype=jnp.float32))
    with pytest.raises(TypeError, match="float32 or float64"):
        objective(jnp.ones((3, width), dtype=jnp.int32))


@pytest.mark.parametrize("target", [lambda x: x, lambda x: x[0] + 1j])
def test_reverse_target_must_return_a_real_scalar(target):
    with pytest.raises(TypeError, match="real scalar"):
        reverse_kl_loss(from_coordinates(coordinates()), sphere_positions(), target)
