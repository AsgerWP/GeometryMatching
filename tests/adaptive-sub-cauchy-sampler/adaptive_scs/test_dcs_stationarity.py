"""DCS integration contracts and independent nonuniform stationary laws."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import gammaln

from adaptive_scs import OptimizerConfig, dcs
from experiments.fernandez_steel_comparison import build_runners


def parameters(d=2, dtype=jnp.float64):
    return dcs.Parameters(
        jnp.zeros(d, dtype),
        jnp.array(1.0, dtype),
        jnp.zeros(d, dtype),
        jnp.array(2.0, dtype),
    )


@pytest.mark.parametrize("dimension", [1, 3, 10])
@pytest.mark.parametrize("beta", [0.3, 2.0, 7.0])
def test_radial_reference_density_and_jacobian(dimension, beta):
    p = parameters(dimension)._replace(beta=jnp.array(beta))
    x = jnp.linspace(0.4, 1.4, dimension)
    # Direct normalized radial density, independently of the transport code.
    log_volume = dimension / 2 * np.log(np.pi) - gammaln(1 + dimension / 2)
    expected = -log_volume - (1 + dimension / beta) * np.log1p(
        np.linalg.norm(x) ** beta
    )
    np.testing.assert_allclose(dcs.log_reference_density(x, p), expected, atol=2e-13)
    for s in [jnp.zeros(dimension), jnp.ones(dimension) / (2 * np.sqrt(dimension))]:
        derivative = jax.jacfwd(lambda u: dcs.project(u, p))(s)
        np.testing.assert_allclose(
            jnp.linalg.slogdet(derivative)[1], dcs.log_jacobian(s, p), atol=1e-12
        )
        np.testing.assert_allclose(
            dcs.inverse_project(dcs.project(s, p), p), s, atol=2e-13
        )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_mobius_near_constraint_boundary_and_at_radial_zero(dtype):
    delta = jnp.array([1 - 2e-6, 0], dtype)
    p = parameters(dtype=dtype)._replace(mobius=delta)
    s = -delta
    np.testing.assert_array_equal(dcs.mobius(s, delta), jnp.zeros(2, dtype))
    np.testing.assert_array_equal(dcs.project(s, p), p.location)
    np.testing.assert_array_equal(dcs.inverse_project(p.location, p), s)
    assert np.isfinite(jax.jacfwd(lambda v: dcs.project(v, p))(s)).all()
    assert np.isfinite(dcs.log_jacobian(s, p))


def test_tiny_radii_with_small_beta_do_not_underflow_before_radial_power():
    p = parameters(1)._replace(beta=jnp.array(0.01))
    s = jnp.array([1e-200])
    expected = s / np.exp(np.log1p(-np.exp(0.01 * np.log(1e-200))) / 0.01)
    np.testing.assert_allclose(dcs.project(s, p), expected, rtol=1e-12, atol=0)
    np.testing.assert_allclose(dcs.inverse_project(expected, p), s, rtol=1e-12, atol=0)
    expected_log_q = -np.log(2) - 101 * np.log1p(np.exp(0.01 * np.log(1e-200)))
    np.testing.assert_allclose(
        dcs.log_reference_density(s, p), expected_log_q, atol=1e-13
    )


@pytest.mark.parametrize("proposal", ["ball_walk", "rwm"])
@pytest.mark.parametrize("dimension", [1, 5])
def test_nonuniform_student_t_stationary_radial_law(proposal, dimension):
    p = parameters(dimension)
    nu = 6.0

    def target(x):
        return -(dimension + nu) / 2 * jnp.log1p(jnp.dot(x, x))

    key, start_key = jax.random.split(jax.random.key(601))
    # Exactly stationary t_nu with scale I/nu, independently generated.
    normal_key, chi_key = jax.random.split(start_key)
    starts = jax.random.normal(normal_key, (4, dimension)) / jnp.sqrt(
        jax.random.chisquare(chi_key, nu, (4, 1))
    )
    method = "dcs_rwm" if proposal == "rwm" else "dcs_bw"
    _, measure = build_runners(target, method)
    radii = []
    for start, chain_key in zip(starts, jax.random.split(key, 4), strict=True):
        state = dcs.init(start, p, target)
        _, (positions, info) = measure(
            state, chain_key, p, 0.5 / np.sqrt(dimension), 6000
        )
        assert not np.asarray(info.numerical_failure).any()
        radii.extend(np.sum(np.asarray(positions) ** 2, axis=-1))
    radius_squared = np.asarray(radii)
    ball_radius_squared = radius_squared / (1 + radius_squared)
    # Pullback radius squared is Beta(d/2, nu/2), not uniform on the ball.
    np.testing.assert_allclose(
        ball_radius_squared.mean(), dimension / (dimension + nu), atol=0.025
    )
    np.testing.assert_allclose(
        np.mean(ball_radius_squared**2),
        dimension * (dimension + 2) / ((dimension + nu) * (dimension + nu + 2)),
        atol=0.025,
    )


def test_validation_selects_best_parameters():
    p = parameters()
    key = jax.random.key(604)
    draws = jax.random.normal(key, (40, 2)) + 0.5
    result = dcs.fit_forward_kl(
        draws[:33],
        p,
        key=key,
        validation_positions=draws[33:],
        num_steps=8,
        patience=3,
        batch_size=7,
        optimizer=OptimizerConfig(learning_rate=0.03),
    )
    assert result.best_step == np.argmin(result.validation_losses)
    np.testing.assert_allclose(
        dcs.forward_kl_loss(result.parameters, draws[33:]),
        result.best_validation_loss,
        atol=1e-12,
    )


def test_invalid_updates_roll_back_optimizer_state():
    p = parameters()
    updater = dcs.DCSOptimizer(
        dcs.forward_kl_loss, config=OptimizerConfig(learning_rate=1e300)
    )
    before = updater.init(p)
    after, info = jax.jit(updater.step)(before, jnp.ones((3, 2)))
    assert info.rejected
    for old, new in zip(
        jax.tree.leaves(before.opt_state), jax.tree.leaves(after.opt_state), strict=True
    ):
        np.testing.assert_array_equal(old, new)


@pytest.mark.parametrize("proposal", ["ball_walk", "rwm"])
def test_zero_density_is_normal_rejection(proposal):
    p = parameters()
    state = dcs.init(jnp.zeros(2), p, lambda x: jnp.array(0.0))
    updated, info = jax.jit(dcs.build_kernel(lambda x: jnp.array(-jnp.inf), proposal))(
        jax.random.key(605), state, p, jnp.array(0.01)
    )
    assert not info.accepted
    assert not info.numerical_failure
    assert not info.boundary_rejected
    assert info.acceptance_probability == 0
    np.testing.assert_array_equal(updated.position, state.position)
