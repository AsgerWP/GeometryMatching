"""Independent change-of-variables, invariance, gradient, and fitting checks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import multivariate_t

from adaptive_scs import OptimizerConfig, dcs
from adaptive_scs.dcs_geometry import mobius, sample_uniform_ball


def parameters(beta=2.0):
    return dcs.Parameters(
        jnp.array([0.3, -0.2]),
        jnp.array(1.4),
        jnp.array([0.1, -0.15]),
        jnp.array(beta),
    )


@pytest.mark.parametrize("beta", [0.2, 1.0, 2.0, 3.7])
def test_roundtrip_and_independent_jacobian(beta):
    p = parameters(beta)
    for s in [jnp.zeros(2), jnp.array([0.2, -0.4]), jnp.array([0.8, 0.1])]:
        x, log_j = dcs.project_with_log_jacobian(s, p)
        np.testing.assert_allclose(dcs.inverse_project(x, p), s, atol=3e-13)
        jacobian = jax.jacfwd(lambda u: dcs.project(u, p))(s)
        np.testing.assert_allclose(jnp.linalg.slogdet(jacobian)[1], log_j, atol=2e-12)
        expected_log_q = -jnp.log(jnp.pi) - log_j
        np.testing.assert_allclose(
            dcs.log_reference_density(x, p), expected_log_q, atol=2e-12
        )


def test_known_student_t_density_and_extreme_draws():
    p = parameters()._replace(mobius=jnp.zeros(2))
    for x in [p.location, jnp.array([3.0, -4.0]), jnp.array([1e100, -1e100])]:
        expected = multivariate_t.logpdf(
            np.asarray(x),
            loc=np.asarray(p.location),
            shape=np.asarray(p.radius**2 * jnp.eye(2) / 2),
            df=2,
        )
        np.testing.assert_allclose(
            dcs.log_reference_density(x, p), expected, atol=1e-12
        )
    at_origin = jax.grad(
        lambda mu: dcs.log_reference_density(p.location, p._replace(location=mu))
    )(p.location)
    assert np.isfinite(at_origin).all()


@pytest.mark.parametrize("beta", [0.2, 2.0, 5.0])
def test_forward_gradient_including_beta_matches_finite_difference(beta):
    p = parameters(beta)
    x = jnp.array([[2.0, -0.6], [-1.0, 0.4], [0.3, -0.2]])
    derivative = jax.grad(lambda b: dcs.forward_kl_loss(p._replace(beta=b), x))(p.beta)
    h = 1e-5
    difference = (
        dcs.forward_kl_loss(p._replace(beta=p.beta + h), x)
        - dcs.forward_kl_loss(p._replace(beta=p.beta - h), x)
    ) / (2 * h)
    np.testing.assert_allclose(derivative, difference, rtol=2e-7, atol=1e-8)


def test_mobius_inverse_and_boundary_stability():
    delta = jnp.array([0.75, -0.1])
    s = jnp.array([1 - 1e-12, 0.0])
    np.testing.assert_allclose(mobius(mobius(s, delta), -delta), s, atol=2e-14)
    p = parameters()._replace(mobius=delta)
    assert np.isfinite(dcs.project_with_log_jacobian(s, p)[1])
    p = p._replace(mobius=jnp.zeros(2))
    assert np.isfinite(jax.jacfwd(lambda u: dcs.project(u, p))(jnp.zeros(2))).all()


def test_forward_fitting_improves_loss_and_learns_radius_and_beta():
    true = parameters()._replace(mobius=jnp.zeros(2))
    initial = true._replace(
        location=jnp.array([0.8, -0.8]), radius=true.radius * 1.5, beta=jnp.array(1.5)
    )
    draws = sample_uniform_ball(jax.random.key(20), 3000, 2, jnp.float64)
    x = jax.vmap(dcs.project, in_axes=(0, None))(draws, true)
    fit = dcs.fit_forward_kl(
        x, initial, num_steps=150, optimizer=OptimizerConfig(learning_rate=0.01)
    )
    assert float(fit.parameters.beta) != float(initial.beta)
    assert float(fit.parameters.radius) != float(initial.radius)
    assert dcs.forward_kl_loss(fit.parameters, x) < dcs.forward_kl_loss(initial, x)
    assert fit.num_steps == 150
    assert int(fit.rejected_updates) == 0
    dcs.validate_parameters(fit.parameters)


def test_failed_updates_and_invalid_inputs():
    p = parameters()
    with pytest.raises(ValueError, match="radius must be a scalar"):
        dcs.validate_parameters(p._replace(radius=jnp.eye(2)))
    with pytest.raises(ValueError, match="radius must be strictly positive"):
        dcs.validate_parameters(p._replace(radius=jnp.array(0.0)))
    with pytest.raises(ValueError):
        dcs.validate_parameters(p._replace(beta=jnp.array(0.0)))
    with pytest.raises(ValueError):
        dcs.validate_parameters(p._replace(mobius=jnp.ones(2)))
    with pytest.raises(ValueError):
        dcs.fit_forward_kl(jnp.empty((0, 2)), p, num_steps=1)
    with pytest.raises(ValueError):
        dcs.build_kernel(lambda x: -jnp.dot(x, x), "bad")
    # Huge steps cannot corrupt either sampler state or Adam moments.
    fit = dcs.fit_forward_kl(
        jnp.ones((3, 2)), p, num_steps=3, optimizer=OptimizerConfig(learning_rate=1e300)
    )
    assert fit.rejected_updates == 3
    for a, b in zip(fit.parameters, p, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("proposal", ["ball_walk", "rwm"])
def test_domain_rejections_and_numerical_failures(proposal):
    p = parameters()

    def density(x):
        return -jnp.dot(x, x)

    state = dcs.init(p.location, p, density)
    kernel = jax.jit(dcs.build_kernel(density, proposal))
    next_state, info = kernel(jax.random.key(51), state, p, jnp.array(1e8))
    assert info.boundary_rejected
    assert not info.numerical_failure
    assert not info.accepted
    assert info.acceptance_probability == 0
    np.testing.assert_array_equal(next_state.position, state.position)

    def invalid_density(x):
        return jnp.array(jnp.nan, x.dtype)

    next_state, info = jax.jit(dcs.build_kernel(invalid_density, proposal))(
        jax.random.key(52), state, p, jnp.array(0.01)
    )
    assert info.numerical_failure
    assert not info.accepted
    np.testing.assert_array_equal(next_state.position, state.position)


def test_minibatch_reproducibility_and_key_consumption():
    p = parameters()
    x = jnp.ones((10, 2))
    key = jax.random.key(55)
    full = dcs.fit_forward_kl(x, p, num_steps=2, key=key, batch_size=10)
    np.testing.assert_array_equal(
        jax.random.key_data(full.key), jax.random.key_data(key)
    )
    a = dcs.fit_forward_kl(x, p, num_steps=2, key=key, batch_size=4)
    b = dcs.fit_forward_kl(x, p, num_steps=2, key=key, batch_size=4)
    np.testing.assert_array_equal(a.losses, b.losses)
    assert not np.array_equal(jax.random.key_data(a.key), jax.random.key_data(key))
