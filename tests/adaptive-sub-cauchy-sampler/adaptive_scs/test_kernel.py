"""Fixed-kernel checks against geometry, exact targets and independent chains."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.linalg import solve_triangular

import adaptive_scs.kernel as kernel_module
from adaptive_scs import ProjectionParameters
from adaptive_scs.geometry import project
from adaptive_scs.kernel import _proposal_from_noise, build_kernel, init, validate_state


def parameters(dimension=2, latitude=1.3, dtype=jnp.float64):
    return ProjectionParameters(
        location=jnp.zeros(dimension, dtype=dtype),
        shape=jnp.eye(dimension, dtype=dtype),
        observer_horizontal=jnp.zeros(dimension, dtype=dtype),
        observer_latitude=jnp.asarray(latitude, dtype=dtype),
    )


def normal(position):
    return -0.5 * jnp.dot(position, position)


def reference_proposal(noise, sphere, boundary, step_size):
    """Walk around the great circle one increment at a time (no exit formula)."""
    tangent = noise - (sphere @ noise) * sphere
    norm = np.linalg.norm(tangent)
    if norm == 0:
        return sphere.copy(), False
    direction = tangent / norm
    angle = np.arctan(step_size * norm)
    for count in range(1, 10001):
        proposal = np.cos(count * angle) * sphere + np.sin(count * angle) * direction
        proposal /= np.linalg.norm(proposal)
        if proposal[-1] < boundary:
            return proposal, count > 1
    raise AssertionError("reference stepping out did not terminate")


@pytest.mark.parametrize("dimension", [1, 2, 7])
@pytest.mark.parametrize("boundary", [0.0, 0.1, 0.8])
def test_proposals_match_iterative_great_circle_reference(dimension, boundary):
    rng = np.random.default_rng(137)
    horizontal = rng.normal(size=dimension)
    horizontal /= np.linalg.norm(horizontal)
    height = boundary - 0.05
    sphere = np.append(horizontal * np.sqrt(1 - height**2), height)
    noise = rng.normal(size=(128, dimension + 1))
    proposals, stepped = jax.jit(
        jax.vmap(_proposal_from_noise, in_axes=(0, None, None, None))
    )(jnp.asarray(noise), jnp.asarray(sphere), jnp.asarray(boundary), jnp.array(0.7))
    reference = [reference_proposal(g, sphere, boundary, 0.7) for g in noise]
    np.testing.assert_allclose(proposals, [item[0] for item in reference], atol=2e-13)
    np.testing.assert_array_equal(stepped, [item[1] for item in reference])
    assert np.any(stepped) and np.any(~stepped)
    np.testing.assert_allclose(np.linalg.norm(proposals, axis=1), 1, atol=2e-15)
    assert np.all(proposals[:, -1] < boundary)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_inactive_step_out_branches_are_safe_under_vmap(dtype):
    sphere = jnp.array([1, 0, 0], dtype=dtype)
    # Zero tangent; parallel noise; horizontal great circle (zero latitude
    # radius); then a proposal that actually needs stepping out.
    noise = jnp.array([[0, 0, 0], [4, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=dtype)
    with jax.debug_nans(True):
        proposals, stepped = jax.jit(
            jax.vmap(_proposal_from_noise, in_axes=(0, None, None, None))
        )(noise, sphere, jnp.asarray(0.2, dtype=dtype), jnp.asarray(0.7, dtype=dtype))
        proposals.block_until_ready()
    np.testing.assert_array_equal(proposals[:2], np.tile(sphere, (2, 1)))
    np.testing.assert_array_equal(stepped, [False, False, False, True])
    assert np.isfinite(proposals).all()
    assert np.all(proposals[:, -1] < 0.2)


def test_transition_matches_independent_metropolis_calculation():
    p = parameters()._replace(
        location=jnp.array([0.2, -0.4]),
        shape=jnp.array([[1.3, 0.0], [0.2, 0.7]]),
        observer_horizontal=jnp.array([0.15, -0.1]),
    )
    state = init(jnp.array([0.5, -0.3]), p, normal)
    validate_state(state, p)
    keys = jax.random.split(jax.random.key(12), 64)
    states, info = jax.jit(
        jax.vmap(build_kernel(normal), in_axes=(0, None, None, None))
    )(keys, state, p, jnp.array(1.2))
    expected_acceptance, expected_accepted, expected_positions = [], [], []
    for key in keys:
        proposal_key, acceptance_key = jax.random.split(key)
        noise = np.asarray(jax.random.normal(proposal_key, (3,), dtype=jnp.float64))
        sphere, _ = reference_proposal(
            noise, np.asarray(state.sphere_position), 0.3, 1.2
        )
        ell = float(p.observer_latitude)
        gap = ell - 1 - sphere[-1]
        unscaled = (
            ell * sphere[:-1] - (sphere[-1] + 1) * np.asarray(p.observer_horizontal)
        ) / gap
        position = np.asarray(p.location) + np.asarray(p.shape) @ unscaled
        observer = np.append(p.observer_horizontal, ell - 1)
        jacobian = np.linalg.det(p.shape) * ell**2 * (1 - sphere @ observer) / gap**3
        ratio = (
            -0.5 * (position @ position)
            + np.log(jacobian)
            - float(state.log_density + state.log_jacobian)
        )
        acceptance = np.exp(min(0, ratio))
        accepted = (
            float(jax.random.uniform(acceptance_key, (), dtype=jnp.float64))
            < acceptance
        )
        expected_acceptance.append(acceptance)
        expected_accepted.append(accepted)
        expected_positions.append(position if accepted else state.position)
    np.testing.assert_allclose(
        info.acceptance_probability, expected_acceptance, atol=3e-14
    )
    np.testing.assert_array_equal(info.accepted, expected_accepted)
    np.testing.assert_allclose(states.position, expected_positions, atol=3e-14)
    assert np.any(info.accepted) and np.any(~info.accepted)
    assert not np.any(info.numerical_failure)


@pytest.mark.parametrize("latitude", [1.0, 1.4])
def test_uniform_cap_pushforward_accepts_every_proposal(latitude):
    p = parameters(latitude=latitude)._replace(
        shape=jnp.array([[1.4, 0.0], [0.3, 0.7]])
    )

    def matched_density(position):
        # Independent specialization of the paper's formula for zero horizontal
        # observer. At latitude 1 this is the affine multivariate Cauchy density.
        u = solve_triangular(p.shape, position - p.location, lower=True)
        delta = latitude * (2 - latitude)
        root = jnp.sqrt(latitude**2 + delta * jnp.dot(u, u))
        m = delta / (delta - latitude + root)
        return (
            -jnp.sum(jnp.log(jnp.diag(p.shape)))
            - jnp.log(root)
            + jnp.log(latitude)
            + 2 * jnp.log(m)
        )

    state = init(jnp.array([2.0, -1.0]), p, matched_density)
    transition = build_kernel(matched_density)
    keys = jax.random.split(jax.random.key(24), 256)

    def step(carry, key):
        return transition(key, carry, p, jnp.array(1.2))

    final_state, info = jax.jit(lambda s: jax.lax.scan(step, s, keys))(state)
    validate_state(final_state, p)
    np.testing.assert_allclose(info.acceptance_probability, 1, atol=3e-12)
    assert np.all(info.accepted) and np.any(info.stepped_out)
    assert not np.any(info.numerical_failure)


@pytest.mark.parametrize(
    "value, failure", [(-jnp.inf, False), (jnp.nan, True), (jnp.inf, True)]
)
def test_rejection_preserves_every_cached_field(value, failure):
    p = parameters()

    def target(position):
        return jnp.where(jnp.all(position == 0), 0.0, value)

    state = init(jnp.zeros(2), p, target)
    states, info = jax.jit(
        jax.vmap(build_kernel(target), in_axes=(0, None, None, None))
    )(jax.random.split(jax.random.key(3), 16), state, p, jnp.array(1.0))
    assert not np.any(info.accepted)
    np.testing.assert_array_equal(info.acceptance_probability, np.zeros(16))
    np.testing.assert_array_equal(info.numerical_failure, np.full(16, failure))
    for actual, expected in zip(states, state, strict=True):
        np.testing.assert_array_equal(actual, np.broadcast_to(expected, actual.shape))


@pytest.mark.parametrize("case", ["boundary", "nonfinite", "overflow"])
def test_invalid_geometry_is_rejected_before_target_evaluation(monkeypatch, case):
    p = parameters()
    if case == "boundary":
        boundary = p.observer_latitude - 1
        sphere = jnp.array([jnp.sqrt(1 - boundary**2), 0, boundary])
    elif case == "nonfinite":
        sphere = jnp.array([jnp.nan, 0, -1])
    else:
        p = parameters(latitude=1.0)._replace(shape=jnp.eye(2) * 1e308)
        sphere = jnp.array([0.9, 0, -jnp.sqrt(0.19)])

    def fixed_proposal(*_):
        return sphere, jnp.array(False)

    monkeypatch.setattr(kernel_module, "_proposal_from_noise", fixed_proposal)
    evaluations = []

    def target(position):
        evaluations.append(np.asarray(position))
        return jnp.array(0.0)

    state = init(jnp.zeros(2), p, target)
    validate_state(state, p)
    evaluations.clear()
    new_state, info = build_kernel(target)(jax.random.key(2), state, p, jnp.array(1.0))
    assert info.numerical_failure and not info.accepted
    assert info.acceptance_probability == 0
    np.testing.assert_array_equal(evaluations, [state.position])
    for old, new in zip(state, new_state, strict=True):
        np.testing.assert_array_equal(old, new)


def test_regular_transition_evaluates_target_once():
    evaluations = []

    def target(position):
        evaluations.append(np.asarray(position))
        return normal(position)

    p = parameters()
    state = init(jnp.zeros(2), p, target)
    assert len(evaluations) == 1
    evaluations.clear()
    build_kernel(target)(jax.random.key(7), state, p, jnp.array(1.0))
    assert len(evaluations) == 1


@pytest.mark.parametrize("sign", [-1, 1])
def test_overflow_of_finite_log_density_difference_is_flagged(sign):
    p = parameters()

    def target(position):
        return jnp.where(jnp.all(position == 0), sign * 1e308, -sign * 1e308)

    state = init(jnp.zeros(2), p, target)
    validate_state(state, p)
    new_state, info = jax.jit(build_kernel(target))(
        jax.random.key(5), state, p, jnp.array(1.0)
    )
    assert info.numerical_failure and not info.accepted
    assert info.acceptance_probability == 0
    for old, new in zip(state, new_state, strict=True):
        np.testing.assert_array_equal(old, new)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_batched_scans_match_independent_chains_and_keep_caches_consistent(dtype):
    first = parameters(dtype=dtype)
    second = first._replace(location=jnp.ones(2, dtype=dtype), shape=2 * first.shape)
    batch = jax.tree.map(lambda a, b: jnp.stack([a, b]), first, second)
    positions = jnp.array([[0.2, -0.5], [1.2, 0.4]], dtype=dtype)
    initial = jax.jit(jax.vmap(lambda x, p: init(x, p, normal)))(positions, batch)
    keys = jax.random.split(jax.random.key(19), (20, 2))
    sizes = jnp.array([0.6, 1.2], dtype=dtype)
    transition = build_kernel(normal)

    def run_batched(state):
        def step(carry, step_keys):
            return jax.vmap(transition)(step_keys, carry, batch, sizes)

        return jax.lax.scan(step, state, keys)

    final_batch, batch_info = jax.jit(run_batched)(initial)
    for chain, p in enumerate((first, second)):
        state = jax.tree.map(lambda x: x[chain], initial)
        validate_state(state, p)
        run_single = jax.jit(
            lambda s: jax.lax.scan(
                lambda carry, key: transition(key, carry, p, sizes[chain]),
                s,
                keys[:, chain],
            )
        )
        final, info = run_single(state)
        validate_state(final, p)
        tolerance = 3e-5 if dtype == jnp.float32 else 2e-12
        for actual, expected in zip(final_batch, final, strict=True):
            assert actual.dtype == dtype
            np.testing.assert_allclose(
                actual[chain], expected, atol=tolerance, rtol=tolerance
            )
        for actual, expected in zip(batch_info, info, strict=True):
            np.testing.assert_allclose(
                actual[:, chain], expected, atol=tolerance, rtol=tolerance
            )
        np.testing.assert_allclose(
            project(final.sphere_position, p), final.position, atol=tolerance
        )
        np.testing.assert_allclose(
            final.log_density, normal(final.position), atol=tolerance
        )


@pytest.mark.parametrize("value", [-jnp.inf, jnp.inf, jnp.nan])
def test_initial_target_must_be_finite(value):
    p = parameters()
    state = init(jnp.zeros(2), p, lambda _: jnp.array(value))
    with pytest.raises(ValueError, match="log_density must be finite"):
        validate_state(state, p)


def test_unrepresentable_initial_sphere_state_is_rejected():
    p = parameters()
    state = init(jnp.array([1e200, 0.0]), p, lambda _: jnp.array(0.0))
    with pytest.raises(ValueError, match="finite|bright side"):
        validate_state(state, p)


def test_state_validation_checks_shape_dtype_and_sphere_support():
    p = parameters()
    state = init(jnp.zeros(2), p, normal)
    with pytest.raises(ValueError, match="shape"):
        validate_state(state._replace(log_density=jnp.array([0.0])), p)
    with pytest.raises(TypeError, match="dtype"):
        validate_state(state._replace(position=state.position.astype(jnp.float32)), p)
    with pytest.raises(ValueError, match="unit length"):
        validate_state(state._replace(sphere_position=2 * state.sphere_position), p)
    with pytest.raises(ValueError, match="bright side"):
        validate_state(state._replace(sphere_position=jnp.array([0.0, 0.0, 1.0])), p)
