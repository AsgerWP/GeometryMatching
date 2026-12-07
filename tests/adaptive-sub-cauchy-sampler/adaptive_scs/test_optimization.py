"""Coordinate restrictions, constrained Adam, rollback and independent states."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from adaptive_scs import ProjectionParameters, ProjectionTuning, validate_projection
from adaptive_scs.kl import forward_kl_loss, reverse_kl_loss
from adaptive_scs.optimization import (
    AdaptiveProjectionOptimizer,
    OptimizerConfig,
    ProjectionOptimizer,
)


def projection(dtype=jnp.float64):
    return ProjectionParameters(
        jnp.array([0.3, -0.4], dtype=dtype),
        jnp.array([[1.2, 0.0], [0.4, 0.7]], dtype=dtype),
        jnp.array([0.2, -0.1], dtype=dtype),
        jnp.array(1.3, dtype=dtype),
    )


def assert_tree_equal(left, right):
    assert jax.tree.structure(left) == jax.tree.structure(right)
    for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True):
        np.testing.assert_array_equal(a, b)


def location_loss(parameters, target):
    return jnp.sum((parameters.location - target) ** 2)


def test_sgd_uses_current_gradient_without_momentum():
    optimizer = AdaptiveProjectionOptimizer(
        location_loss,
        tuning=ProjectionTuning(trainable=("location",), shape_mode="fixed"),
        config=OptimizerConfig(learning_rate=0.1, gradient_clip_norm=0.5),
    )
    state = optimizer.init(projection())
    for target in (jnp.array([2.0, -1.0]), jnp.array([-1.0, 2.0])):
        gradient = 2 * (state.parameters.location - target)
        expected = state.parameters.location - 0.1 * gradient * jnp.minimum(
            1.0, 0.5 / jnp.linalg.norm(gradient)
        )
        state, info = jax.jit(optimizer.step)(state, target)
        np.testing.assert_allclose(state.parameters.location, expected, atol=1e-14)
        assert info.applied and not info.rejected
        assert not jax.tree.leaves(state.opt_state)


@pytest.mark.parametrize("dimension", [1, 50])
@pytest.mark.parametrize("mode", ["full", "scale"])
def test_radius_step_is_scalar_and_preserves_relative_shape(dimension, mode):
    p = ProjectionParameters(
        jnp.zeros(dimension),
        2 * jnp.eye(dimension) + 0.1 * jnp.tril(jnp.ones((dimension, dimension)), -1),
        jnp.zeros(dimension),
        jnp.array(1.5),
    )
    optimizer = AdaptiveProjectionOptimizer(
        lambda p: -jnp.log(jnp.diag(p.shape)).sum(),
        tuning=ProjectionTuning(trainable=(), shape_mode=mode),
        config=OptimizerConfig(
            learning_rate=0.01,
            gradient_clip_norm=100.0,
        ),
    )
    state, info = jax.jit(optimizer.step)(optimizer.init(p))
    assert info.applied
    # d(log det A)/d(log R)=d; a scalar radius step rescales EVERY matrix entry.
    np.testing.assert_allclose(
        state.parameters.shape,
        p.shape * np.exp(0.01 * dimension),
        rtol=2e-14,
        atol=1e-14,
    )
    if mode == "full":
        normalized = state.parameters.shape / jnp.exp(state.coordinates["log_radius"])
        assert float(jnp.log(jnp.diag(normalized)).sum()) == pytest.approx(0, abs=2e-14)
        assert state.coordinates["diagonal_contrasts"].size == dimension - 1


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("mode", ["full", "scale", "fixed"])
def test_initial_state_preserves_parameters_and_uses_only_active_coordinates(
    dtype, mode
):
    p = projection(dtype)
    optimizer = ProjectionOptimizer(
        location_loss, tuning=ProjectionTuning(trainable=("location",), shape_mode=mode)
    )
    state = optimizer.init(p)
    assert_tree_equal(state.parameters, p)
    keys = {"location"}
    if mode == "full":
        keys |= {"lower_triangle", "log_radius", "diagonal_contrasts"}
        assert state.coordinates["lower_triangle"].shape == (1,)
        assert state.coordinates["diagonal_contrasts"].shape == (1,)
        assert state.reference_shape is None
    elif mode == "scale":
        keys.add("log_scale")
        assert state.coordinates["log_scale"] == 0
        assert_tree_equal(state.reference_shape, p.shape)
    assert set(state.coordinates) == keys
    assert all(x.dtype == dtype for x in state.coordinates.values())


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("mode", ["full", "scale", "fixed"])
@pytest.mark.parametrize("reverse", [False, True])
def test_both_kl_objectives_take_finite_steps_and_keep_frozen_fields(
    dtype, mode, reverse
):
    p = projection(dtype)
    data = jnp.array([[0.2, -0.3], [0.5, 0.8], [4.0, -2.0]], dtype=dtype)
    if reverse:
        data = jnp.column_stack((data, -jnp.ones(3, dtype=dtype)))
        data = data / jnp.linalg.norm(data, axis=1, keepdims=True)

        def loss(p, data):
            return reverse_kl_loss(p, data, lambda x: -1.5 * jnp.log1p(jnp.dot(x, x)))
    else:
        loss = forward_kl_loss
    optimizer = ProjectionOptimizer(
        loss, tuning=ProjectionTuning(trainable=("location",), shape_mode=mode)
    )
    state, info = jax.jit(optimizer.step)(optimizer.init(p), data)
    assert info.applied and not info.rejected
    assert info.candidate_loss < info.loss
    validate_projection(state.parameters)
    for x in state.parameters:
        assert x.dtype == dtype
    assert_tree_equal(state.parameters.observer_horizontal, p.observer_horizontal)
    assert_tree_equal(state.parameters.observer_latitude, p.observer_latitude)
    if mode == "fixed":
        assert_tree_equal(state.parameters.shape, p.shape)
    elif mode == "scale":
        ratio = (
            np.asarray(state.parameters.shape)[np.tril_indices(2)]
            / np.asarray(p.shape)[np.tril_indices(2)]
        )
        np.testing.assert_allclose(ratio, ratio[0], rtol=2e-7)


def test_scale_gradient_agrees_with_finite_difference_on_nontrivial_reference():
    p = projection()
    data = jnp.array([[0.0, 1.0], [3.0, -4.0], [-0.2, 0.3]])
    optimizer = ProjectionOptimizer(
        forward_kl_loss, tuning=ProjectionTuning(trainable=(), shape_mode="scale")
    )
    state, info = jax.jit(optimizer.step)(optimizer.init(p), data)
    epsilon = 1e-5
    values = [
        forward_kl_loss(p._replace(shape=jnp.exp(s) * p.shape), data)
        for s in (-epsilon, epsilon)
    ]
    gradient = (values[1] - values[0]) / (2 * epsilon)
    np.testing.assert_allclose(info.gradient_norm, abs(gradient), rtol=1e-8)
    np.testing.assert_allclose(state.opt_state[1][0].mu["log_scale"], 0.1 * gradient)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_full_shape_remains_triangular_positive_and_handles_dimension_one(dtype):
    p = ProjectionParameters(
        jnp.zeros(1, dtype=dtype),
        jnp.ones((1, 1), dtype=dtype),
        jnp.zeros(1, dtype=dtype),
        jnp.array(1.1, dtype=dtype),
    )
    optimizer = ProjectionOptimizer(
        lambda p: jnp.sum(p.shape),
        tuning=ProjectionTuning(trainable=(), shape_mode="full"),
        config=OptimizerConfig(learning_rate=10),
    )
    state, info = jax.jit(optimizer.step)(optimizer.init(p))
    assert info.applied
    assert state.coordinates["lower_triangle"].shape == (0,)
    assert 0 < state.parameters.shape[0, 0] < 0.001
    validate_projection(state.parameters)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize(
    "fields",
    [
        ("observer_horizontal", "observer_latitude"),
        ("observer_horizontal",),
        ("observer_latitude",),
    ],
)
def test_observer_projection_respects_joint_ball_and_frozen_components(dtype, fields):
    p = projection(dtype)
    optimizer = ProjectionOptimizer(
        lambda p: -jnp.sum(p.observer_horizontal) - p.observer_latitude,
        tuning=ProjectionTuning(trainable=fields, shape_mode="fixed"),
        config=OptimizerConfig(learning_rate=5, observer_margin=0.2),
    )
    state, info = jax.jit(optimizer.step)(optimizer.init(p))
    assert info.applied
    validate_projection(state.parameters, observer_margin=0.2)
    for name in p._fields:
        if name not in fields:
            assert_tree_equal(getattr(state.parameters, name), getattr(p, name))
    radius = np.linalg.norm(
        np.append(
            state.parameters.observer_horizontal,
            float(state.parameters.observer_latitude) - 1,
        )
    )
    assert 0.79999 < radius <= 0.8


@pytest.mark.parametrize(
    "fields",
    [
        ("observer_horizontal", "observer_latitude"),
        ("observer_latitude",),
    ],
)
def test_observer_projection_includes_latitude_one(fields):
    optimizer = ProjectionOptimizer(
        lambda p: p.observer_latitude,
        tuning=ProjectionTuning(trainable=fields, shape_mode="fixed"),
        config=OptimizerConfig(learning_rate=5),
    )
    state, info = jax.jit(optimizer.step)(optimizer.init(projection()))
    assert info.applied
    assert state.parameters.observer_latitude == 1
    validate_projection(state.parameters)


def test_global_clipping_and_persistent_adam_match_independent_numpy_recurrence():
    optimizer = ProjectionOptimizer(
        lambda p, weights: jnp.dot(p.location, weights),
        tuning=ProjectionTuning(trainable=("location",), shape_mode="fixed"),
        config=OptimizerConfig(learning_rate=0.02, gradient_clip_norm=2),
    )
    state = optimizer.init(projection())
    step = jax.jit(optimizer.step)
    expected = np.array(state.parameters.location)
    mean = np.zeros(2)
    variance = np.zeros(2)
    for t, weights in enumerate(([3.0, 4.0], [-12.0, 5.0], [0.1, -0.2]), start=1):
        g = np.array(weights)
        norm = np.linalg.norm(g)
        g *= min(1, 2 / norm)
        mean = 0.9 * mean + 0.1 * g
        variance = 0.999 * variance + 0.001 * g**2
        expected -= (
            0.02 * (mean / (1 - 0.9**t)) / (np.sqrt(variance / (1 - 0.999**t)) + 1e-8)
        )
        state, info = step(state, jnp.array(weights))
        assert info.applied
        np.testing.assert_allclose(info.gradient_norm, norm, rtol=1e-14)
        np.testing.assert_allclose(state.parameters.location, expected, rtol=1e-14)
        np.testing.assert_allclose(state.opt_state[1][0].mu["location"], mean)
        np.testing.assert_allclose(state.opt_state[1][0].nu["location"], variance)
        assert state.opt_state[1][0].count == t


def test_nonfinite_update_rolls_back_moments_clock_and_coordinates_then_can_recover():
    optimizer = ProjectionOptimizer(
        location_loss,
        tuning=ProjectionTuning(trainable=("location",), shape_mode="fixed"),
    )
    step = jax.jit(optimizer.step)
    warm, _ = step(optimizer.init(projection()), jnp.ones(2))
    failed, info = step(warm, jnp.array([jnp.nan, 1.0]))
    assert info.rejected and not info.applied
    assert failed.rejected_updates == 1
    assert_tree_equal(failed._replace(rejected_updates=warm.rejected_updates), warm)
    recovered, _ = step(failed, jnp.zeros(2))
    expected, _ = step(warm, jnp.zeros(2))
    assert_tree_equal(
        recovered._replace(rejected_updates=expected.rejected_updates), expected
    )


@pytest.mark.parametrize("failure", ["gradient", "candidate_loss", "diagonal_overflow"])
def test_nonfinite_candidates_or_gradients_reject_even_when_current_loss_is_finite(
    failure,
):
    p = projection()
    if failure == "gradient":

        def loss(p):
            return jnp.sqrt(p.location[0] - 0.3)

        tuning = ProjectionTuning(trainable=("location",), shape_mode="fixed")
    elif failure == "candidate_loss":

        def loss(p):
            return jnp.log(1 - p.location[0])

        tuning = ProjectionTuning(trainable=("location",), shape_mode="fixed")
    else:

        def loss(p):
            return -jnp.sum(jnp.log(jnp.diag(p.shape)))

        tuning = ProjectionTuning(trainable=(), shape_mode="full")
    optimizer = ProjectionOptimizer(
        loss, tuning=tuning, config=OptimizerConfig(learning_rate=1000)
    )
    initial = optimizer.init(p)
    state, info = jax.jit(optimizer.step)(initial)
    assert jnp.isfinite(info.loss)
    assert info.rejected and not info.applied
    assert_tree_equal(
        state._replace(rejected_updates=initial.rejected_updates), initial
    )


def test_online_candidate_must_represent_current_position():
    optimizer = ProjectionOptimizer(
        location_loss,
        tuning=ProjectionTuning(trainable=("location",), shape_mode="fixed"),
    )
    initial = optimizer.init(projection())
    step = jax.jit(optimizer.step)
    _, info = step(initial, jnp.ones(2), current_position=jnp.zeros(2))
    assert info.applied
    state, info = step(initial, jnp.ones(2), current_position=jnp.array([1e200, 0.0]))
    assert info.rejected
    assert_tree_equal(
        state._replace(rejected_updates=initial.rejected_updates), initial
    )


def test_fully_frozen_projection_is_an_exact_noop():
    optimizer = ProjectionOptimizer(
        forward_kl_loss, tuning=ProjectionTuning(trainable=(), shape_mode="fixed")
    )
    initial = optimizer.init(projection())
    state, info = jax.jit(optimizer.step)(
        initial, jnp.zeros((3, 2)), count=jnp.array(2)
    )
    assert_tree_equal(state, initial)
    assert not info.applied and not info.rejected
    assert info.gradient_norm == 0
    assert info.candidate_loss == info.loss


def test_batched_scans_match_independent_chains_with_distinct_scale_references():
    optimizer = ProjectionOptimizer(
        forward_kl_loss,
        tuning=ProjectionTuning(trainable=("location",), shape_mode="scale"),
    )
    p = projection()
    initial = [optimizer.init(p), optimizer.init(p._replace(shape=p.shape * 3))]
    # Each scan step represents a different full block, with independent chain data.
    data = jnp.array(
        [
            [[[0.0, 1.0], [2.0, 3.0]], [[-1.0, 2.0], [-3.0, 4.0]]],
            [[[1.0, 0.0], [1.0, 0.0]], [[jnp.nan, 1.0], [-4.0, 3.0]]],
            [[[2.0, 0.0], [1.0, -1.0]], [[-3.0, 0.0], [-1.0, 2.0]]],
        ]
    )
    stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *initial)
    batched = jax.jit(lambda s, x: jax.lax.scan(jax.vmap(optimizer.step), s, x))
    final, info = batched(stacked, data)
    np.testing.assert_array_equal(
        info.applied, [[True, True], [True, False], [True, True]]
    )
    np.testing.assert_array_equal(final.rejected_updates, [0, 1])
    single = jax.jit(lambda s, x: jax.lax.scan(optimizer.step, s, x))
    for chain in range(2):
        expected, expected_info = single(initial[chain], data[:, chain])
        actual = jax.tree.map(lambda x: x[chain], final)
        for a, b in zip(
            jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
        ):
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(
            info.candidate_loss[:, chain], expected_info.candidate_loss, equal_nan=True
        )
        np.testing.assert_array_equal(
            final.reference_shape[chain], initial[chain].reference_shape
        )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("learning_rate", 0),
        ("learning_rate", -1),
        ("learning_rate", np.inf),
        ("gradient_clip_norm", 0),
        ("gradient_clip_norm", np.nan),
        ("observer_margin", 0),
        ("observer_margin", 1),
        ("observer_margin", np.nan),
    ],
)
def test_invalid_optimizer_settings_are_rejected(name, value):
    with pytest.raises(ValueError, match=name):
        OptimizerConfig(**{name: value})


def test_initial_projection_is_validated_without_clipping():
    optimizer = ProjectionOptimizer(location_loss)
    with pytest.raises(ValueError, match="inside the sphere"):
        optimizer.init(projection()._replace(observer_horizontal=jnp.ones(2)))


@pytest.mark.parametrize(
    ("dtype", "value"),
    [
        (jnp.float32, np.finfo(np.float32).smallest_subnormal),
        (jnp.float64, np.finfo(np.float64).smallest_subnormal),
        (jnp.float32, np.finfo(np.float32).max),
    ],
)
def test_full_mode_rejects_initial_diagonals_that_cannot_roundtrip_log_coordinates(
    dtype, value
):
    p = projection(dtype)._replace(shape=jnp.diag(jnp.array([value, 1.0], dtype=dtype)))
    validate_projection(p)
    with pytest.raises(ValueError, match="cannot be represented in log coordinates"):
        ProjectionOptimizer(location_loss).init(p)
