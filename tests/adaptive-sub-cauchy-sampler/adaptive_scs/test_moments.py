"""Spherical empirical moments, direct updates, constraints and AIR integration."""

from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from adaptive_scs import (
    AdaptationConfig,
    MomentConfig,
    ProjectionParameters,
    ProjectionTuning,
    sample,
    validate_projection,
)
from adaptive_scs.geometry import inverse_project, log_jacobian
from adaptive_scs.kernel import init
from adaptive_scs.moments import (
    init_moment_statistics,
    update_moment_block,
    update_moment_statistics,
)


def normal(x):
    return -jnp.dot(x, x) / 2


def projection(dtype=jnp.float64):
    return ProjectionParameters(
        jnp.array([0.2, -0.3], dtype),
        jnp.array([[1.2, 0], [0.4, 0.8]], dtype),
        jnp.array([0.05, -0.1], dtype),
        jnp.array(1.3, dtype),
    )


def statistics(points, *, track=True):
    initial = init_moment_statistics(
        points.shape[1] - 1, points.dtype, track_covariance=track
    )
    return jax.lax.scan(
        lambda s, z: (update_moment_statistics(s, z), None), initial, points
    )[0]


def assert_close(left, right, tolerance=2e-12):
    assert jax.tree.structure(left) == jax.tree.structure(right)
    for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True):
        if jax.dtypes.issubdtype(a.dtype, jax.dtypes.prng_key):
            a, b = jax.random.key_data(a), jax.random.key_data(b)
        np.testing.assert_allclose(a, b, rtol=tolerance, atol=tolerance, equal_nan=True)


def test_config_defaults_and_validation():
    assert AdaptationConfig().adaptation_rule == "forward-kl"
    assert MomentConfig() == MomentConfig(0.1, 0.1, 0.01, 0.01, 0.01)
    with pytest.raises(ValueError, match="adaptation_rule"):
        AdaptationConfig(adaptation_rule="other")
    with pytest.raises(TypeError, match="MomentConfig"):
        AdaptationConfig(moments={})
    for name in MomentConfig.__dataclass_fields__:
        for invalid in (-1, np.inf, np.nan):
            with pytest.raises(ValueError, match=name):
                MomentConfig(**{name: invalid})
    with pytest.raises(ValueError, match="shape_gain"):
        MomentConfig(shape_gain=1)


@pytest.mark.parametrize("track", [True, False])
def test_welford_matches_empirical_moments_with_repeated_states(track):
    points = jnp.array(
        [[0.8, 0, -0.6], [0.8, 0, -0.6], [0, 0.6, -0.8], [-0.6, 0, -0.8]]
    )
    stats = jax.jit(partial(statistics, track=track))(points)
    centered = np.asarray(points) - np.asarray(points).mean(axis=0)
    covariance = centered.T @ centered / len(points)
    np.testing.assert_allclose(stats.mean_horizontal, points[:, :-1].mean(axis=0))
    np.testing.assert_allclose(stats.mean_centered_latitude, points[:, -1].mean())
    np.testing.assert_allclose(stats.latitude_m2 / stats.count, covariance[-1, -1])
    np.testing.assert_allclose(
        stats.cross_m2 / stats.count, covariance[-1, :-1], atol=1e-16
    )
    if track:
        np.testing.assert_allclose(
            stats.horizontal_m2 / stats.count, covariance[:-1, :-1]
        )
    else:
        assert stats.horizontal_m2 is None


@pytest.mark.parametrize("mode", ["full", "scale", "fixed"])
def test_simultaneous_updates_match_independent_reference_and_refresh_cache(mode):
    p = projection()
    state = init(jnp.array([0.4, 0.6]), p, normal)
    points = jnp.array([[0.8, 0, -0.6], [0, 0.6, -0.8], [-0.6, 0, -0.8]])
    stats = statistics(points, track=mode == "full")
    config = AdaptationConfig(
        adaptation_rule="moments", tuning=ProjectionTuning(shape_mode=mode)
    )
    updated, cache, info = jax.jit(partial(update_moment_block, config=config))(
        p, state, stats
    )
    mean = np.asarray(points).mean(axis=0)
    centered = np.asarray(points) - mean
    covariance = centered.T @ centered / len(points)
    shape = np.asarray(p.shape)
    if mode == "full":
        horizontal = covariance[:-1, :-1]
        root = np.linalg.cholesky(
            0.99 * np.eye(2) + 0.01 * 2 * horizontal / np.trace(horizontal)
        )
        shape = shape @ (root / np.linalg.det(root) ** 0.5)
    if mode != "fixed":
        shape = np.exp(0.1 * mean[-1]) * shape
    np.testing.assert_allclose(updated.shape, shape, atol=1e-14)
    np.testing.assert_allclose(
        updated.location, p.location + 0.1 * (p.shape @ mean[:-1])
    )
    np.testing.assert_allclose(
        updated.observer_latitude,
        p.observer_latitude + 0.01 * (1 - 2 * covariance[-1, -1]),
    )
    np.testing.assert_allclose(
        updated.observer_horizontal, p.observer_horizontal - 0.02 * covariance[-1, :-1]
    )
    assert info.applied and not info.rejected
    assert not info.observer_constrained
    assert_close(cache.position, state.position)
    assert_close(cache.log_density, state.log_density)
    assert_close(cache.sphere_position, inverse_project(state.position, updated))
    assert_close(cache.log_jacobian, log_jacobian(cache.sphere_position, updated))
    if mode != "fixed":
        # Only the radius update changes volume, including for nonidentity initial shape.
        assert np.linalg.det(updated.shape) / np.linalg.det(p.shape) == pytest.approx(
            np.exp(0.2 * mean[-1])
        )


@pytest.mark.parametrize("dimension", [1, 3, 8])
def test_shape_correction_handles_singular_covariance_and_preserves_volume(dimension):
    p = ProjectionParameters(
        jnp.zeros(dimension), jnp.eye(dimension), jnp.zeros(dimension), jnp.array(1.2)
    )
    state = init(jnp.zeros(dimension), p, normal)
    points = (
        jnp.zeros((2, dimension + 1))
        .at[:, 0]
        .set(jnp.array([-0.6, 0.6]))
        .at[:, -1]
        .set(-0.8)
    )
    config = AdaptationConfig(
        adaptation_rule="moments",
        tuning=ProjectionTuning(trainable=()),
        moments=MomentConfig(radius_gain=0, shape_gain=0.8),
    )
    updated, _, info = jax.jit(partial(update_moment_block, config=config))(
        p, state, statistics(points)
    )
    assert info.applied
    validate_projection(updated)
    assert np.linalg.det(updated.shape) == pytest.approx(1)
    if dimension > 1:
        assert updated.shape[0, 0] > updated.shape[1, 1]
    else:
        assert_close(updated.shape, p.shape)


def test_zero_covariance_leaves_shape_unchanged_and_marks_anisotropy_undefined():
    p = projection()
    config = AdaptationConfig(
        adaptation_rule="moments",
        tuning=ProjectionTuning(trainable=()),
        moments=MomentConfig(radius_gain=0),
    )
    points = jnp.broadcast_to(jnp.array([0, 0, -1.0]), (4, 3))
    updated, _, info = update_moment_block(
        p, init(jnp.zeros(2), p, normal), statistics(points), config=config
    )
    assert_close(updated, p)
    assert info.applied and jnp.isnan(info.shape_anisotropy)


@pytest.mark.parametrize(
    "field", ["location", "observer_horizontal", "observer_latitude"]
)
def test_trainable_mask_and_zero_gains_preserve_frozen_fields(field):
    p = projection()
    state = init(jnp.zeros(2), p, normal)
    stats = statistics(jnp.array([[0.8, 0, -0.6], [0, 0.6, -0.8]]), track=False)
    config = AdaptationConfig(
        adaptation_rule="moments",
        tuning=ProjectionTuning(trainable=(field,), shape_mode="fixed"),
    )
    updated, _, _ = update_moment_block(p, state, stats, config=config)
    for name in p._fields:
        if name != field:
            assert_close(getattr(updated, name), getattr(p, name))
    frozen = replace(config, moments=replace(config.moments, **{field + "_gain": 0}))
    updated, cache, info = update_moment_block(p, state, stats, config=frozen)
    assert_close(updated, p)
    assert_close(cache, state)
    assert not info.applied and not info.rejected


def test_observer_constraints_preserve_frozen_horizontal_component():
    p = projection()
    config = AdaptationConfig(
        adaptation_rule="moments",
        tuning=ProjectionTuning(trainable=("observer_latitude",), shape_mode="fixed"),
        moments=MomentConfig(observer_latitude_gain=100),
    )
    stats = statistics(jnp.array([[0, 0, -1.0], [0, 0, -1.0]]), track=False)
    updated, _, info = update_moment_block(
        p, init(jnp.zeros(2), p, normal), stats, config=config
    )
    assert info.applied and info.observer_constrained
    assert_close(updated.observer_horizontal, p.observer_horizontal)
    validate_projection(updated)


@pytest.mark.parametrize("mode", ["full", "scale", "fixed"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_batched_moment_sampling_matches_independent_chains_and_progress(mode, dtype):
    config = AdaptationConfig(
        adaptation_rule="moments",
        initial_block_length=3,
        block_growth=1.5,
        adaptation_delay=2,
        adaptation_stop=11,
        gradient_steps=7,
        tuning=ProjectionTuning(shape_mode=mode),
    )
    keys = jax.random.split(jax.random.key(17), 2)
    starts = jnp.array([[0, 0], [0.3, -0.4]], dtype)
    kwargs = dict(
        num_steps=14,
        adaptation=config,
    )
    result = sample(keys, normal, starts, projection(dtype), 0.5, **kwargs)
    assert result.adaptation.optimizer.applied.shape == (2, 2, 0)
    np.testing.assert_array_equal(result.adaptation.transition_counts, [0, 5, 10])
    assert result.adaptation.moments.applied.shape == (2, 2)
    assert (result.adaptation.moments.shape_anisotropy is None) == (mode != "full")
    for c in range(2):
        independent = sample(
            keys[c : c + 1], normal, starts[c : c + 1], projection(dtype), 0.5, **kwargs
        )
        for name in (
            "positions",
            "parameters",
            "final_state",
            "step_size",
        ):
            assert_close(
                jax.tree.map(lambda x: x[c : c + 1], getattr(result, name)),
                getattr(independent, name),
                2e-6 if dtype == jnp.float32 else 2e-12,
            )
        assert_close(
            jax.tree.map(lambda x: x[c : c + 1], result.adaptation.moments),
            independent.adaptation.moments,
            2e-6 if dtype == jnp.float32 else 2e-12,
        )
    if dtype == jnp.float64 and mode == "full":
        reported = sample(
            keys, normal, starts, projection(dtype), 0.5, progress_bar=True, **kwargs
        )
        assert_close(result, reported)


def test_moment_diagnostics_use_only_current_block_under_its_old_projection(
    monkeypatch,
):
    def forbidden(*args, **kwargs):
        raise AssertionError("moment adaptation must not construct a KL optimizer")

    monkeypatch.setattr("adaptive_scs.sampler.AdaptiveProjectionOptimizer", forbidden)
    config = AdaptationConfig(
        adaptation_rule="moments",
        initial_block_length=3,
        block_growth=1,
        adaptation_delay=2,
        adaptation_stop=8,
    )
    result = sample(
        jax.random.key(7),
        normal,
        jnp.zeros((1, 2)),
        projection(),
        0.5,
        num_steps=11,
        adaptation=config,
    )
    for k in range(2):
        prefix = sample(
            jax.random.key(7),
            normal,
            jnp.zeros((1, 2)),
            projection(),
            0.5,
            num_steps=2 + 3 * k,
            adaptation=config,
        )
        old = jax.tree.map(lambda x: x[0], prefix.parameters)
        points = jax.vmap(partial(inverse_project, parameters=old))(
            result.positions[0, 2 + 3 * k : 5 + 3 * k]
        )
        mean = np.asarray(points).mean(axis=0)
        covariance = np.cov(np.asarray(points).T, bias=True)
        info = result.adaptation.moments
        assert info.mean_centered_latitude[0, k] == pytest.approx(mean[-1])
        assert info.horizontal_mean_norm[0, k] == pytest.approx(
            np.linalg.norm(mean[:-1])
        )
        assert info.scaled_latitude_variance[0, k] == pytest.approx(
            2 * covariance[-1, -1]
        )
        assert info.scaled_cross_covariance_norm[0, k] == pytest.approx(
            2 * np.linalg.norm(covariance[-1, :-1])
        )
    final_p = jax.tree.map(lambda x: x[0], result.parameters)
    assert_close(
        result.final_state.sphere_position[0],
        inverse_project(result.positions[0, -1], final_p),
    )


def test_rejected_moment_updates_keep_projection_and_still_adapt_step_size():
    def point_target(x):
        return jnp.where(jnp.all(x == 0), 0.0, -jnp.inf)

    config = AdaptationConfig(
        adaptation_rule="moments",
        initial_block_length=3,
        block_growth=1,
        tuning=ProjectionTuning(trainable=(), shape_mode="scale"),
        moments=MomentConfig(radius_gain=1e308),
    )
    p = projection()._replace(location=jnp.zeros(2), observer_horizontal=jnp.zeros(2))
    result = sample(
        jax.random.key(2),
        point_target,
        jnp.zeros((1, 2)),
        p,
        0.5,
        num_steps=6,
        adaptation=config,
    )
    assert_close(jax.tree.map(lambda x: x[0], result.parameters), p)
    assert result.adaptation.rejected_updates[0] == 2
    assert jnp.all(result.adaptation.moments.rejected)
    np.testing.assert_allclose(result.step_size[0], 0.5 * np.exp(-2 * 0.234))
    np.testing.assert_array_equal(result.positions, 0)
