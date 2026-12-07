"""Geometric schedules, paper's scale rule and cache-consistent adaptation."""

from functools import partial
from math import ceil

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from adaptive_scs import ProjectionParameters, ProjectionTuning
from adaptive_scs.adaptation import (
    AdaptationConfig,
    block_schedule,
    update_block,
    update_step_size,
)
from adaptive_scs.geometry import inverse_project, log_jacobian
from adaptive_scs.kernel import init
from adaptive_scs.kl import forward_kl_loss
from adaptive_scs.optimization import ProjectionOptimizer


@pytest.mark.parametrize("growth", [1.0, 1.01, 1.2, 1.5, 2.0, 1e300])
def test_schedule_uses_direct_geometric_formula_and_complete_blocks(growth):
    config = AdaptationConfig(
        initial_block_length=3,
        block_growth=growth,
        adaptation_delay=7,
        adaptation_stop=103,
    )
    lengths, ends = block_schedule(200, config)
    expected, end = [], 7
    for k in range(50):
        value = 3 * growth**k
        if value > 103 - end:
            break
        expected.append(ceil(value))
        end += expected[-1]
    np.testing.assert_array_equal(lengths, expected)
    np.testing.assert_array_equal(ends, 7 + np.cumsum(expected))
    assert (ends <= 103).all()


@pytest.mark.parametrize(
    ("budget", "delay", "stop"),
    [(0, 0, None), (10, 20, None), (10, 2, 1), (2, 0, None)],
)
def test_no_complete_block_means_empty_schedule(budget, delay, stop):
    lengths, ends = block_schedule(
        budget,
        AdaptationConfig(
            initial_block_length=3, adaptation_delay=delay, adaptation_stop=stop
        ),
    )
    assert lengths.shape == ends.shape == (0,)


def test_geometric_formula_does_not_repeatedly_round():
    lengths, ends = block_schedule(
        100, AdaptationConfig(initial_block_length=3, block_growth=1.2)
    )
    np.testing.assert_array_equal(lengths[:4], [3, 4, 5, 6])
    np.testing.assert_array_equal(ends[:4], [3, 7, 12, 18])


@pytest.mark.parametrize("growth", [1.0, 1.2, 2.0, 1e300])
def test_step_size_growth_counts_only_blocks_after_projection_delay(growth):
    config = AdaptationConfig(
        initial_block_length=3,
        block_growth=growth,
        adaptation_delay=7,
        adaptation_stop=103,
    )
    lengths, ends = block_schedule(200, config, step_size=True)
    projection_lengths, projection_ends = block_schedule(200, config)
    np.testing.assert_array_equal(lengths[:3], [3, 3, 1])
    np.testing.assert_array_equal(ends[:3], [3, 6, 7])
    np.testing.assert_array_equal(lengths[3:], projection_lengths)
    np.testing.assert_array_equal(ends[3:], projection_ends)


@pytest.mark.parametrize(
    ("stop", "expected"), [(0, []), (2, []), (5, [3]), (6, [3, 6]), (7, [3, 6, 7])]
)
def test_step_size_blocks_during_delay_respect_run_and_stop_limits(stop, expected):
    config = AdaptationConfig(
        initial_block_length=3, adaptation_delay=7, adaptation_stop=stop
    )
    lengths, ends = block_schedule(20, config, step_size=True)
    np.testing.assert_array_equal(ends, expected)
    np.testing.assert_array_equal(lengths, np.diff([0, *expected]))
    _, run_ends = block_schedule(
        stop,
        AdaptationConfig(initial_block_length=3, adaptation_delay=7),
        step_size=True,
    )
    np.testing.assert_array_equal(run_ends, expected)


def test_step_size_schedule_is_empty_when_step_size_is_frozen():
    config = AdaptationConfig(adapt_step_size=False)
    lengths, ends = block_schedule(1000, config, step_size=True)
    assert lengths.shape == ends.shape == (0,)
    assert block_schedule(1000, config)[0].size > 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("initial_block_length", 0),
        ("gradient_steps", 0),
        ("block_growth", 0.9),
        ("block_growth", np.inf),
        ("adaptation_delay", -1),
        ("adaptation_stop", -1),
        ("target_acceptance", 1),
        ("step_size_gain", 0),
        ("step_size_bounds", (2.0, 1.0)),
    ],
)
def test_invalid_config_rejected(field, value):
    with pytest.raises(ValueError):
        AdaptationConfig(**{field: value})


def test_step_size_uses_acceptance_probability_and_respects_bounds():
    config = AdaptationConfig(
        target_acceptance=0.3, step_size_gain=2, step_size_bounds=(0.1, 2.0)
    )
    update = jax.jit(partial(update_step_size, config=config))
    np.testing.assert_allclose(
        update(jnp.array(0.5), jnp.array(0.7)), 0.5 * np.exp(2 * (0.7 - 0.3))
    )
    assert update(jnp.array(1.9), jnp.array(1.0)) == 2
    lower = update(jnp.array(0.1), jnp.array(0.0))
    np.testing.assert_allclose(lower, 0.1, rtol=1e-15)
    assert lower >= 0.1


def test_block_update_matches_optimizer_and_reprojects_without_changing_target_cache():
    p = ProjectionParameters(jnp.zeros(2), jnp.eye(2), jnp.zeros(2), jnp.array(1.1))
    config = AdaptationConfig(gradient_steps=2)
    updater = ProjectionOptimizer(
        forward_kl_loss, tuning=config.tuning, config=config.optimizer
    )
    state = updater.init(p)
    chain = init(jnp.array([0.2, -0.3]), p, lambda x: -jnp.dot(x, x))
    # Repeated positions count twice; padded NaNs must never enter the objective.
    data = jnp.array([[1.0, 2.0], [1.0, 2.0], [jnp.nan, jnp.nan]])
    count = jnp.array(2)
    expected = state
    step = jax.jit(updater.step)
    for _ in range(2):
        expected, _ = step(expected, data, count=count, current_position=chain.position)
    update = jax.jit(partial(update_block, optimizer=updater, config=config))
    (actual, cached, h), info = update(
        state, chain, jnp.array(0.5), data, count, jnp.array(0.4)
    )
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14)
    assert jnp.all(info.applied)
    np.testing.assert_array_equal(cached.position, chain.position)
    np.testing.assert_array_equal(cached.log_density, chain.log_density)
    z = inverse_project(chain.position, actual.parameters)
    np.testing.assert_allclose(cached.sphere_position, z)
    np.testing.assert_allclose(cached.log_jacobian, log_jacobian(z, actual.parameters))
    np.testing.assert_allclose(h, 0.5 * np.exp(0.4 - 0.234))


def test_step_size_only_does_not_evaluate_projection_loss():
    p = ProjectionParameters(jnp.zeros(1), jnp.eye(1), jnp.zeros(1), jnp.array(1.1))
    chain = init(jnp.zeros(1), p, lambda x: -jnp.dot(x, x))
    config = AdaptationConfig(tuning=ProjectionTuning(trainable=(), shape_mode="fixed"))
    update = jax.jit(partial(update_block, optimizer=None, config=config))
    (opt, cached, h), info = update(
        None, chain, jnp.array(0.5), None, jnp.array(1), jnp.array(0.7)
    )
    assert opt is None and info.applied.shape == (0,)
    for a, b in zip(cached, chain, strict=True):
        np.testing.assert_array_equal(a, b)
    assert h > 0.5
    fixed = AdaptationConfig(tuning=config.tuning, adapt_step_size=False)
    assert block_schedule(1000, fixed)[0].size == 0
