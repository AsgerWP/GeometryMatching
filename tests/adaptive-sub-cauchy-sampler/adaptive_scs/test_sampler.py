"""Fixed and adaptive chains and their block-boundary updates."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from adaptive_scs import (
    AdaptationConfig,
    OptimizerConfig,
    ProjectionParameters,
    ProjectionTuning,
    sample,
)
from adaptive_scs.geometry import inverse_project, log_jacobian
from adaptive_scs.kernel import build_kernel, init
from adaptive_scs.kl import forward_kl_loss
from adaptive_scs.optimization import AdaptiveProjectionOptimizer


def projection(dtype=jnp.float64):
    return ProjectionParameters(
        jnp.zeros(2, dtype),
        jnp.array([[1.0, 0.0], [0.2, 1.5]], dtype),
        jnp.zeros(2, dtype),
        jnp.array(1.1, dtype),
    )


def normal(x):
    return -jnp.dot(x, x) / 2


def assert_close(a, b, tolerance=2e-11):
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        if jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key):
            x, y = jax.random.key_data(x), jax.random.key_data(y)
        np.testing.assert_allclose(x, y, rtol=tolerance, atol=tolerance, equal_nan=True)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("steps", [0, 9])
def test_fixed_sampling_matches_raw_kernel(dtype, steps):
    p = projection(dtype)
    root = jax.random.key(1)
    initial = jnp.zeros((2, 2), dtype)
    result = sample(
        root,
        normal,
        initial,
        p,
        0.5,
        num_steps=steps,
        adaptation=None,
    )
    transition = build_kernel(normal)
    for c, key in enumerate(jax.random.split(root, 2)):

        def body(carry, _):
            key, state = carry
            key, step_key = jax.random.split(key)
            state, info = transition(step_key, state, p, jnp.array(0.5, dtype))
            return (key, state), (state.position, info)

        (_, expected_state), (draws, info) = jax.jit(
            lambda key: jax.lax.scan(
                body, (key, init(initial[c], p, normal)), None, length=steps
            )
        )(key)
        assert_close(result.positions[c], draws, 2e-5)
        assert_close(jax.tree.map(lambda x: x[c], result.diagnostics), info, 2e-5)
        assert_close(
            jax.tree.map(lambda x: x[c], result.final_state), expected_state, 2e-5
        )
    assert result.positions.shape == (2, steps, 2)
    assert result.parameters.shape.shape == (2, 2, 2)
    assert result.adaptation.block_lengths.shape == (0,)
    assert result.adaptation.optimizer.applied.shape == (2, 0, 0)


@pytest.mark.parametrize("mode", ["full", "scale", "fixed"])
def test_batched_adaptation_matches_independent_chains(mode):
    p = projection()
    per_chain = jax.tree.map(lambda x: jnp.stack((x, x)), p)
    per_chain = per_chain._replace(shape=per_chain.shape.at[1].multiply(2.0))
    positions = jnp.array([[0.0, 0.0], [1.0, -2.0]])
    keys = jax.random.split(jax.random.key(8), 2)
    config = AdaptationConfig(
        initial_block_length=2,
        block_growth=2,
        tuning=ProjectionTuning(trainable=(), shape_mode=mode),
    )
    batch = sample(
        keys,
        normal,
        positions,
        per_chain,
        0.5,
        num_steps=8,
        adaptation=config,
    )
    for c in range(2):
        one = sample(
            keys[c : c + 1],
            normal,
            positions[c : c + 1],
            jax.tree.map(lambda x: x[c], per_chain),
            0.5,
            num_steps=8,
            adaptation=config,
        )
        assert_close(batch.positions[c : c + 1], one.positions)
        assert_close(
            jax.tree.map(lambda x: x[c : c + 1], batch.parameters),
            one.parameters,
        )
        assert_close(
            jax.tree.map(lambda x: x[c : c + 1], batch.adaptation.optimizer),
            one.adaptation.optimizer,
        )
        assert_close(
            batch.adaptation.step_size_history[c : c + 1],
            one.adaptation.step_size_history,
        )


@pytest.mark.parametrize("delay", [1, 5])
@pytest.mark.parametrize("adapt_step_size", [False, True])
def test_delay_stop_and_full_block_fitting_agree_with_stepwise_reference(
    delay, adapt_step_size
):
    p = projection()
    config = AdaptationConfig(
        initial_block_length=2,
        block_growth=2,
        adaptation_delay=delay,
        adaptation_stop=delay + 7,
        gradient_steps=2,
        adapt_step_size=adapt_step_size,
    )
    keys = jax.random.split(jax.random.key(11), 1)
    result = sample(
        keys,
        normal,
        jnp.zeros((1, 2)),
        p,
        0.5,
        num_steps=delay + 10,
        adaptation=config,
    )
    projection_ends = [delay + 2, delay + 6]
    step_size_ends = (
        [*range(2, delay, 2), delay, *projection_ends] if adapt_step_size else []
    )
    np.testing.assert_array_equal(
        result.adaptation.transition_counts, [0, *projection_ends]
    )
    np.testing.assert_array_equal(
        result.adaptation.step_size_transition_counts, [0, *step_size_ends]
    )
    np.testing.assert_array_equal(result.adaptation.block_lengths, [2, 4])
    optimizer = AdaptiveProjectionOptimizer(forward_kl_loss)
    opt = optimizer.init(p)
    optimize = jax.jit(optimizer.step)
    transition = jax.jit(build_kernel(normal))
    state, h, key = init(jnp.zeros(2), p, normal), jnp.array(0.5), keys[0]
    block, probabilities = [], []
    step_history_index = 1
    for t in range(1, delay + 11):
        key, step_key = jax.random.split(key)
        state, info = transition(step_key, state, p, h)
        assert_close(result.positions[0, t - 1], state.position)
        if delay < t <= delay + 6:
            block.append(state.position)
        probabilities.append(info.acceptance_probability)
        if t in step_size_ends:
            h *= jnp.exp(jnp.mean(jnp.array(probabilities)) - 0.234)
            assert_close(result.adaptation.step_size_history[0, step_history_index], h)
            step_history_index += 1
            probabilities = []
        if t in projection_ends:
            # Independent host reference uses exactly the completed block.
            data = jnp.stack(block)
            for _ in range(2):
                opt, _ = optimize(opt, data, current_position=state.position)
            p = opt.parameters
            sphere = inverse_project(state.position, p)
            state = state._replace(
                sphere_position=sphere, log_jacobian=log_jacobian(sphere, p)
            )
            block = []
    assert_close(jax.tree.map(lambda x: x[0], result.final_state), state)
    assert_close(result.step_size[0], h)


@pytest.mark.parametrize("rule", ["forward-kl", "moments"])
def test_step_size_adapts_during_delay_without_completed_projection_blocks(rule):
    config = AdaptationConfig(
        adaptation_rule=rule,
        initial_block_length=2,
        block_growth=2,
        adaptation_delay=10,
        adaptation_stop=5,
    )
    kwargs = dict(
        key=jax.random.key(9),
        log_density=normal,
        initial_positions=jnp.zeros((2, 2)),
        initial_projection=projection(),
        step_size=0.5,
        num_steps=8,
    )
    delayed = sample(**kwargs, adaptation=config)
    step_only = sample(
        **kwargs,
        adaptation=replace(
            config,
            tuning=ProjectionTuning(trainable=(), shape_mode="fixed"),
            block_growth=1,
        ),
    )
    assert_close(delayed.positions, step_only.positions)
    assert_close(delayed.step_size, step_only.step_size)
    np.testing.assert_array_equal(delayed.adaptation.transition_counts, [0])
    np.testing.assert_array_equal(
        delayed.adaptation.step_size_transition_counts, [0, 2, 4]
    )
    assert delayed.adaptation.step_size_history.shape == (2, 3)
    assert not np.allclose(delayed.step_size, 0.5)


@pytest.mark.parametrize("rule", ["forward-kl", "moments"])
def test_step_size_only_ignores_projection_delay(rule):
    config = AdaptationConfig(
        adaptation_rule=rule,
        initial_block_length=2,
        block_growth=2,
        adaptation_delay=7,
        tuning=ProjectionTuning(trainable=(), shape_mode="fixed"),
    )
    kwargs = dict(
        key=jax.random.key(9),
        log_density=normal,
        initial_positions=jnp.zeros((2, 2)),
        initial_projection=projection(),
        step_size=0.5,
        num_steps=11,
    )
    delayed = sample(**kwargs, adaptation=config)
    immediate = sample(**kwargs, adaptation=replace(config, adaptation_delay=0))
    assert_close(delayed, immediate)


def test_progress_preserves_sampling_and_completes_aggregate_bar(capsys):
    p = projection()
    config = AdaptationConfig(initial_block_length=2, block_growth=2)
    kwargs = dict(num_steps=13, adaptation=config)
    plain = sample(jax.random.key(4), normal, jnp.zeros((2, 2)), p, 0.5, **kwargs)
    recorded = sample(
        jax.random.key(4),
        normal,
        jnp.zeros((2, 2)),
        p,
        0.5,
        progress_bar=True,
        **kwargs,
    )
    assert_close(plain, recorded)
    output = capsys.readouterr().err
    assert "100%" in output and "26/26" in output


def test_fully_frozen_config_and_no_complete_blocks_match_fixed_sampling():
    p = projection()
    fixed = sample(
        jax.random.key(2),
        normal,
        jnp.zeros((1, 2)),
        p,
        0.5,
        num_steps=5,
        adaptation=None,
    )
    configs = [
        AdaptationConfig(initial_block_length=10),
        AdaptationConfig(
            tuning=ProjectionTuning(trainable=(), shape_mode="fixed"),
            adapt_step_size=False,
        ),
    ]
    for config in configs:
        result = sample(
            jax.random.key(2),
            normal,
            jnp.zeros((1, 2)),
            p,
            0.5,
            num_steps=5,
            adaptation=config,
        )
        assert_close(result, fixed)


def test_rejected_projection_update_preserves_cache_and_records_failure():
    config = AdaptationConfig(
        initial_block_length=2,
        block_growth=1,
        optimizer=OptimizerConfig(learning_rate=1e4),
        adapt_step_size=False,
    )
    p = projection()
    adaptive = sample(
        jax.random.key(19),
        normal,
        jnp.zeros((1, 2)),
        p,
        0.5,
        num_steps=4,
        adaptation=config,
    )
    fixed = sample(
        jax.random.key(19),
        normal,
        jnp.zeros((1, 2)),
        p,
        0.5,
        num_steps=4,
        adaptation=None,
    )
    assert adaptive.adaptation.rejected_updates[0] == 2
    assert_close(adaptive.positions, fixed.positions)
    assert_close(jax.tree.map(lambda x: x[0], adaptive.parameters), p)


@pytest.mark.parametrize(
    "bad",
    ["positions", "dimension", "dtype", "density", "step_size", "bounds", "steps"],
)
def test_invalid_public_inputs_fail_before_running(bad):
    p = projection()
    kwargs = dict(
        key=jax.random.key(1),
        log_density=normal,
        initial_positions=jnp.zeros((1, 2)),
        initial_projection=p,
        step_size=0.5,
        num_steps=3,
    )
    if bad == "positions":
        kwargs["initial_positions"] = jnp.zeros(2)
    elif bad == "dimension":
        kwargs["initial_positions"] = jnp.zeros((1, 3))
    elif bad == "dtype":
        kwargs["initial_positions"] = jnp.zeros((1, 2), dtype=jnp.float32)
    elif bad == "density":
        kwargs["log_density"] = lambda x: x
    elif bad == "step_size":
        kwargs["step_size"] = 0
    elif bad == "bounds":
        kwargs["step_size"] = 101
    else:
        kwargs["num_steps"] = -1
    with pytest.raises((ValueError, TypeError)):
        sample(**kwargs)
