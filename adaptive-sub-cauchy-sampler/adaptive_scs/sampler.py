"""Independent chains batched inside a shared compiled transition loop."""

from dataclasses import replace
from functools import lru_cache, partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from adaptive_scs._loops import nonnegative_integer, run_scan
from adaptive_scs.adaptation import (
    AdaptationConfig,
    block_schedule,
    update_block,
    update_step_size,
)
from adaptive_scs.kernel import LogDensity, build_kernel, init, validate_state
from adaptive_scs.kl import forward_kl_loss
from adaptive_scs.moments import (
    MomentInfo,
    MomentStatistics,
    empty_moment_info,
    init_moment_statistics,
    update_moment_block,
    update_moment_statistics,
)
from adaptive_scs.optimization import (
    AdaptiveProjectionOptimizer,
    OptimizerInfo,
    _validate_initial_projection,
)
from adaptive_scs.types import (
    ProjectionParameters,
    SCSInfo,
    SCSState,
    validate_projection,
    validate_step_size,
)


class AdaptationInfo(NamedTuple):
    """Block diagnostics; chain axes come first, followed by block/gradient step.

    transition_counts includes the initial entry at zero.
    Other arrays describe completed blocks only. No incomplete block is fitted.
    Moment adaptation has an empty optimizer-step axis and separate scalar
    summaries in moments. Without completed moment blocks, moments is None.
    step_size_history uses its own step_size_transition_counts, including the
    initial entry at zero, because step-size blocks also run during the delay.
    """

    block_lengths: jax.Array
    transition_counts: jax.Array
    acceptance_probability: jax.Array
    step_size_history: jax.Array
    optimizer: OptimizerInfo
    rejected_updates: jax.Array
    moments: MomentInfo | None = None
    step_size_transition_counts: jax.Array | None = None


class SampleResult(NamedTuple):
    """Post-transition samples (chains, draws, d), plus final state and diagnostics."""

    positions: jax.Array
    diagnostics: SCSInfo
    parameters: ProjectionParameters
    step_size: jax.Array
    final_state: SCSState
    adaptation: AdaptationInfo


class _Carry(NamedTuple):
    chain: SCSState
    keys: jax.Array
    parameters: ProjectionParameters
    step_size: jax.Array
    optimizer: object
    buffer: jax.Array | None
    count: jax.Array
    acceptance_sum: jax.Array
    step_size_acceptance_sum: jax.Array
    step_size_block_index: jax.Array
    block_index: jax.Array
    block_acceptance: jax.Array
    optimizer_info: OptimizerInfo
    step_size_history: jax.Array
    moment_statistics: MomentStatistics | None
    moment_info: MomentInfo | None


def _empty_info(shape, dtype):
    values = jnp.zeros(shape, dtype=dtype)
    flags = jnp.zeros(shape, dtype=jnp.bool_)
    return OptimizerInfo(values, values, values, flags, flags)


@lru_cache(maxsize=16)
def _body(log_density, config, lengths, ends, step_size_ends):
    """Reuse compiled loops for repeated calls with the same target and settings."""
    transition = jax.vmap(build_kernel(log_density))
    active = bool(ends)
    fit_projection = active and config.adapt_projection
    use_moments = active and config.adaptation_rule == "moments"
    fit_kl = fit_projection and not use_moments
    if step_size_ends:
        step_size_ends_array = jnp.array(step_size_ends)
        step_size_lengths_array = jnp.diff(jnp.array((0,) + step_size_ends))
    if active:
        lengths_array, ends_array = jnp.array(lengths), jnp.array(ends)
        updater = (
            AdaptiveProjectionOptimizer(
                forward_kl_loss, tuning=config.tuning, config=config.optimizer
            )
            if fit_kl
            else None
        )
        boundary_update = jax.vmap(
            partial(
                update_block,
                optimizer=updater,
                config=replace(config, adapt_step_size=False),
            ),
            in_axes=(
                0 if fit_kl else None,
                0,
                0,
                0 if fit_kl else None,
                None,
                0,
            ),
        )
        moment_update = jax.vmap(partial(update_moment_block, config=config))

    def body(carry, i):
        split = jax.vmap(jax.random.split)(carry.keys)
        chain, info = transition(
            split[:, 1], carry.chain, carry.parameters, carry.step_size
        )
        carry = carry._replace(chain=chain, keys=split[:, 0])
        if step_size_ends:
            step_index = jnp.minimum(
                carry.step_size_block_index, len(step_size_ends) - 1
            )

            def accumulate_step_size(c):
                return c._replace(
                    step_size_acceptance_sum=(
                        c.step_size_acceptance_sum + info.acceptance_probability
                    )
                )

            carry = jax.lax.cond(
                carry.step_size_block_index < len(step_size_ends),
                accumulate_step_size,
                lambda c: c,
                carry,
            )

            def adapt_step_size(c):
                mean = c.step_size_acceptance_sum / step_size_lengths_array[step_index]
                h = update_step_size(c.step_size, mean, config)
                return c._replace(
                    step_size=h,
                    step_size_acceptance_sum=jnp.zeros_like(mean),
                    step_size_block_index=c.step_size_block_index + 1,
                    step_size_history=c.step_size_history.at[:, step_index + 1].set(h),
                )

            carry = jax.lax.cond(
                (carry.step_size_block_index < len(step_size_ends))
                & (i + 1 == step_size_ends_array[step_index]),
                adapt_step_size,
                lambda c: c,
                carry,
            )
        if active:
            index = jnp.minimum(carry.block_index, len(ends) - 1)
            end = ends_array[index]
            start = end - lengths_array[index]
            in_block = (carry.block_index < len(ends)) & (i >= start) & (i < end)

            def accumulate(c):
                buffer = c.buffer.at[:, c.count].set(chain.position) if fit_kl else None
                return c._replace(
                    buffer=buffer,
                    count=c.count + 1,
                    acceptance_sum=c.acceptance_sum + info.acceptance_probability,
                    moment_statistics=(
                        jax.vmap(update_moment_statistics)(
                            c.moment_statistics, chain.sphere_position
                        )
                        if use_moments
                        else None
                    ),
                )

            carry = jax.lax.cond(in_block, accumulate, lambda c: c, carry)

            def adapt(c):
                mean = c.acceptance_sum / c.count
                if use_moments:
                    parameters, cache, moment_diagnostics = moment_update(
                        c.parameters, c.chain, c.moment_statistics
                    )
                    opt = None
                    h = c.step_size
                    diagnostics = _empty_info((c.step_size.size, 0), c.step_size.dtype)
                    moment_info = jax.tree.map(
                        lambda xs, x: xs.at[:, index].set(x),
                        c.moment_info,
                        moment_diagnostics,
                    )
                else:
                    (opt, cache, h), diagnostics = boundary_update(
                        c.optimizer, c.chain, c.step_size, c.buffer, c.count, mean
                    )
                    parameters = opt.parameters if fit_projection else c.parameters
                    moment_info = None
                return c._replace(
                    chain=cache,
                    parameters=parameters,
                    step_size=h,
                    optimizer=opt,
                    count=jnp.array(0, jnp.int32),
                    acceptance_sum=jnp.zeros_like(mean),
                    block_index=c.block_index + 1,
                    block_acceptance=c.block_acceptance.at[:, index].set(mean),
                    optimizer_info=jax.tree.map(
                        lambda xs, x: xs.at[:, index].set(x),
                        c.optimizer_info,
                        diagnostics,
                    ),
                    moment_statistics=jax.tree.map(jnp.zeros_like, c.moment_statistics),
                    moment_info=moment_info,
                )

            # One scalar predicate outside vmap: no KL work on ordinary steps.
            carry = jax.lax.cond(in_block & (i + 1 == end), adapt, lambda c: c, carry)
        return carry, (chain.position, info)

    return body


def sample(
    key: jax.Array,
    log_density: LogDensity,
    initial_positions: jax.Array,
    initial_projection: ProjectionParameters,
    step_size: float | jax.Array,
    *,
    num_steps: int,
    adaptation: AdaptationConfig | None = AdaptationConfig(),
    progress_bar: bool = False,
) -> SampleResult:
    """Run independent chains; preconditioning is never invoked implicitly.

    Positions have shape (chains, d). Supply a shared projection and scalar step
    size or per-chain arrays. A root key is split once into chain keys; an array
    of chain keys is used directly. Use adaptation=None for a fixed projection
    and step size. Each adaptive run starts a fresh block schedule.
    """
    num_steps = nonnegative_integer(num_steps, "num_steps")
    if num_steps > np.iinfo(np.int32).max:
        raise ValueError("num_steps exceeds the supported int32 transition count")
    positions = jnp.asarray(initial_positions)
    if positions.ndim != 2 or min(positions.shape) == 0:
        raise ValueError("initial_positions must have nonempty shape (chains, d)")
    chains, dimension = positions.shape
    dtype = positions.dtype
    if (
        dtype not in (jnp.float32, jnp.float64)
        or dtype != initial_projection.location.dtype
    ):
        raise TypeError(
            "initial_positions must have the projection's float32 or float64 dtype"
        )
    if not np.isfinite(np.asarray(positions)).all():
        raise ValueError("initial_positions must be finite")
    margin = adaptation.optimizer.observer_margin if adaptation is not None else 1e-6
    validate_parameters = (
        partial(_validate_initial_projection, config=adaptation.optimizer)
        if adaptation is not None
        else validate_projection
    )
    if initial_projection.location.ndim == 1:
        validate_parameters(initial_projection)
        parameters = jax.tree.map(
            lambda x: jnp.broadcast_to(x, (chains,) + x.shape), initial_projection
        )
    else:
        parameters = initial_projection
        if any(x.shape[0] != chains for x in parameters):
            raise ValueError("per-chain projection arrays must match the chain count")
        for chain_index in range(chains):
            validate_parameters(jax.tree.map(lambda x: x[chain_index], parameters))
    if parameters.location.shape != (chains, dimension):
        raise ValueError("projection dimension must match initial_positions")
    h = jnp.asarray(step_size, dtype=dtype)
    if h.shape == ():
        h = jnp.broadcast_to(h, (chains,))
    if h.shape != (chains,):
        raise ValueError("step_size must be scalar or have shape (chains,)")
    for value in h:
        validate_step_size(value)
    if adaptation is not None and adaptation.adapt_step_size:
        lo, hi = jnp.asarray(adaptation.step_size_bounds, dtype=dtype)
        validate_step_size(lo)
        validate_step_size(hi)
        if bool(jnp.any((h < lo) | (h > hi))):
            raise ValueError("initial step_size must lie within step_size_bounds")
    key_shape = jax.random.key_data(key).shape
    if len(key_shape) == 1:
        keys = jax.random.split(key, chains)
    elif len(key_shape) == 2 and key_shape[0] == chains:
        keys = key
    else:
        raise ValueError("key must be a root key or an array of one key per chain")
    target_shape = jax.eval_shape(log_density, positions[0])
    if target_shape.shape != () or jnp.issubdtype(
        target_shape.dtype, jnp.complexfloating
    ):
        raise TypeError("log_density must return a real scalar")
    chain_state = jax.vmap(partial(init, log_density=log_density))(
        positions, parameters
    )
    for chain_index in range(chains):
        cache = jax.tree.map(lambda x: x[chain_index], chain_state)
        validate_state(
            cache,
            jax.tree.map(lambda x: x[chain_index], parameters),
            observer_margin=margin,
        )
    lengths, ends = (
        block_schedule(num_steps, adaptation)
        if adaptation is not None
        else (np.empty(0, np.int32), np.empty(0, np.int32))
    )
    _, step_size_ends = (
        block_schedule(num_steps, adaptation, step_size=True)
        if adaptation is not None
        else (np.empty(0, np.int32), np.empty(0, np.int32))
    )
    blocks = len(ends)
    fit_projection = blocks > 0 and adaptation.adapt_projection
    use_moments = blocks > 0 and adaptation.adaptation_rule == "moments"
    fit_kl = fit_projection and not use_moments
    track_covariance = use_moments and adaptation.projection_tuning.shape_mode == "full"
    opt_state = None
    if fit_kl:
        updater = AdaptiveProjectionOptimizer(
            forward_kl_loss, tuning=adaptation.tuning, config=adaptation.optimizer
        )
        states = [
            updater.init(jax.tree.map(lambda x: x[c], parameters))
            for c in range(chains)
        ]
        opt_state = jax.tree.map(lambda *xs: jnp.stack(xs), *states)
    carry = _Carry(
        chain_state,
        keys,
        parameters,
        h,
        opt_state,
        jnp.zeros((chains, int(max(lengths)), dimension), dtype) if fit_kl else None,
        jnp.array(0, jnp.int32),
        jnp.zeros(chains, dtype),
        jnp.zeros(chains, dtype),
        jnp.array(0, jnp.int32),
        jnp.array(0, jnp.int32),
        jnp.zeros((chains, blocks), dtype),
        _empty_info(
            (chains, blocks, adaptation.gradient_steps if fit_kl else 0), dtype
        ),
        jnp.broadcast_to(h[:, None], (chains, len(step_size_ends) + 1)),
        jax.tree.map(
            lambda x: jnp.broadcast_to(x, (chains,) + x.shape),
            init_moment_statistics(dimension, dtype, track_covariance=track_covariance),
        )
        if use_moments
        else None,
        empty_moment_info((chains, blocks), dtype, track_covariance=track_covariance)
        if use_moments
        else None,
    )
    body = _body(
        log_density,
        adaptation,
        tuple(map(int, lengths)),
        tuple(map(int, ends)),
        tuple(map(int, step_size_ends)),
    )
    final, (draws, info) = run_scan(
        body,
        carry,
        num_steps,
        progress_bar=progress_bar,
        description="Sampling",
        unit_scale=chains,
    )
    diagnostics = AdaptationInfo(
        jnp.asarray(lengths),
        jnp.asarray(np.concatenate(([0], ends)), dtype=jnp.int32),
        final.block_acceptance,
        final.step_size_history,
        final.optimizer_info,
        jnp.sum(final.moment_info.rejected, axis=1, dtype=jnp.int32)
        if use_moments
        else (
            final.optimizer.rejected_updates if fit_kl else jnp.zeros(chains, jnp.int32)
        ),
        final.moment_info,
        jnp.asarray(np.concatenate(([0], step_size_ends)), dtype=jnp.int32),
    )
    return SampleResult(
        jnp.swapaxes(draws, 0, 1),
        jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), info),
        final.parameters,
        final.step_size,
        final.chain,
        diagnostics,
    )
