"""Geometric AIR schedules and pure block-boundary updates."""

from dataclasses import dataclass
from math import ceil, isfinite, log
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from adaptive_scs._loops import nonnegative_integer
from adaptive_scs.geometry import inverse_project, log_jacobian
from adaptive_scs.moments import MomentConfig
from adaptive_scs.optimization import OptimizerConfig, OptimizerInfo
from adaptive_scs.types import ProjectionTuning


@dataclass(frozen=True)
class AdaptationConfig:
    """AIR scheduling and either KL optimization or constant-gain moment updates.

    The optimizer's observer margin applies to both rules;
    its learning controls and gradient_steps are used only by forward KL.
    adaptation_delay applies only to projection fitting; step-size blocks start
    at transition zero with constant length during the delay. Geometric growth
    starts with the first projection block. adaptation_stop applies to both.
    """

    initial_block_length: int = 100
    block_growth: float = 1.2
    adaptation_delay: int = 0
    adaptation_stop: int | None = None
    gradient_steps: int = 1
    tuning: ProjectionTuning = ProjectionTuning()
    optimizer: OptimizerConfig = OptimizerConfig()
    adapt_step_size: bool = True
    target_acceptance: float = 0.234
    step_size_gain: float = 1.0
    step_size_bounds: tuple[float, float] = (1e-6, 100.0)
    adaptation_rule: Literal["forward-kl", "moments"] = "forward-kl"
    moments: MomentConfig = MomentConfig()

    def __post_init__(self):
        if self.adaptation_rule not in ("forward-kl", "moments"):
            raise ValueError("adaptation_rule must be 'forward-kl' or 'moments'")
        if not isinstance(self.moments, MomentConfig):
            raise TypeError("moments must be a MomentConfig")
        for name in ("initial_block_length", "gradient_steps"):
            if nonnegative_integer(getattr(self, name), name) == 0:
                raise ValueError(f"{name} must be positive")
        nonnegative_integer(self.adaptation_delay, "adaptation_delay")
        if self.adaptation_stop is not None:
            nonnegative_integer(self.adaptation_stop, "adaptation_stop")
        if not isfinite(self.block_growth) or self.block_growth < 1:
            raise ValueError("block_growth must be finite and at least 1")
        if not isfinite(self.target_acceptance) or not 0 < self.target_acceptance < 1:
            raise ValueError("target_acceptance must be strictly between 0 and 1")
        if not isfinite(self.step_size_gain) or self.step_size_gain <= 0:
            raise ValueError("step_size_gain must be finite and positive")
        if (
            not isinstance(self.step_size_bounds, tuple)
            or len(self.step_size_bounds) != 2
            or not all(isfinite(x) and x > 0 for x in self.step_size_bounds)
            or self.step_size_bounds[0] > self.step_size_bounds[1]
        ):
            raise ValueError("step_size_bounds must be a finite positive ordered pair")

    @property
    def adapt_projection(self):
        tuning = self.projection_tuning
        return bool(tuning.trainable) or tuning.shape_mode != "fixed"

    @property
    def projection_tuning(self):
        """Effective fields; a zero moment gain freezes that component exactly."""
        if self.adaptation_rule == "forward-kl":
            return self.tuning
        trainable = tuple(
            name
            for name in self.tuning.trainable
            if getattr(self.moments, name + "_gain") > 0
        )
        mode = self.tuning.shape_mode
        if mode == "full" and self.moments.shape_gain == 0:
            mode = "scale"
        if mode == "scale" and self.moments.radius_gain == 0:
            mode = "fixed"
        return ProjectionTuning(trainable=trainable, shape_mode=mode)


def block_schedule(
    num_steps: int, config: AdaptationConfig, *, step_size: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Completed block lengths and absolute end counts, computed on the host.

    Projection blocks exclude the delay. Step-size blocks use the initial
    length during the delay, shortening the last delay block to align with
    projection fitting. Growth starts at k=0 after the delay. With projection
    tuning disabled, the delay is ignored. Incomplete blocks at the run/stop
    boundary are never fitted. Each ceiling uses initial_length * growth**k,
    not the previous rounded length.
    """
    num_steps = nonnegative_integer(num_steps, "num_steps")
    if num_steps > np.iinfo(np.int32).max:
        raise ValueError("num_steps exceeds the supported int32 transition count")
    stop = min(
        num_steps,
        config.adaptation_stop if config.adaptation_stop is not None else num_steps,
    )
    lengths, ends = [], []
    delay = config.adaptation_delay if config.adapt_projection else 0
    end = delay
    enabled = (
        config.adapt_step_size
        if step_size
        else config.adapt_projection or config.adapt_step_size
    )
    if enabled:
        if step_size:
            end = 0
            while end < min(delay, stop):
                length = min(config.initial_block_length, delay - end)
                if length > stop - end:
                    break
                end += length
                lengths.append(length)
                ends.append(end)
            if end < delay:
                return np.asarray(lengths, np.int32), np.asarray(ends, np.int32)
        geometric_start = len(lengths)
        while end < stop:
            k = len(lengths) - geometric_start
            remaining = stop - end
            # A generous logarithmic guard prevents overflow without rounding a
            # feasible endpoint away. The actual ceiling decides membership.
            if (
                log(config.initial_block_length) + k * log(config.block_growth)
                > log(remaining) + 1
            ):
                break
            length = ceil(config.initial_block_length * config.block_growth**k)
            if length > remaining:
                break
            end += length
            lengths.append(length)
            ends.append(end)
    return np.asarray(lengths, dtype=np.int32), np.asarray(ends, dtype=np.int32)


def update_step_size(step_size, mean_acceptance, config: AdaptationConfig):
    """Paper's log-step update from mean acceptance probability, with bounds."""
    if not config.adapt_step_size:
        return step_size
    lo, hi = (jnp.asarray(x, step_size.dtype) for x in config.step_size_bounds)
    log_h = jnp.log(step_size) + config.step_size_gain * (
        mean_acceptance - config.target_acceptance
    )
    return jnp.clip(jnp.exp(jnp.clip(log_h, jnp.log(lo), jnp.log(hi))), lo, hi)


def update_block(
    opt_state,
    chain_state,
    step_size,
    positions,
    count,
    mean_acceptance,
    *,
    optimizer,
    config,
):
    """Update one chain after a completed block; preserve its Euclidean state.

    The caller places the shared block predicate OUTSIDE vmap(update_block).
    Retain opt_state between blocks. With projection tuning disabled, pass None
    for both optimizer and opt_state; no loss is evaluated or buffer required.
    """
    if config.adapt_projection:

        def fit(state, _):
            return optimizer.step(
                state, positions, count=count, current_position=chain_state.position
            )

        opt_state, info = jax.lax.scan(
            fit, opt_state, None, length=config.gradient_steps
        )
        parameters = opt_state.parameters
        sphere = inverse_project(chain_state.position, parameters)
        changed = jnp.any(info.applied)
        chain_state = chain_state._replace(
            sphere_position=jnp.where(changed, sphere, chain_state.sphere_position),
            log_jacobian=jnp.where(
                changed, log_jacobian(sphere, parameters), chain_state.log_jacobian
            ),
        )
    else:
        empty = jnp.empty((0,), dtype=chain_state.position.dtype)
        flags = jnp.empty((0,), dtype=jnp.bool_)
        info = OptimizerInfo(empty, empty, empty, flags, flags)
    return (
        opt_state,
        chain_state,
        update_step_size(step_size, mean_acceptance, config),
    ), info
