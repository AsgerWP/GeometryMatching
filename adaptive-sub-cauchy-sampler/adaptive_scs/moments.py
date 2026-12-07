"""Streaming spherical moments and one simultaneous projection update per block."""

from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple

import jax
import jax.numpy as jnp

from adaptive_scs.geometry import inverse_project, log_jacobian
from adaptive_scs.optimization import (
    _all_finite,
    _constrain_projection,
    _valid_projection_candidate,
)


@dataclass(frozen=True)
class MomentConfig:
    """Constant gains; latitude variance always targets 1/d. Zero freezes a gain."""

    location_gain: float = 0.1
    radius_gain: float = 0.1
    observer_latitude_gain: float = 0.01
    observer_horizontal_gain: float = 0.01
    shape_gain: float = 0.01

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.shape_gain >= 1:
            raise ValueError("shape_gain must be strictly below 1")


class MomentStatistics(NamedTuple):
    """Welford accumulators under one fixed projection, reset after each block."""

    count: jax.Array
    mean_horizontal: jax.Array
    mean_centered_latitude: jax.Array
    latitude_m2: jax.Array
    cross_m2: jax.Array
    horizontal_m2: jax.Array | None


class MomentInfo(NamedTuple):
    """Scalar block summaries BEFORE updating, with no optimizer or loss fields.

    Histories have shape (chains, completed blocks). Shape anisotropy is None
    without relative-shape adaptation, and NaN for zero horizontal variance.
    Applied/rejected refer to projection attempts; a frozen projection sets both
    false. Observer constraints are reported even if the candidate is rejected.
    """

    mean_centered_latitude: jax.Array
    horizontal_mean_norm: jax.Array
    scaled_latitude_variance: jax.Array
    scaled_cross_covariance_norm: jax.Array
    shape_anisotropy: jax.Array | None
    applied: jax.Array
    rejected: jax.Array
    observer_constrained: jax.Array


def init_moment_statistics(dimension, dtype, *, track_covariance):
    return MomentStatistics(
        jnp.array(0, jnp.int32),
        jnp.zeros(dimension, dtype),
        jnp.array(0, dtype),
        jnp.array(0, dtype),
        jnp.zeros(dimension, dtype),
        jnp.zeros((dimension, dimension), dtype) if track_covariance else None,
    )


def empty_moment_info(shape, dtype, *, track_covariance):
    value = jnp.zeros(shape, dtype)
    flag = jnp.zeros(shape, jnp.bool_)
    return MomentInfo(
        value,
        value,
        value,
        value,
        value if track_covariance else None,
        flag,
        flag,
        flag,
    )


def update_moment_statistics(statistics, sphere_position):
    """Include every post-transition state, including states repeated on rejection."""
    horizontal, latitude = sphere_position[:-1], sphere_position[-1]
    count = statistics.count + 1
    divisor = count.astype(sphere_position.dtype)
    delta_horizontal = horizontal - statistics.mean_horizontal
    delta_latitude = latitude - statistics.mean_centered_latitude
    mean_horizontal = statistics.mean_horizontal + delta_horizontal / divisor
    mean_latitude = statistics.mean_centered_latitude + delta_latitude / divisor
    horizontal_m2 = statistics.horizontal_m2
    if horizontal_m2 is not None:
        horizontal_m2 = horizontal_m2 + jnp.outer(
            delta_horizontal, horizontal - mean_horizontal
        )
    return MomentStatistics(
        count,
        mean_horizontal,
        mean_latitude,
        statistics.latitude_m2 + delta_latitude * (latitude - mean_latitude),
        statistics.cross_m2 + delta_latitude * (horizontal - mean_horizontal),
        horizontal_m2,
    )


def update_moment_block(parameters, chain_state, statistics, *, config):
    """Propose simultaneous moment updates, constrain, and adopt or roll back atomically."""
    dimension = parameters.location.size
    dtype = parameters.location.dtype
    divisor = statistics.count.astype(dtype)
    variance = statistics.latitude_m2 / divisor
    cross_covariance = statistics.cross_m2 / divisor
    gains, tuning = config.moments, config.projection_tuning
    candidate = parameters
    if "location" in tuning.trainable:
        candidate = candidate._replace(
            location=parameters.location
            + gains.location_gain * (parameters.shape @ statistics.mean_horizontal)
        )
    if "observer_latitude" in tuning.trainable:
        candidate = candidate._replace(
            observer_latitude=parameters.observer_latitude
            + gains.observer_latitude_gain * (1 - dimension * variance)
        )
    if "observer_horizontal" in tuning.trainable:
        candidate = candidate._replace(
            observer_horizontal=parameters.observer_horizontal
            - gains.observer_horizontal_gain * dimension * cross_covariance
        )

    anisotropy = None
    if tuning.shape_mode == "full":
        covariance = statistics.horizontal_m2 / divisor
        covariance = (covariance + covariance.T) / 2
        trace = jnp.trace(covariance)
        identity = jnp.eye(dimension, dtype=dtype)
        normalized = jnp.where(
            trace > 0, dimension * covariance / jnp.where(trace > 0, trace, 1), identity
        )
        correction = jnp.linalg.cholesky(
            (1 - gains.shape_gain) * identity + gains.shape_gain * normalized
        )
        correction = correction / jnp.exp(jnp.log(jnp.diag(correction)).mean())
        candidate = candidate._replace(shape=parameters.shape @ correction)
        anisotropy = jnp.where(
            trace > 0,
            jnp.linalg.norm(normalized - identity) / jnp.sqrt(dimension),
            jnp.nan,
        )
    if tuning.shape_mode != "fixed" and gains.radius_gain > 0:
        candidate = candidate._replace(
            shape=jnp.exp(gains.radius_gain * statistics.mean_centered_latitude)
            * candidate.shape
        )

    applied, rejected, constrained = (jnp.array(False),) * 3
    if config.adapt_projection:
        raw = candidate
        candidate = _constrain_projection(candidate, tuning, config.optimizer)
        constrained = jnp.any(
            raw.observer_horizontal != candidate.observer_horizontal
        ) | (raw.observer_latitude != candidate.observer_latitude)
        applied = _all_finite((statistics, raw)) & _valid_projection_candidate(
            candidate, config.optimizer, chain_state.position
        )
        rejected = ~applied
        parameters = jax.lax.cond(applied, lambda: candidate, lambda: parameters)

        def refresh(state):
            sphere = inverse_project(state.position, parameters)
            return state._replace(
                sphere_position=sphere, log_jacobian=log_jacobian(sphere, parameters)
            )

        chain_state = jax.lax.cond(applied, refresh, lambda state: state, chain_state)
    info = MomentInfo(
        statistics.mean_centered_latitude,
        jnp.linalg.norm(statistics.mean_horizontal),
        dimension * variance,
        dimension * jnp.linalg.norm(cross_covariance),
        anisotropy,
        applied,
        rejected,
        constrained,
    )
    return parameters, chain_state, info
