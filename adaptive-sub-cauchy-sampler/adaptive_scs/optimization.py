"""Shared optimizer updates for KL fitting and blockwise projection adaptation.

Construct an optimizer and validate its initial state on the host, then compile
``optimizer.step`` or compose it with scan/vmap. Each state owns its coordinates,
scale reference, and optimizer state, so chains can adapt independently. A failed
attempt rolls back the entire update, including optimizer state.
"""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from adaptive_scs._shape import shape_diagonal
from adaptive_scs.geometry import inverse_project, log_jacobian
from adaptive_scs.types import (
    ProjectionParameters,
    ProjectionTuning,
    validate_projection,
)


@dataclass(frozen=True)
class OptimizerConfig:
    """Learning and clipping controls for offline Adam and online SGD updates."""

    learning_rate: float = 1e-3
    gradient_clip_norm: float = 10.0
    observer_margin: float = 1e-6

    def __post_init__(self) -> None:
        for name in ("learning_rate", "gradient_clip_norm"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and strictly positive")
        if not isfinite(self.observer_margin) or not 0 < self.observer_margin < 1:
            raise ValueError(
                "observer_margin must be finite and strictly between 0 and 1"
            )


class OptimizerState[ParametersT](NamedTuple):
    """Carry across updates; reinitialize to start a separate fitting phase."""

    parameters: ParametersT
    coordinates: dict[str, jax.Array]
    reference_shape: jax.Array | None
    opt_state: optax.OptState
    rejected_updates: jax.Array


class OptimizerInfo(NamedTuple):
    """Losses before/after the attempted update and the unclipped gradient norm.

    ``candidate_loss`` may be non-finite; it describes the attempted parameters,
    including on rejection. ``applied`` does not imply the loss decreased.
    An entirely frozen projection is a no-op, with both status flags false.
    """

    loss: jax.Array
    candidate_loss: jax.Array
    gradient_norm: jax.Array
    applied: jax.Array
    rejected: jax.Array


def _all_finite(tree) -> jax.Array:
    result = jnp.array(True)
    for leaf in jax.tree.leaves(tree):
        result = result & jnp.all(jnp.isfinite(leaf))
    return result


def _project_ball(vector: jax.Array, radius: jax.Array) -> jax.Array:
    # Rescale before the norm so finite, very large proposals do not overflow.
    scale = jnp.maximum(1, jnp.max(jnp.abs(vector)))
    norm = jnp.linalg.norm(vector / scale)
    factor = jnp.minimum(1, (radius / scale) / jnp.where(norm > 0, norm, 1))
    return vector * factor


def _constrain_observer(horizontal, latitude, train_horizontal, train_latitude, config):
    """Project enabled observer components, preserving frozen fields exactly."""
    dtype = horizontal.dtype
    radius = jnp.asarray(
        max(0.0, 1 - config.observer_margin - 8 * np.finfo(dtype).eps), dtype
    )
    height = jnp.maximum(latitude - 1, 0)
    if train_horizontal and train_latitude:
        observer = _project_ball(jnp.append(horizontal, height), radius)
        horizontal, latitude = observer[:-1], 1 + observer[-1]
    elif train_horizontal:
        available = jnp.sqrt(jnp.maximum(0, radius**2 - height**2))
        horizontal = _project_ball(horizontal, available)
    elif train_latitude:
        available = jnp.sqrt(
            jnp.maximum(0, radius**2 - jnp.dot(horizontal, horizontal))
        )
        latitude = 1 + jnp.minimum(height, available)
    return horizontal, latitude


def _constrain_projection(parameters, tuning, config):
    """Physical constraints shared by direct moment updates and KL optimization."""
    horizontal, latitude = _constrain_observer(
        parameters.observer_horizontal,
        parameters.observer_latitude,
        "observer_horizontal" in tuning.trainable,
        "observer_latitude" in tuning.trainable,
        config,
    )
    parameters = parameters._replace(
        observer_horizontal=horizontal, observer_latitude=latitude
    )
    return parameters


def _valid_projection_candidate(candidate, config, current_position=None):
    """Check physical feasibility and representability of the current chain state."""
    observer = jnp.append(
        candidate.observer_horizontal, candidate.observer_latitude - 1
    )
    valid = (
        _all_finite(candidate)
        & jnp.all(shape_diagonal(candidate.shape) > 0)
        & (candidate.observer_latitude >= 1)
        & (candidate.observer_latitude < 2)
        & (jnp.linalg.norm(observer) <= 1 - config.observer_margin)
    )
    if current_position is not None:
        sphere = inverse_project(current_position, candidate)
        valid = (
            valid
            & _all_finite((sphere, log_jacobian(sphere, candidate)))
            & (sphere[-1] < candidate.observer_latitude - 1)
            & (jnp.abs(jnp.linalg.norm(sphere) - 1) <= 64 * jnp.finfo(sphere.dtype).eps)
        )
    return valid


def _diagonal_contrasts(log_diagonal):
    """Orthonormal Helmert coordinates for a zero-sum log diagonal (d-1 values)."""
    k = jnp.arange(1, log_diagonal.size, dtype=log_diagonal.dtype)
    return (jnp.cumsum(log_diagonal)[:-1] - k * log_diagonal[1:]) / jnp.sqrt(
        k * (k + 1)
    )


def _shape_log_diagonal(contrasts):
    """Expand the contrasts in O(d), with no redundant common-scale coordinate."""
    k = jnp.arange(1, contrasts.size + 1, dtype=contrasts.dtype)
    weighted = contrasts / jnp.sqrt(k * (k + 1))
    zero = jnp.zeros((1,), dtype=contrasts.dtype)
    return jnp.concatenate((jnp.cumsum(weighted[::-1])[::-1], zero)) - jnp.concatenate(
        (zero, k * weighted)
    )


def _full_shape_coordinates(log_diagonal, lower_triangle):
    """Encode A = exp(log_radius) L with det(L)=1 and positive diagonal."""
    log_radius = jnp.mean(log_diagonal)
    return {
        "log_radius": log_radius,
        "diagonal_contrasts": _diagonal_contrasts(log_diagonal - log_radius),
        "lower_triangle": lower_triangle * jnp.exp(-log_radius),
    }


def _validate_initial_projection(parameters, config):
    """Validate physical parameters before optimization."""
    validate_projection(parameters, observer_margin=config.observer_margin)


class ProjectionOptimizer:
    """Reusable optimizer for a scalar ``loss(parameters, *args, **kwargs)``.

    ``init`` validates concrete parameters without clipping them. ``step`` is a
    pure function; reference data may change between calls (e.g. AIR blocks),
    while the coordinate system, constraints, and optimizer state persist.
    Freeze latitude in ``tuning`` when optimizing the reverse-KL cap estimator.
    """

    def __init__(
        self,
        loss: Callable,
        *,
        tuning: ProjectionTuning = ProjectionTuning(),
        config: OptimizerConfig = OptimizerConfig(),
    ) -> None:
        self.loss = loss
        self.tuning = tuning
        self.config = config
        self.transform = optax.chain(
            optax.clip_by_global_norm(config.gradient_clip_norm),
            self._optimizer(config.learning_rate),
        )

    _optimizer = staticmethod(optax.adam)

    def init(self, parameters: ProjectionParameters) -> OptimizerState:
        """Create fresh optimizer state, retaining supplied physical values exactly."""
        self._validate_initial(parameters)
        coordinates = {
            name: getattr(parameters, name) for name in self.tuning.trainable
        }
        reference_shape = None
        if self.tuning.shape_mode == "full":
            lower = jnp.tril_indices(parameters.location.size, k=-1)
            log_diagonal = jnp.log(jnp.diag(parameters.shape))
            diagonal = np.asarray(jnp.exp(log_diagonal))
            if not np.isfinite(diagonal).all() or np.any(diagonal <= 0):
                raise ValueError(
                    "initial shape diagonals cannot be represented in log coordinates"
                )
            coordinates.update(
                _full_shape_coordinates(log_diagonal, parameters.shape[lower])
            )
            if not bool(_all_finite(coordinates)):
                raise ValueError("initial normalized shape cannot be represented")
        elif self.tuning.shape_mode == "scale":
            coordinates["log_scale"] = jnp.zeros((), dtype=parameters.location.dtype)
            reference_shape = parameters.shape
        return OptimizerState(
            parameters,
            coordinates,
            reference_shape,
            self.transform.init(coordinates),
            jnp.array(0, dtype=jnp.int32),
        )

    def _decode(self, coordinates: dict, state: OptimizerState) -> ProjectionParameters:
        parameters = state.parameters._replace(
            **{name: coordinates[name] for name in self.tuning.trainable}
        )
        if self.tuning.shape_mode == "full":
            lower = jnp.tril_indices(parameters.location.size, k=-1)
            log_radius = coordinates["log_radius"]
            log_diagonal = log_radius + _shape_log_diagonal(
                coordinates["diagonal_contrasts"]
            )
            shape = jnp.diag(jnp.exp(log_diagonal))
            parameters = parameters._replace(
                shape=shape.at[lower].set(
                    jnp.exp(log_radius) * coordinates["lower_triangle"]
                )
            )
        elif self.tuning.shape_mode == "scale":
            parameters = parameters._replace(
                shape=jnp.exp(coordinates["log_scale"]) * state.reference_shape
            )
        return parameters

    def _validate_initial(self, parameters):
        _validate_initial_projection(parameters, self.config)

    def _valid_candidate(self, candidate, current_position):
        return _valid_projection_candidate(candidate, self.config, current_position)

    def _constrain(self, coordinates: dict, state: OptimizerState) -> dict:
        coordinates = dict(coordinates)
        horizontal = coordinates.get(
            "observer_horizontal", state.parameters.observer_horizontal
        )
        latitude = coordinates.get(
            "observer_latitude", state.parameters.observer_latitude
        )
        train_horizontal = "observer_horizontal" in coordinates
        train_latitude = "observer_latitude" in coordinates
        horizontal, latitude = _constrain_observer(
            horizontal, latitude, train_horizontal, train_latitude, self.config
        )
        if train_horizontal:
            coordinates["observer_horizontal"] = horizontal
        if train_latitude:
            coordinates["observer_latitude"] = latitude
        return coordinates

    def step(
        self,
        state: OptimizerState,
        *args,
        current_position: jax.Array | None = None,
        **kwargs,
    ) -> tuple[OptimizerState, OptimizerInfo]:
        """Attempt one update, retaining all state except the counter on rejection.

        Pass loss data through args/kwargs. Online adaptation additionally passes
        ``current_position``: the candidate must give it a finite, bright-side
        sphere representation and Jacobian before it can be adopted. The caller
        remains responsible for rebuilding the sampler cache after adoption.
        """
        if not state.coordinates:
            value = self.loss(state.parameters, *args, **kwargs)
            return state, OptimizerInfo(
                value, value, jnp.zeros_like(value), jnp.array(False), jnp.array(False)
            )

        def objective(coordinates):
            return self.loss(self._decode(coordinates, state), *args, **kwargs)

        value, gradients = jax.value_and_grad(objective)(state.coordinates)
        norm = optax.tree.norm(gradients)
        updates, opt_state = self.transform.update(
            gradients, state.opt_state, state.coordinates
        )
        raw = optax.apply_updates(state.coordinates, updates)
        coordinates = self._constrain(raw, state)
        candidate = self._decode(coordinates, state)
        candidate_loss = self.loss(candidate, *args, **kwargs)
        valid = (
            _all_finite(
                (value, norm, gradients, raw, coordinates, candidate, opt_state)
            )
            & jnp.isfinite(candidate_loss)
            & self._valid_candidate(candidate, current_position)
        )
        proposed = state._replace(
            parameters=candidate, coordinates=coordinates, opt_state=opt_state
        )
        rejected = state._replace(rejected_updates=state.rejected_updates + 1)
        new_state = jax.lax.cond(valid, lambda: proposed, lambda: rejected)
        return new_state, OptimizerInfo(value, candidate_loss, norm, valid, ~valid)


class AdaptiveProjectionOptimizer(ProjectionOptimizer):
    """SGD projection updates for online forward-KL adaptation."""

    _optimizer = staticmethod(optax.sgd)
