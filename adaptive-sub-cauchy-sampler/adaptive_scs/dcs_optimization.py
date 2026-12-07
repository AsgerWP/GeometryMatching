"""DCS scalar-radius coordinates with shared Adam and rollback updates."""

import jax.numpy as jnp
import numpy as np

from adaptive_scs.dcs_types import validate_parameters
from adaptive_scs.optimization import (
    OptimizerConfig,
    OptimizerState,
    ProjectionOptimizer,
    _all_finite,
    _project_ball,
)


class DCSOptimizer(ProjectionOptimizer):
    """Fit location, radius, Möbius vector and beta with Adam."""

    def __init__(self, loss, *, tuning=None, config=OptimizerConfig()):
        super().__init__(loss, tuning=tuning, config=config)

    def init(self, parameters):
        validate_parameters(parameters, mobius_margin=self.config.observer_margin)
        coordinates = dict(
            location=parameters.location,
            log_scale=jnp.zeros((), parameters.radius.dtype),
            mobius=parameters.mobius,
            log_beta=jnp.log(parameters.beta),
        )
        return OptimizerState(
            parameters,
            coordinates,
            parameters.radius,
            self.transform.init(coordinates),
            jnp.array(0, jnp.int32),
        )

    def _decode(self, coordinates, state):
        return state.parameters._replace(
            location=coordinates["location"],
            radius=jnp.exp(coordinates["log_scale"]) * state.reference_shape,
            mobius=coordinates["mobius"],
            beta=jnp.exp(coordinates["log_beta"]),
        )

    def _constrain(self, coordinates, state):
        coordinates = dict(coordinates)
        dtype = state.parameters.location.dtype
        radius = jnp.asarray(
            max(0, 1 - self.config.observer_margin - 8 * np.finfo(dtype).eps), dtype
        )
        coordinates["mobius"] = _project_ball(coordinates["mobius"], radius)
        return coordinates

    def _valid_candidate(self, candidate, current_position):
        return (
            _all_finite(candidate)
            & (candidate.radius > 0)
            & (candidate.beta > 0)
            & (jnp.linalg.norm(candidate.mobius) <= 1 - self.config.observer_margin)
        )
