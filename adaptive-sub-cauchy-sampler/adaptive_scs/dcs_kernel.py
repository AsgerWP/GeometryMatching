"""Fixed-parameter DCS Ball Walk and Gaussian RWM on the unit ball."""

import jax
import jax.numpy as jnp
import numpy as np

from adaptive_scs.dcs_geometry import (
    inverse_project_with_log_jacobian,
    project_with_log_jacobian,
    sample_uniform_ball,
)
from adaptive_scs.dcs_types import Info, Parameters, State, validate_parameters
from adaptive_scs.kernel import LogDensity


def init(position: jax.Array, parameters: Parameters, log_density: LogDensity) -> State:
    """Construct one cache under JAX transforms; validate_state runs host checks."""
    ball, log_j = inverse_project_with_log_jacobian(position, parameters)
    return State(
        position, ball, jnp.asarray(log_density(position), position.dtype), log_j
    )


def validate_state(state: State, parameters: Parameters):
    """Check cache shape, dtype, finiteness and strict ball support.

    As with SCS caches, target and parameter provenance are the caller's
    responsibility. Never reuse a cache after changing either.
    """
    validate_parameters(parameters)
    if not isinstance(state, State):
        raise TypeError("state must be a dcs.State instance")
    d = parameters.location.size
    for name, value, shape in zip(
        state._fields, state, ((d,), (d,), (), ()), strict=True
    ):
        if not isinstance(value, jax.Array) or value.dtype != parameters.location.dtype:
            raise TypeError(f"{name} must be a JAX array with the parameter dtype")
        if value.shape != shape:
            raise ValueError(f"{name} must have shape {shape}")
        if not np.isfinite(np.asarray(value)).all():
            raise ValueError(f"initial {name} must be finite")
    if not float(jnp.dot(state.ball_position, state.ball_position)) < 1:
        raise ValueError("ball_position must be representable strictly inside the ball")


def build_kernel(log_density: LogDensity, proposal: str = "ball_walk"):
    """Build transition(key, state, parameters, step_size) -> (state, info).

    Ball Walk adds a uniform ball increment of radius step_size; RWM adds
    N(0, step_size**2 I). Both reject proposals outside B(1), without resampling
    or projecting them. Valid proposals use the target times the full Jacobian.
    A target of -inf is an ordinary rejection; NaN/+inf or unrepresentable
    geometry causes a flagged rejection. No target derivatives are required.
    """
    if proposal not in ("ball_walk", "rwm"):
        raise ValueError("proposal must be 'ball_walk' or 'rwm'")

    def transition(key, state, parameters, step_size):
        proposal_key, acceptance_key = jax.random.split(key)
        if proposal == "ball_walk":
            noise = sample_uniform_ball(
                proposal_key, 1, state.position.size, state.position.dtype
            )[0]
        else:
            noise = jax.random.normal(
                proposal_key, state.position.shape, state.position.dtype
            )
        ball = state.ball_position + step_size * noise
        finite_ball = jnp.all(jnp.isfinite(ball))
        boundary_rejected = finite_ball & (jnp.dot(ball, ball) >= 1)
        interior = finite_ball & ~boundary_rejected
        # Inactive branches must also be safe under vmap. No substituted point
        # can be accepted: the validity flags always refer to the real proposal.
        safe_ball = jnp.where(interior, ball, state.ball_position)
        position, log_j = project_with_log_jacobian(safe_ball, parameters)
        geometry_valid = jnp.all(jnp.isfinite(position)) & jnp.isfinite(log_j)
        safe_position = jnp.where(geometry_valid, position, state.position)

        def evaluate():
            target = jnp.asarray(log_density(safe_position))
            if target.shape != () or jnp.iscomplexobj(target):
                raise TypeError("log_density must return a real scalar")
            return target.astype(state.position.dtype)

        target = jax.lax.cond(
            interior & geometry_valid, evaluate, lambda: state.log_density
        )
        ratio = (target - state.log_density) + (log_j - state.log_jacobian)
        failure = ~finite_ball | (
            interior
            & (
                ~geometry_valid
                | jnp.isnan(target)
                | jnp.isposinf(target)
                | (jnp.isfinite(target) & ~jnp.isfinite(ratio))
            )
        )
        log_acceptance = jnp.minimum(0, jnp.where(interior & ~failure, ratio, -jnp.inf))
        accepted = (
            jnp.log(jax.random.uniform(acceptance_key, (), state.position.dtype))
            < log_acceptance
        )
        candidate = State(position, ball, target, log_j)
        updated = jax.tree.map(
            lambda old, new: jnp.where(accepted, new, old), state, candidate
        )
        return updated, Info(
            jnp.exp(log_acceptance), accepted, boundary_rejected, failure
        )

    return transition
