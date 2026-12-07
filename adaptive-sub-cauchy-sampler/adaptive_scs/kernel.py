"""One fixed-parameter sub-Cauchy transition, composable with jit/vmap/scan.

The target is a JAX-compatible scalar real log density; no target derivatives
are used. Validate inputs on the host before starting a compiled chain. Keep
the projection fixed while reusing its cached state. Step size is separate.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from adaptive_scs.geometry import (
    inverse_project,
    log_jacobian,
    project_with_log_jacobian,
)
from adaptive_scs.types import (
    ProjectionParameters,
    SCSInfo,
    SCSState,
    validate_projection,
)

type LogDensity = Callable[[jax.Array], jax.Array]
type Kernel = Callable[
    [jax.Array, SCSState, ProjectionParameters, jax.Array], tuple[SCSState, SCSInfo]
]


def init(
    position: jax.Array, parameters: ProjectionParameters, log_density: LogDensity
) -> SCSState:
    """Construct one chain's cache without host checks (safe under JAX transforms).

    Run validate_state on the result before sampling. The initial target log
    density must be finite and the sphere image strictly on the bright side.
    """
    sphere = inverse_project(position, parameters)
    return SCSState(
        position=position,
        sphere_position=sphere,
        log_density=jnp.asarray(log_density(position), dtype=position.dtype),
        log_jacobian=log_jacobian(sphere, parameters),
    )


def validate_state(
    state: SCSState, parameters: ProjectionParameters, *, observer_margin: float = 1e-6
) -> None:
    """Check cache shapes, precision, finiteness and sphere support on the host.

    This does not reevaluate the target or verify cache provenance: construct
    states with init and never pair a cache with different projection parameters.
    """
    validate_projection(parameters, observer_margin=observer_margin)
    if not isinstance(state, SCSState):
        raise TypeError("state must be an SCSState instance")
    dimension = parameters.location.shape[0]
    shapes = ((dimension,), (dimension + 1,), (), ())
    for name, value, shape in zip(state._fields, state, shapes, strict=True):
        if not isinstance(value, jax.Array) or value.dtype != parameters.location.dtype:
            raise TypeError(f"{name} must be a JAX array with the projection dtype")
        if value.shape != shape:
            raise ValueError(f"{name} must have shape {shape}")
    host = jax.device_get(state)
    for name, value in zip(state._fields, host, strict=True):
        if not np.isfinite(value).all():
            raise ValueError(f"initial {name} must be finite")
    tolerance = 64 * np.finfo(host.sphere_position.dtype).eps
    if abs(np.linalg.norm(host.sphere_position) - 1) > tolerance:
        raise ValueError("sphere_position must have unit length")
    if host.sphere_position[-1] >= float(parameters.observer_latitude) - 1:
        raise ValueError("sphere_position must lie strictly on the bright side")


def _step_out(
    sphere: jax.Array, direction: jax.Array, angle: jax.Array, boundary: jax.Array
) -> jax.Array:
    """Take the first integer multiple of angle beyond the dark arc's exit.

    This is Eq. (5) of Grazzi et al. (arXiv:2601.11066), in centered coordinates.
    Safe denominators also keep inactive branches finite when cond is vmapped.
    """
    radius = jnp.hypot(sphere[-1], direction[-1])
    safe_radius = jnp.where(radius > 0, radius, 1)
    phase = jnp.arccos(jnp.clip(sphere[-1] / safe_radius, -1, 1))
    half_dark_arc = jnp.arccos(jnp.clip(boundary / safe_radius, -1, 1))
    safe_angle = jnp.where(angle > 0, angle, 1)
    count = jnp.floor((phase + half_dark_arc) / safe_angle) + 1
    stepped_angle = count * angle
    proposal = jnp.cos(stepped_angle) * sphere + jnp.sin(stepped_angle) * direction
    return proposal / jnp.linalg.norm(proposal)


def _proposal_from_noise(
    noise: jax.Array, sphere: jax.Array, boundary: jax.Array, step_size: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Project Gaussian noise into the tangent space, then return to the sphere."""
    tangent = noise - jnp.dot(sphere, noise) * sphere
    norm = jnp.linalg.norm(tangent)
    direction = tangent / jnp.where(norm > 0, norm, 1)
    angle = jnp.arctan2(step_size * norm, 1)
    proposal = jnp.cos(angle) * sphere + jnp.sin(angle) * direction
    # Limit accumulated norm drift across many accepted transitions.
    proposal = proposal / jnp.linalg.norm(proposal)
    stepped_out = proposal[-1] >= boundary
    proposal = jax.lax.cond(
        stepped_out,
        lambda: _step_out(sphere, direction, angle, boundary),
        lambda: proposal,
    )
    return proposal, stepped_out


def build_kernel(log_density: LogDensity) -> Kernel:
    """Build transition(key, state, projection, step_size) -> (state, info).

    Each key is consumed once; the caller owns key splitting between transitions.
    A valid proposal uses one target evaluation. A target value of -inf denotes
    zero density and gives an ordinary rejection; NaN, +inf, nonrepresentable
    geometry or overflow of a finite log ratio gives a flagged rejection.
    The target's scalar output is stored at the position's precision.
    """

    def transition(
        key: jax.Array,
        state: SCSState,
        parameters: ProjectionParameters,
        step_size: jax.Array,
    ) -> tuple[SCSState, SCSInfo]:
        proposal_key, acceptance_key = jax.random.split(key)
        noise = jax.random.normal(
            proposal_key, state.sphere_position.shape, dtype=state.position.dtype
        )
        sphere, stepped_out = _proposal_from_noise(
            noise, state.sphere_position, parameters.observer_latitude - 1, step_size
        )
        sphere_valid = jnp.all(jnp.isfinite(sphere)) & (
            sphere[-1] < parameters.observer_latitude - 1
        )
        # Substitutions make batched evaluation safe; the ORIGINAL proposal's
        # validity decides acceptance. No invalid proposal is clipped and used.
        safe_sphere = jnp.where(sphere_valid, sphere, state.sphere_position)
        position, log_j = project_with_log_jacobian(safe_sphere, parameters)
        geometry_valid = (
            sphere_valid & jnp.all(jnp.isfinite(position)) & jnp.isfinite(log_j)
        )
        safe_position = jnp.where(geometry_valid, position, state.position)
        target = jnp.asarray(log_density(safe_position), dtype=state.position.dtype)
        log_ratio = (target - state.log_density) + (log_j - state.log_jacobian)
        numerical_failure = (
            ~geometry_valid
            | jnp.isnan(target)
            | jnp.isposinf(target)
            | (jnp.isfinite(target) & ~jnp.isfinite(log_ratio))
        )
        log_acceptance = jnp.minimum(
            0, jnp.where(numerical_failure, -jnp.inf, log_ratio)
        )
        log_uniform = jnp.log(
            jax.random.uniform(acceptance_key, (), dtype=state.position.dtype)
        )
        accepted = log_uniform < log_acceptance
        proposal = SCSState(position, sphere, target, log_j)
        new_state = jax.tree.map(
            lambda old, new: jnp.where(accepted, new, old), state, proposal
        )
        info = SCSInfo(
            jnp.exp(log_acceptance), accepted, stepped_out, numerical_failure
        )
        return new_state, info

    return transition
