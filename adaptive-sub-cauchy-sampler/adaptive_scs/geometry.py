"""Sub-Cauchy projection and bright-cap geometry on the centered unit sphere.

Sphere positions are length-(d + 1) vectors centered at zero: subtract e_{d+1}
from the paper's sphere coordinates. Projection parameters retain the paper's
observer latitude. A bright-side point satisfies z[-1] < observer_latitude - 1.

These single-point primitives assume validated parameters and matching floating
dtypes. They do not clip inputs, configure JAX, or perform host-side validation;
compose them with jit/vmap/grad as needed. Every log-Jacobian is the FULL forward
surface-to-Euclidean volume factor, including the shape determinant.
"""

from math import lgamma, log, pi
from operator import index

import jax
import jax.numpy as jnp
from jax.scipy.special import betainc

from adaptive_scs._shape import apply_shape, log_shape_determinant, solve_shape
from adaptive_scs.types import ProjectionParameters


def _sphere_terms(
    sphere_position: jax.Array, parameters: ProjectionParameters
) -> tuple[jax.Array, jax.Array]:
    """Return the latitude gap and log of the observer-normal factor."""
    centered_latitude = parameters.observer_latitude - 1
    gap = centered_latitude - sphere_position[-1]
    inner = (
        jnp.dot(sphere_position[:-1], parameters.observer_horizontal)
        + sphere_position[-1] * centered_latitude
    )
    return gap, jnp.log1p(-inner)


def _log_shape_determinant(parameters: ProjectionParameters) -> jax.Array:
    return log_shape_determinant(parameters.shape, parameters.location.size)


def project(sphere_position: jax.Array, parameters: ProjectionParameters) -> jax.Array:
    """Map one centered, unit-length bright-side point to Euclidean space."""
    gap = (parameters.observer_latitude - 1) - sphere_position[-1]
    unscaled = (
        parameters.observer_latitude * sphere_position[:-1]
        - (sphere_position[-1] + 1) * parameters.observer_horizontal
    ) / gap
    return parameters.location + apply_shape(parameters.shape, unscaled)


def log_jacobian(
    sphere_position: jax.Array, parameters: ProjectionParameters
) -> jax.Array:
    """Return log J(z), with J measured relative to sphere surface area.

    The sphere point must lie strictly on the bright side. For a Euclidean tail
    draw, prefer inverse_project_with_log_jacobian: rounding its sphere image
    onto the cap boundary can make this expression infinite.
    """
    dimension = parameters.location.shape[0]
    gap, log_normal = _sphere_terms(sphere_position, parameters)
    return (
        _log_shape_determinant(parameters)
        + dimension * jnp.log(parameters.observer_latitude)
        + log_normal
        - (dimension + 1) * jnp.log(gap)
    )


def project_with_log_jacobian(
    sphere_position: jax.Array, parameters: ProjectionParameters
) -> tuple[jax.Array, jax.Array]:
    """Return the Euclidean point and full forward log J for a sphere point."""
    return project(sphere_position, parameters), log_jacobian(
        sphere_position, parameters
    )


def _inverse_terms(
    position: jax.Array, parameters: ProjectionParameters
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Solve the observer-to-plane ray intersection using a scaled quadratic."""
    unscaled = solve_shape(parameters.shape, position - parameters.location)
    horizontal = parameters.observer_horizontal
    latitude = parameters.observer_latitude
    centered_latitude = latitude - 1
    displacement = unscaled - horizontal

    # Write the ray as o_centered + M * (displacement, -latitude).
    # Rescale before squaring to avoid overflow in large Euclidean tails.
    # The scale cancels algebraically, so it need not be differentiated.
    scale = jax.lax.stop_gradient(jnp.maximum(latitude, jnp.max(jnp.abs(displacement))))
    direction = jnp.concatenate(
        (displacement / scale, jnp.atleast_1d(-latitude / scale))
    )
    observer = jnp.concatenate((horizontal, jnp.atleast_1d(centered_latitude)))
    delta = 1 - jnp.dot(observer, observer)
    linear = jnp.dot(direction, observer)
    quadratic = jnp.dot(direction, direction)
    root = jnp.sqrt(linear**2 + quadratic * delta)

    # Solve for t = M * scale. Select a cancellation-free form of the positive
    # root in each half-plane; both evaluated branches have safe denominators.
    denominator = root + jnp.abs(linear)
    distance = jnp.where(linear >= 0, delta / denominator, denominator / quadratic)
    return observer, direction, distance, root, scale


def inverse_project(position: jax.Array, parameters: ProjectionParameters) -> jax.Array:
    """Map one Euclidean point to the centered unit sphere's bright side.

    Very large inputs may round onto the cap boundary at the chosen precision.
    No artificial displacement or clipping is applied to the returned point.
    """
    observer, direction, distance, _, _ = _inverse_terms(position, parameters)
    return observer + distance * direction


def inverse_project_with_log_jacobian(
    position: jax.Array, parameters: ProjectionParameters
) -> tuple[jax.Array, jax.Array]:
    """Return z = SCP^{-1}(x) and the FULL FORWARD log J(z).

    This is not the log-Jacobian of the inverse map. Compute it from the ray
    intersection, without subtracting nearly equal sphere latitudes. It can
    remain finite even when z rounds onto the cap boundary, which is useful for
    forward-KL fitting. A sampler still needs a representable bright-side state.
    """
    observer, direction, distance, root, scale = _inverse_terms(position, parameters)
    sphere_position = observer + distance * direction
    dimension = parameters.location.shape[0]
    # 1 - z.dot(o_centered) = distance * root and M = distance / scale.
    log_j = (
        _log_shape_determinant(parameters)
        + jnp.log(root)
        - dimension * jnp.log(distance)
        + (dimension + 1) * jnp.log(scale)
        - jnp.log(parameters.observer_latitude)
    )
    return sphere_position, log_j


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a static positive integer")
    value = index(value)
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def _cap_latitude(observer_latitude: jax.Array) -> tuple[jax.Array, jax.Array]:
    latitude = jnp.asarray(observer_latitude)
    if latitude.shape != () or latitude.dtype not in (jnp.float32, jnp.float64):
        raise TypeError("observer_latitude must be a float32 or float64 scalar")
    valid = jnp.isfinite(latitude) & (latitude >= 1) & (latitude < 2)
    return latitude, valid


def log_cap_area(observer_latitude: jax.Array, dimension: int) -> jax.Array:
    """Log surface area of {z in S^d: z[-1] < observer_latitude - 1}.

    ``dimension`` is the Euclidean dimension d, a positive static integer under
    jit. Latitude is a floating scalar in [1, 2); invalid values return NaN.
    The result preserves its dtype and is differentiable in latitude, including
    at 1. This is an area, not just the fraction of the full sphere's area.
    """
    dimension = _positive_integer(dimension, "dimension")
    latitude, valid = _cap_latitude(observer_latitude)
    safe_latitude = jnp.where(valid, latitude, 1)
    half_dimension = jnp.asarray(dimension / 2, dtype=latitude.dtype)
    # For a uniform sphere point, (z[-1] + 1) / 2 ~ Beta(d/2, d/2).
    # Use latitude/2 directly to retain the nonzero derivative at latitude 1.
    fraction = betainc(half_dimension, half_dimension, safe_latitude / 2)
    half_ambient = (dimension + 1) / 2
    log_sphere_area = jnp.asarray(
        log(2) + half_ambient * log(pi) - lgamma(half_ambient), dtype=latitude.dtype
    )
    return jnp.where(valid, log_sphere_area + jnp.log(fraction), jnp.nan)


def sample_uniform_cap(
    key: jax.Array,
    observer_latitude: jax.Array,
    *,
    num_samples: int,
    dimension: int,
) -> tuple[jax.Array, jax.Array]:
    """Return (centered sphere draws, next_key) for a uniform bright cap.

    The output has shape (num_samples, dimension + 1) and the latitude's dtype.
    Both sizes must be positive static integers under jit. Latitude must be a
    floating scalar in [1, 2); invalid values return NaN draws without looping.

    Rejection from the full sphere has acceptance at least 1/2. Accepted draws
    fill a fixed buffer in order, without redrawing completed rows. The returned
    key is split off before sampling, independent of the number of retries.
    This function supports jit/vmap, but draws are not differentiable reference
    data: hold both the cap latitude and these draws fixed in reverse-KL fitting.
    """
    dimension = _positive_integer(dimension, "dimension")
    num_samples = _positive_integer(num_samples, "num_samples")
    latitude, valid = _cap_latitude(observer_latitude)
    next_key, work_key = jax.random.split(key)
    shape = (num_samples, dimension + 1)
    initial = (
        work_key,
        jnp.array(0, dtype=jnp.int32),
        jnp.zeros(shape, latitude.dtype),
    )

    def incomplete(carry):
        # Put validity in the loop condition itself: vmap can evaluate both
        # branches of an outer cond, which would not prevent an invalid loop.
        return valid & (carry[1] < num_samples)

    def fill(carry):
        current_key, count, samples = carry
        current_key, draw_key = jax.random.split(current_key)
        normals = jax.random.normal(draw_key, shape, dtype=latitude.dtype)
        norms = jnp.linalg.norm(normals, axis=1)
        proposals = normals / jnp.where(norms > 0, norms, 1)[:, None]
        keep = (norms > 0) & jnp.isfinite(norms) & (proposals[:, -1] < latitude - 1)
        destinations = count + jnp.cumsum(keep, dtype=jnp.int32) - 1
        destinations = jnp.where(keep, destinations, num_samples)
        # Rejected rows and surplus accepted rows have out-of-bounds indices.
        samples = samples.at[destinations].set(proposals, mode="drop")
        count = jnp.minimum(num_samples, count + jnp.sum(keep, dtype=jnp.int32))
        return current_key, count, samples

    _, _, samples = jax.lax.while_loop(incomplete, fill, initial)
    return jnp.where(valid, samples, jnp.nan), next_key
