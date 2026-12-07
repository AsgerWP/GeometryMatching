"""Unit-ball DCS geometry from arXiv:2608.04284, Eqs. (3), (8), (31), (33).

The projection uses a positive scalar radius. All Jacobians
are FULL forward volume factors from the unit ball to Euclidean space. These
single-point functions compose with jit/vmap/grad and assume validated inputs.
"""

from math import lgamma, log, pi

import jax
import jax.numpy as jnp

from adaptive_scs._loops import nonnegative_integer
from adaptive_scs.dcs_types import Parameters


def log_ball_volume(dimension: int) -> float:
    return dimension / 2 * log(pi) - lgamma(1 + dimension / 2)


def _mobius_terms(s, delta):
    squared = jnp.dot(s, s)
    delta_squared = jnp.dot(delta, delta)
    displacement_squared = jnp.dot(s + delta, s + delta)
    # Equivalent to 1 + 2 <s,delta> + |delta|^2 |s|^2, without
    # catastrophic cancellation when s and delta nearly oppose at the boundary.
    denominator = displacement_squared + (1 - delta_squared) * (1 - squared)
    return squared, delta_squared, displacement_squared, denominator


def mobius(s: jax.Array, delta: jax.Array) -> jax.Array:
    """Ball automorphism M_delta; its inverse is M_{-delta}."""
    _, delta_squared, displacement_squared, denominator = _mobius_terms(s, delta)
    return (
        (1 - delta_squared) * (s + delta) + displacement_squared * delta
    ) / denominator


def _mobius_log_jacobian(s, delta):
    _, delta_squared, _, denominator = _mobius_terms(s, delta)
    return s.size * (jnp.log1p(-delta_squared) - jnp.log(denominator))


def _scaled_norm_terms(vector):
    """Log norm without squaring huge/tiny inputs; safe inactive branch at zero."""
    largest = jnp.max(jnp.abs(vector))
    nonzero = largest > 0
    scale = jax.lax.stop_gradient(jnp.where(nonzero, largest, 1))
    scaled = vector / scale
    squared = jnp.dot(scaled, scaled)
    log_norm = jnp.log(scale) + 0.5 * jnp.log(jnp.where(nonzero, squared, 1))
    return scaled, scale, log_norm, nonzero


def _forward_terms(s, parameters):
    y = mobius(s, parameters.mobius)
    squared, delta_squared, _, denominator = _mobius_terms(s, parameters.mobius)
    # 1 - |M_delta(s)|^2 computed without subtracting its rounded norm from 1.
    gap = (1 - delta_squared) * (1 - squared) / denominator
    y_squared = jnp.dot(y, y)
    _, _, log_norm, nonzero = _scaled_norm_terms(y)
    near_boundary = y_squared > 0.5
    log_radius = jnp.where(
        near_boundary,
        0.5 * jnp.log1p(-jnp.where(near_boundary, gap, 0)),
        log_norm,
    )
    # Safe inactive branches give the radial map its identity derivative at 0.
    log_gap = jnp.where(
        nonzero,
        jnp.log(-jnp.expm1(parameters.beta * jnp.where(nonzero, log_radius, -1))),
        0,
    )
    log_j = (
        s.size * jnp.log(parameters.radius)
        + _mobius_log_jacobian(s, parameters.mobius)
        - (1 + s.size / parameters.beta) * log_gap
    )
    return y, log_gap, log_j


def project_with_log_jacobian(s: jax.Array, parameters: Parameters):
    """Return F(s) and log |det DF(s)| for a point strictly inside the ball."""
    y, log_gap, log_j = _forward_terms(s, parameters)
    x = parameters.location + parameters.radius * (
        y * jnp.exp(-log_gap / parameters.beta)
    )
    return x, log_j


def project(s: jax.Array, parameters: Parameters) -> jax.Array:
    return project_with_log_jacobian(s, parameters)[0]


def log_jacobian(s: jax.Array, parameters: Parameters) -> jax.Array:
    return _forward_terms(s, parameters)[2]


def inverse_project_with_log_jacobian(x: jax.Array, parameters: Parameters):
    """Return F^{-1}(x) and the FULL FORWARD log Jacobian at that point.

    Evaluate radial terms in log space so tail densities remain finite even
    when the ball image rounds onto the boundary. Sampling still requires a
    representable interior point. At radial zero we use a zero subgradient for
    the radial log density (which has a cusp when beta <= 1).
    """
    v = (x - parameters.location) / parameters.radius
    scaled, scale, log_norm, nonzero = _scaled_norm_terms(v)
    radial_log = jnp.where(nonzero, jnp.logaddexp(0, parameters.beta * log_norm), 0)
    # Keep the direct linear expression at the origin for the inverse derivative.
    y = scaled * jnp.exp(jnp.log(scale) - radial_log / parameters.beta)
    s = mobius(y, -parameters.mobius)
    log_j = (
        v.size * jnp.log(parameters.radius)
        + (1 + v.size / parameters.beta) * radial_log
        - _mobius_log_jacobian(y, -parameters.mobius)
    )
    return s, log_j


def inverse_project(x: jax.Array, parameters: Parameters) -> jax.Array:
    return inverse_project_with_log_jacobian(x, parameters)[0]


def log_reference_density(x: jax.Array, parameters: Parameters) -> jax.Array:
    """Normalized density of F(S) for S uniform on the unit ball."""
    _, log_j = inverse_project_with_log_jacobian(x, parameters)
    return -log_ball_volume(x.size) - log_j


def sample_uniform_ball(key, num_samples: int, dimension: int, dtype=jnp.float64):
    """Draw (num_samples, dimension) points from the open unit ball.

    The first d coordinates of a uniform direction in d+2 dimensions are
    uniform in B(1). Resample the rare floating-point boundary point, to
    keep increments strictly inside the ball. The key is consumed.
    """
    num_samples = nonnegative_integer(num_samples, "num_samples")
    dimension = nonnegative_integer(dimension, "dimension")
    if dimension == 0:
        raise ValueError("dimension must be positive")
    if jnp.dtype(dtype) not in (jnp.dtype("float32"), jnp.dtype("float64")):
        raise TypeError("dtype must be float32 or float64")

    def draw(draw_key):
        noise = jax.random.normal(draw_key, (num_samples, dimension + 2), dtype=dtype)
        return noise[:, :dimension] / jnp.linalg.norm(noise, axis=1, keepdims=True)

    def invalid(points):
        return ~jnp.all(jnp.isfinite(points), axis=1) | (
            jnp.sum(points**2, axis=1) >= 1
        )

    def retry(carry):
        key, points = carry
        key, draw_key = jax.random.split(key)
        return key, jnp.where(invalid(points)[:, None], draw(draw_key), points)

    key, draw_key = jax.random.split(key)
    return jax.lax.while_loop(
        lambda carry: jnp.any(invalid(carry[1])), retry, (key, draw(draw_key))
    )[1]
