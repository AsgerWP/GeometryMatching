"""Forward- and reverse-KL fitting objectives on fixed reference datasets.

The forward loss is cross entropy, omitting the target's entropy. The reverse
loss equals an empirical KL only for a normalized target log density; otherwise
it differs by an unknown constant. Raw values from the two losses should not be
compared as absolute KL divergences. Both include the full cap area and Jacobian.

Validate projection parameters and reference datasets before fitting. These
pure losses check static array contracts, preserve precision and support JAX
transforms; they never clip observations, projected points or non-finite losses.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp

from adaptive_scs.geometry import (
    inverse_project_with_log_jacobian,
    log_cap_area,
    project_with_log_jacobian,
)
from adaptive_scs.types import ProjectionParameters


def _reference_samples(
    samples: jax.Array, parameters: ProjectionParameters, width: int
) -> jax.Array:
    samples = jnp.asarray(samples)
    if samples.ndim != 2 or samples.shape[0] == 0 or samples.shape[1] != width:
        raise ValueError(f"samples must have nonempty shape (n, {width})")
    if samples.dtype not in (jnp.float32, jnp.float64):
        raise TypeError("samples must have float32 or float64 dtype")
    if samples.dtype != parameters.location.dtype:
        raise TypeError("samples and projection parameters must have the same dtype")
    return jax.lax.stop_gradient(samples)


def forward_kl_loss(
    parameters: ProjectionParameters,
    positions: jax.Array,
    *,
    count: jax.Array | None = None,
) -> jax.Array:
    """Return log A + mean(log J(SCP^{-1}(x))) for fixed Euclidean samples.

    ``positions`` has shape (n, d), with repeated chain states retained. The
    optional scalar integer ``count`` selects a nonempty prefix of a padded
    buffer. Unused rows are replaced BEFORE geometry is evaluated, so even NaN
    padding cannot affect the value or gradients. Invalid counts return NaN.

    Only projection parameters are differentiated. This needs no target log
    density or target derivatives, and includes the latitude derivative of A.
    """
    dimension = parameters.location.shape[0]
    positions = _reference_samples(positions, parameters, dimension)
    if count is None:
        count = jnp.asarray(positions.shape[0])
    else:
        count = jnp.asarray(count)
        if count.shape != () or not jnp.issubdtype(count.dtype, jnp.integer):
            raise TypeError("count must be an integer scalar")
    valid_count = (count > 0) & (count <= positions.shape[0])
    mask = jnp.arange(positions.shape[0]) < count
    safe_positions = jnp.where(
        mask[:, None], positions, jax.lax.stop_gradient(parameters.location)
    )
    # JAX batches the shared triangular matrix's solves over all right-hand
    # sides; only the log-Jacobian output is needed from inverse geometry.
    log_j = jax.vmap(lambda x: inverse_project_with_log_jacobian(x, parameters)[1])(
        safe_positions
    )
    mean_log_j = jnp.sum(jnp.where(mask, log_j, 0)) / jnp.where(valid_count, count, 1)
    loss = log_cap_area(parameters.observer_latitude, dimension) + mean_log_j
    return jnp.where(valid_count, loss, jnp.nan)


def reverse_kl_loss(
    parameters: ProjectionParameters,
    sphere_positions: jax.Array,
    log_density: Callable[[jax.Array], jax.Array],
) -> jax.Array:
    """Return -log A - mean(log pi(SCP(z)) + log J(z)) on fixed cap draws.

    ``sphere_positions`` has shape (n, d + 1) and must contain centered unit-sphere
    draws uniform below the supplied observer latitude. Keep this dataset AND
    latitude fixed across evaluations. Gradients through the dataset and latitude
    are explicitly stopped: changing latitude changes the reference law, so its
    derivative is not an adaptation direction for this estimator.

    Gradients pass through the projection and target log density at the actual
    projected points. The target must return a real scalar; its output is used
    at the projection's precision. Close over the callable when applying jit.
    """
    dimension = parameters.location.shape[0]
    sphere_positions = _reference_samples(sphere_positions, parameters, dimension + 1)
    parameters = parameters._replace(
        observer_latitude=jax.lax.stop_gradient(parameters.observer_latitude)
    )
    positions, log_j = jax.vmap(project_with_log_jacobian, in_axes=(0, None))(
        sphere_positions, parameters
    )
    target_values = jax.vmap(log_density)(positions)
    if target_values.shape != (sphere_positions.shape[0],) or jnp.iscomplexobj(
        target_values
    ):
        raise TypeError("log_density must return a real scalar")
    target_values = target_values.astype(positions.dtype)
    return -log_cap_area(parameters.observer_latitude, dimension) - jnp.mean(
        target_values + log_j
    )
