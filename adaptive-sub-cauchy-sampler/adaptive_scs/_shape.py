"""Shape operations with a private scalar representation of an exact r*I.

Public parameter/result matrices remain dense. Compiled isotropic loops use a
scalar radius; dispatch depends on array rank, never on traced matrix values.
"""

import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular


def apply_shape(shape, vector):
    return shape * vector if shape.ndim == 0 else shape @ vector


def solve_shape(shape, vector):
    if shape.ndim == 0:
        return vector / shape
    return solve_triangular(shape, vector, lower=True)


def log_shape_determinant(shape, dimension):
    if shape.ndim == 0:
        return dimension * jnp.log(shape)
    return jnp.sum(jnp.log(jnp.diag(shape)))


def shape_diagonal(shape):
    return jnp.atleast_1d(shape) if shape.ndim == 0 else jnp.diag(shape)


def compact_isotropic(parameters):
    """Host-only exact check; return scalar parameters or None for a dense shape."""
    shape = np.asarray(parameters.shape)
    dimension = parameters.location.size
    if shape.shape != (dimension, dimension):
        return None
    radius = shape[0, 0]
    if not np.isfinite(radius) or radius <= 0:
        return None
    if not np.array_equal(shape, radius * np.eye(dimension, dtype=shape.dtype)):
        return None
    return parameters._replace(shape=parameters.shape[0, 0])


def expand_isotropic(parameters):
    """Restore the public SCS matrix representation."""
    dimension = parameters.location.shape[-1]
    shape = parameters.shape[..., None, None] * jnp.eye(
        dimension, dtype=parameters.shape.dtype
    )
    return parameters._replace(shape=shape)


def expand_isotropic_fit(result):
    return result._replace(parameters=expand_isotropic(result.parameters))
