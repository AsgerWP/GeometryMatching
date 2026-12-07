"""DCS physical parameters and host-side validation."""

from math import isfinite
from typing import NamedTuple

import jax
import numpy as np


class Parameters(NamedTuple):
    """The map is x = location + radius * RC_beta(M_mobius(s)), |s| < 1.

    radius is a positive scalar.
    All leaves are JAX arrays of the same float32 or float64 dtype. beta is a
    positive scalar; mobius is a vector strictly inside the unit ball.
    """

    location: jax.Array
    radius: jax.Array
    mobius: jax.Array
    beta: jax.Array


class State(NamedTuple):
    """One chain's cache; reuse only with the same parameters and target."""

    position: jax.Array
    ball_position: jax.Array
    log_density: jax.Array
    log_jacobian: jax.Array


class Info(NamedTuple):
    acceptance_probability: jax.Array
    accepted: jax.Array
    boundary_rejected: jax.Array
    numerical_failure: jax.Array


def validate_parameters(parameters: Parameters, *, mobius_margin: float = 1e-6):
    """Validate one unbatched parameter set without clipping supplied inputs."""
    if not isfinite(mobius_margin) or not 0 < mobius_margin < 1:
        raise ValueError("mobius_margin must be finite and strictly between 0 and 1")
    if not isinstance(parameters, Parameters):
        raise TypeError("parameters must be a dcs.Parameters instance")
    for name, value in zip(parameters._fields, parameters, strict=True):
        if not isinstance(value, jax.Array):
            raise TypeError(f"{name} must be a JAX array")
        if value.dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise TypeError(f"{name} must have float32 or float64 dtype")
        if value.dtype != parameters.location.dtype:
            raise TypeError("all DCS parameters must have the same dtype")
    location, radius, delta, beta = jax.device_get(parameters)
    if location.ndim != 1 or location.size == 0:
        raise ValueError("location must have shape (d,) with d >= 1")
    if radius.shape != ():
        raise ValueError("radius must be a scalar array")
    if delta.shape != location.shape:
        raise ValueError("mobius must have shape (d,), matching location")
    if beta.shape != ():
        raise ValueError("beta must be a scalar array")
    for name, value in zip(
        parameters._fields, (location, radius, delta, beta), strict=True
    ):
        if not np.isfinite(value).all():
            raise ValueError(f"{name} must contain only finite values")
    if radius <= 0:
        raise ValueError("radius must be strictly positive")
    if beta <= 0:
        raise ValueError("beta must be strictly positive")
    if np.hypot.reduce(delta.astype(np.float64)) > 1 - mobius_margin:
        raise ValueError(
            "mobius must lie inside the unit ball with the requested margin"
        )
