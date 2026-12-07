"""Projection data and host-side input validation.

Validate concrete inputs before entering compiled code. The parameter tuple
itself performs no validation, so JAX can freely trace, batch and differentiate
its array leaves.
"""

from dataclasses import dataclass
from math import isfinite
from typing import Literal, NamedTuple

import jax
import numpy as np

type ShapeMode = Literal["full", "scale", "fixed"]
type ProjectionField = Literal["location", "observer_horizontal", "observer_latitude"]


class ProjectionParameters(NamedTuple):
    """Physical projection parameters for one chain, stored as JAX arrays.

    ``shape`` includes the paper's radius and must be lower triangular with
    positive diagonal. Observer latitude uses the paper's sphere centered at
    e_{d+1}, rather than centered-sphere coordinates. All leaves have the same
    float32 or float64 dtype. Step size is a separate sampler parameter.
    """

    location: jax.Array
    shape: jax.Array
    observer_horizontal: jax.Array
    observer_latitude: jax.Array


class SCSState(NamedTuple):
    """Single-chain cache, valid only for the projection used to construct it."""

    position: jax.Array
    sphere_position: jax.Array
    log_density: jax.Array
    log_jacobian: jax.Array


class SCSInfo(NamedTuple):
    """Diagnostics from one transition; failed proposals have acceptance zero."""

    acceptance_probability: jax.Array
    accepted: jax.Array
    stepped_out: jax.Array
    numerical_failure: jax.Array


@dataclass(frozen=True)
class ProjectionTuning:
    """Static selection shared by the KL fitters and both online adaptation rules.

    ``shape_mode='scale'`` optimizes one log-scale multiplying the initial
    matrix, preserving its relative shape. ``trainable`` controls only the
    remaining projection fields. Use an empty tuple and ``shape_mode='fixed'``
    to freeze the entire projection. This class only describes the selection;
    optimizer updates are implemented separately.
    """

    trainable: tuple[ProjectionField, ...] = (
        "location",
        "observer_horizontal",
        "observer_latitude",
    )
    shape_mode: ShapeMode = "full"

    def __post_init__(self) -> None:
        if self.shape_mode not in ("full", "scale", "fixed"):
            raise ValueError("shape_mode must be 'full', 'scale', or 'fixed'")
        if not isinstance(self.trainable, tuple):
            raise TypeError("trainable must be a tuple of projection field names")
        allowed = ("location", "observer_horizontal", "observer_latitude")
        if any(name not in allowed for name in self.trainable):
            raise ValueError(
                "trainable may contain only location, observer_horizontal, "
                "and observer_latitude; use shape_mode to control the matrix"
            )
        if len(set(self.trainable)) != len(self.trainable):
            raise ValueError("trainable must not contain duplicate fields")


def validate_projection(
    parameters: ProjectionParameters, *, observer_margin: float = 1e-6
) -> None:
    """Check one unbatched projection without changing any supplied values.

    The observer must have latitude at least one and Euclidean distance at most
    ``1 - observer_margin`` from the sphere center. Validation transfers arrays
    to the host and must run outside ``jit``/``vmap``. It neither clips invalid
    inputs nor changes their precision.
    """
    if not isfinite(observer_margin) or not 0.0 < observer_margin < 1.0:
        raise ValueError("observer_margin must be finite and strictly between 0 and 1")
    if not isinstance(parameters, ProjectionParameters):
        raise TypeError("parameters must be a ProjectionParameters instance")

    for name, value in zip(parameters._fields, parameters, strict=True):
        if not isinstance(value, jax.Array):
            raise TypeError(f"{name} must be a JAX array")
        if value.dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise TypeError(f"{name} must have float32 or float64 dtype")
        if value.dtype != parameters.location.dtype:
            raise TypeError("all projection parameters must have the same dtype")

    host_parameters = jax.device_get(parameters)
    location, shape, horizontal, latitude = host_parameters
    if location.ndim != 1 or location.size == 0:
        raise ValueError("location must have shape (d,) with d >= 1")
    dimension = location.size
    if shape.shape != (dimension, dimension):
        raise ValueError("shape must have shape (d, d), matching location")
    if horizontal.shape != (dimension,):
        raise ValueError("observer_horizontal must have shape (d,), matching location")
    if latitude.shape != ():
        raise ValueError("observer_latitude must be a scalar array")
    for name, value in zip(parameters._fields, host_parameters, strict=True):
        if not np.isfinite(value).all():
            raise ValueError(f"{name} must contain only finite values")
    if np.any(np.triu(shape, k=1) != 0):
        raise ValueError("shape must be lower triangular")
    if np.any(np.diag(shape) <= 0):
        raise ValueError("shape must have strictly positive diagonal entries")
    if latitude < 1:
        raise ValueError("observer_latitude must be at least 1")
    # Float64 host arithmetic and hypot avoid overflow for invalid large inputs.
    centered_observer = np.append(horizontal.astype(np.float64), float(latitude) - 1)
    if np.hypot.reduce(centered_observer) > 1 - observer_margin:
        raise ValueError(
            "observer must lie inside the sphere with the requested margin"
        )


def validate_step_size(step_size: float | jax.Array) -> None:
    """Check that a single chain's proposal scale is a finite positive scalar."""
    value = np.asarray(jax.device_get(step_size))
    if value.shape != () or value.dtype.kind not in "fiu":
        raise ValueError("step_size must be a real scalar")
    if not np.isfinite(value) or value <= 0:
        raise ValueError("step_size must be finite and strictly positive")
