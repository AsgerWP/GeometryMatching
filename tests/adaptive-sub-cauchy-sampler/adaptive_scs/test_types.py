"""Contracts needed before implementing projection geometry and adaptation."""

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from adaptive_scs import (
    ProjectionParameters,
    ProjectionTuning,
    validate_projection,
    validate_step_size,
)


def projection(dtype=jnp.float64):
    return ProjectionParameters(
        location=jnp.array([0.3, -0.4], dtype=dtype),
        shape=jnp.array([[2.0, 0.0], [0.5, 0.7]], dtype=dtype),
        observer_horizontal=jnp.array([0.2, -0.1], dtype=dtype),
        observer_latitude=jnp.array(1.1, dtype=dtype),
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_valid_projection_keeps_values_and_precision(dtype):
    parameters = projection(dtype)
    original_leaves = tuple(parameters)
    validate_projection(parameters)
    assert all(a is b for a, b in zip(parameters, original_leaves, strict=True))
    assert all(value.dtype == dtype for value in parameters)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("location", [], "location must have shape"),
        ("location", [[1.0, 2.0]], "location must have shape"),
        ("shape", [1.0, 2.0], "shape must have shape"),
        ("shape", [[1.0, 0.1], [0.0, 1.0]], "lower triangular"),
        ("shape", [[0.0, 0.0], [0.0, 1.0]], "positive diagonal"),
        ("shape", [[-1.0, 0.0], [0.0, -1.0]], "positive diagonal"),
        ("observer_horizontal", [0.0], "observer_horizontal must have shape"),
        ("observer_latitude", [1.1], "scalar array"),
        ("observer_latitude", 0.9, "at least 1"),
        ("observer_latitude", 2.0, "inside the sphere"),
        ("observer_horizontal", [0.9, 0.9], "inside the sphere"),
        ("location", [np.inf, 0.0], "finite values"),
        ("shape", [[1.0, 0.0], [np.nan, 1.0]], "finite values"),
        ("observer_horizontal", [np.nan, 0.0], "finite values"),
        ("observer_latitude", np.nan, "finite values"),
    ],
)
def test_invalid_projection_is_rejected(field, value, message):
    parameters = projection()._replace(**{field: jnp.asarray(value, dtype=jnp.float64)})
    with pytest.raises(ValueError, match=message):
        validate_projection(parameters)


def test_observer_constraint_is_joint_and_includes_latitude_one():
    parameters = projection()._replace(
        observer_horizontal=jnp.array([0.75, 0.0]),
        observer_latitude=jnp.array(1.0),
    )
    validate_projection(parameters, observer_margin=0.25)
    with pytest.raises(ValueError, match="inside the sphere"):
        validate_projection(parameters._replace(observer_latitude=jnp.array(1.75)))
    with pytest.raises(ValueError, match="inside the sphere"):
        validate_projection(parameters, observer_margin=0.3)


@pytest.mark.parametrize("margin", [0.0, -0.1, 1.0, np.inf, np.nan])
def test_invalid_observer_margin_is_rejected(margin):
    with pytest.raises(ValueError, match="observer_margin"):
        validate_projection(projection(), observer_margin=margin)


def test_projection_rejects_implicit_or_mixed_precision():
    parameters = projection()
    with pytest.raises(TypeError, match="JAX array"):
        validate_projection(parameters._replace(observer_latitude=1.1))
    with pytest.raises(TypeError, match="same dtype"):
        validate_projection(
            parameters._replace(shape=parameters.shape.astype(jnp.float32))
        )
    with pytest.raises(TypeError, match="float32 or float64"):
        validate_projection(
            parameters._replace(shape=parameters.shape.astype(jnp.int32))
        )


def test_projection_is_a_pytree_usable_by_jit_vmap_and_grad():
    parameters = projection()

    # A scalar objective exercises all leaves under JAX transformations.
    def objective(p):
        return sum(jnp.sum(value**2) for value in jax.tree.leaves(p))

    gradient = jax.jit(jax.grad(objective))(parameters)
    assert isinstance(gradient, ProjectionParameters)
    for value, derivative in zip(parameters, gradient, strict=True):
        np.testing.assert_allclose(derivative, 2 * value)

    batch = jax.tree.map(lambda value: jnp.stack([value, 2 * value]), parameters)
    values = jax.jit(jax.vmap(objective))(batch)
    np.testing.assert_allclose(
        values, [objective(parameters), 4 * objective(parameters)]
    )


@pytest.mark.parametrize("mode", ["full", "scale", "fixed"])
def test_tuning_selection_is_hashable_and_independent_of_matrix_mode(mode):
    settings = ProjectionTuning(trainable=("location",), shape_mode=mode)
    assert {settings: "settings"}[settings] == "settings"
    assert settings.trainable == ("location",)
    assert ProjectionTuning(trainable=(), shape_mode=mode).trainable == ()


@pytest.mark.parametrize(
    ("settings", "error", "message"),
    [
        ({"shape_mode": "diagonal"}, ValueError, "shape_mode"),
        ({"trainable": ("radius",)}, ValueError, "trainable"),
        ({"trainable": ("shape",)}, ValueError, "shape_mode"),
        ({"trainable": ("location", "location")}, ValueError, "duplicate"),
        ({"trainable": ["location"]}, TypeError, "tuple"),
    ],
)
def test_invalid_tuning_selection_is_rejected(settings, error, message):
    with pytest.raises(error, match=message):
        ProjectionTuning(**settings)


@pytest.mark.parametrize("value", [0, -1, np.inf, np.nan, 1j, [0.1], True])
def test_invalid_step_size_is_rejected(value):
    with pytest.raises(ValueError, match="step_size"):
        validate_step_size(value)


def test_step_size_accepts_python_and_jax_scalars():
    validate_step_size(0.2)
    validate_step_size(jnp.array(0.2))


def test_import_does_not_enable_x64_or_require_the_working_directory(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import jax; import adaptive_scs; assert not jax.config.x64_enabled",
        ],
        env={**os.environ, "JAX_ENABLE_X64": "false"},
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
