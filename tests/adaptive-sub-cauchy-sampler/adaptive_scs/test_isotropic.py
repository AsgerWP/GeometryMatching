"""Scalar-radius execution agrees with dense r*I geometry, fits and chains."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from adaptive_scs import (
    OptimizerConfig,
    ProjectionParameters,
    ProjectionTuning,
    fit_forward_kl,
    fit_reverse_kl,
    geometry,
    preconditioning,
)
from adaptive_scs._shape import compact_isotropic, expand_isotropic
from adaptive_scs.kl import forward_kl_loss
from experiments import fernandez_steel_comparison as experiment
from experiments.densities import FernandezSteelSkewT


def parameters(dtype=jnp.float64, dimension=5):
    location = jnp.linspace(-0.2, 0.2, dimension, dtype=dtype)
    shape = jnp.eye(dimension, dtype=dtype) * 1.7
    observer = jnp.linspace(-0.04, 0.03, dimension, dtype=dtype)
    return ProjectionParameters(location, shape, observer, jnp.array(1.3, dtype))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_scalar_geometry_losses_and_gradients_match_dense(dtype):
    dense = parameters(dtype)
    scalar = compact_isotropic(dense)
    geo = geometry
    loss = forward_kl_loss
    positions = jax.random.normal(jax.random.key(121), (7, 5), dtype)
    tolerance = 2e-5 if dtype == jnp.float32 else 2e-12
    inverse = jax.jit(
        jax.vmap(geo.inverse_project_with_log_jacobian, in_axes=(0, None))
    )
    z, log_j = inverse(positions, scalar)
    z_dense, log_j_dense = inverse(positions, dense)
    np.testing.assert_allclose(z, z_dense, rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(log_j, log_j_dense, rtol=tolerance, atol=tolerance)
    forward = jax.jit(jax.vmap(geo.project_with_log_jacobian, in_axes=(0, None)))
    actual = forward(z, scalar)
    expected = forward(z, dense)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_allclose(a, b, rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(actual[0], positions, rtol=tolerance, atol=tolerance)
    fast = jax.jit(jax.value_and_grad(loss))(scalar, positions)
    reference = jax.jit(jax.value_and_grad(lambda p, x: loss(expand_isotropic(p), x)))(
        scalar, positions
    )
    for a, b in zip(jax.tree.leaves(fast), jax.tree.leaves(reference), strict=True):
        np.testing.assert_allclose(a, b, rtol=tolerance, atol=tolerance)
    scalar_ir = str(jax.make_jaxpr(jax.value_and_grad(loss))(scalar, positions))
    dense_ir = str(jax.make_jaxpr(loss)(dense, positions))
    assert "triangular_solve" in dense_ir
    assert "triangular_solve" not in scalar_ir
    assert "[5,5]" not in scalar_ir  # No matrix-valued intermediates or gradients.


@pytest.mark.parametrize("mode", ["scale", "fixed"])
@pytest.mark.parametrize("patience", [None, 3])
@pytest.mark.parametrize("steps", [0, 4])
@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_scalar_fits_preserve_validation_losses_and_keys(
    monkeypatch, mode, patience, steps, direction
):
    dense = parameters()
    draws = jax.random.normal(jax.random.key(122), (25, 5), jnp.float64) + 0.4
    validation = jax.random.normal(jax.random.key(123), (25, 5), jnp.float64)
    tuning = ProjectionTuning(shape_mode=mode)
    options = dict(
        num_steps=steps,
        batch_size=8,
        patience=patience,
        tuning=tuning,
        optimizer=OptimizerConfig(learning_rate=0.01),
    )
    key = jax.random.key(124)
    if direction == "forward":
        fitter = fit_forward_kl
        run = partial(
            fitter,
            draws,
            dense,
            key=key,
            validation_positions=validation if patience else None,
            **options,
        )
    else:
        fitter = fit_reverse_kl
        run = partial(
            fitter,
            key,
            lambda x: -jnp.sum(jnp.log1p(x**2)),
            dense,
            num_samples=25,
            **options,
        )
    fast = run()
    with monkeypatch.context() as patch:
        patch.setattr(preconditioning, "compact_isotropic", lambda _: None)
        reference = run()
    if direction == "reverse":
        field = "observer_latitude"
        np.testing.assert_array_equal(
            getattr(fast.parameters, field), getattr(dense, field)
        )
    assert fast.parameters.shape.shape == (5, 5)
    for a, b in zip(jax.tree.leaves(fast), jax.tree.leaves(reference), strict=True):
        if jax.dtypes.issubdtype(a.dtype, jax.dtypes.prng_key):
            np.testing.assert_array_equal(
                jax.random.key_data(a), jax.random.key_data(b)
            )
        else:
            np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-11)


def test_compaction_requires_exact_isotropy_and_keeps_dense_fallback():
    dense = parameters()
    assert compact_isotropic(dense).shape.shape == ()
    anisotropic = dense._replace(shape=dense.shape.at[1, 0].set(1e-15))
    assert compact_isotropic(anisotropic) is None
    assert (
        compact_isotropic(dense._replace(shape=dense.shape.at[1, 1].add(1e-12))) is None
    )
    assert compact_isotropic(dense._replace(shape=dense.shape * 0)) is None
    fitter = fit_forward_kl
    tuning = ProjectionTuning(shape_mode="scale")
    data = jnp.ones((4, 5))
    result = fitter(data, anisotropic, num_steps=1, tuning=tuning)
    ratio = result.parameters.shape[0, 0] / anisotropic.shape[0, 0]
    np.testing.assert_allclose(
        result.parameters.shape, ratio * anisotropic.shape, atol=1e-25
    )
    assert result.parameters.shape[1, 0] != 0


def test_scalar_sampling_and_calibration_match_dense(monkeypatch):
    config = experiment.Config(
        chains=2, num_steps=71, chunk_size=23, step_size_bisection_steps=6
    )
    projection = parameters()
    target = FernandezSteelSkewT(5, 3, 1.5)
    key = jax.random.key(125)
    args = (
        config,
        target,
        "scs_rwm",
        projection,
        key,
        target.sample(jax.random.key(126), config.chains),
        target.sample(jax.random.key(127), 33),
        np.array([1, 3, 10]),
    )
    with monkeypatch.context() as patch:
        patch.setattr(experiment, "compact_isotropic", lambda _: None)
        reference = experiment.run_method(*args)
    actual = experiment.run_method(*args)
    for chain, dense_chain in zip(actual, reference, strict=True):
        for name in chain:
            np.testing.assert_allclose(
                chain[name], dense_chain[name], rtol=1e-11, atol=1e-11
            )
