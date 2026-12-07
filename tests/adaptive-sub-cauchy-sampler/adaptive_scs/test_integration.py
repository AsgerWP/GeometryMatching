"""Stationarity and adaptation checks for the sub-Cauchy sampler."""

import importlib

import jax
import jax.numpy as jnp
import numpy as np

from adaptive_scs import (
    AdaptationConfig,
    ProjectionParameters,
    ProjectionTuning,
    fit_forward_kl,
    sample,
)
from adaptive_scs.kl import forward_kl_loss


def projection(dtype=jnp.float64, latitude=1.1):
    return ProjectionParameters(
        jnp.zeros(2, dtype),
        jnp.eye(2, dtype=dtype),
        jnp.zeros(2, dtype),
        jnp.array(latitude, dtype),
    )


def normal(x):
    return -0.5 * jnp.dot(x, x)


def cauchy(x):
    return -1.5 * jnp.log1p(jnp.dot(x, x))


def test_adaptive_gaussian_matches_mean_and_covariance():
    result = sample(
        jax.random.key(100),
        normal,
        jnp.zeros((4, 2)),
        projection(),
        0.6,
        num_steps=8000,
        adaptation=AdaptationConfig(
            initial_block_length=100, block_growth=1.5, adaptation_stop=1000
        ),
    )
    draws = np.asarray(result.positions[:, 1000:]).reshape(-1, 2)
    np.testing.assert_allclose(draws.mean(axis=0), [0.0, 0.0], atol=0.1)
    np.testing.assert_allclose(np.cov(draws.T), np.eye(2), atol=0.1)
    assert not np.any(result.diagnostics.numerical_failure)


def test_matched_cauchy_matches_quantiles_and_accepts_every_step():
    result = sample(
        jax.random.key(101),
        cauchy,
        jnp.zeros((4, 2)),
        projection(latitude=1.0),
        0.8,
        num_steps=8000,
        adaptation=None,
    )
    draws = np.asarray(result.positions[:, 1000:]).reshape(-1, 2)
    np.testing.assert_allclose(
        np.quantile(draws, [0.25, 0.5, 0.75], axis=0),
        [[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]],
        atol=0.12,
    )
    np.testing.assert_allclose(
        result.diagnostics.acceptance_probability, 1.0, atol=1e-12
    )
    assert np.all(result.diagnostics.accepted)


def test_float32_adaptation_preserves_precision():
    result = sample(
        jax.random.key(20),
        normal,
        jnp.zeros((2, 2), jnp.float32),
        projection(jnp.float32),
        0.5,
        num_steps=25,
        adaptation=AdaptationConfig(initial_block_length=3),
    )
    assert result.positions.dtype == jnp.float32
    assert all(x.dtype == jnp.float32 for x in result.parameters)
    assert np.isfinite(np.asarray(result.positions)).all()
    assert not np.any(result.adaptation.optimizer.rejected)


def test_loss_runs_only_at_block_boundaries(monkeypatch):
    module = importlib.import_module("adaptive_scs.sampler")
    calls = []

    def counted_loss(p, data, *, count=None):
        jax.debug.callback(lambda _: calls.append(1), p.observer_latitude)
        return forward_kl_loss(p, data, count=count)

    monkeypatch.setattr(module, "forward_kl_loss", counted_loss)
    result = sample(
        jax.random.key(2),
        normal,
        jnp.zeros((2, 2)),
        projection(),
        0.5,
        num_steps=9,
        adaptation=AdaptationConfig(
            initial_block_length=2, block_growth=2, gradient_steps=2
        ),
    )
    jax.block_until_ready(result)
    jax.effects_barrier()
    # Current + candidate loss, two chains, two completed blocks, two updates.
    assert len(calls) == 2 * 2 * 2 * 2


def test_fixed_and_step_size_only_sampling_never_construct_optimizer(monkeypatch):
    module = importlib.import_module("adaptive_scs.sampler")

    def unexpected(*args, **kwargs):
        raise AssertionError("projection optimizer must not be constructed")

    monkeypatch.setattr(module, "AdaptiveProjectionOptimizer", unexpected)
    for config in (
        None,
        AdaptationConfig(
            initial_block_length=2,
            tuning=ProjectionTuning(trainable=(), shape_mode="fixed"),
        ),
    ):
        result = sample(
            jax.random.key(22),
            normal,
            jnp.zeros((1, 2)),
            projection(),
            0.5,
            num_steps=5,
            adaptation=config,
        )
        assert result.adaptation.optimizer.applied.size == 0


def test_repeated_fit_uses_new_reference_data_with_reused_compilation():
    p = projection()
    tuning = ProjectionTuning(trainable=("location",), shape_mode="fixed")
    left = fit_forward_kl(-jnp.ones((5, 2)), p, num_steps=3, tuning=tuning)
    right = fit_forward_kl(jnp.ones((5, 2)), p, num_steps=3, tuning=tuning)
    np.testing.assert_allclose(left.parameters.location, -right.parameters.location)
    assert np.all(left.parameters.location < 0)
