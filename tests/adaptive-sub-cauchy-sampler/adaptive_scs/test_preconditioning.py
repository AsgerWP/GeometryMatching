"""Fitting loops, fixed references, histories and optional host reporting."""

import importlib

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from adaptive_scs import (
    OptimizerConfig,
    ProjectionParameters,
    ProjectionTuning,
    fit_forward_kl,
    fit_reverse_kl,
)
from adaptive_scs.geometry import sample_uniform_cap
from adaptive_scs.kl import forward_kl_loss, reverse_kl_loss
from adaptive_scs.optimization import ProjectionOptimizer


def projection(dtype=jnp.float64):
    return ProjectionParameters(
        jnp.array([1.0, -1.0], dtype),
        jnp.eye(2, dtype=dtype),
        jnp.zeros(2, dtype),
        jnp.array(1.2, dtype),
    )


def cauchy(x):
    return -1.5 * jnp.log1p(jnp.dot(x, x))


def assert_tree_close(a, b):
    assert jax.tree.structure(a) == jax.tree.structure(b)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        if jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key):
            x, y = jax.random.key_data(x), jax.random.key_data(y)
        np.testing.assert_allclose(x, y, rtol=2e-6, atol=1e-7, equal_nan=True)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("mode", ["full", "scale", "fixed"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_fits_agree_with_shared_updates_and_report_every_attempt(reverse, mode, dtype):
    p = projection(dtype)
    tuning = ProjectionTuning(trainable=("location",), shape_mode=mode)
    if reverse:
        key = jax.random.key(12)
        data, next_key = sample_uniform_cap(
            key, p.observer_latitude, num_samples=16, dimension=2
        )

        def loss(p, data):
            return reverse_kl_loss(p, data, cauchy)

        result = fit_reverse_kl(
            key,
            cauchy,
            p,
            num_steps=3,
            num_samples=16,
            tuning=tuning,
        )
        np.testing.assert_array_equal(
            jax.random.key_data(result.key), jax.random.key_data(next_key)
        )
    else:
        data = jnp.array([[0.0, 0.0], [1.0, 2.0], [1.0, 2.0]], dtype)
        loss = forward_kl_loss
        result = fit_forward_kl(
            data,
            p,
            num_steps=3,
            tuning=tuning,
        )
        assert result.key is None
    updater = ProjectionOptimizer(loss, tuning=tuning)
    state = updater.init(p)
    step = jax.jit(updater.step)
    for i in range(3):
        state, info = step(state, data)
        assert_tree_close(jax.tree.map(lambda x: x[i], result.diagnostics), info)
    assert_tree_close(result.parameters, state.parameters)
    assert result.losses.shape == (4,)
    assert result.losses[-1] < result.losses[0]


def test_reverse_always_freezes_latitude_even_with_default_tuning():
    p = projection()
    fit = fit_reverse_kl(
        jax.random.key(2),
        cauchy,
        p,
        num_steps=8,
        num_samples=16,
    )
    np.testing.assert_array_equal(fit.parameters.observer_latitude, p.observer_latitude)


def test_rejected_updates_remain_in_diagnostics():
    p = projection()
    # Large steps can overflow the shape. All attempts must remain visible.
    fit = fit_forward_kl(
        jnp.zeros((3, 2)),
        p,
        num_steps=3,
        optimizer=OptimizerConfig(learning_rate=1e4),
    )
    assert fit.rejected_updates == 3
    np.testing.assert_array_equal(fit.diagnostics.rejected, [True] * 3)
    assert_tree_close(fit.parameters, p)


@pytest.mark.parametrize(
    "data", [jnp.zeros((0, 2)), jnp.zeros((3, 1)), jnp.full((2, 2), jnp.nan)]
)
def test_bad_reference_data_rejected(data):
    with pytest.raises(ValueError, match="positions"):
        fit_forward_kl(data, projection(), num_steps=1)


def test_nonfinite_initial_loss_and_invalid_budget_rejected():
    with pytest.raises(ValueError, match="initial fitting loss"):
        fit_reverse_kl(
            jax.random.key(1),
            lambda x: jnp.array(-jnp.inf),
            projection(),
            num_steps=1,
            num_samples=8,
        )
    with pytest.raises(ValueError, match="num_steps"):
        fit_forward_kl(jnp.zeros((2, 2)), projection(), num_steps=-1)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_mini_batches_match_manual_updates_and_advance_key(reverse, dtype):
    p = projection(dtype)
    root_key = jax.random.key(43)
    key = root_key
    tuning = ProjectionTuning(trainable=("location",), shape_mode="scale")
    config = OptimizerConfig()
    if reverse:
        data, key = sample_uniform_cap(
            key, p.observer_latitude, num_samples=7, dimension=2
        )

        def loss(p, data):
            return reverse_kl_loss(p, data, cauchy)

        result = fit_reverse_kl(
            root_key,
            cauchy,
            p,
            num_steps=3,
            num_samples=7,
            batch_size=3,
            tuning=tuning,
            optimizer=config,
        )
    else:
        data = jnp.array(
            [[-4, 1], [0, 0], [1, 2], [1, 2], [2, -1], [3, 4], [-2, -3]], dtype
        )
        loss = forward_kl_loss
        result = fit_forward_kl(
            data,
            p,
            num_steps=3,
            batch_size=3,
            key=root_key,
            tuning=tuning,
            optimizer=config,
        )

    def next_batch(key):
        key, batch_key = jax.random.split(key)
        indices = jax.random.randint(batch_key, (3,), 0, len(data))
        return key, data[indices]

    key, initial_batch = next_batch(key)
    np.testing.assert_allclose(
        result.losses[0], jax.jit(loss)(p, initial_batch), rtol=2e-6
    )
    updater = ProjectionOptimizer(loss, tuning=tuning, config=config)
    state = updater.init(p)
    step = jax.jit(updater.step)
    for i in range(3):
        key, batch = next_batch(key)
        state, info = step(state, batch)
        assert_tree_close(jax.tree.map(lambda x: x[i], result.diagnostics), info)
        expected_loss = jnp.where(info.applied, info.candidate_loss, info.loss)
        np.testing.assert_allclose(result.losses[i + 1], expected_loss, rtol=2e-6)
    assert_tree_close(result.parameters, state.parameters)
    np.testing.assert_array_equal(
        jax.random.key_data(result.key), jax.random.key_data(key)
    )
    assert result.losses.dtype == dtype
    assert result.rejected_updates == state.rejected_updates


@pytest.mark.parametrize("reverse", [False, True])
def test_complete_batch_preserves_full_data_results_and_keys(reverse):
    p = projection()
    if reverse:

        def fit(**kwargs):
            return fit_reverse_kl(
                jax.random.key(9), cauchy, p, num_steps=3, num_samples=7, **kwargs
            )
    else:

        def fit(**kwargs):
            return fit_forward_kl(
                jnp.arange(14.0).reshape(7, 2), p, num_steps=3, **kwargs
            )

    assert_tree_close(fit(), fit(batch_size=7))
    if not reverse:
        key = jax.random.key(10)
        keyed = fit(batch_size=7, key=key)
        assert_tree_close(fit(), keyed._replace(key=None))
        np.testing.assert_array_equal(
            jax.random.key_data(keyed.key), jax.random.key_data(key)
        )


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("batch_size", [0, -1, 8, 1.5, True])
def test_invalid_batch_size_rejected(reverse, batch_size):
    with pytest.raises((ValueError, TypeError)):
        if reverse:
            fit_reverse_kl(
                jax.random.key(0),
                cauchy,
                projection(),
                num_steps=1,
                num_samples=7,
                batch_size=batch_size,
            )
        else:
            fit_forward_kl(
                jnp.zeros((7, 2)),
                projection(),
                num_steps=1,
                batch_size=batch_size,
                key=jax.random.key(0),
            )


def test_forward_mini_batches_require_an_explicit_key():
    with pytest.raises(ValueError, match="key is required"):
        fit_forward_kl(jnp.zeros((7, 2)), projection(), num_steps=1, batch_size=3)


@pytest.mark.parametrize("reverse", [False, True])
def test_loss_evaluations_only_receive_mini_batches(reverse, monkeypatch):
    module = importlib.import_module("adaptive_scs.preconditioning")
    original = module.reverse_kl_loss if reverse else module.forward_kl_loss
    widths = []

    def checked_loss(p, batch, *args):
        widths.append(batch.shape[0])
        assert batch.shape[0] == 3
        return original(p, batch, *args)

    if reverse:
        monkeypatch.setattr(module, "reverse_kl_loss", checked_loss)
        # A fresh callable avoids reusing a cached wrapper around the old loss.
        fit = fit_reverse_kl(
            jax.random.key(5),
            lambda x: cauchy(x),
            projection(),
            num_steps=2,
            num_samples=7,
            batch_size=3,
        )
    else:
        monkeypatch.setattr(module, "forward_kl_loss", checked_loss)
        fit = fit_forward_kl(
            jnp.zeros((7, 2)),
            projection(),
            num_steps=2,
            batch_size=3,
            key=jax.random.key(5),
        )
    assert widths
    assert np.isfinite(fit.losses).all()


def test_mini_batch_rejections_keep_parameters_and_advance_keys():
    key = jax.random.key(17)
    p = projection()
    fit = fit_forward_kl(
        jnp.zeros((7, 2)),
        p,
        num_steps=3,
        batch_size=3,
        key=key,
        optimizer=OptimizerConfig(learning_rate=1e4),
    )
    assert fit.rejected_updates == 3
    np.testing.assert_array_equal(fit.diagnostics.rejected, [True] * 3)
    np.testing.assert_allclose(fit.losses[1:], fit.diagnostics.loss)
    assert_tree_close(fit.parameters, p)
    for _ in range(4):
        key, _ = jax.random.split(key)
    np.testing.assert_array_equal(
        jax.random.key_data(fit.key), jax.random.key_data(key)
    )


def controlled_validation_fit(
    monkeypatch,
    reverse,
    *,
    validation_goal=0.0,
    num_steps=20,
    patience=2,
    batch_size=None,
    learning_rate=0.25,
    tuning=None,
    progress_bar=False,
    validation_function=None,
):
    """Isolate stopping logic with a known trajectory and separate validation loss."""
    monkeypatch.setattr(ProjectionOptimizer, "_optimizer", staticmethod(optax.sgd))
    module = importlib.import_module("adaptive_scs.preconditioning")
    p = projection()
    key = jax.random.key(61)
    if reverse:
        _, validation_key = sample_uniform_cap(
            key, p.observer_latitude, num_samples=7, dimension=2
        )
        validation, _ = sample_uniform_cap(
            validation_key, p.observer_latitude, num_samples=2, dimension=2
        )
    else:
        validation = jnp.ones((2, 2))

    def loss(p, data):
        is_validation = jnp.all(data[0] == validation[0])
        val = (p.location[0] - validation_goal) ** 2
        if validation_function is not None:
            val = validation_function(p.location[0])
        return jnp.where(is_validation, val, p.location[0] ** 2)

    kwargs = dict(
        num_steps=num_steps,
        patience=patience,
        batch_size=batch_size,
        tuning=tuning or ProjectionTuning(trainable=("location",), shape_mode="fixed"),
        optimizer=OptimizerConfig(learning_rate=learning_rate),
        progress_bar=progress_bar,
    )
    if reverse:
        monkeypatch.setattr(module, "_reverse_loss", lambda _: loss)
        return fit_reverse_kl(key, cauchy, p, num_samples=7, **kwargs)
    monkeypatch.setattr(module, "forward_kl_loss", loss)
    return fit_forward_kl(
        jnp.zeros((7, 2)), p, key=key, validation_positions=validation, **kwargs
    )


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("batch_size", [None, 3])
def test_validation_stops_and_restores_best_intermediate_parameters(
    monkeypatch, reverse, batch_size
):
    # Training halves x: 1 -> .5 -> .25 -> .125. Validation is best at .5.
    fit = controlled_validation_fit(
        monkeypatch, reverse, validation_goal=0.5, batch_size=batch_size
    )
    assert fit.stopped_early
    assert fit.num_steps == 3
    assert fit.best_step == 1
    assert fit.best_validation_loss == 0
    np.testing.assert_allclose(fit.validation_losses, [0.25, 0, 0.0625, 0.140625])
    np.testing.assert_allclose(fit.parameters.location, [0.5, -1])
    assert fit.losses[-1] < fit.losses[1]  # Improving training cannot reset patience.

    key = jax.random.key(61)
    if reverse:
        for num_samples in (7, 2):
            _, key = sample_uniform_cap(
                key,
                projection().observer_latitude,
                num_samples=num_samples,
                dimension=2,
            )
    if batch_size is not None:
        for _ in range(fit.num_steps + 1):
            key, _ = jax.random.split(key)
    np.testing.assert_array_equal(
        jax.random.key_data(fit.key), jax.random.key_data(key)
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_validation_can_restore_initial_parameters_and_ties_exhaust_patience(
    monkeypatch, reverse
):
    fit = controlled_validation_fit(monkeypatch, reverse, validation_goal=2)
    assert fit.num_steps == 2
    assert fit.best_step == 0
    assert fit.stopped_early
    assert_tree_close(fit.parameters, projection())

    frozen = controlled_validation_fit(
        monkeypatch,
        reverse,
        patience=3,
        tuning=ProjectionTuning(trainable=(), shape_mode="fixed"),
    )
    assert frozen.num_steps == 3
    assert frozen.best_step == 0
    np.testing.assert_array_equal(frozen.validation_losses, np.ones(4))


@pytest.mark.parametrize("reverse", [False, True])
def test_validation_improvement_resets_patience(monkeypatch, reverse):
    # x_t=(-.6)^t; a non-improvement at t=4 is followed by a new best at t=5.
    fit = controlled_validation_fit(
        monkeypatch, reverse, learning_rate=0.8, validation_goal=-0.1
    )
    assert fit.stopped_early
    assert fit.num_steps == 7
    assert fit.best_step == 5
    np.testing.assert_allclose(fit.parameters.location[0], (-0.6) ** 5)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("budget", [0, 2])
def test_validation_restores_best_even_when_budget_expires(
    monkeypatch, reverse, budget
):
    fit = controlled_validation_fit(
        monkeypatch, reverse, num_steps=budget, patience=10, validation_goal=0.5
    )
    assert not fit.stopped_early
    assert fit.num_steps == budget
    assert fit.best_step == min(budget, 1)
    assert fit.validation_losses.shape == (budget + 1,)
    np.testing.assert_allclose(fit.parameters.location, [1 if budget == 0 else 0.5, -1])


@pytest.mark.parametrize("reverse", [False, True])
def test_nonfinite_validation_counts_as_no_improvement(monkeypatch, reverse):
    fit = controlled_validation_fit(
        monkeypatch,
        reverse,
        validation_function=lambda x: jnp.where(x <= 0.25, jnp.nan, x**2),
    )
    assert fit.num_steps == 3
    assert fit.best_step == 1
    assert np.isnan(fit.validation_losses[-2:]).all()
    assert np.isfinite(fit.best_validation_loss)
    assert np.isfinite(fit.parameters.location).all()


@pytest.mark.parametrize("reverse", [False, True])
def test_rejected_updates_exhaust_validation_patience(monkeypatch, reverse):
    fit = controlled_validation_fit(
        monkeypatch, reverse, learning_rate=1e308, batch_size=3
    )
    assert fit.num_steps == 2
    assert fit.stopped_early
    assert fit.best_step == 0
    assert fit.rejected_updates == 2
    np.testing.assert_array_equal(fit.diagnostics.rejected, [True, True])
    np.testing.assert_array_equal(fit.validation_losses, [1, 1, 1])
    assert_tree_close(fit.parameters, projection())


@pytest.mark.parametrize("reverse", [False, True])
def test_nonfinite_initial_validation_loss_rejected(monkeypatch, reverse):
    with pytest.raises(ValueError, match="initial validation loss"):
        controlled_validation_fit(
            monkeypatch, reverse, validation_function=lambda x: jnp.array(jnp.inf)
        )


@pytest.mark.parametrize("reverse", [False, True])
def test_validation_progress_preserves_early_stop_and_random_stream(
    monkeypatch, reverse, capsys
):
    plain = controlled_validation_fit(
        monkeypatch, reverse, validation_goal=0.5, batch_size=3
    )
    progress = controlled_validation_fit(
        monkeypatch, reverse, validation_goal=0.5, batch_size=3, progress_bar=True
    )
    assert_tree_close(plain, progress)
    assert "KL" in capsys.readouterr().err


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_validation_matches_manual_full_set_evaluations_and_independent_keys(
    reverse, dtype
):
    p = projection(dtype)
    root = jax.random.key(72)
    key = root
    if reverse:
        train, key = sample_uniform_cap(
            key, p.observer_latitude, num_samples=7, dimension=2
        )
        validation, key = sample_uniform_cap(
            key, p.observer_latitude, num_samples=2, dimension=2
        )

        def loss(p, data):
            return reverse_kl_loss(p, data, cauchy)
    else:
        train = jnp.arange(14, dtype=dtype).reshape(7, 2) / 5
        validation = -train[:2] - 1
        loss = forward_kl_loss
    assert not np.array_equal(train[:2], validation)
    tuning = ProjectionTuning(trainable=("location",), shape_mode="scale")
    config = OptimizerConfig()
    kwargs = dict(
        num_steps=4,
        patience=10,
        batch_size=3,
        tuning=tuning,
        optimizer=config,
    )
    if reverse:
        fit = fit_reverse_kl(root, cauchy, p, num_samples=7, **kwargs)
    else:
        fit = fit_forward_kl(
            train, p, key=root, validation_positions=validation, **kwargs
        )

    # The initial training estimate consumes its own batch key.
    key, _ = jax.random.split(key)
    updater = ProjectionOptimizer(loss, tuning=tuning, config=config)
    state = updater.init(p)
    step = jax.jit(updater.step)
    evaluate = jax.jit(loss)
    validations = [evaluate(p, validation)]
    parameters = [p]
    for i in range(4):
        key, batch_key = jax.random.split(key)
        indices = jax.random.randint(batch_key, (3,), 0, 7)
        state, info = step(state, train[indices])
        assert_tree_close(jax.tree.map(lambda x: x[i], fit.diagnostics), info)
        parameters.append(state.parameters)
        validations.append(evaluate(state.parameters, validation))
    np.testing.assert_allclose(fit.validation_losses, validations, rtol=2e-6, atol=1e-6)
    best = int(np.argmin(validations))
    assert int(fit.best_step) == best
    assert_tree_close(fit.parameters, parameters[best])
    np.testing.assert_array_equal(
        jax.random.key_data(fit.key), jax.random.key_data(key)
    )
    assert fit.num_steps == 4
    assert not fit.stopped_early


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("patience", [0, -1, 1.5, True])
def test_invalid_patience_rejected(reverse, patience):
    with pytest.raises((TypeError, ValueError), match="patience|integer"):
        if reverse:
            fit_reverse_kl(
                jax.random.key(0), cauchy, projection(), num_steps=1, patience=patience
            )
        else:
            fit_forward_kl(
                jnp.zeros((7, 2)), projection(), num_steps=1, patience=patience
            )


@pytest.mark.parametrize(
    "validation,error",
    [
        (None, ValueError),
        (jnp.zeros((0, 2)), ValueError),
        (jnp.zeros((2,)), ValueError),
        (jnp.zeros((2, 2, 1)), ValueError),
        (jnp.zeros((2, 3)), ValueError),
        (jnp.zeros((2, 2), jnp.float32), TypeError),
        (jnp.full((2, 2), jnp.nan), ValueError),
    ],
)
def test_forward_requires_matching_finite_validation_set(validation, error):
    with pytest.raises(error, match="validation_positions"):
        fit_forward_kl(
            jnp.zeros((7, 2)),
            projection(),
            num_steps=1,
            patience=2,
            validation_positions=validation,
        )


def test_validation_set_requires_explicit_patience():
    with pytest.raises(ValueError, match="requires patience"):
        fit_forward_kl(
            jnp.zeros((7, 2)),
            projection(),
            num_steps=1,
            validation_positions=jnp.ones((2, 2)),
        )
