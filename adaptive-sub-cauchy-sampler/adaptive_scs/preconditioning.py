"""Offline forward- and reverse-KL fits using one shared optimization loop."""

from dataclasses import replace
from functools import lru_cache
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from tqdm.auto import tqdm

from adaptive_scs._isotropic import ISOTROPIC_OPTIMIZERS
from adaptive_scs._loops import nonnegative_integer, run_scan
from adaptive_scs._shape import compact_isotropic, expand_isotropic_fit
from adaptive_scs.geometry import sample_uniform_cap
from adaptive_scs.kernel import LogDensity
from adaptive_scs.kl import forward_kl_loss, reverse_kl_loss
from adaptive_scs.optimization import (
    OptimizerConfig,
    OptimizerInfo,
    OptimizerState,
    ProjectionOptimizer,
)
from adaptive_scs.types import (
    ProjectionParameters,
    ProjectionTuning,
    validate_projection,
)


class FitResult[ParametersT](NamedTuple):
    """Losses include the initial value and every attempted update.

    Diagnostics have one entry per attempt, including rejections. With mini-
    batches, the initial loss uses a separate random batch; subsequent losses
    and diagnostics use each update's batch. Values across updates are noisy
    estimates, not evaluations on a common dataset. Each diagnostic's before
    and candidate losses use the SAME batch, including on rejection.

    ``key`` is a fresh continuation key after any reference or batch draws,
    unchanged if no draws were needed, or None for forward KL without a key.
    Losses omit target entropy or normalization constants as applicable.

    With early stopping, validation_losses contains full validation-set losses
    at the initial parameters and every attempt. parameters restores the lowest
    validation-loss iterate, indexed by best_step (zero means initialization),
    even when the budget is exhausted. num_steps counts actual attempts; stopped_early
    is true only if patience stopped the fit before the requested budget.
    Without early stopping, validation_losses and best_step are None.
    """

    parameters: ParametersT
    losses: jax.Array
    diagnostics: OptimizerInfo
    rejected_updates: jax.Array
    key: jax.Array | None
    validation_losses: jax.Array | None
    best_step: jax.Array | None
    stopped_early: jax.Array

    @property
    def num_steps(self) -> int:
        return self.diagnostics.applied.shape[0]

    @property
    def best_validation_loss(self) -> jax.Array | None:
        if self.validation_losses is None:
            return None
        return self.validation_losses[self.best_step]


class _ValidationState(NamedTuple):
    optimizer: OptimizerState
    key: jax.Array | None
    step: jax.Array
    stale_steps: jax.Array
    best_parameters: ProjectionParameters
    best_loss: jax.Array
    best_step: jax.Array
    losses: jax.Array
    validation_losses: jax.Array
    diagnostics: OptimizerInfo


def _validate_patience(patience):
    if patience is not None:
        patience = nonnegative_integer(patience, "patience")
        if patience == 0:
            raise ValueError("patience must be positive or None")
    return patience


def _reference_batch(key, data, batch_size):
    if batch_size is None:
        return key, data
    key, batch_key = jax.random.split(key)
    indices = jax.random.randint(batch_key, (batch_size,), 0, data.shape[0])
    return key, data[indices]


@lru_cache(maxsize=16)
def _fit_body(loss, tuning, config, batch_size, optimizer_type):
    updater = optimizer_type(loss, tuning=tuning, config=config)

    def body(carry, _):
        state, data, key = carry
        key, batch = _reference_batch(key, data, batch_size)
        state, info = updater.step(state, batch)
        return (state, data, key), info

    return body


@lru_cache(maxsize=16)
def _reverse_loss(log_density):
    def loss(parameters, data):
        return reverse_kl_loss(parameters, data, log_density)

    return loss


@lru_cache(maxsize=16)
def _validation_loop(loss, tuning, config, batch_size, patience, optimizer_type):
    updater = optimizer_type(loss, tuning=tuning, config=config)

    @jax.jit
    def advance(carry, data, validation_data, stop_at):
        def condition(carry):
            return (carry.step < stop_at) & (carry.stale_steps < patience)

        def body(carry):
            key, batch = _reference_batch(carry.key, data, batch_size)
            state, info = updater.step(carry.optimizer, batch)
            validation_loss = loss(state.parameters, validation_data)
            improved = jnp.isfinite(validation_loss) & (
                validation_loss < carry.best_loss
            )
            step = carry.step + 1
            best_parameters = jax.tree.map(
                lambda new, best: jnp.where(improved, new, best),
                state.parameters,
                carry.best_parameters,
            )
            diagnostics = jax.tree.map(
                lambda values, value: values.at[carry.step].set(value),
                carry.diagnostics,
                info,
            )
            return _ValidationState(
                state,
                key,
                step,
                jnp.where(improved, 0, carry.stale_steps + 1),
                best_parameters,
                jnp.where(improved, validation_loss, carry.best_loss),
                jnp.where(improved, step, carry.best_step),
                carry.losses.at[step].set(
                    jnp.where(info.applied, info.candidate_loss, info.loss)
                ),
                carry.validation_losses.at[step].set(validation_loss),
                diagnostics,
            )

        return jax.lax.while_loop(condition, body, carry)

    return advance


def _fit_with_validation(
    loss,
    data,
    validation_data,
    initial,
    initial_loss,
    *,
    num_steps,
    patience,
    tuning,
    optimizer,
    progress_bar,
    description,
    batch_size,
    key,
    optimizer_type,
):
    validation_loss = jax.jit(loss)(initial.parameters, validation_data)
    if not bool(jnp.isfinite(validation_loss)):
        raise ValueError("initial validation loss must be finite")
    dtype = initial_loss.dtype
    zeros = jnp.zeros((num_steps,), dtype=dtype)
    flags = jnp.zeros((num_steps,), dtype=bool)
    carry = _ValidationState(
        initial,
        key,
        jnp.array(0, jnp.int32),
        jnp.array(0, jnp.int32),
        initial.parameters,
        validation_loss,
        jnp.array(0, jnp.int32),
        jnp.zeros((num_steps + 1,), dtype).at[0].set(initial_loss),
        jnp.zeros((num_steps + 1,), dtype).at[0].set(validation_loss),
        OptimizerInfo(zeros, zeros, zeros, flags, flags),
    )
    advance = _validation_loop(
        loss, tuning, optimizer, batch_size, patience, optimizer_type
    )
    chunk = max(1, min(256, (num_steps + 99) // 100)) if progress_bar else num_steps
    completed = 0
    with tqdm(total=num_steps, desc=description, disable=not progress_bar) as bar:
        while completed < num_steps:
            stop_at = min(num_steps, completed + chunk)
            carry = advance(carry, data, validation_data, jnp.array(stop_at, jnp.int32))
            updated = int(carry.step)
            bar.update(updated - completed)
            completed = updated
            if int(carry.stale_steps) >= patience:
                break
    diagnostics = jax.tree.map(lambda x: x[:completed], carry.diagnostics)
    return FitResult(
        carry.best_parameters,
        carry.losses[: completed + 1],
        diagnostics,
        carry.optimizer.rejected_updates,
        carry.key,
        carry.validation_losses[: completed + 1],
        carry.best_step,
        jnp.array(completed < num_steps),
    )


def _fit(
    loss,
    data,
    initial_projection,
    *,
    num_steps,
    tuning,
    optimizer,
    progress_bar,
    description,
    batch_size=None,
    key=None,
    validation_data=None,
    patience=None,
    optimizer_type=ProjectionOptimizer,
    compact_isotropic_shape=False,
):
    num_steps = nonnegative_integer(num_steps, "num_steps")
    if batch_size is not None:
        batch_size = nonnegative_integer(batch_size, "batch_size")
        if not 1 <= batch_size <= data.shape[0]:
            raise ValueError(
                "batch_size must be between 1 and the reference sample count"
            )
        # A complete batch is exactly the deterministic full-data fit, not a
        # resampled dataset with duplicates and omitted observations.
        if batch_size == data.shape[0]:
            batch_size = None
    if batch_size is not None and key is None:
        raise ValueError("key is required for mini-batch fitting")

    compact = (
        compact_isotropic(initial_projection)
        if compact_isotropic_shape
        and tuning.shape_mode in ("scale", "fixed")
        and optimizer_type in ISOTROPIC_OPTIMIZERS
        else None
    )
    if compact is not None:
        initial_projection = compact
        optimizer_type = ISOTROPIC_OPTIMIZERS[optimizer_type]
    updater = optimizer_type(loss, tuning=tuning, config=optimizer)
    initial = updater.init(initial_projection)
    key, initial_batch = _reference_batch(key, data, batch_size)
    initial_loss = jax.jit(loss)(initial_projection, initial_batch)
    if not bool(jnp.isfinite(initial_loss)):
        raise ValueError("initial fitting loss must be finite")

    if patience is not None:
        result = _fit_with_validation(
            loss,
            data,
            validation_data,
            initial,
            initial_loss,
            num_steps=num_steps,
            patience=patience,
            tuning=tuning,
            optimizer=optimizer,
            progress_bar=progress_bar,
            description=description,
            batch_size=batch_size,
            key=key,
            optimizer_type=optimizer_type,
        )
        return expand_isotropic_fit(result) if compact is not None else result

    # Data are loop-invariant array operands, not constants embedded in the
    # executable. Repeated fits can reuse compilation with a new dataset.
    body = _fit_body(loss, tuning, optimizer, batch_size, optimizer_type)
    (final, _, key), info = run_scan(
        body,
        (initial, data, key),
        num_steps,
        progress_bar=progress_bar,
        description=description,
    )
    losses = jnp.concatenate(
        (initial_loss[None], jnp.where(info.applied, info.candidate_loss, info.loss))
    )
    result = FitResult(
        final.parameters,
        losses,
        info,
        final.rejected_updates,
        key,
        None,
        None,
        jnp.array(False),
    )
    return expand_isotropic_fit(result) if compact is not None else result


def fit_forward_kl(
    positions: jax.Array,
    initial_projection: ProjectionParameters,
    *,
    num_steps: int,
    batch_size: int | None = None,
    key: jax.Array | None = None,
    validation_positions: jax.Array | None = None,
    patience: int | None = None,
    tuning: ProjectionTuning = ProjectionTuning(),
    optimizer: OptimizerConfig = OptimizerConfig(),
    progress_bar: bool = False,
) -> FitResult:
    """Fit supplied target draws (n, d), retaining repeated observations.

    The default batch_size=None uses all rows at every update and needs no key.
    For 1 <= batch_size < n, supply a key: the initial loss and each update use
    independently sampled uniform batches WITH replacement. The result returns
    a continuation key, including after the initial batch if num_steps=0.
    Setting batch_size=n uses the full data without consuming a key.

    No target log density is needed. Input precision must match the initial
    projection. Latitude is trainable unless excluded by tuning. Optimizer
    state persists across batches; num_steps is the maximum attempted updates.
    Scale/fixed tuning with an exactly isotropic initial matrix uses scalar
    shape operations internally; returned parameters retain matrices.

    For early stopping, set patience to a positive number of consecutive
    non-improving updates and supply independent validation_positions with any
    positive number of rows, the same dimension and dtype as positions.
    Evaluate this full, fixed validation set after each attempt, including
    mini-batch updates. A strictly lower finite loss resets patience. Return the
    best validation parameters, including initialization, whether patience or
    the budget ends the fit. The default
    patience=None preserves fixed-budget fitting and needs no validation set.
    """
    validate_projection(initial_projection, observer_margin=optimizer.observer_margin)
    positions = jnp.asarray(positions)
    if (
        positions.ndim != 2
        or positions.shape[0] == 0
        or positions.shape[1] != initial_projection.location.size
    ):
        raise ValueError("positions must have nonempty shape (n, d)")
    if positions.dtype != initial_projection.location.dtype:
        raise TypeError("positions must have the projection dtype")
    if not np.isfinite(np.asarray(positions)).all():
        raise ValueError("positions must be finite")
    patience = _validate_patience(patience)
    if patience is not None:
        if validation_positions is None:
            raise ValueError("validation_positions is required when patience is set")
        validation_positions = jnp.asarray(validation_positions)
        if (
            validation_positions.ndim != 2
            or validation_positions.shape[0] == 0
            or validation_positions.shape[1] != positions.shape[1]
        ):
            raise ValueError(
                "validation_positions must have nonempty shape (n, d), matching positions dimension"
            )
        if validation_positions.dtype != positions.dtype:
            raise TypeError("validation_positions must have the positions dtype")
        if not np.isfinite(np.asarray(validation_positions)).all():
            raise ValueError("validation_positions must be finite")
    elif validation_positions is not None:
        raise ValueError("validation_positions requires patience")
    return _fit(
        forward_kl_loss,
        positions,
        initial_projection,
        num_steps=num_steps,
        tuning=tuning,
        optimizer=optimizer,
        progress_bar=progress_bar,
        description="Forward KL",
        batch_size=batch_size,
        key=key,
        validation_data=validation_positions,
        patience=patience,
        compact_isotropic_shape=True,
    )


def fit_reverse_kl(
    key: jax.Array,
    log_density: LogDensity,
    initial_projection: ProjectionParameters,
    *,
    num_steps: int,
    num_samples: int = 2000,
    batch_size: int | None = None,
    patience: int | None = None,
    tuning: ProjectionTuning = ProjectionTuning(),
    optimizer: OptimizerConfig = OptimizerConfig(),
    progress_bar: bool = False,
) -> FitResult:
    """Fit the Grazzi reverse-KL objective on one fixed uniform-cap dataset.

    Generate num_samples reference points once. The default batch_size=None
    uses all of them at every update. For 1 <= batch_size < num_samples, draw
    uniform batches WITH replacement from this fixed pool for the initial
    loss and each update. The returned key accounts for all draws, even with
    num_steps=0. Setting batch_size=num_samples is the full-data path.

    Latitude is always frozen, even if present in tuning.trainable. The target
    must be differentiable at projected points. Scale mode preserves the relative shape.
    An exactly isotropic initial matrix with scale/fixed tuning uses scalar
    shape operations internally, as in forward-KL fitting.

    Set patience to a positive number of consecutive non-improving updates for
    early stopping. Independently draw a second fixed set with 20% as many
    cap points (rounded up) and evaluate its full
    reverse-KL loss after every attempt.
    Latitude stays frozen, so both reference sets retain the correct cap law.
    Return the best validation parameters, possibly the initialization, even if
    the budget is exhausted. The continuation key accounts for both sets and actual batch
    draws. With patience=None all updates run.
    """
    validate_projection(initial_projection, observer_margin=optimizer.observer_margin)
    nonnegative_integer(num_steps, "num_steps")
    patience = _validate_patience(patience)
    tuning = replace(
        tuning, trainable=tuple(n for n in tuning.trainable if n != "observer_latitude")
    )
    draws, key = jax.jit(
        sample_uniform_cap, static_argnames=("num_samples", "dimension")
    )(
        key,
        initial_projection.observer_latitude,
        num_samples=num_samples,
        dimension=initial_projection.location.size,
    )
    validation_draws = None
    if patience is not None:
        validation_draws, key = jax.jit(
            sample_uniform_cap, static_argnames=("num_samples", "dimension")
        )(
            key,
            initial_projection.observer_latitude,
            num_samples=(num_samples + 4) // 5,
            dimension=initial_projection.location.size,
        )

    return _fit(
        _reverse_loss(log_density),
        draws,
        initial_projection,
        num_steps=num_steps,
        tuning=tuning,
        optimizer=optimizer,
        progress_bar=progress_bar,
        description="Reverse KL",
        batch_size=batch_size,
        key=key,
        validation_data=validation_draws,
        patience=patience,
        compact_isotropic_shape=True,
    )
