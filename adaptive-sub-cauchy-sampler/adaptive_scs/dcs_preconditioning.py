"""Offline DCS fitting using the same training/validation loop as SCS."""

import jax
import jax.numpy as jnp
import numpy as np

from adaptive_scs.dcs_kl import forward_kl_loss
from adaptive_scs.dcs_optimization import DCSOptimizer
from adaptive_scs.dcs_types import Parameters, validate_parameters
from adaptive_scs.optimization import OptimizerConfig
from adaptive_scs.preconditioning import (
    FitResult,
    _fit,
    _validate_patience,
)


def fit_forward_kl(
    positions: jax.Array,
    initial_parameters: Parameters,
    *,
    num_steps: int,
    batch_size: int | None = None,
    key: jax.Array | None = None,
    validation_positions: jax.Array | None = None,
    patience: int | None = None,
    optimizer: OptimizerConfig = OptimizerConfig(),
    progress_bar: bool = False,
) -> FitResult[Parameters]:
    """Fit all DCS parameters, including beta, to target draws of shape (n, d).

    No target density or its gradients are needed. Full-data updates are the
    default; mini-batches require a key and sample with replacement from this
    fixed pool. batch_size=n consumes no batch keys. For early stopping supply
    patience and independent validation_positions with any positive row count. Return
    the best validation iterate.
    See the SCS fit_forward_kl documentation for the shared loop semantics.
    """
    validate_parameters(initial_parameters, mobius_margin=optimizer.observer_margin)
    positions = jnp.asarray(positions)
    if (
        positions.ndim != 2
        or positions.shape[0] == 0
        or positions.shape[1] != initial_parameters.location.size
    ):
        raise ValueError("positions must have nonempty shape (n, d)")
    if positions.dtype != initial_parameters.location.dtype:
        raise TypeError("positions must have the parameter dtype")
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
        initial_parameters,
        num_steps=num_steps,
        tuning=None,
        optimizer=optimizer,
        progress_bar=progress_bar,
        description="DCS forward KL",
        batch_size=batch_size,
        key=key,
        validation_data=validation_positions,
        patience=patience,
        optimizer_type=DCSOptimizer,
    )
