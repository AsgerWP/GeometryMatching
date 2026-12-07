"""Sampling and rolling diagnostics for the three adaptive SCS comparisons."""

import argparse
from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import EngFormatter, MaxNLocator

from adaptive_scs import (
    AdaptationConfig,
    OptimizerConfig,
    ProjectionParameters,
    ProjectionTuning,
    fit_forward_kl,
    fit_reverse_kl,
    sample,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
SEED = 23_10_2026


@dataclass(frozen=True)
class Method:
    rule: str
    label: str
    color: str | tuple
    stream: int
    latitude: float = 1.1


METHODS = (
    Method("forward_kl", "Forward-KL-initialized", "tab:blue", 0),
    Method("reverse_kl", "Reverse-KL-initialized (latitude 1.1)", "tab:orange", 1),
    Method(
        "reverse_kl", "Reverse-KL-initialized (latitude 1.7)", (0.68, 0.2, 0.8), 1, 1.7
    ),
    Method("adaptive", "Adaptive-forward-KL", "tab:green", 2),
    Method("adaptive_moments", "Adaptive-moment-matching", "tab:red", 3),
)
ERROR_PROBABILITIES = {
    "percentile_5": 0.05,
    "percentile_50": 0.5,
    "percentile_95": 0.95,
}


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def build_parser(description, directory, num_steps):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--num-steps", type=positive_int, default=num_steps)
    parser.add_argument("--chains", type=positive_int, default=10)
    parser.add_argument("--reference-samples", type=positive_int, default=50_000)
    parser.add_argument("--fit-steps", type=positive_int, default=10_000)
    parser.add_argument("--fit-batch-size", type=positive_int, default=1024)
    parser.add_argument("--esjd-window", type=positive_int, default=10_000)
    parser.add_argument("--error-window", type=positive_int, default=50_000)
    parser.add_argument("--no-progress", action="store_false", dest="progress")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / directory)
    return parser


def run_method(args, target, method, reference, high_latitude_rate):
    """Fit or adapt the projection, using independent streams for each method."""
    dimension = target.dimension
    latitude = method.latitude
    radius = sqrt(dimension) * (latitude - 1) / latitude
    zeros = jnp.zeros(dimension)
    parameters = ProjectionParameters(
        zeros, radius * jnp.eye(dimension), zeros, jnp.array(latitude)
    )
    reference_key, fit_key, _, sample_key = jax.random.split(jax.random.key(SEED), 4)
    if method.stream:
        fit_key = jax.random.fold_in(fit_key, method.stream)
        sample_key = jax.random.fold_in(sample_key, method.stream)
    if latitude == 1.7:
        for word in np.array([latitude], dtype="<f8").view("<u4"):
            fit_key = jax.random.fold_in(fit_key, int(word))
            sample_key = jax.random.fold_in(sample_key, int(word))

    initialized = method.rule in ("forward_kl", "reverse_kl")
    if initialized:
        fit_options = dict(
            num_steps=args.fit_steps,
            batch_size=args.fit_batch_size,
            patience=100,
            optimizer=OptimizerConfig(
                learning_rate=high_latitude_rate if latitude == 1.7 else 0.001
            ),
            progress_bar=args.progress,
        )
        if method.rule == "forward_kl":
            if reference is None:
                train = target.sample(reference_key, args.reference_samples)
                fit_key, validation_key = jax.random.split(fit_key)
                validation = target.sample(
                    validation_key, (args.reference_samples + 4) // 5
                )
            else:
                train, validation = reference
            fit = fit_forward_kl(
                train,
                parameters,
                key=fit_key,
                validation_positions=validation,
                **fit_options,
            )
        else:
            fit = fit_reverse_kl(
                fit_key,
                target.log_density,
                parameters,
                num_samples=args.reference_samples,
                **fit_options,
            )
        parameters = fit.parameters

    moments = method.rule == "adaptive_moments"
    adaptation = AdaptationConfig(
        adaptation_rule="moments" if moments else "forward-kl",
        initial_block_length=250 if moments else 100,
        block_growth=1.001,
        adaptation_delay=10_000,
        tuning=ProjectionTuning(trainable=(), shape_mode="fixed")
        if initialized
        else ProjectionTuning(),
        optimizer=OptimizerConfig(learning_rate=0.01),
    )
    initial = jnp.zeros((args.chains, dimension))
    result = sample(
        sample_key,
        target.log_density,
        initial,
        parameters,
        1 / dimension,
        num_steps=args.num_steps,
        adaptation=adaptation,
        progress_bar=args.progress,
    )
    print(
        f"Acceptance: {float(result.diagnostics.accepted.mean()):.3f}, "
        f"numerical failures: {int(result.diagnostics.numerical_failure.sum())}, "
        f"rejected online projection updates: {int(result.adaptation.rejected_updates.sum())}",
        flush=True,
    )
    return result.positions, initial


def _squared_jump_distances(positions, initial_positions, *, marginal_cdf=None):
    """Per-transition squared jumps, retaining rejections and the first jump."""
    positions = np.asarray(positions)
    initial_positions = np.asarray(initial_positions)
    if (
        positions.ndim != 3
        or min(positions.shape) == 0
        or initial_positions.shape != (positions.shape[0], positions.shape[2])
    ):
        raise ValueError(
            "positions must have shape (chains, steps, d) and initial_positions (chains, d)"
        )
    previous = initial_positions
    squared_jumps = np.empty(positions.shape[:2], dtype=np.float64)
    if marginal_cdf is not None:
        previous = marginal_cdf(previous)
        jumps = np.empty(positions.shape[1], dtype=np.float64)
        squared_jumps.fill(0)
        for chain, chain_positions in enumerate(positions):
            for coordinate in range(positions.shape[2]):
                probabilities = marginal_cdf(
                    chain_positions[:, coordinate], coordinate=coordinate
                )
                jumps[0] = probabilities[0] - previous[chain, coordinate]
                np.subtract(probabilities[1:], probabilities[:-1], out=jumps[1:])
                np.square(jumps, out=jumps)
                squared_jumps[chain] += jumps
        return squared_jumps
    # Reuse one chain's buffer; convert before subtraction/squaring for float32.
    jumps = np.empty(positions.shape[1:], dtype=np.float64)
    for chain, chain_positions in enumerate(positions):
        np.subtract(chain_positions[0], previous[chain], out=jumps[0], dtype=np.float64)
        np.subtract(
            chain_positions[1:], chain_positions[:-1], out=jumps[1:], dtype=np.float64
        )
        np.einsum("ij,ij->i", jumps, jumps, out=squared_jumps[chain])
    return squared_jumps


def rolling_esjd(positions, initial_positions, window, *, marginal_cdf=None):
    """Per-chain trailing-window ESJD, with one value per complete window.

    Include the first jump from the initial position. Rejected
    proposals contribute zero. Cap the window at the retained transition count
    so even a one-transition run has one value. Use float64 prefix sums for
    linear-time rolling averages without crossing chain boundaries.
    If marginal_cdf is supplied, measure squared Euclidean jumps after applying
    each coordinate's target marginal CDF, including the preceding state.
    """
    if not isinstance(window, (int, np.integer)) or window < 1:
        raise ValueError("window must be a positive integer")
    squared_jumps = _squared_jump_distances(
        positions, initial_positions, marginal_cdf=marginal_cdf
    )
    window = min(window, squared_jumps.shape[1])
    cumulative = np.empty((squared_jumps.shape[0], squared_jumps.shape[1] + 1))
    cumulative[:, 0] = 0
    np.cumsum(squared_jumps, axis=1, out=cumulative[:, 1:])
    return (cumulative[:, window:] - cumulative[:, :-window]) / window


def _window_ends(num_samples, num_checkpoints, window):
    """Evenly spaced endpoints of complete rolling windows."""
    if not isinstance(num_checkpoints, (int, np.integer)) or num_checkpoints < 1:
        raise ValueError("num_checkpoints must be a positive integer")
    if not isinstance(window, (int, np.integer)) or window < 1:
        raise ValueError("window must be a positive integer")
    num_checkpoints = min(num_checkpoints, max(0, num_samples - window + 1))
    if num_checkpoints == 0:
        counts = np.empty(0, dtype=np.int64)
    elif num_checkpoints == 1:
        counts = np.array([num_samples], dtype=np.int64)
    else:
        counts = window + (
            np.arange(num_checkpoints, dtype=np.int64) * (num_samples - window)
            + num_checkpoints
            - 2
        ) // (num_checkpoints - 1)
    return counts


def rolling_cdf_errors(positions, target, *, window, num_checkpoints=100):
    """Per-chain CDF RMSE at reference 5th, 50th and 95th marginal quantiles.

    Compare each coordinate's window fraction X_j <= q_j(p) with p, then take
    RMSE across coordinates. Repeated states and equality are included.
    Reference quantiles may be scalar or coordinate-specific.

    Integer prefix sums count each chronological window exactly. Reuse one
    coordinate's buffer to avoid a chains-by-draws-by-coordinates allocation.
    No additional sampling or target density evaluations are required.
    """
    positions = np.asarray(positions)
    if (
        positions.ndim != 3
        or min(positions.shape) == 0
        or positions.shape[2] != target.dimension
    ):
        raise ValueError(
            "positions must have nonempty shape (chains, steps, target.dimension)"
        )
    counts = _window_ends(positions.shape[1], num_checkpoints, window)
    errors = {
        name: np.zeros((positions.shape[0], counts.size))
        for name in ERROR_PROBABILITIES
    }
    if counts.size == 0:
        return counts, errors
    references = {
        name: np.broadcast_to(
            target.marginal_quantile(probability), (target.dimension,)
        )
        for name, probability in ERROR_PROBABILITIES.items()
    }
    cumulative = np.empty(positions.shape[1] + 1, dtype=np.int64)
    cumulative[0] = 0
    normalization = sqrt(target.dimension)
    for chain, chain_positions in enumerate(positions):
        for coordinate in range(target.dimension):
            for name, probability in ERROR_PROBABILITIES.items():
                np.cumsum(
                    chain_positions[:, coordinate] <= references[name][coordinate],
                    out=cumulative[1:],
                )
                observed = (cumulative[counts] - cumulative[counts - window]) / window
                np.hypot(
                    errors[name][chain],
                    (observed - probability) / normalization,
                    out=errors[name][chain],
                )
    return counts, errors


def _format_iteration_axis(axis):
    """Keep iteration counts readable in narrow panels and on long runs."""
    axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    axis.xaxis.set_major_formatter(EngFormatter(sep=""))


def _plot_cdf_error_panels(axes, paths, window):
    for axis, name in zip(axes, ERROR_PROBABILITIES, strict=True):
        percentile = name.removeprefix("percentile_")
        title = f"Rolling Distribution Function Error at {percentile}th percentile"
        axis.set_title(f"{title}\nRolling window: {window:,} transitions")
        axis.set_ylabel("RMSE across coordinates")
        axis.set_yscale("log")
        if not any(steps.size for steps, _ in paths.values()):
            axis.text(
                0.5,
                0.5,
                "Unavailable: requires a complete\nrolling window",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
            continue
        values = [errors[name] for _, errors in paths.values()]
        minimum_positive = min(
            np.min(value, where=(value > 0) & np.isfinite(value), initial=np.inf)
            for value in values
        )
        floor = (
            max(minimum_positive / 10, np.nextafter(0.0, 1.0))
            if np.isfinite(minimum_positive)
            else np.finfo(float).eps
        )
        # Only replace exact zeros for display on logarithmic axes.
        for method, (steps, errors) in paths.items():
            if steps.size == 0:
                continue
            errors = errors[name]
            color = method.color
            marker = "o" if steps.size == 1 else None
            for chain_errors in errors:
                axis.plot(
                    steps,
                    np.where(chain_errors == 0, floor, chain_errors),
                    color=color,
                    linewidth=0.8,
                    alpha=0.25,
                    marker=marker,
                )
            mean = errors.mean(axis=0, dtype=np.float64)
            axis.plot(
                steps,
                np.where(mean == 0, floor, mean),
                color=color,
                linewidth=2.0,
                alpha=1.0,
                marker=marker,
                label=method.label,
            )
        if any(np.any(value == 0) for value in values):
            axis.text(
                0.02,
                0.03,
                "Zero error shown at plotting floor",
                fontsize="x-small",
                transform=axis.transAxes,
            )


def _add_esjd(axis, method, values, window, num_steps):
    effective_window = min(window, num_steps)
    steps = np.arange(effective_window, num_steps + 1)
    color = method.color
    for chain_values in values:
        axis.plot(
            steps,
            chain_values,
            color=color,
            linewidth=0.8,
            alpha=0.25,
            marker="o" if steps.size == 1 else None,
        )
    axis.plot(
        steps,
        values.mean(axis=0),
        color=color,
        linewidth=2.0,
        alpha=1.0,
        marker="o" if steps.size == 1 else None,
        label=method.label,
    )


def run_comparison(
    args,
    target,
    title,
    *,
    reference=None,
    quantiles=None,
    marginal_cdf=None,
    high_latitude_rate=0.001,
):
    """Generate the four-panel figure, keeping one method's draws at a time."""
    if args.fit_batch_size > args.reference_samples:
        raise ValueError("fit-batch-size must not exceed reference-samples")
    figure = Figure(figsize=(12, 9), layout="constrained")
    esjd_axis, *axes = figure.subplots(2, 2, sharex=True).ravel()
    paths = {}
    for method in METHODS:
        print(method.label, flush=True)
        positions, initial = run_method(
            args, target, method, reference, high_latitude_rate
        )
        values = rolling_esjd(
            positions, initial, args.esjd_window, marginal_cdf=marginal_cdf
        )
        _add_esjd(esjd_axis, method, values, args.esjd_window, args.num_steps)
        paths[method] = rolling_cdf_errors(
            positions,
            target if quantiles is None else quantiles,
            window=args.error_window,
        )
        del positions, values

    window = min(args.esjd_window, args.num_steps)
    esjd_axis.set_title(
        f"Rolling mean squared jumping distance\nRolling window: {window:,} transitions"
    )
    esjd_axis.set_ylabel("Mean squared jumping distance")
    esjd_axis.set_ylim(bottom=0)
    _plot_cdf_error_panels(axes, paths, args.error_window)
    for panel in [esjd_axis, *axes]:
        panel.set_xlim(0, args.num_steps)
        _format_iteration_axis(panel)
        panel.grid(alpha=0.25)
        panel.set_xlabel("Sampling transition")
    handles, labels = axes[0].get_legend_handles_labels()
    if not handles:
        handles, labels = esjd_axis.get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="outside lower center", ncols=3, fontsize="medium"
    )
    figure.suptitle(title)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "rolling_cdf_errors.png"
    figure.savefig(path, dpi=180)
    print(f"Saved {path}")
