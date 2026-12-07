"""Compare SCS, DCS and independent draws on a grid of product skewed t targets."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from math import isfinite, sqrt
from multiprocessing import get_context
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from matplotlib.figure import Figure
from scipy.stats import norm
from tqdm.auto import tqdm

from adaptive_scs import ProjectionParameters, ProjectionTuning, dcs, fit_forward_kl
from adaptive_scs import kernel as scs_kernel
from adaptive_scs._shape import compact_isotropic
from experiments.densities import FernandezSteelSkewT
from experiments.scs_comparison import OUTPUT_DIR, positive_int

DEFAULT_OUTPUT_DIR = OUTPUT_DIR / "fernandez_steel_comparison"
DEFAULT_DIMENSIONS = (50, 100, 200)
MCMC_METHODS = ("scs_rwm", "dcs_rwm", "dcs_bw")
METHODS = (*MCMC_METHODS, "iid")
LABELS = {
    "scs_rwm": "SCS",
    "dcs_rwm": "DCS RWM",
    "dcs_bw": "DCS Ball-Walk",
    "iid": "IID",
}
PROBABILITIES = (0.05, 0.5, 0.95)


@dataclass(frozen=True)
class Config:
    """One projection fit per sampler family and target, shared by all chains."""

    dimensions: tuple[int, ...] = DEFAULT_DIMENSIONS
    dofs: tuple[float, ...] = (0.5, 1, 3, 10, 100)
    chains: int = 20
    num_steps: int = 100_000
    chunk_size: int = 1_000
    fit_steps: int = 20_000
    reference_samples: int = 100_000
    validation_samples: int = 20_000
    norm_reference_samples: int = 1_000_000
    fit_batch_size: int = 4096
    step_size_reference_samples: int = 10_000
    step_size_bisection_steps: int = 20

    target_name = "Product of Skewed t-Distributions"
    target_family = "fernandez_steel"

    def __post_init__(self):
        if not self.dimensions or not self.dofs:
            raise ValueError("the grid must contain at least one target")
        if any(d < 1 for d in self.dimensions) or any(
            not isfinite(nu) or nu <= 0 for nu in self.dofs
        ):
            raise ValueError("dimensions and degrees of freedom must be positive")
        if len(set(self.dimensions)) != len(self.dimensions) or len(
            set(self.dofs)
        ) != len(self.dofs):
            raise ValueError("grid dimensions and degrees of freedom must be distinct")
        if self.fit_batch_size > self.reference_samples:
            raise ValueError("fit-batch-size must not exceed reference-samples")

    def make_target(self, dimension, dof):
        return FernandezSteelSkewT(dimension, dof, skewness=1.5, location=1)


def cell_key(dimension, dof):
    """Independent streams keyed by the dimension and degrees of freedom."""
    key = jax.random.fold_in(jax.random.key(31_10_2026), dimension)
    for word in np.asarray(dof, dtype="<f8").reshape(1).view("<u4"):
        key = jax.random.fold_in(key, int(word))
    return jax.random.fold_in(key, 0)


def norm_reference_quantiles(config, target, key):
    """Estimate quantiles of the Euclidean norm using a separate target stream."""
    key = jax.random.fold_in(key, 4)
    radii = np.empty(config.norm_reference_samples)
    batch_size = 16_384
    for batch, start in enumerate(range(0, radii.size, batch_size)):
        stop = min(start + batch_size, radii.size)
        draws = target.sample(
            jax.random.fold_in(key, batch), stop - start, dtype=jnp.float64
        )
        radii[start:stop] = np.hypot.reduce(
            np.asarray(draws), axis=-1, dtype=np.float64
        )
    return np.quantile(radii, PROBABILITIES)


def fit_parameters(config, target, key):
    train = target.sample(jax.random.fold_in(key, 1), config.reference_samples)
    validation = target.sample(jax.random.fold_in(key, 2), config.validation_samples)
    options = dict(
        key=jax.random.fold_in(key, 3),
        validation_positions=validation,
        patience=300,
        num_steps=config.fit_steps,
        batch_size=config.fit_batch_size,
    )
    zeros = jnp.zeros(target.dimension)
    latitude = 1.1
    radius = sqrt(target.dimension) * ((latitude - 1) / latitude)
    scs = fit_forward_kl(
        train,
        ProjectionParameters(
            zeros, radius * jnp.eye(target.dimension), zeros, jnp.array(latitude)
        ),
        tuning=ProjectionTuning(shape_mode="scale"),
        **options,
    )
    ball = dcs.fit_forward_kl(
        train,
        dcs.Parameters(zeros, jnp.array(sqrt(target.dimension)), zeros, jnp.array(1.0)),
        **options,
    )
    return scs.parameters, ball.parameters


def build_runners(log_density, method):
    if method not in MCMC_METHODS:
        raise ValueError(f"unknown method: {method}")
    transition = (
        scs_kernel.build_kernel(log_density)
        if method == "scs_rwm"
        else dcs.build_kernel(
            log_density, "rwm" if method == "dcs_rwm" else "ball_walk"
        )
    )
    api = scs_kernel if method == "scs_rwm" else dcs

    @jax.jit
    def acceptance(positions, keys, parameters, h):
        def proposal(position, key):
            state = api.init(position, parameters, log_density)
            _, info = transition(key, state, parameters, h)
            return info.acceptance_probability

        return jax.vmap(proposal)(positions, keys).mean()

    @partial(jax.jit, static_argnums=4)
    def measure(state, key, parameters, h, length):
        def body(carry, _):
            state, key = carry
            key, transition_key = jax.random.split(key)
            state, info = transition(transition_key, state, parameters, h)
            return (state, key), (state.position, info)

        return jax.lax.scan(body, (state, key), None, length=length)

    return acceptance, measure


def calibrate_step_size(config, method, parameters, key, positions, acceptance):
    """Calibrate stationary acceptance with fixed IID states and proposal keys."""
    dtype = parameters.location.dtype
    proposal_key = jax.random.fold_in(key, 200 + METHODS.index(method))
    keys = jax.random.split(proposal_key, len(positions))
    target = 0.234

    def evaluate(h):
        probability = float(
            acceptance(positions, keys, parameters, jnp.asarray(h, dtype))
        )
        if not np.isfinite(probability):
            raise ValueError("step-size calibration produced non-finite acceptance")
        return probability

    low, high = 1e-6, 100.0
    if evaluate(low) <= target:
        return low
    if evaluate(high) >= target:
        return high
    log_low, log_high = np.log(low), np.log(high)
    for _ in range(config.step_size_bisection_steps):
        log_mid = (log_low + log_high) / 2
        if evaluate(np.exp(log_mid)) > target:
            log_low = log_mid
        else:
            log_high = log_mid
    return float(np.clip(np.exp((log_low + log_high) / 2), low, high))


class ProbabilityStatistics:
    """O(chunk_size*d) diagnostics retaining rejections and cross-chunk jumps."""

    def __init__(self, target, initial_position, norm_quantiles):
        self.target = target
        self.quantiles = np.array([target.marginal_quantile(p) for p in PROBABILITIES])
        self.counts = np.zeros((len(PROBABILITIES), target.dimension), dtype=np.int64)
        self.norm_quantiles = norm_quantiles
        self.norm_counts = np.zeros(len(PROBABILITIES), dtype=np.int64)
        self.previous = target.marginal_cdf(initial_position)
        self.squared_jump_sum = 0.0
        self.num_steps = 0

    def update(self, positions):
        positions = np.asarray(positions)
        u = self.target.marginal_cdf(positions)
        jumps = np.empty_like(u)
        jumps[0] = u[0] - self.previous
        np.subtract(u[1:], u[:-1], out=jumps[1:])
        self.squared_jump_sum += float(np.einsum("ij,ij->", jumps, jumps))
        self.previous = u[-1].copy()
        for index, quantile in enumerate(self.quantiles):
            self.counts[index] += np.sum(positions <= quantile, axis=0, dtype=np.int64)
        radii = np.hypot.reduce(positions, axis=-1, dtype=np.float64)
        self.norm_counts += np.count_nonzero(
            radii[:, None] <= self.norm_quantiles, axis=0
        )
        self.num_steps += positions.shape[0]

    def estimates(self):
        errors = self.counts / self.num_steps - np.asarray(PROBABILITIES)[:, None]
        norm_errors = self.norm_counts / self.num_steps - PROBABILITIES
        return dict(
            probability_esjd=self.squared_jump_sum / self.num_steps,
            coordinate_cdf_mse=np.mean(errors**2, axis=1).mean(),
            norm_cdf_mse=np.mean(norm_errors**2),
        )


def chain_keys(key, method, chains):
    root = jax.random.fold_in(key, 100 + METHODS.index(method))
    return [jax.random.fold_in(root, chain) for chain in range(chains)]


def run_iid(config, target, key, norm_quantiles):
    @partial(jax.jit, static_argnums=1)
    def draw(key, length):
        next_key, draw_key = jax.random.split(key)
        return next_key, target.sample(draw_key, length)

    rows = []
    for chain_key in chain_keys(key, "iid", config.chains):
        chain_key, initial = draw(chain_key, 1)
        stats = ProbabilityStatistics(target, initial[0], norm_quantiles)
        for offset in range(0, config.num_steps, config.chunk_size):
            chain_key, positions = draw(
                chain_key, min(config.chunk_size, config.num_steps - offset)
            )
            stats.update(positions)
        rows.append(stats.estimates())
    return rows


def run_method(
    config,
    target,
    method,
    parameters,
    key,
    starts,
    calibration_positions,
    norm_quantiles,
):
    """Tune one step size on stationary draws and measure each chain in chunks."""
    api = scs_kernel if method == "scs_rwm" else dcs
    public_parameters = parameters
    if method == "scs_rwm":
        compact = compact_isotropic(parameters)
        if compact is not None:
            parameters = compact
    acceptance, measure = build_runners(target.log_density, method)
    step = calibrate_step_size(
        config, method, parameters, key, calibration_positions, acceptance
    )
    rows = []
    for initial, chain_key in zip(
        starts, chain_keys(key, method, config.chains), strict=True
    ):
        state = api.init(initial, parameters, target.log_density)
        api.validate_state(state, public_parameters)
        stats = ProbabilityStatistics(target, initial, norm_quantiles)
        accepted = failures = 0
        for offset in range(0, config.num_steps, config.chunk_size):
            length = min(config.chunk_size, config.num_steps - offset)
            (state, chain_key), (positions, info) = measure(
                state, chain_key, parameters, jnp.asarray(step), length
            )
            stats.update(positions)
            accepted += int(np.count_nonzero(info.accepted))
            failures += int(np.count_nonzero(info.numerical_failure))
        rows.append(
            dict(
                **stats.estimates(),
                accepted=accepted,
                numerical_failures=failures,
                step_size=step,
            )
        )
    return rows


def run_cell(config, dimension, dof, path):
    jax.config.update("jax_enable_x64", True)
    target = config.make_target(dimension, dof)
    key = cell_key(dimension, dof)
    thresholds = norm_reference_quantiles(config, target, key)
    scs, ball = fit_parameters(config, target, key)
    starts = target.sample(jax.random.fold_in(key, 5), config.chains)
    calibration = target.sample(
        jax.random.fold_in(key, 6), config.step_size_reference_samples
    )
    methods = {
        method: run_method(
            config,
            target,
            method,
            scs if method == "scs_rwm" else ball,
            key,
            starts,
            calibration,
            thresholds,
        )
        for method in MCMC_METHODS
    }
    methods["iid"] = run_iid(config, target, key, thresholds)
    cell = dict(
        dimension=dimension,
        dof=dof,
        norm_quantiles=thresholds.tolist(),
        methods=methods,
    )
    write_json(path, cell)
    jax.clear_caches()
    return cell


def aggregate(cells):
    """Compute means and standard errors over the chains sharing each fitted map."""
    summary = []
    for cell in cells:
        methods = {}
        for method, chains in cell["methods"].items():
            metrics = {}
            for name in ("probability_esjd", "coordinate_cdf_mse", "norm_cdf_mse"):
                values = [chain[name] for chain in chains]
                metrics[name] = float(np.mean(values))
                metrics[name + "_se"] = (
                    float(np.std(values, ddof=1) / sqrt(len(values)))
                    if len(values) > 1
                    else None
                )
            methods[method] = metrics
        summary.append(
            dict(dimension=cell["dimension"], dof=cell["dof"], methods=methods)
        )
    return {"cells": summary}


def _gaussian_metric_interval(record, metric):
    estimate = record[metric]
    se = record[metric + "_se"]
    if metric != "probability_esjd":
        estimate = sqrt(estimate)
        se = se / (2 * estimate) if estimate > 0 and se is not None else None
    if se is None:
        return estimate, np.nan, np.nan
    width = norm.ppf(0.975) * se
    return estimate, estimate - width, estimate + width


def plot_results(config, summary, output_dir):
    """Plot probability-scale ESJD and coordinate and norm CDF errors with 95% intervals."""
    output_dir = Path(output_dir)
    target_name = config.target_name
    if len(config.dimensions) == 1:
        target_name = f"{config.dimensions[0]}-Dimensional {target_name}"
    cells = {(c["dimension"], c["dof"]): c for c in summary["cells"]}
    styles = {
        "scs_rwm": dict(color="#0072b2", marker="o", linestyle="-", markersize=4),
        "dcs_rwm": dict(color="#d55e00", marker="s", linestyle="--", markersize=3.3),
        "dcs_bw": dict(color="#8755a3", marker="^", linestyle=":", markersize=3.1),
        "iid": dict(color="#007a58", marker="D", linestyle="-.", markersize=3.1),
    }
    metric_rows = ("probability_esjd", "coordinate_cdf_mse", "norm_cdf_mse")
    x = np.array(sorted(config.dofs))
    facets = sorted(config.dimensions)
    xlabel = "Degrees of freedom"
    width = max(6.0, 1.875 * len(facets) + 2.0)
    height = 1.25 * len(metric_rows) + 1.3
    figure = Figure(figsize=(width, height))
    axes = figure.subplots(len(metric_rows), len(facets), squeeze=False, sharex=True).T
    for col, reference in enumerate((axes[0, 0], axes[0, 1], axes[0, 1])):
        for axis in axes[:, col]:
            if axis is not reference:
                axis.sharey(reference)
    metric_titles = []
    metric_bounds = []
    handles = []
    for col, metric in enumerate(metric_rows):
        metric_title = (
            "Probability-scale\nESJD",
            "Coordinate\nCDF RMSE",
            "Norm\nCDF RMSE",
        )[col]
        all_bounds = []
        for row, fixed in enumerate(facets):
            axis = axes[row, col]
            for method in METHODS:
                means = np.full(x.size, np.nan)
                (lower, upper) = (means.copy(), means.copy())
                for index, value in enumerate(x):
                    cell = cells.get((fixed, value))
                    record = None if cell is None else cell["methods"].get(method)
                    if record is None:
                        continue
                    (means[index], lower[index], upper[index]) = (
                        _gaussian_metric_interval(record, metric)
                    )
                artist = axis.errorbar(
                    x,
                    means,
                    yerr=np.stack((means - lower, upper - means)),
                    label=LABELS[method],
                    markerfacecolor="none",
                    markeredgewidth=0.9,
                    linewidth=1.1,
                    elinewidth=0.7,
                    capsize=1.8,
                    **styles[method],
                )
                if row == col == 0:
                    handles.append(artist)
                all_bounds.extend((means, lower, upper))
            axis.set_xscale("log")
            axis.set_xticks(x, labels=[f"{value:g}" for value in x])
            axis.minorticks_off()
            axis.tick_params(axis="both", labelsize=8, length=2.5, pad=2)
            axis.grid(axis="y", alpha=0.18, linewidth=0.6)
            axis.spines[["top", "right"]].set_visible(False)
            axis.spines[["bottom", "left"]].set_linewidth(0.6)
            axis.tick_params(labelleft=row == 0)
            if col == 0:
                axis.set_title(f"d = {fixed:g}", fontsize=9.5, pad=7)
        bounds = np.concatenate(all_bounds)
        metric_bounds.append(bounds[np.isfinite(bounds)])
        metric_titles.append(metric_title)
    cdf_bounds = np.concatenate(metric_bounds[1:])
    metric_bounds[1:] = [cdf_bounds, cdf_bounds]
    for col, bounds in enumerate(metric_bounds):
        positive = bounds[bounds > 0]
        if positive.size:
            if np.any(bounds <= 0):
                threshold = 10 ** np.floor(np.log10(positive.min()))
                axes[0, col].set_yscale("symlog", linthresh=threshold, linscale=0.6)
                metric_titles[col] += "\n(symlog)"
            else:
                axes[0, col].set_yscale("log")
        for axis in axes[:, col]:
            axis.minorticks_off()
    (left, right) = (2.0 / width, 1 - 0.16 / width)
    figure.subplots_adjust(
        left=left,
        right=right,
        bottom=0.53 / height,
        top=1 - 0.93 / height,
        hspace=0.21,
        wspace=0.15,
    )
    for axis, title in zip(axes[0, :], metric_titles):
        position = axis.get_position()
        figure.text(
            0.16 / width,
            (position.y0 + position.y1) / 2,
            title,
            ha="left",
            va="center",
            fontsize=8.5,
        )
    center = (left + right) / 2
    figure.suptitle(target_name, x=center, y=1 - 0.08 / height, fontsize=12)
    figure.legend(
        handles=handles,
        labels=[LABELS[m] for m in METHODS],
        loc="upper center",
        bbox_to_anchor=(center, 1 - 0.37 / height),
        ncol=len(METHODS),
        frameon=False,
        fontsize=8,
        handlelength=1.8,
        columnspacing=1.25,
        borderaxespad=0,
    )
    figure.text(center, 0.13 / height, xlabel, ha="center", fontsize=9)
    figure.savefig(output_dir / "performance_vs_dof.png", dpi=180)
    return figure


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run_grid(config, output_dir, *, resume=False, workers=1, progress=True):
    output_dir.mkdir(parents=True, exist_ok=True)
    settings = dict(config=asdict(config), target={"family": config.target_family})
    settings_path = output_dir / "settings.json"
    cells_dir = output_dir / "cells"
    cells_dir.mkdir(exist_ok=True)
    if resume and settings_path.is_file():
        if json.loads(settings_path.read_text()) != json.loads(json.dumps(settings)):
            raise ValueError("resume requires matching experiment settings")
    else:
        for filename in ("summary.json", "performance_vs_dof.png"):
            (output_dir / filename).unlink(missing_ok=True)
        for path in cells_dir.glob("d*_dof*.json"):
            path.unlink()
        write_json(settings_path, settings)
    tasks = []
    completed = []
    for dimension in config.dimensions:
        for dof in config.dofs:
            path = cells_dir / f"d{dimension}_dof{dof:.17g}.json"
            if resume and path.is_file():
                completed.append(json.loads(path.read_text()))
            else:
                tasks.append((config, dimension, dof, path))
    if workers == 1:
        for task in tqdm(tasks, disable=not progress, unit="cell"):
            completed.append(run_cell(*task))
    else:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn")
        ) as executor:
            futures = [executor.submit(run_cell, *task) for task in tasks]
            for future in tqdm(futures, disable=not progress, unit="cell"):
                completed.append(future.result())
    summary = aggregate(
        sorted(completed, key=lambda cell: (cell["dimension"], cell["dof"]))
    )
    write_json(output_dir / "summary.json", summary)
    plot_results(config, summary, output_dir)


def main(argv=None, *, config_type=Config, output_dir=DEFAULT_OUTPUT_DIR):
    parser = argparse.ArgumentParser(
        description=f"SCS and DCS on {config_type.target_name}"
    )
    defaults = config_type()
    parser.add_argument(
        "--dimensions", nargs="+", type=positive_int, default=defaults.dimensions
    )
    parser.add_argument("--dofs", nargs="+", type=float, default=defaults.dofs)
    for name, value in asdict(defaults).items():
        if name not in ("dimensions", "dofs"):
            parser.add_argument(
                "--" + name.replace("_", "-"), type=positive_int, default=value
            )
    parser.add_argument("--output-dir", type=Path, default=output_dir)
    parser.add_argument("--no-progress", action="store_false", dest="progress")
    parser.add_argument("--workers", type=positive_int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed cells with matching settings.",
    )
    mode.add_argument(
        "--plot-only",
        action="store_true",
        help="Redraw the figure from the saved summary.",
    )
    args = vars(parser.parse_args(argv))
    directory, resume, plot_only, workers, progress = (
        args.pop(k)
        for k in ("output_dir", "resume", "plot_only", "workers", "progress")
    )
    if plot_only:
        summary = json.loads((directory / "summary.json").read_text())
        settings = json.loads((directory / "settings.json").read_text())
        if settings["target"]["family"] != config_type.target_family:
            parser.error("saved grid belongs to a different target")
        config = config_type(
            dimensions=settings["config"]["dimensions"], dofs=settings["config"]["dofs"]
        )
        plot_results(config, summary, directory)
    else:
        run_grid(
            config_type(**args),
            directory,
            workers=workers,
            resume=resume,
            progress=progress,
        )
    print(f"Saved {directory / 'performance_vs_dof.png'}")


if __name__ == "__main__":
    main()
