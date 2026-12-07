"""Generate the pooled NUTS reference for the logistic horseshoe experiment."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from arviz_stats.base import array_stats
from numpyro.infer import MCMC, NUTS

from experiments.densities import LogisticHorseshoe, build_logistic_design
from experiments.scs_comparison import OUTPUT_DIR, SEED, positive_int

DEFAULT_OUTPUT_DIR = OUTPUT_DIR / "logistic_horseshoe_nuts"
DEFAULT_REFERENCE_FILE = DEFAULT_OUTPUT_DIR / "reference.npz"
PROBABILITIES = (0.05, 0.5, 0.95)


def make_target():
    return LogisticHorseshoe(*build_logistic_design())


def convergence_diagnostics(draws):
    """Rank-normalized diagnostics for (chains, draws, coordinates)."""
    draws = np.asarray(draws)
    if draws.shape[1] < 4:
        return {"bulk_ess": None, "tail_ess": None, "rhat": None}
    stats = {"bulk_ess": [], "tail_ess": [], "rhat": []}
    for coordinate in range(draws.shape[-1]):
        values = np.array(draws[..., coordinate], dtype=np.float64, copy=True)
        for method in ("bulk", "tail"):
            stats[f"{method}_ess"].append(
                float(
                    array_stats.ess(
                        values,
                        chain_axis=0,
                        draw_axis=1,
                        method=method,
                        **({"prob": (0.05, 0.95)} if method == "tail" else {}),
                    )
                )
            )
        if draws.shape[0] > 1:
            stats["rhat"].append(
                float(array_stats.rhat(values, chain_axis=0, draw_axis=1))
            )
    return {
        name: [v if np.isfinite(v) else None for v in values] or None
        for name, values in stats.items()
    }


def _reference_fingerprint(target):
    digest = hashlib.sha256()
    for array in (target.X, target.y):
        digest.update(np.asarray(array).tobytes())
    digest.update(target.parametrization.encode())
    return digest.hexdigest()


@dataclass(frozen=True)
class PosteriorQuantiles:
    """Marginal state quantiles used by the common estimation-error plot."""

    dimension: int
    values: np.ndarray

    def marginal_quantile(self, probability):
        matches = np.flatnonzero(
            np.isclose(PROBABILITIES, probability, rtol=0, atol=1e-12)
        )
        if len(matches) != 1:
            raise ValueError("only saved 5th, 50th and 95th percentiles are available")
        return self.values[matches[0]]


def load_reference(path, target, reference_samples):
    """Select disjoint fitting subsets and compute marginal quantiles on the full pool."""
    if not path.is_file():
        raise ValueError(
            f"Missing {path}. Run python -m experiments.logistic_horseshoe_nuts first."
        )
    with np.load(path, allow_pickle=False) as data:
        if str(data["fingerprint"]) != _reference_fingerprint(target):
            raise ValueError(
                "posterior reference does not match data or parametrization"
            )
        pool = data["pool"]
    if (
        pool.ndim != 2
        or pool.shape[1] != target.dimension
        or not np.isfinite(pool).all()
    ):
        raise ValueError(
            "posterior reference must contain finite draws of the target dimension"
        )
    required = reference_samples + (reference_samples + 4) // 5
    if reference_samples < 1 or len(pool) < required:
        raise ValueError(
            "too few pooled draws for the requested training and validation sets"
        )
    indices = np.random.default_rng(SEED).choice(len(pool), required, replace=False)
    quantiles = PosteriorQuantiles(
        target.dimension, np.quantile(pool, PROBABILITIES, axis=0)
    )
    return (
        pool[indices[:reference_samples]],
        pool[indices[reference_samples:]],
    ), quantiles


def generate_reference(args, target):
    path = args.output_dir / "reference.npz"
    fingerprint = _reference_fingerprint(target)
    settings = dict(
        method="NUTS",
        seed=0,
        target_acceptance=0.99,
        dense_mass=True,
        warmup=args.reference_warmup,
        chains=args.reference_chains,
        draws_per_chain=args.reference_draws_per_chain,
        fingerprint=fingerprint,
    )
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"]))
            if all(metadata.get(key) == value for key, value in settings.items()):
                print(f"Using {path}")
                return

    chains, divergences, acceptances = [], [], []
    count = args.reference_draws_per_chain
    for chain in range(args.reference_chains):
        print(
            f"Posterior reference: NUTS chain {chain + 1}/{args.reference_chains}, {count} draws",
            flush=True,
        )
        kernel = NUTS(
            potential_fn=lambda state: -target.log_density(state),
            target_accept_prob=settings["target_acceptance"],
            dense_mass=True,
        )
        mcmc = MCMC(
            kernel,
            num_warmup=args.reference_warmup,
            num_samples=count,
            num_chains=1,
            progress_bar=args.progress,
        )
        mcmc.run(
            jax.random.fold_in(jax.random.key(settings["seed"]), chain),
            init_params=jnp.zeros(target.dimension, dtype=target.X.dtype),
            extra_fields=("accept_prob", "diverging"),
        )
        chains.append(np.asarray(mcmc.get_samples()).copy())
        fields = jax.device_get(mcmc.get_extra_fields())
        divergences.append(int(fields["diverging"].sum()))
        acceptances.append(float(fields["accept_prob"].mean()))
    draws = np.stack(chains)
    pool = draws.reshape(-1, target.dimension)
    metadata = dict(
        settings,
        pool_samples=len(pool),
        divergences=divergences,
        acceptance=acceptances,
        diagnostics=convergence_diagnostics(draws),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            fingerprint=fingerprint,
            pool=pool,
            metadata=json.dumps(metadata, allow_nan=False),
        )
    temporary.replace(path)
    print(f"Saved {len(pool)} draws to {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-chains", type=positive_int, default=10)
    parser.add_argument("--reference-warmup", type=positive_int, default=4_000)
    parser.add_argument(
        "--reference-draws-per-chain", type=positive_int, default=25_000
    )
    parser.add_argument("--no-progress", dest="progress", action="store_false")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    jax.config.update("jax_enable_x64", True)
    generate_reference(args, make_target())


if __name__ == "__main__":
    main()
