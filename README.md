This repository reproduces the numerical experiments for the paper Beyond Optimal Scaling: Adaptive High-dimensional Sub-Cauchy Sampling via Geometry Matching
## Set up the environment

From the repository root, use uv to install the locked dependencies for Python 3.14. Run the experiments on the CPU in the same shell. The scripts enable 64-bit arithmetic and set the random seeds.

```sh
uv sync --locked --python 3.14
export JAX_PLATFORMS=cpu
```

## Reproduce the main comparisons

Run the following commands from the repository root. The NUTS command generates the posterior draws used for forward-KL fitting and marginal quantiles in the logistic regression experiment.

```sh
uv run python -m experiments.fernandez_steel_skew_t
uv run python -m experiments.skew_t
uv run python -m experiments.logistic_horseshoe_nuts
uv run python -m experiments.logistic_horseshoe
```

Each comparison runs five sampler configurations with 10 chains each. The figure shows rolling ESJD over 10,000 transitions and marginal CDF errors over 50,000 transitions. Paths below are relative to `experiments/outputs/`.

| Target | Transitions per chain | Figure |
| --- | ---: | --- |
| Product of skewed t-distributions | 600,000 | `fernandez_steel_skew_t/rolling_cdf_errors.png` |
| Skewed multivariate t-distribution | 1,000,000 | `skew_t/rolling_cdf_errors.png` |
| Logistic regression with horseshoe prior | 300,000 | `logistic_horseshoe/rolling_cdf_errors.png` |

The NUTS run uses 10 chains with 4,000 warmup iterations and 25,000 retained draws per chain. It saves the pooled draws in `logistic_horseshoe_nuts/reference.npz` and reuses that file on subsequent runs with the same settings.

## Reproduce the appendix comparison of sphere and ball geometry

```sh
uv run python -m experiments.skew_t_comparison
uv run python -m experiments.fernandez_steel_comparison
```

Each command compares SCS, both DCS proposals, and independent draws at dimensions 50, 100, and 200 and degrees of freedom 0.5, 1, 3, 10, and 100. Each grid cell uses 20 chains of 100,000 transitions. The figures are `experiments/outputs/skew_t_comparison/performance_vs_dof.png` and `experiments/outputs/fernandez_steel_comparison/performance_vs_dof.png`.

To continue an interrupted grid, rerun its command with `--resume`. To regenerate a completed figure from its saved summary, use `--plot-only`.
