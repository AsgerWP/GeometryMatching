"""Compare adaptive and KL-initialized SCS on a correlated multivariate skew-t."""

import jax
import numpy as np

from experiments.densities import SkewMultivariateStudentT
from experiments.scs_comparison import build_parser, positive_int, run_comparison


def make_target(dimension):
    indices = np.arange(dimension)
    scale = 0.8 ** np.abs(indices[:, None] - indices[None, :])
    alpha = np.zeros(dimension)
    alpha[0] = 100
    if dimension > 1:
        alpha[1] = -100
    return SkewMultivariateStudentT(
        np.ones(dimension), np.linalg.cholesky(scale), 1, alpha
    )


def main(argv=None):
    parser = build_parser(__doc__, "skew_t", 1_000_000)
    parser.add_argument("--dimension", type=positive_int, default=100)
    args = parser.parse_args(argv)
    jax.config.update("jax_enable_x64", True)
    target = make_target(args.dimension)
    run_comparison(
        args,
        target,
        f"{target.dimension}-Dimensional Skewed Multivariate Cauchy Distribution",
        marginal_cdf=target.marginal_cdf,
    )


if __name__ == "__main__":
    main()
