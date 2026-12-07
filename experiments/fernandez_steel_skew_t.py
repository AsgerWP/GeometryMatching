"""Compare adaptive and KL-initialized SCS on a product of skewed t-distributions."""

import jax

from experiments.densities import FernandezSteelSkewT
from experiments.scs_comparison import build_parser, positive_int, run_comparison


def main(argv=None):
    parser = build_parser(__doc__, "fernandez_steel_skew_t", 600_000)
    parser.add_argument("--dimension", type=positive_int, default=100)
    args = parser.parse_args(argv)
    jax.config.update("jax_enable_x64", True)
    target = FernandezSteelSkewT(args.dimension, dof=5, skewness=1.5, location=1)
    run_comparison(
        args,
        target,
        f"{target.dimension}-Dimensional Product of Skewed t-Distributions",
    )


if __name__ == "__main__":
    main()
