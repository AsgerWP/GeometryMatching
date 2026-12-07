"""Compare adaptive and KL-initialized SCS on the logistic horseshoe posterior."""

from pathlib import Path

import jax

from experiments.logistic_horseshoe_nuts import (
    DEFAULT_REFERENCE_FILE,
    load_reference,
    make_target,
)
from experiments.scs_comparison import build_parser, run_comparison


def main(argv=None):
    parser = build_parser(__doc__, "logistic_horseshoe", 300_000)
    parser.add_argument("--reference-file", type=Path, default=DEFAULT_REFERENCE_FILE)
    args = parser.parse_args(argv)
    jax.config.update("jax_enable_x64", True)
    target = make_target()
    try:
        reference, quantiles = load_reference(
            args.reference_file, target, args.reference_samples
        )
    except ValueError as error:
        parser.error(str(error))
    run_comparison(
        args,
        target,
        "Bayesian Logistic Regression with Horseshoe Prior",
        reference=reference,
        quantiles=quantiles,
        high_latitude_rate=0.01,
    )


if __name__ == "__main__":
    main()
