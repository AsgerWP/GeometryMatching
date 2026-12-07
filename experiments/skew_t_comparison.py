"""Compare SCS, DCS and independent draws on identity-scale multivariate skew-t targets."""

from experiments import fernandez_steel_comparison as comparison
from experiments.densities import SkewMultivariateStudentT
from experiments.scs_comparison import OUTPUT_DIR


class Config(comparison.Config):
    target_name = "Skewed Multivariate t-Distribution"
    target_family = "multivariate_skew_t"

    def make_target(self, dimension, dof):
        return SkewMultivariateStudentT.standard(
            dimension, dof, alpha_scale=100, location=1
        )


def main(argv=None):
    comparison.main(
        argv, config_type=Config, output_dir=OUTPUT_DIR / "skew_t_comparison"
    )


if __name__ == "__main__":
    main()
