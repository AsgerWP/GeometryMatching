"""JAX building blocks for adaptive sub-Cauchy sampling.

Importing this package does not configure JAX precision or devices.
"""

from adaptive_scs import dcs
from adaptive_scs.adaptation import AdaptationConfig
from adaptive_scs.moments import MomentConfig, MomentInfo
from adaptive_scs.optimization import OptimizerConfig
from adaptive_scs.preconditioning import FitResult, fit_forward_kl, fit_reverse_kl
from adaptive_scs.sampler import AdaptationInfo, SampleResult, sample
from adaptive_scs.types import (
    ProjectionParameters,
    ProjectionTuning,
    SCSInfo,
    SCSState,
    validate_projection,
    validate_step_size,
)

__all__ = [
    "dcs",
    "AdaptationConfig",
    "AdaptationInfo",
    "MomentConfig",
    "MomentInfo",
    "SampleResult",
    "sample",
    "OptimizerConfig",
    "FitResult",
    "fit_forward_kl",
    "fit_reverse_kl",
    "ProjectionParameters",
    "ProjectionTuning",
    "SCSInfo",
    "SCSState",
    "validate_projection",
    "validate_step_size",
]
