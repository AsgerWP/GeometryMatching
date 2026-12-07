"""Diffeomorphic Contraction Sampler (arXiv:2608.04284) with a scalar radius.

Use ``from adaptive_scs import dcs`` for the parallel DCS API. Sampling uses
fixed parameters; forward-KL preconditioning is explicit. The proposal
scale is measured on the unit ball, while Parameters.radius is the scalar radius.
"""

from adaptive_scs.dcs_geometry import (
    inverse_project,
    inverse_project_with_log_jacobian,
    log_ball_volume,
    log_jacobian,
    log_reference_density,
    mobius,
    project,
    project_with_log_jacobian,
    sample_uniform_ball,
)
from adaptive_scs.dcs_kernel import build_kernel, init, validate_state
from adaptive_scs.dcs_kl import forward_kl_loss
from adaptive_scs.dcs_optimization import DCSOptimizer
from adaptive_scs.dcs_preconditioning import fit_forward_kl
from adaptive_scs.dcs_types import Info, Parameters, State, validate_parameters
from adaptive_scs.preconditioning import FitResult

__all__ = [
    "Parameters",
    "State",
    "Info",
    "FitResult",
    "DCSOptimizer",
    "validate_parameters",
    "validate_state",
    "init",
    "build_kernel",
    "fit_forward_kl",
    "forward_kl_loss",
    "project",
    "project_with_log_jacobian",
    "inverse_project",
    "inverse_project_with_log_jacobian",
    "log_jacobian",
    "log_reference_density",
    "mobius",
    "log_ball_volume",
    "sample_uniform_ball",
]
