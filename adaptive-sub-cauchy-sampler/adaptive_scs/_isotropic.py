"""Private scalar-shape optimizer variants sharing the existing update rules."""

from adaptive_scs._shape import expand_isotropic
from adaptive_scs.optimization import ProjectionOptimizer


class _ScalarShapeValidation:
    def _validate_initial(self, parameters):
        if self.tuning.shape_mode not in ("scale", "fixed"):
            raise ValueError("scalar shapes require scale or fixed tuning")
        if parameters.shape.ndim != 0:
            raise ValueError("the private isotropic optimizer requires a scalar radius")
        # Validate the same physical parameters once, outside compiled updates.
        super()._validate_initial(expand_isotropic(parameters))


class IsotropicProjectionOptimizer(_ScalarShapeValidation, ProjectionOptimizer):
    pass


ISOTROPIC_OPTIMIZERS = {
    ProjectionOptimizer: IsotropicProjectionOptimizer,
}
