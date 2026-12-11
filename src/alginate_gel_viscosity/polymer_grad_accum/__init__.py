"""L2-proximal micro-batch gradient accumulation with generation fencing."""

from alginate_gel_viscosity.polymer_grad_accum.contracts import (
    GenerationFenceError,
    GradAccumConfig,
    PolymerWeightState,
    ProximalStepReport,
    StagedGradBuffer,
)
from alginate_gel_viscosity.polymer_grad_accum.service import (
    PolymerGradAccumService,
    initial_weight_state,
)

__all__ = [
    "GenerationFenceError",
    "GradAccumConfig",
    "PolymerGradAccumService",
    "PolymerWeightState",
    "ProximalStepReport",
    "StagedGradBuffer",
    "initial_weight_state",
]
