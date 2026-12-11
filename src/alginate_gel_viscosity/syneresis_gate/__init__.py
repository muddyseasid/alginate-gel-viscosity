"""Cross-batch gel syneresis drift gate and overflow-safe vat weighting."""

from alginate_gel_viscosity.syneresis_gate.contracts import (
    RecipeGenerationFenceError,
    SyneresisGateConfig,
    SyneresisGateReport,
    VatSyneresisMetric,
)
from alginate_gel_viscosity.syneresis_gate.service import (
    SyneresisGateService,
    safe_shifted_softmax,
)

__all__ = [
    "RecipeGenerationFenceError",
    "SyneresisGateConfig",
    "SyneresisGateReport",
    "SyneresisGateService",
    "VatSyneresisMetric",
    "safe_shifted_softmax",
]
