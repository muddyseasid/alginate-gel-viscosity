"""Six-mode parity verification, fault-replay orchestration, and O(N) benchmark."""

from alginate_gel_viscosity.gel_parity_suite.contracts import (
    BenchmarkReport,
    FaultReplayReport,
    ModeParityOutcome,
    SixModeParityReport,
)
from alginate_gel_viscosity.gel_parity_suite.service import (
    GelParitySuiteService,
    generate_synthetic_vat_batch,
)

__all__ = [
    "BenchmarkReport",
    "FaultReplayReport",
    "GelParitySuiteService",
    "ModeParityOutcome",
    "SixModeParityReport",
    "generate_synthetic_vat_batch",
]
