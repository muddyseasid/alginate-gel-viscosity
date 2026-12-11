"""Reactor-shard batch coordination: policy planning and durable group folding."""

from alginate_gel_viscosity.batch_coordinator.contracts import (
    BatchCoordinationConfig,
    BatchCoordinationError,
    BatchPlan,
    GroupPlan,
    ScaleCheckReport,
    ShardEnvelope,
)
from alginate_gel_viscosity.batch_coordinator.service import (
    BatchCoordinator,
    BatchPlanner,
    canonical_key_string,
    run_thousand_vat_load,
)

# Descriptive aliases for callers that name the subsystem after its role.
ShardGroupCoordinator = BatchCoordinator
BatchGroupPlanner = BatchPlanner

__all__ = [
    "BatchCoordinationConfig",
    "BatchCoordinationError",
    "BatchCoordinator",
    "ShardGroupCoordinator",
    "BatchPlanner",
    "BatchGroupPlanner",
    "BatchPlan",
    "GroupPlan",
    "ScaleCheckReport",
    "ShardEnvelope",
    "canonical_key_string",
    "run_thousand_vat_load",
]
