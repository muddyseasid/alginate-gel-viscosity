"""Short facade for the reactor shard batching subsystem.

The canonical implementation lives in
:mod:`alginate_gel_viscosity.batch_coordinator`; this module re-exports its
public surface so callers can import the batching capability under a stable,
domain-obvious path::

    from alginate_gel_viscosity.batching import BatchCoordinator, BatchPlan
"""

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
