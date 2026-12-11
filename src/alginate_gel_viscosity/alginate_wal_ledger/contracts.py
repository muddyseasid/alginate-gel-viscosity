"""Data contracts for SQLite WAL generation ledger and atomic JSON mirror."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class OptimisticGenerationConflictError(RuntimeError):
    """Raised when expected_generation does not match active ledger generation."""


class BatchKeyConflictError(ValueError):
    """Raised when a batch_key is reused with a different payload digest."""


class RollbackError(ValueError):
    """Raised when a requested rollback target generation does not exist."""


@dataclass(frozen=True)
class LedgerConfig:
    """Storage configuration for SQLite WAL ledger and optional JSON mirror."""

    db_path: str = ":memory:"
    mirror_path: str | None = None
    busy_timeout_ms: int = 5000


@dataclass(frozen=True)
class GenerationSnapshot:
    """Durable checkpoint snapshot stored in alginate_generations."""

    generation: int
    step_index: int
    weights_state: dict[str, Any]
    scaler_state: dict[str, Any]
    fold_state: dict[str, Any]
    syneresis_baseline: float | None
    checksum: str
    created_at: float
    active: bool


@dataclass(frozen=True)
class VatReceipt:
    """Idempotent commit receipt stored in vat_receipts."""

    batch_key: str
    generation: int
    payload_hash: str
    kelp_lot: str
    sample_count: int
    fold_checksum: str
    status: str
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_key": self.batch_key, "generation": self.generation,
            "payload_hash": self.payload_hash, "kelp_lot": self.kelp_lot,
            "sample_count": self.sample_count, "fold_checksum": self.fold_checksum,
            "status": self.status, "created_at": self.created_at,
        }


@dataclass(frozen=True)
class RetractionRecord:
    """Late-vat retraction audit entry stored in retracted_vats."""

    retraction_id: int
    batch_key: str
    kelp_lot: str
    retracted_at_gen: int
    delta_checksum: str
    reason: str
    created_at: float


@dataclass(frozen=True)
class CommitLedgerResult:
    """Result returned by committing a micro-batch generation."""

    generation: int
    idempotent_replay: bool
    receipt: VatReceipt
    snapshot: GenerationSnapshot


@dataclass(frozen=True)
class RetractionLedgerResult:
    """Result returned by recording a late-vat retraction."""

    generation: int
    retraction: RetractionRecord
    snapshot: GenerationSnapshot


@dataclass(frozen=True)
class RollbackLedgerResult:
    """Result returned by rolling back ledger state to a prior generation."""

    previous_generation: int
    target_generation: int
    rolled_back_receipts: int
    restored_snapshot: GenerationSnapshot
