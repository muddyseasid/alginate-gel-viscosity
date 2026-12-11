"""Data contracts for six-mode parity verification, fault replay, and benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModeParityOutcome:
    """Parity verification outcome for a single execution mode."""

    mode: str
    sample_count: int
    fold_checksum: str
    weights: tuple[str, str, str, str]
    bias: str
    max_abs_diff: str
    matches_reference: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "sample_count": self.sample_count,
            "fold_checksum": self.fold_checksum,
            "weights": list(self.weights),
            "bias": self.bias,
            "max_abs_diff": self.max_abs_diff,
            "matches_reference": self.matches_reference,
        }


@dataclass(frozen=True)
class SixModeParityReport:
    """Consolidated report comparing single/micro/full/shuffled/sharded/padded runs."""

    all_bit_identical: bool
    reference_checksum: str
    reference_weights: tuple[str, str, str, str]
    reference_bias: str
    outcomes: tuple[ModeParityOutcome, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_bit_identical": self.all_bit_identical,
            "reference_checksum": self.reference_checksum,
            "reference_weights": list(self.reference_weights),
            "reference_bias": self.reference_bias,
            "outcomes": [o.to_dict() for o in self.outcomes],
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """Verification report covering parity, idempotency, retraction, and rollback fencing."""

    passed: bool
    six_mode_parity_ok: bool
    idempotent_replay_ok: bool
    conflict_rejected_ok: bool
    retraction_exact_ok: bool
    rollback_fenced_ok: bool
    staged_wipe_ok: bool
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "six_mode_parity_ok": self.six_mode_parity_ok,
            "idempotent_replay_ok": self.idempotent_replay_ok,
            "conflict_rejected_ok": self.conflict_rejected_ok,
            "retraction_exact_ok": self.retraction_exact_ok,
            "rollback_fenced_ok": self.rollback_fenced_ok,
            "staged_wipe_ok": self.staged_wipe_ok,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class BenchmarkReport:
    """Throughput, latency P95, and tracemalloc peak memory metrics."""

    items_processed: int
    batches: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kib: float
    final_fold_checksum: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "items_processed": self.items_processed,
            "batches": self.batches,
            "elapsed_ms": self.elapsed_ms,
            "throughput_items_per_sec": self.throughput_items_per_sec,
            "p95_batch_ms": self.p95_batch_ms,
            "peak_memory_kib": self.peak_memory_kib,
            "final_fold_checksum": self.final_fold_checksum,
        }
