"""Contracts for the reactor-shard batch coordinator and grouping policy.

The coordinator sits behind the existing reactor commit endpoint
(``POST /api/v1/vats/commit``). It decides how concurrently delivered, possibly
out-of-order shards are grouped into canonical training charges, records the
decision basis in every receipt, and makes restart/resume converge to the same
booked weights as a whole-vat direct calculation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from alginate_gel_viscosity.kelp_vat_ingest.contracts import VatTelemetryReading


class BatchCoordinationError(ValueError):
    """Raised when a coordination request is invalid or cannot be scheduled."""


@dataclass(frozen=True)
class BatchCoordinationConfig:
    """Policy knobs for deterministic shard grouping and flush windows."""

    #: auto = calcium-regime aware affinity grouping; explicit alternatives:
    #: vat_lot (one group per (vat_line, kelp_lot)), calcium_cohort (coalesce
    #: same calcium band), per_request (one group per commit call).
    default_strategy: str = "auto"
    ca_low_max: float = 25.0
    ca_high_min: float = 60.0
    #: In ``auto`` mode, distinct affinity groups in one submission are only
    #: coalesced when they share a calcium band and stay under this sample cap.
    coalesce_max_samples: int = 256
    #: Flush an accumulating group once it holds this many accepted samples.
    flush_max_samples: int = 256
    #: Flush an accumulating group once this many distinct shards attached.
    flush_max_shards: int = 32
    #: Optional age-based flush in seconds (0 disables time-driven flushing).
    idle_flush_seconds: float = 0.0
    #: When true, divergent calcium bands always split into per-vat-lot groups.
    ca_guard: bool = True
    #: Scale-load budgets inherited from the repository's existing caps.
    scale_memory_limit_kib: float = 16384.0
    scale_p95_limit_ms: float = 100.0

    def __post_init__(self) -> None:
        if self.default_strategy not in ("auto", "vat_lot", "calcium_cohort", "per_request"):
            raise ValueError(
                "default_strategy must be one of auto|vat_lot|calcium_cohort|per_request"
            )
        if self.ca_low_max >= self.ca_high_min:
            raise ValueError("ca_low_max must be strictly below ca_high_min")
        if self.coalesce_max_samples < 1:
            raise ValueError("coalesce_max_samples must be >= 1")
        if self.flush_max_samples < 1:
            raise ValueError("flush_max_samples must be >= 1")
        if self.flush_max_shards < 1:
            raise ValueError("flush_max_shards must be >= 1")
        if self.idle_flush_seconds < 0.0:
            raise ValueError("idle_flush_seconds must be >= 0")
        if self.scale_memory_limit_kib <= 0.0 or self.scale_p95_limit_ms <= 0.0:
            raise ValueError("scale limits must be positive")


@dataclass(frozen=True)
class ShardEnvelope:
    """One reactor commit payload viewed as a shard of a logical charge."""

    batch_key: str
    readings: Sequence[VatTelemetryReading]
    group_key: str | None = None
    shard_index: int | None = None
    shard_count: int | None = None
    group_complete: bool = False
    strategy: str | None = None
    cutoff_ts: float | None = None
    apply_step: bool = True
    expected_generation: int | None = None
    force_flush: bool = False


@dataclass(frozen=True)
class GroupPlan:
    """Decision for one decided group inside a :class:`BatchPlan`."""

    group_key: str
    strategy: str
    action: str  # accumulate | flush | ignored | late_rejected
    scope: str  # vat_lot | calcium_cohort | request | isolated
    vat_lines: tuple[str, ...]
    kelp_lots: tuple[str, ...]
    ca_band: str  # low | mid | high | mixed | unknown
    ca_mean: float | None
    ca_min: float | None
    ca_max: float | None
    shard_index: int | None
    shard_count_hint: int | None
    seen_indices: tuple[int, ...]
    seen_shards: int
    expected_shards: int | None
    sample_count_in_shard: int
    pending_samples: int
    reason_codes: tuple[str, ...]
    rationale: tuple[str, ...]
    member_batch_keys: tuple[str, ...] = field(default_factory=tuple)
    #: Correctly aligned ``(vat_line, kelp_lot)`` pairs owned by this group.
    affinity_pairs: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_key": self.group_key,
            "strategy": self.strategy,
            "action": self.action,
            "scope": self.scope,
            "vat_lines": list(self.vat_lines),
            "kelp_lots": list(self.kelp_lots),
            "ca_band": self.ca_band,
            "ca_mean": self.ca_mean,
            "ca_min": self.ca_min,
            "ca_max": self.ca_max,
            "shard_index": self.shard_index,
            "shard_count_hint": self.shard_count_hint,
            "seen_indices": list(self.seen_indices),
            "seen_shards": self.seen_shards,
            "expected_shards": self.expected_shards,
            "sample_count_in_shard": self.sample_count_in_shard,
            "pending_samples": self.pending_samples,
            "reason_codes": list(self.reason_codes),
            "rationale": list(self.rationale),
            "member_batch_keys": list(self.member_batch_keys),
            "affinity_pairs": [list(pair) for pair in self.affinity_pairs],
        }


@dataclass(frozen=True)
class BatchPlan:
    """System grouping decision attached to every commit receipt."""

    plan_id: str
    strategy: str
    coordinated: bool
    groups: tuple[GroupPlan, ...]
    rationale: tuple[str, ...]
    basis: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "strategy": self.strategy,
            "coordinated": self.coordinated,
            "groups": [g.to_dict() for g in self.groups],
            "rationale": list(self.rationale),
            "decision_basis": dict(self.basis),
        }


@dataclass(frozen=True)
class ScaleCheckReport:
    """Thousand-vat full-load latency and memory budget report."""

    vats: int
    samples_per_vat: int
    total_samples: int
    commits: int
    elapsed_ms: float
    p50_commit_ms: float
    p95_commit_ms: float
    max_commit_ms: float
    peak_memory_kib: float
    memory_limit_kib: float
    p95_limit_ms: float
    within_limits: bool
    all_groups_flushed: bool
    final_generation: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "vats": self.vats,
            "samples_per_vat": self.samples_per_vat,
            "total_samples": self.total_samples,
            "commits": self.commits,
            "elapsed_ms": self.elapsed_ms,
            "p50_commit_ms": self.p50_commit_ms,
            "p95_commit_ms": self.p95_commit_ms,
            "max_commit_ms": self.max_commit_ms,
            "peak_memory_kib": round(self.peak_memory_kib, 2),
            "memory_limit_kib": self.memory_limit_kib,
            "p95_limit_ms": self.p95_limit_ms,
            "within_limits": self.within_limits,
            "all_groups_flushed": self.all_groups_flushed,
            "final_generation": self.final_generation,
        }
