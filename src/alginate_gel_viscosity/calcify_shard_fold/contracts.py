"""Data contracts for radix-bucketed Decimal shard folding and retraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

UPPER_TRI_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 0),
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 1),
    (1, 2),
    (1, 3),
    (2, 2),
    (2, 3),
    (3, 3),
)


@dataclass(frozen=True)
class ShardFoldConfig:
    """Precision and radix-bucketing settings for deterministic folding."""

    radix_buckets: int = 16
    decimal_prec: int = 28
    output_quantize: str = "1e-12"

    def __post_init__(self) -> None:
        if self.radix_buckets not in (4, 8, 16, 32, 64):
            raise ValueError("radix_buckets must be a power of two in {4, 8, 16, 32, 64}")
        if self.decimal_prec < 28:
            raise ValueError("decimal_prec must be >= 28")


@dataclass(frozen=True)
class CalcifyFoldSummary:
    """Exact additive sufficient statistics for gel viscosity micro-batches."""

    sample_count: int
    total_weight: str
    feature_sum: tuple[str, str, str, str]
    feature_sq_sum: tuple[str, str, str, str]
    xtx_upper: tuple[str, ...]
    xty: tuple[str, str, str, str]
    target_sum: str
    target_sq_sum: str
    key_ring_hash: str
    fold_checksum: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "total_weight": self.total_weight,
            "feature_sum": list(self.feature_sum),
            "feature_sq_sum": list(self.feature_sq_sum),
            "xtx_upper": list(self.xtx_upper),
            "xty": list(self.xty),
            "target_sum": self.target_sum,
            "target_sq_sum": self.target_sq_sum,
            "key_ring_hash": self.key_ring_hash,
            "fold_checksum": self.fold_checksum,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CalcifyFoldSummary:
        f_sum = raw["feature_sum"]
        f_sq = raw["feature_sq_sum"]
        xty = raw["xty"]
        return cls(
            sample_count=int(raw["sample_count"]),
            total_weight=str(raw["total_weight"]),
            feature_sum=(str(f_sum[0]), str(f_sum[1]), str(f_sum[2]), str(f_sum[3])),
            feature_sq_sum=(str(f_sq[0]), str(f_sq[1]), str(f_sq[2]), str(f_sq[3])),
            xtx_upper=tuple(str(v) for v in raw["xtx_upper"]),
            xty=(str(xty[0]), str(xty[1]), str(xty[2]), str(xty[3])),
            target_sum=str(raw["target_sum"]),
            target_sq_sum=str(raw["target_sq_sum"]),
            key_ring_hash=str(raw["key_ring_hash"]),
            fold_checksum=str(raw["fold_checksum"]),
        )


@dataclass(frozen=True)
class RetractionDelta:
    """Signed retraction payload removing late-invalidated vat lots."""

    retracted_count: int
    retracted_weight: str
    delta_summary: CalcifyFoldSummary
    reason: str
