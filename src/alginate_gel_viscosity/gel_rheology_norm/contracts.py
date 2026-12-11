"""Data contracts for shift-invariant gel rheology normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FEATURE_NAMES: tuple[str, str, str, str] = (
    "digest_ph",
    "ca_mmol_l",
    "shear_rate_s1",
    "vat_temp_c",
)


class ScalerGenerationError(ValueError):
    """Raised when a scaling operation uses a stale recipe generation."""


@dataclass(frozen=True)
class RheologyNormConfig:
    """Configuration for trimmed-anchor shift-invariant scaling."""

    trim_ratio: float = 0.1
    min_variance_eps: str = "1e-18"
    quantize_digits: int = 10
    decimal_prec: int = 28

    def __post_init__(self) -> None:
        if not (0.0 <= self.trim_ratio < 0.45):
            raise ValueError("trim_ratio must lie in [0.0, 0.45)")
        if self.quantize_digits < 4 or self.quantize_digits > 14:
            raise ValueError("quantize_digits must lie in [4, 14]")
        if self.decimal_prec < 24:
            raise ValueError("decimal_prec must be >= 24")


@dataclass(frozen=True)
class ChannelScaleStats:
    """Exact Decimal normalization parameters for one telemetry channel."""

    channel_name: str
    anchor: str
    mean: str
    variance: str
    std: str
    is_constant: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel_name": self.channel_name,
            "anchor": self.anchor,
            "mean": self.mean,
            "variance": self.variance,
            "std": self.std,
            "is_constant": self.is_constant,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ChannelScaleStats:
        return cls(
            channel_name=str(raw["channel_name"]),
            anchor=str(raw["anchor"]),
            mean=str(raw["mean"]),
            variance=str(raw["variance"]),
            std=str(raw["std"]),
            is_constant=bool(raw["is_constant"]),
        )


@dataclass(frozen=True)
class RheologyScalerState:
    """Immutable fitted normalization snapshot bound to a ledger generation."""

    generation: int
    sample_count: int
    total_weight: str
    is_empty: bool
    feature_stats: tuple[ChannelScaleStats, ...]
    target_stats: ChannelScaleStats

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "sample_count": self.sample_count,
            "total_weight": self.total_weight,
            "is_empty": self.is_empty,
            "feature_stats": [s.to_dict() for s in self.feature_stats],
            "target_stats": self.target_stats.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RheologyScalerState:
        return cls(
            generation=int(raw["generation"]),
            sample_count=int(raw["sample_count"]),
            total_weight=str(raw["total_weight"]),
            is_empty=bool(raw["is_empty"]),
            feature_stats=tuple(
                ChannelScaleStats.from_dict(item) for item in raw["feature_stats"]
            ),
            target_stats=ChannelScaleStats.from_dict(raw["target_stats"]),
        )


@dataclass(frozen=True)
class ScaledVatSample:
    """Canonical vat sample with quantized high-precision scaled features and label."""

    canonical_key: tuple[str, str, int]
    vat_line: str
    kelp_lot: str
    shard_id: int
    scaled_features: tuple[str, str, str, str]
    scaled_target: str
    sample_weight: str
    raw_viscosity_cp: float
