"""Data contracts for cross-batch gel syneresis drift gating and quarantine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class RecipeGenerationFenceError(ValueError):
    """Raised when a syneresis gate evaluation targets a stale recipe generation."""


@dataclass(frozen=True)
class SyneresisGateConfig:
    """Thresholds for outlier vat quarantine, drift detection, and softmax scaling."""

    quarantine_z_threshold: float = 3.5
    drift_tolerance: float = 0.45
    temperature_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.quarantine_z_threshold <= 0.0:
            raise ValueError("quarantine_z_threshold must be positive")
        if self.drift_tolerance < 0.0:
            raise ValueError("drift_tolerance must be non-negative")
        if self.temperature_scale <= 0.0:
            raise ValueError("temperature_scale must be positive")


@dataclass(frozen=True)
class VatSyneresisMetric:
    """Per-vat syneresis risk score, quarantine flag, and normalized quality weight."""

    vat_line: str
    sample_count: int
    mean_target: float
    dispersion: float
    bleed_index: float
    raw_logit: float
    quarantined: bool
    softmax_weight: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "vat_line": self.vat_line,
            "sample_count": self.sample_count,
            "mean_target": self.mean_target,
            "dispersion": self.dispersion,
            "bleed_index": self.bleed_index,
            "raw_logit": self.raw_logit,
            "quarantined": self.quarantined,
            "softmax_weight": self.softmax_weight,
        }


@dataclass(frozen=True)
class SyneresisGateReport:
    """Cross-batch syneresis quality evaluation and vat quarantine verdict."""

    generation: int
    batch_bleed_score: float
    baseline_bleed_score: float
    drift_delta: float
    drift_breached: bool
    all_quarantined: bool
    quarantined_vats: tuple[str, ...]
    vat_weights: dict[str, float]
    vat_metrics: tuple[VatSyneresisMetric, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "batch_bleed_score": self.batch_bleed_score,
            "baseline_bleed_score": self.baseline_bleed_score,
            "drift_delta": self.drift_delta,
            "drift_breached": self.drift_breached,
            "all_quarantined": self.all_quarantined,
            "quarantined_vats": list(self.quarantined_vats),
            "vat_weights": dict(self.vat_weights),
            "vat_metrics": [m.to_dict() for m in self.vat_metrics],
        }
