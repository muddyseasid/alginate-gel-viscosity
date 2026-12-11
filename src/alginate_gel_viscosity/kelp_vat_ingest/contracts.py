"""Data contracts for kelp extraction and CaCl2 gelation telemetry intake."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class IngestConfig:
    """Physical intake thresholds and deterministic sharding parameters."""

    num_shards: int = 4
    min_ph: float = 5.5
    max_ph: float = 14.0
    min_ca_mmol_l: float = 0.0
    min_shear_rate_s1: float = 0.0
    min_temp_c: float = 0.0
    max_temp_c: float = 110.0

    def __post_init__(self) -> None:
        if self.num_shards < 1:
            raise ValueError("num_shards must be >= 1")
        if self.min_ph >= self.max_ph:
            raise ValueError("min_ph must be strictly less than max_ph")
        if self.min_temp_c >= self.max_temp_c:
            raise ValueError("min_temp_c must be strictly less than max_temp_c")


@dataclass(frozen=True)
class VatTelemetryReading:
    """Raw reactor sensor sample from alkaline kelp digestion and gelation."""

    vat_line: str
    kelp_lot: str
    sample_seq: int
    digest_ts: float
    digest_ph: float
    ca_mmol_l: float
    shear_rate_s1: float
    vat_temp_c: float
    viscosity_cp: float
    is_wash_pad: bool = False
    sample_weight: float = 1.0

    def canonical_key(self) -> tuple[str, str, int]:
        """Return canonical ordering key (vat_line, kelp_lot, sample_seq)."""
        return (self.vat_line.strip(), self.kelp_lot.strip(), int(self.sample_seq))

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> VatTelemetryReading:
        """Build a reading from a JSON-compatible dictionary."""
        return cls(
            vat_line=str(raw["vat_line"]),
            kelp_lot=str(raw["kelp_lot"]),
            sample_seq=int(raw["sample_seq"]),
            digest_ts=float(raw["digest_ts"]),
            digest_ph=float(raw["digest_ph"]),
            ca_mmol_l=float(raw["ca_mmol_l"]),
            shear_rate_s1=float(raw["shear_rate_s1"]),
            vat_temp_c=float(raw["vat_temp_c"]),
            viscosity_cp=float(raw["viscosity_cp"]),
            is_wash_pad=bool(raw.get("is_wash_pad", False)),
            sample_weight=float(raw.get("sample_weight", 1.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize reading to a plain dictionary."""
        return {
            "vat_line": self.vat_line,
            "kelp_lot": self.kelp_lot,
            "sample_seq": self.sample_seq,
            "digest_ts": self.digest_ts,
            "digest_ph": self.digest_ph,
            "ca_mmol_l": self.ca_mmol_l,
            "shear_rate_s1": self.shear_rate_s1,
            "vat_temp_c": self.vat_temp_c,
            "viscosity_cp": self.viscosity_cp,
            "is_wash_pad": self.is_wash_pad,
            "sample_weight": self.sample_weight,
        }


@dataclass(frozen=True)
class CleanVatSample:
    """Validated, causally filtered, and shard-assigned reactor telemetry item."""

    canonical_key: tuple[str, str, int]
    vat_line: str
    kelp_lot: str
    sample_seq: int
    shard_id: int
    digest_ts: float
    features: tuple[float, float, float, float]
    viscosity_cp: float
    sample_weight: float


@dataclass(frozen=True)
class IngestRejectionStats:
    """Auditable counts of accepted and filtered raw sensor readings."""

    total_received: int
    accepted: int
    wash_pad_masked: int
    non_finite_rejected: int
    future_cutoff_dropped: int
    out_of_range_rejected: int
    duplicate_keys_skipped: int


@dataclass(frozen=True)
class IngestBatchResult:
    """Canonical ingestion output with per-lot acceptance breakdown."""

    samples: tuple[CleanVatSample, ...]
    stats: IngestRejectionStats
    cutoff_ts: float | None
    lot_counts: dict[str, int]
