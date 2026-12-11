"""Intake sanitization, causal cutoff enforcement, and canonical sharding."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, Sequence

from alginate_gel_viscosity.kelp_vat_ingest.contracts import (
    CleanVatSample,
    IngestBatchResult,
    IngestConfig,
    IngestRejectionStats,
    VatTelemetryReading,
)


def compute_shard_id(vat_line: str, kelp_lot: str, num_shards: int) -> int:
    """Map (vat_line, kelp_lot) deterministically to a shard index."""
    if num_shards < 1:
        raise ValueError("num_shards must be >= 1")
    token = f"{vat_line.strip()}|{kelp_lot.strip()}".encode("utf-8")
    digest = hashlib.blake2b(token, digest_size=8).digest()
    return int.from_bytes(digest, "big") % num_shards


def compute_payload_hash(readings: Sequence[VatTelemetryReading]) -> str:
    """Compute a deterministic SHA-256 digest over a reading sequence."""
    canonical_rows = []
    for item in readings:
        canonical_rows.append(
            [
                item.vat_line.strip(),
                item.kelp_lot.strip(),
                int(item.sample_seq),
                repr(item.digest_ts),
                repr(item.digest_ph),
                repr(item.ca_mmol_l),
                repr(item.shear_rate_s1),
                repr(item.vat_temp_c),
                repr(item.viscosity_cp),
                bool(item.is_wash_pad),
                repr(item.sample_weight),
            ]
        )
    canonical_rows.sort()
    encoded = json.dumps(canonical_rows, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class KelpVatIngestService:
    """Validates raw kelp extraction readings into canonical shard-ready samples."""

    def __init__(self, config: IngestConfig | None = None) -> None:
        self._config = config or IngestConfig()

    @property
    def config(self) -> IngestConfig:
        """Return active ingest configuration."""
        return self._config

    def _is_all_finite(self, item: VatTelemetryReading) -> bool:
        numeric_fields = (
            item.digest_ts,
            item.digest_ph,
            item.ca_mmol_l,
            item.shear_rate_s1,
            item.vat_temp_c,
            item.viscosity_cp,
            item.sample_weight,
        )
        return all(isinstance(v, (int, float)) and math.isfinite(v) for v in numeric_fields)

    def _within_physical_bounds(self, item: VatTelemetryReading) -> bool:
        cfg = self._config
        if item.digest_ph < cfg.min_ph or item.digest_ph > cfg.max_ph:
            return False
        if item.ca_mmol_l < cfg.min_ca_mmol_l:
            return False
        if item.shear_rate_s1 < cfg.min_shear_rate_s1:
            return False
        if item.vat_temp_c < cfg.min_temp_c or item.vat_temp_c > cfg.max_temp_c:
            return False
        return True

    def ingest(
        self,
        readings: Iterable[VatTelemetryReading],
        cutoff_ts: float | None = None,
    ) -> IngestBatchResult:
        """Filter wash pads, non-finite inputs, and future timestamps into canonical order."""
        if cutoff_ts is not None and not math.isfinite(cutoff_ts):
            raise ValueError("cutoff_ts must be finite when provided")

        total_received = 0
        wash_pad_masked = 0
        non_finite_rejected = 0
        future_cutoff_dropped = 0
        out_of_range_rejected = 0

        candidates: list[CleanVatSample] = []

        for item in readings:
            total_received += 1

            # Isolate rinse/wash-water flush slots and zero/negative weight pads first
            if item.is_wash_pad:
                wash_pad_masked += 1
                continue

            if not self._is_all_finite(item):
                non_finite_rejected += 1
                continue

            if item.sample_weight <= 0.0:
                wash_pad_masked += 1
                continue

            if cutoff_ts is not None and item.digest_ts > cutoff_ts:
                future_cutoff_dropped += 1
                continue

            vat_line = item.vat_line.strip()
            kelp_lot = item.kelp_lot.strip()
            if not vat_line or not kelp_lot or not self._within_physical_bounds(item):
                out_of_range_rejected += 1
                continue

            key = (vat_line, kelp_lot, int(item.sample_seq))
            shard_id = compute_shard_id(vat_line, kelp_lot, self._config.num_shards)
            candidates.append(
                CleanVatSample(
                    canonical_key=key,
                    vat_line=vat_line,
                    kelp_lot=kelp_lot,
                    sample_seq=int(item.sample_seq),
                    shard_id=shard_id,
                    digest_ts=float(item.digest_ts),
                    features=(
                        float(item.digest_ph),
                        float(item.ca_mmol_l),
                        float(item.shear_rate_s1),
                        float(item.vat_temp_c),
                    ),
                    viscosity_cp=float(item.viscosity_cp),
                    sample_weight=float(item.sample_weight),
                )
            )

        # Deterministic sort independent of arrival permutation before deduplication
        candidates.sort(
            key=lambda s: (
                s.canonical_key,
                s.digest_ts,
                s.viscosity_cp,
                s.features,
                s.sample_weight,
            )
        )

        deduped: list[CleanVatSample] = []
        seen_keys: set[tuple[str, str, int]] = set()
        duplicate_keys_skipped = 0
        lot_counts: dict[str, int] = {}

        for sample in candidates:
            if sample.canonical_key in seen_keys:
                duplicate_keys_skipped += 1
                continue
            seen_keys.add(sample.canonical_key)
            deduped.append(sample)
            lot_counts[sample.kelp_lot] = lot_counts.get(sample.kelp_lot, 0) + 1

        stats = IngestRejectionStats(
            total_received=total_received,
            accepted=len(deduped),
            wash_pad_masked=wash_pad_masked,
            non_finite_rejected=non_finite_rejected,
            future_cutoff_dropped=future_cutoff_dropped,
            out_of_range_rejected=out_of_range_rejected,
            duplicate_keys_skipped=duplicate_keys_skipped,
        )
        return IngestBatchResult(
            samples=tuple(deduped),
            stats=stats,
            cutoff_ts=cutoff_ts,
            lot_counts=dict(sorted(lot_counts.items())),
        )

    def partition_by_shard(
        self,
        samples: Sequence[CleanVatSample],
    ) -> dict[int, tuple[CleanVatSample, ...]]:
        """Group canonical samples by deterministic shard_id."""
        buckets: dict[int, list[CleanVatSample]] = {
            idx: [] for idx in range(self._config.num_shards)
        }
        for sample in sorted(samples, key=lambda s: s.canonical_key):
            shard = sample.shard_id % self._config.num_shards
            buckets[shard].append(sample)
        return {shard: tuple(items) for shard, items in buckets.items() if items}

    def group_by_vat_line(
        self,
        samples: Sequence[CleanVatSample],
    ) -> dict[str, tuple[CleanVatSample, ...]]:
        """Group canonical samples by extraction reactor vat_line."""
        groups: dict[str, list[CleanVatSample]] = {}
        for sample in sorted(samples, key=lambda s: s.canonical_key):
            groups.setdefault(sample.vat_line, []).append(sample)
        return {vat: tuple(items) for vat, items in sorted(groups.items())}
