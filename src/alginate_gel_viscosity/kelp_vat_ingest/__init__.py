"""Kelp extraction and calcium-crosslinking vat telemetry ingestion."""

from alginate_gel_viscosity.kelp_vat_ingest.contracts import (
    CleanVatSample,
    IngestBatchResult,
    IngestConfig,
    IngestRejectionStats,
    VatTelemetryReading,
)
from alginate_gel_viscosity.kelp_vat_ingest.service import (
    KelpVatIngestService,
    compute_payload_hash,
    compute_shard_id,
)

__all__ = [
    "CleanVatSample",
    "IngestBatchResult",
    "IngestConfig",
    "IngestRejectionStats",
    "KelpVatIngestService",
    "VatTelemetryReading",
    "compute_payload_hash",
    "compute_shard_id",
]
