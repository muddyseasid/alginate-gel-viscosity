"""End-to-end orchestration pipeline for sodium alginate gel viscosity control."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Sequence

from alginate_gel_viscosity.alginate_wal_ledger import AlginateWalLedger, LedgerConfig
from alginate_gel_viscosity.calcify_shard_fold import (
    CalcifyFoldSummary,
    CalcifyShardFolder,
    ShardFoldConfig,
    empty_fold_summary,
)
from alginate_gel_viscosity.gel_parity_suite import GelParitySuiteService, SixModeParityReport
from alginate_gel_viscosity.gel_rheology_norm import (
    GelRheologyNormService,
    RheologyNormConfig,
    RheologyScalerState,
    empty_scaler_state,
)
from alginate_gel_viscosity.kelp_vat_ingest import (
    IngestConfig,
    KelpVatIngestService,
    VatTelemetryReading,
    compute_payload_hash,
)
from alginate_gel_viscosity.polymer_grad_accum import (
    GradAccumConfig,
    PolymerGradAccumService,
    PolymerWeightState,
    initial_weight_state,
)
from alginate_gel_viscosity.syneresis_gate import SyneresisGateConfig, SyneresisGateService


@dataclass(frozen=True)
class PipelineConfig:
    """Aggregate configuration across all seven alginate viscosity modules."""

    ingest: IngestConfig = field(default_factory=IngestConfig)
    rheology_norm: RheologyNormConfig = field(default_factory=RheologyNormConfig)
    shard_fold: ShardFoldConfig = field(default_factory=ShardFoldConfig)
    grad_accum: GradAccumConfig = field(default_factory=GradAccumConfig)
    syneresis_gate: SyneresisGateConfig = field(default_factory=SyneresisGateConfig)
    ledger: LedgerConfig = field(default_factory=LedgerConfig)


def load_default_config(config_path: str | Path | None = None) -> PipelineConfig:
    """Load pipeline configuration from defaults.json when available."""
    path = (
        Path(config_path)
        if config_path is not None
        else Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    )
    if not path.exists():
        return PipelineConfig()
    raw = json.loads(path.read_text(encoding="utf-8"))
    return PipelineConfig(
        ingest=IngestConfig(**raw.get("ingest", {})),
        rheology_norm=RheologyNormConfig(**raw.get("rheology_norm", {})),
        shard_fold=ShardFoldConfig(**raw.get("shard_fold", {})),
        grad_accum=GradAccumConfig(**raw.get("grad_accum", {})),
        syneresis_gate=SyneresisGateConfig(**raw.get("syneresis_gate", {})),
        ledger=LedgerConfig(**raw.get("ledger", {})),
    )


class AlginateViscosityPipeline:
    """Coordinates intake, scaling, folding, gradient steps, syneresis gate, and WAL."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self._config = config or PipelineConfig()
        self.ingest = KelpVatIngestService(self._config.ingest)
        self.norm = GelRheologyNormService(self._config.rheology_norm)
        self.folder = CalcifyShardFolder(self._config.shard_fold)
        self.grad = PolymerGradAccumService(self._config.grad_accum)
        self.gate = SyneresisGateService(self._config.syneresis_gate)
        self.ledger = AlginateWalLedger(self._config.ledger)
        self.parity = GelParitySuiteService()

        snap = self.ledger.bootstrap_genesis(
            initial_weight_state(0).to_dict(),
            empty_scaler_state(0).to_dict(),
            empty_fold_summary(self._config.shard_fold.output_quantize).to_dict(),
        )
        self._sync_modules(snap.generation, snap)

    def _sync_modules(self, generation: int, snap: Any) -> None:
        self.norm.reset_for_generation(generation, RheologyScalerState.from_dict(snap.scaler_state))
        self.grad.rollback_to_generation(generation, PolymerWeightState.from_dict(snap.weights_state))
        self.gate.reset_to_generation(generation, snap.syneresis_baseline)
        self._accum_fold = CalcifyFoldSummary.from_dict(snap.fold_state)

    def close(self) -> None:
        """Close underlying SQLite ledger connection cleanly."""
        self.ledger.close()

    def commit_batch(
        self,
        batch_key: str,
        readings: Sequence[VatTelemetryReading],
        expected_generation: int | None = None,
        cutoff_ts: float | None = None,
        apply_step: bool = True,
    ) -> dict[str, Any]:
        """Run full deterministic pipeline and commit generation atomically."""
        payload_hash = compute_payload_hash(readings)
        replay = self.ledger.inspect_batch_key(batch_key, payload_hash)
        if replay is not None:
            snap = self.ledger.get_snapshot(replay.generation)
            return {
                "generation": replay.generation,
                "idempotent_replay": True,
                "batch_key": batch_key,
                "fold_checksum": replay.fold_checksum,
                "sample_count": replay.sample_count,
                "weights": snap.weights_state["weights"],
                "bias": snap.weights_state["bias"],
            }

        active_gen = self.ledger.get_active_snapshot().generation
        exp_gen = active_gen if expected_generation is None else int(expected_generation)

        ing = self.ingest.ingest(readings, cutoff_ts=cutoff_ts)
        scaler = (
            self.norm.fit_scaler(ing.samples, generation=exp_gen)
            if (self.norm.active_scaler.is_empty and ing.samples)
            else self.norm.active_scaler
        )
        scaled = self.norm.transform_samples(ing.samples, scaler=scaler)
        batch_fold = self.folder.fold_samples(scaled)
        merged_fold = self.folder.merge_summaries([self._accum_fold, batch_fold])

        vat_folds = {
            vat: self.folder.fold_samples(self.norm.transform_samples(items, scaler=scaler))
            for vat, items in self.ingest.group_by_vat_line(ing.samples).items()
        }
        gate_rep = self.gate.evaluate_vat_folds(vat_folds, expected_generation=exp_gen)

        self.grad.stage_fold(batch_fold, expected_generation=exp_gen)
        step_rep = self.grad.apply_proximal_step(expected_generation=exp_gen) if apply_step else None

        primary_lot = next(iter(ing.lot_counts.keys()), "EMPTY-LOT")
        res = self.ledger.commit_generation(
            batch_key, payload_hash, primary_lot, batch_fold.sample_count, merged_fold.fold_checksum,
            exp_gen, self.grad.step_index, self.grad.snapshot_weights().to_dict(),
            scaler.to_dict(), merged_fold.to_dict(), gate_rep.baseline_bleed_score,
        )
        self._accum_fold = merged_fold
        self.norm.advance_generation(res.generation)
        self.grad.advance_generation(res.generation)
        self.gate.advance_generation(res.generation, gate_rep.baseline_bleed_score)

        w_snap = self.grad.snapshot_weights()
        return {
            "generation": res.generation,
            "idempotent_replay": res.idempotent_replay,
            "batch_key": batch_key,
            "accepted_samples": ing.stats.accepted,
            "wash_pad_masked": ing.stats.wash_pad_masked,
            "non_finite_rejected": ing.stats.non_finite_rejected,
            "future_cutoff_dropped": ing.stats.future_cutoff_dropped,
            "fold_checksum": merged_fold.fold_checksum,
            "weights": list(w_snap.weights),
            "bias": w_snap.bias,
            "step_applied": step_rep is not None,
            "syneresis_gate": gate_rep.to_dict(),
        }

    def retract_vat_batch(
        self,
        batch_key: str,
        retracted_readings: Sequence[VatTelemetryReading],
        reason: str = "late_vat_retraction",
    ) -> dict[str, Any]:
        """Subtract a late-invalidated vat batch and commit retraction generation."""
        active_gen = self.ledger.get_active_snapshot().generation
        clean = self.ingest.ingest(retracted_readings).samples
        delta = self.folder.build_retraction_delta(
            self.norm.transform_samples(clean, scaler=self.norm.active_scaler), reason=reason
        )
        updated = self.folder.apply_retraction(self._accum_fold, delta)
        lot = clean[0].kelp_lot if clean else "UNKNOWN-LOT"
        res = self.ledger.record_retraction(
            batch_key, lot, delta.delta_summary.fold_checksum, reason, active_gen,
            self.grad.step_index, self.grad.snapshot_weights().to_dict(),
            self.norm.active_scaler.to_dict(), updated.to_dict(), self.gate.baseline_bleed_score,
        )
        self._accum_fold = updated
        self.norm.advance_generation(res.generation)
        self.grad.advance_generation(res.generation)
        self.gate.advance_generation(res.generation)
        return {
            "generation": res.generation,
            "retracted_count": delta.retracted_count,
            "fold_checksum": updated.fold_checksum,
            "reason": reason,
        }

    def rollback(self, target_generation: int) -> dict[str, Any]:
        """Roll back WAL ledger and atomically fence scaler, gradient, and gate states."""
        rb = self.ledger.rollback_to_generation(target_generation)
        self._sync_modules(rb.target_generation, rb.restored_snapshot)
        w = self.grad.snapshot_weights()
        return {
            "previous_generation": rb.previous_generation,
            "target_generation": rb.target_generation,
            "rolled_back_receipts": rb.rolled_back_receipts,
            "fold_checksum": self._accum_fold.fold_checksum,
            "staged_samples_after_wipe": self.grad.staged_buffer().staged_samples,
            "weights": list(w.weights),
            "bias": w.bias,
        }

    def get_state(self) -> dict[str, Any]:
        """Return active generation state, weights, quarantine info, and ledger receipts."""
        snap = self.ledger.get_active_snapshot()
        w = self.grad.snapshot_weights()
        return {
            "generation": snap.generation,
            "step_index": snap.step_index,
            "journal_mode": self.ledger.journal_mode,
            "fold_checksum": self._accum_fold.fold_checksum,
            "total_samples": self._accum_fold.sample_count,
            "weights": list(w.weights),
            "bias": w.bias,
            "staged_samples": self.grad.staged_buffer().staged_samples,
            "quarantined_vats": list(self.gate.quarantined_vats),
            "syneresis_baseline": self.gate.baseline_bleed_score,
            "recent_receipts": [r.to_dict() for r in self.ledger.list_receipts(limit=10)],
        }

    def run_parity_check(
        self, readings: Sequence[VatTelemetryReading], cutoff_ts: float | None = None
    ) -> SixModeParityReport:
        """Delegate six-mode parity audit to gel_parity_suite."""
        return self.parity.run_six_mode_parity(readings, cutoff_ts=cutoff_ts)
