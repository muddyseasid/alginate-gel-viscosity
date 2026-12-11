"""End-to-end orchestration pipeline for sodium alginate gel viscosity control."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import threading
from typing import Any, Sequence

from alginate_gel_viscosity.alginate_wal_ledger import AlginateWalLedger, LedgerConfig
from alginate_gel_viscosity.batch_coordinator import (
    BatchCoordinator,
    BatchCoordinationConfig,
    BatchPlan,
    GroupPlan,
    ShardEnvelope,
)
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
    """Aggregate configuration across all alginate viscosity modules."""

    ingest: IngestConfig = field(default_factory=IngestConfig)
    rheology_norm: RheologyNormConfig = field(default_factory=RheologyNormConfig)
    shard_fold: ShardFoldConfig = field(default_factory=ShardFoldConfig)
    grad_accum: GradAccumConfig = field(default_factory=GradAccumConfig)
    syneresis_gate: SyneresisGateConfig = field(default_factory=SyneresisGateConfig)
    ledger: LedgerConfig = field(default_factory=LedgerConfig)
    batch_coordination: BatchCoordinationConfig = field(default_factory=BatchCoordinationConfig)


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
        batch_coordination=BatchCoordinationConfig(**raw.get("batch_coordination", {})),
    )


def _immediate_batch_plan(batch_key: str, accepted: int, vat_lines: Sequence[str],
                           kelp_lots: Sequence[str], stats: Any) -> BatchPlan:
    """Build the receipt plan for the legacy single-request commit path."""
    gp = GroupPlan(
        group_key=f"request::{batch_key}", strategy="immediate", action="committed",
        scope="request", vat_lines=tuple(sorted(set(vat_lines))),
        kelp_lots=tuple(sorted(set(kelp_lots))), ca_band="unknown",
        ca_mean=None, ca_min=None, ca_max=None, shard_index=None, shard_count_hint=None,
        seen_indices=(), seen_shards=1, expected_shards=None,
        sample_count_in_shard=accepted, pending_samples=accepted,
        reason_codes=("SINGLE_REQUEST_CANONICAL_COMMIT",),
        rationale=(
            "未携带分片组批标记：本次请求即一个完整入账窗口，直接执行 "
            "ingest→shift-invariant scaler→radix Decimal fold→L2 近端步→WAL 提交；"
            "回执权重就是该批 readings 的整批直算结果，与分片聚合路径共用同一条计算链。"
        ),
        member_batch_keys=(batch_key,),
    )
    return BatchPlan(
        plan_id="bp-imm-" + hashlib.sha256(batch_key.encode("utf-8")).hexdigest()[:20],
        strategy="immediate_commit", coordinated=False, groups=(gp,),
        rationale=("组批依据：单请求整批提交（immediate_commit），无需跨片等待；"
                   "幂等键 batch_key 与 payload_hash 保证重放不变。"),
        basis={
            "mode": "single_request", "batch_key": batch_key,
            "accepted_samples": accepted,
            "wash_pad_masked": getattr(stats, "wash_pad_masked", 0),
            "non_finite_rejected": getattr(stats, "non_finite_rejected", 0),
            "future_cutoff_dropped": getattr(stats, "future_cutoff_dropped", 0),
        },
    )


def _replay_batch_plan(batch_key: str, generation: int) -> BatchPlan:
    gp = GroupPlan(
        group_key=f"request::{batch_key}", strategy="idempotent_replay", action="replay",
        scope="request", vat_lines=(), kelp_lots=(), ca_band="unknown",
        ca_mean=None, ca_min=None, ca_max=None, shard_index=None, shard_count_hint=None,
        seen_indices=(), seen_shards=0, expected_shards=None,
        sample_count_in_shard=0, pending_samples=0,
        reason_codes=("IDEMPOTENT_REPLAY",),
        rationale=(
            f"batch_key={batch_key} 已以相同 payload_hash 在 generation {generation} 入账；"
            "按事务幂等契约原样返回原回执，不重复推进权重。"
        ),
    )
    return BatchPlan(
        plan_id=f"bp-replay-{generation:06d}", strategy="idempotent_replay",
        coordinated=False, groups=(gp,),
        rationale=("组批依据：幂等重放（identical batch_key + payload_hash），状态不变。"),
        basis={"mode": "idempotent_replay", "batch_key": batch_key, "generation": generation},
    )


def _isolated_empty_plan(batch_key: str, stats: Any) -> BatchPlan:
    gp = GroupPlan(
        group_key=f"__ignored__::{batch_key}", strategy="isolation", action="ignored",
        scope="isolated", vat_lines=(), kelp_lots=(), ca_band="unknown",
        ca_mean=None, ca_min=None, ca_max=None, shard_index=None, shard_count_hint=None,
        seen_indices=(), seen_shards=0, expected_shards=None,
        sample_count_in_shard=0, pending_samples=0,
        reason_codes=("EMPTY_PLACEHOLDER_ISOLATED",),
        rationale=(
            "请求内没有有效读数（空釜占位/wash pad、非正权重、非有限值、物理越界或 cutoff 丢弃）；"
            "空釜占位与过期/哨兵读数只审计不入账：不推进 generation，不改 scaler/fold/梯度/权重。"
        ),
    )
    return BatchPlan(
        plan_id="bp-empty-" + f"{stats.total_received:06d}", strategy="isolation",
        coordinated=False, groups=(gp,),
        rationale=("组批依据：accepted=0，执行占位隔离而不是空提交。"),
        basis={
            "mode": "empty_isolated", "batch_key": batch_key,
            "total_received": stats.total_received,
            "wash_pad_masked": stats.wash_pad_masked,
            "non_finite_rejected": stats.non_finite_rejected,
            "future_cutoff_dropped": stats.future_cutoff_dropped,
            "out_of_range_rejected": stats.out_of_range_rejected,
        },
    )


class AlginateViscosityPipeline:
    """Coordinates intake, scaling, folding, gradient steps, syneresis gate, and WAL."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self._config = config or PipelineConfig()
        # Serializes the whole read-compute-commit critical section so concurrent
        # shard deliveries through the threaded HTTP endpoint are processed in a
        # deterministic order instead of losing races to the ledger fence.
        self._commit_lock = threading.RLock()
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
        # Durable shard-group coordinator; recovers ACCUMULATING groups from the WAL.
        self.coordinator = BatchCoordinator(self)

    def _sync_modules(self, generation: int, snap: Any) -> None:
        self.norm.reset_for_generation(generation, RheologyScalerState.from_dict(snap.scaler_state))
        self.grad.rollback_to_generation(generation, PolymerWeightState.from_dict(snap.weights_state))
        self.gate.reset_to_generation(generation, snap.syneresis_baseline)
        self._accum_fold = CalcifyFoldSummary.from_dict(snap.fold_state)

    def close(self) -> None:
        """Close underlying SQLite ledger connection cleanly."""
        self.ledger.close()

    # ----------------------------------------------------------------- commit entry
    def commit_batch(
        self,
        batch_key: str,
        readings: Sequence[VatTelemetryReading],
        expected_generation: int | None = None,
        cutoff_ts: float | None = None,
        apply_step: bool = True,
        *,
        coordinate: bool = False,
        group_key: str | None = None,
        shard_index: int | None = None,
        shard_count: int | None = None,
        group_complete: bool | None = None,
        strategy: str | None = None,
        force_flush: bool = False,
    ) -> dict[str, Any]:
        """Run the deterministic pipeline and commit generation atomically.

        Coordination knobs route the payload through the durable shard-group
        coordinator; without them the call keeps the original single-request
        immediate-commit contract.
        """
        with self._commit_lock:
            return self._commit_locked(
                batch_key=batch_key,
                readings=readings,
                expected_generation=expected_generation,
                cutoff_ts=cutoff_ts,
                apply_step=apply_step,
                coordinate=coordinate,
                group_key=group_key,
                shard_index=shard_index,
                shard_count=shard_count,
                group_complete=group_complete,
                strategy=strategy,
                force_flush=force_flush,
            )

    def _commit_locked(
        self,
        batch_key: str,
        readings: Sequence[VatTelemetryReading],
        expected_generation: int | None,
        cutoff_ts: float | None,
        apply_step: bool,
        coordinate: bool,
        group_key: str | None,
        shard_index: int | None,
        shard_count: int | None,
        group_complete: bool | None,
        strategy: str | None,
        force_flush: bool,
    ) -> dict[str, Any]:
        payload_hash = compute_payload_hash(readings)
        coord_requested = (
            coordinate
            or group_key is not None
            or shard_index is not None
            or shard_count is not None
            or group_complete is not None
            or strategy is not None
            or force_flush
        )
        if coord_requested:
            envelope = ShardEnvelope(
                batch_key=batch_key,
                readings=readings,
                group_key=(group_key.strip() if isinstance(group_key, str) and group_key.strip() else group_key),
                shard_index=None if shard_index is None else int(shard_index),
                shard_count=None if shard_count is None else int(shard_count),
                group_complete=bool(group_complete),
                strategy=strategy,
                cutoff_ts=cutoff_ts,
                apply_step=apply_step,
                expected_generation=expected_generation,
                force_flush=force_flush,
            )
            return self.coordinator.submit(envelope)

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
                "batch_plan": _replay_batch_plan(batch_key, replay.generation).to_dict(),
                "batch_decision": _replay_batch_plan(batch_key, replay.generation).to_dict(),
            }

        ing = self.ingest.ingest(readings, cutoff_ts=cutoff_ts)
        active_gen = self.ledger.get_active_snapshot().generation
        exp_gen = active_gen if expected_generation is None else int(expected_generation)
        if expected_generation is not None and exp_gen != active_gen:
            # Mirror the ledger optimistic fence for empty payloads too, so stale
            # callers still receive 409 instead of a silent no-op.
            from alginate_gel_viscosity.alginate_wal_ledger import OptimisticGenerationConflictError

            raise OptimisticGenerationConflictError(
                f"expected generation {exp_gen}, active is {active_gen}"
            )

        if ing.stats.accepted == 0:
            # Placeholder-only / fully filtered submissions are audited but never
            # book a generation and never touch scaler/fold/gradient state.
            w = self.grad.snapshot_weights()
            return {
                "generation": active_gen,
                "idempotent_replay": False,
                "posted": False,
                "coordinated": False,
                "batch_key": batch_key,
                "accepted_samples": 0,
                "wash_pad_masked": ing.stats.wash_pad_masked,
                "non_finite_rejected": ing.stats.non_finite_rejected,
                "future_cutoff_dropped": ing.stats.future_cutoff_dropped,
                "out_of_range_rejected": ing.stats.out_of_range_rejected,
                "duplicate_keys_skipped": ing.stats.duplicate_keys_skipped,
                "fold_checksum": self._accum_fold.fold_checksum,
                "weights": list(w.weights),
                "bias": w.bias,
                "step_applied": False,
                "syneresis_gate": None,
                "batch_plan": _isolated_empty_plan(batch_key, ing.stats).to_dict(),
                "batch_decision": _isolated_empty_plan(batch_key, ing.stats).to_dict(),
            }

        vat_lines = sorted({s.vat_line for s in ing.samples})
        kelp_lots = sorted({s.kelp_lot for s in ing.samples})
        plan = _immediate_batch_plan(batch_key, ing.stats.accepted, vat_lines, kelp_lots, ing.stats)
        return self.canonical_commit(
            batch_key=batch_key,
            readings=readings,
            expected_generation=expected_generation,
            cutoff_ts=cutoff_ts,
            apply_step=apply_step,
            payload_hash=payload_hash,
            batch_plan=plan,
            ingest_result=ing,
        )

    def canonical_commit(
        self,
        batch_key: str,
        readings: Sequence[VatTelemetryReading],
        *,
        expected_generation: int | None = None,
        cutoff_ts: float | None = None,
        apply_step: bool = True,
        payload_hash: str | None = None,
        batch_plan: BatchPlan | None = None,
        ingest_result: Any | None = None,
    ) -> dict[str, Any]:
        """Run the shared canonical ingest→scale→fold→step→WAL chain.

        Both the single-request endpoint and the shard-group flush call this
        method, so aggregated shards are definitionally equivalent to a direct
        whole-batch calculation over the same readings and starting state.
        """
        if payload_hash is None:
            payload_hash = compute_payload_hash(readings)

        active_gen = self.ledger.get_active_snapshot().generation
        exp_gen = active_gen if expected_generation is None else int(expected_generation)

        ing = ingest_result if ingest_result is not None else self.ingest.ingest(
            readings, cutoff_ts=cutoff_ts
        )
        scaler = (
            self.norm.fit_scaler(ing.samples, generation=exp_gen)
            if (self.norm.active_scaler.is_empty and ing.samples)
            else self.norm.active_scaler
        )
        scaled = self.norm.transform_samples(ing.samples, scaler=scaler)
        batch_fold = self.folder.fold_samples(scaled)
        merged_fold = self.folder.merge_summaries([self._accum_fold, batch_fold])

        # Gate evaluation is per reactor vat with a vat-local normalization so a
        # high-calcium shard's scale cannot distort a low-calcium vat's bleed
        # score / quarantine decision. The booked regression fold/weights still
        # use the single canonical batch scaler above.
        vat_folds = self._vat_local_gate_folds(ing.samples)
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
        if batch_plan is None:
            batch_plan = _immediate_batch_plan(
                batch_key, ing.stats.accepted,
                sorted({s.vat_line for s in ing.samples}),
                sorted({s.kelp_lot for s in ing.samples}), ing.stats,
            )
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
            "batch_plan": batch_plan.to_dict(),
            "batch_decision": batch_plan.to_dict(),
            "rationale": list(batch_plan.rationale),
        }

    def _vat_local_gate_folds(self, samples: Sequence[Any]) -> dict[str, CalcifyFoldSummary]:
        """Fold each vat line with its own fitted scaler for fair cross-Ca gating."""
        groups = self.ingest.group_by_vat_line(samples)
        folds: dict[str, CalcifyFoldSummary] = {}
        for vat, items in groups.items():
            if not items:
                continue
            local_norm = GelRheologyNormService(self._config.rheology_norm)
            local_scaler = local_norm.fit_scaler(items, generation=0)
            scaled_items = local_norm.transform_samples(items, scaler=local_scaler)
            folds[vat] = self.folder.fold_samples(scaled_items)
        return folds

    # ------------------------------------------------------------- coordinator sugar
    def submit_shard(self, envelope: ShardEnvelope) -> dict[str, Any]:
        """Submit a :class:`ShardEnvelope` directly to the batch coordinator."""
        return self.coordinator.submit(envelope)

    def flush_batch_group(self, group_key: str) -> dict[str, Any]:
        """Flush one accumulated shard group by key."""
        return self.coordinator.flush_group(group_key)

    def drain_batch_groups(self) -> list[dict[str, Any]]:
        """Flush all accumulated groups in deterministic key order."""
        return self.coordinator.drain()

    def plan_batch(self, readings: Sequence[VatTelemetryReading], **kwargs: Any) -> dict[str, Any]:
        """Dry-run the grouping policy for a raw submission without persisting."""
        envelope = ShardEnvelope(readings=readings, batch_key=kwargs.pop("batch_key", "PLAN-DRYRUN"), **kwargs)
        ing = self.ingest.ingest(readings, cutoff_ts=envelope.cutoff_ts)
        plan = self.coordinator.planner.plan_envelope(
            envelope, ing, lambda gk: self.ledger.coord_get_group(gk)
        )
        return plan.to_dict()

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
        with self._commit_lock:
            return self._rollback_locked(target_generation)

    def _rollback_locked(self, target_generation: int) -> dict[str, Any]:
        rb = self.ledger.rollback_to_generation(target_generation)
        self._sync_modules(rb.target_generation, rb.restored_snapshot)
        self.coordinator.after_rollback(rb.target_generation)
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
            "batch_groups": self.coordinator.list_groups(),
            "recent_receipts": [r.to_dict() for r in self.ledger.list_receipts(limit=10)],
        }

    def run_parity_check(
        self, readings: Sequence[VatTelemetryReading], cutoff_ts: float | None = None
    ) -> SixModeParityReport:
        """Delegate six-mode parity audit to gel_parity_suite."""
        return self.parity.run_six_mode_parity(readings, cutoff_ts=cutoff_ts)
