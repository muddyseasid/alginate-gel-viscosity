"""Six-mode parity verifier, fault-replay harness, and bounded-memory benchmark."""

from __future__ import annotations

from decimal import Decimal
import math
import random
import time
import tracemalloc
from typing import Sequence

from alginate_gel_viscosity.alginate_wal_ledger import (
    AlginateWalLedger, BatchKeyConflictError, LedgerConfig,
)
from alginate_gel_viscosity.calcify_shard_fold import (
    CalcifyFoldSummary, CalcifyShardFolder, empty_fold_summary,
)
from alginate_gel_viscosity.gel_parity_suite.contracts import (
    BenchmarkReport, FaultReplayReport, ModeParityOutcome, SixModeParityReport,
)
from alginate_gel_viscosity.gel_rheology_norm import (
    GelRheologyNormService, RheologyScalerState, empty_scaler_state,
)
from alginate_gel_viscosity.kelp_vat_ingest import (
    IngestConfig, KelpVatIngestService, VatTelemetryReading, compute_payload_hash,
)
from alginate_gel_viscosity.polymer_grad_accum import (
    GenerationFenceError, PolymerGradAccumService, PolymerWeightState, initial_weight_state,
)
from alginate_gel_viscosity.syneresis_gate import RecipeGenerationFenceError, SyneresisGateService

_VAT_LINES = ("VAT-A", "VAT-B", "VAT-C", "VAT-D")


def generate_synthetic_vat_batch(
    count: int = 48, seed: int = 1516, include_wash_pads: bool = False,
    offset_shift: float = 0.0, base_ts: float = 1700000000.0, lot_prefix: str = "KL-2026",
) -> list[VatTelemetryReading]:
    """Generate deterministic sodium-alginate extraction and gelation readings."""
    rng = random.Random(seed)
    rows: list[VatTelemetryReading] = []
    for idx in range(count):
        vat = _VAT_LINES[idx % len(_VAT_LINES)]
        lot = f"{lot_prefix}-{(idx // 12) + 1:02d}"
        ph, ca = round(9.6 + rng.uniform(-0.8, 0.9), 4), round(42.0 + rng.uniform(-8.0, 12.0), 4)
        shear, temp = round(25.0 + rng.uniform(-6.0, 14.0), 4), round(54.0 + rng.uniform(-5.0, 7.0), 4)
        visc = round(
            620.0 + 28.5 * (ph - 9.5) + 9.4 * (ca - 40.0) - 4.2 * (shear - 25.0)
            - 3.1 * (temp - 55.0) + rng.uniform(-8.0, 8.0) + offset_shift, 4,
        )
        rows.append(VatTelemetryReading(vat, lot, idx + 1, base_ts + idx * 15.0, ph, ca, shear, temp, visc, False, round(rng.uniform(0.8, 1.4), 3)))
        if include_wash_pads and idx % 8 == 0:
            rows.append(VatTelemetryReading(vat, lot, 90000 + idx, base_ts + idx * 15.0 + 1.0, 7.0, 0.1, 1.0, 20.0, 1.0, True, 0.0))
    return rows


class GelParitySuiteService:
    """Executes six-mode numerical parity, fault-replay, and O(N) memory checks."""

    def _run_chunks(
        self, chunks: Sequence[Sequence[VatTelemetryReading]], scaler: RheologyScalerState,
        ingest: KelpVatIngestService, norm: GelRheologyNormService,
        folder: CalcifyShardFolder, cutoff_ts: float | None,
    ) -> tuple[CalcifyFoldSummary, tuple[str, str, str, str], str]:
        grad = PolymerGradAccumService()
        parts: list[CalcifyFoldSummary] = []
        for chunk in chunks:
            clean = ingest.ingest(chunk, cutoff_ts=cutoff_ts).samples
            part = folder.fold_samples(norm.transform_samples(clean, scaler=scaler))
            parts.append(part)
            grad.stage_fold(part, expected_generation=0)
        step = grad.apply_proximal_step(expected_generation=0)
        return folder.merge_summaries(parts), step.weights, step.bias

    def _max_diff(self, rw: tuple[str, str, str, str], rb: str, cw: tuple[str, str, str, str], cb: str) -> str:
        worst = max([abs(Decimal(a) - Decimal(b)) for a, b in zip(rw, cw)] + [abs(Decimal(rb) - Decimal(cb))])
        return "0" if worst == 0 else format(worst, "f")

    def run_six_mode_parity(
        self, readings: Sequence[VatTelemetryReading], cutoff_ts: float | None = None,
        micro_batch_size: int = 5, num_shards: int = 4, seed: int = 1516,
    ) -> SixModeParityReport:
        """Verify bit-identical folds and proximal weights across six execution modes."""
        ingest, norm, folder = KelpVatIngestService(IngestConfig(num_shards=num_shards)), GelRheologyNormService(), CalcifyShardFolder()
        clean_full = ingest.ingest(readings, cutoff_ts=cutoff_ts).samples
        ref_scaler = norm.fit_scaler(clean_full, generation=0)

        full_r = self._run_chunks([readings], ref_scaler, ingest, norm, folder, cutoff_ts)
        single_r = self._run_chunks([[r] for r in readings], ref_scaler, ingest, norm, folder, cutoff_ts)
        sz = max(1, micro_batch_size)
        micro_r = self._run_chunks([readings[i : i + sz] for i in range(0, len(readings), sz)], ref_scaler, ingest, norm, folder, cutoff_ts)

        shuffled = list(readings)
        random.Random(seed).shuffle(shuffled)
        shuf_scaler = GelRheologyNormService().fit_scaler(ingest.ingest(shuffled, cutoff_ts=cutoff_ts).samples, 0)
        shuf_r = self._run_chunks([shuffled], shuf_scaler, ingest, norm, folder, cutoff_ts)

        shards = ingest.partition_by_shard(clean_full)
        s_grad, s_folds = PolymerGradAccumService(), []
        for sid in sorted(shards):
            sf = folder.fold_samples(norm.transform_samples(shards[sid], scaler=ref_scaler))
            s_folds.append(sf)
            s_grad.stage_fold(sf, expected_generation=0)
        s_step = s_grad.apply_proximal_step(expected_generation=0)
        shard_r = (folder.merge_summaries(s_folds), s_step.weights, s_step.bias)

        eff_cut = max((r.digest_ts for r in readings), default=1700000000.0) if cutoff_ts is None else cutoff_ts
        padded = list(readings) + [
            VatTelemetryReading("VAT-PAD", "KL-W", 99901, eff_cut - 1.0, 9.5, 30.0, 20.0, 45.0, 500.0, True, 0.0),
            VatTelemetryReading("VAT-NAN", "KL-N", 99902, eff_cut - 1.0, math.nan, 30.0, 20.0, 45.0, 500.0),
            VatTelemetryReading("VAT-FUT", "KL-F", 99903, eff_cut + 600.0, 10.1, 45.0, 22.0, 52.0, 999.0),
        ]
        pad_scaler = GelRheologyNormService().fit_scaler(ingest.ingest(padded, cutoff_ts=eff_cut).samples, 0)
        pad_r = self._run_chunks([padded], pad_scaler, ingest, norm, folder, eff_cut)

        ref_fold, ref_w, ref_b = full_r
        outcomes = tuple(
            ModeParityOutcome(
                name, f.sample_count, f.fold_checksum, w, b,
                diff := self._max_diff(ref_w, ref_b, w, b),
                f.fold_checksum == ref_fold.fold_checksum and w == ref_w and b == ref_b and diff == "0",
            )
            for name, (f, w, b) in [
                ("full", full_r), ("single", single_r), ("micro", micro_r),
                ("shuffled", shuf_r), ("sharded", shard_r), ("padded", pad_r),
            ]
        )
        return SixModeParityReport(all(o.matches_reference for o in outcomes), ref_fold.fold_checksum, ref_w, ref_b, outcomes)

    def run_fault_replay(self, db_path: str = ":memory:", mirror_path: str | None = None) -> FaultReplayReport:
        """Exercise six-mode parity, idempotency, late retraction, and rollback fencing."""
        lot_a = generate_synthetic_vat_batch(count=16, seed=1516, lot_prefix="KL-A")
        lot_b = generate_synthetic_vat_batch(count=12, seed=1517, base_ts=1700010000.0, lot_prefix="KL-B")
        parity = self.run_six_mode_parity(lot_a + lot_b)

        ingest, norm, folder = KelpVatIngestService(), GelRheologyNormService(), CalcifyShardFolder()
        grad, gate = PolymerGradAccumService(), SyneresisGateService()
        ledger = AlginateWalLedger(LedgerConfig(db_path=db_path, mirror_path=mirror_path))
        try:
            ledger.bootstrap_genesis(initial_weight_state(0).to_dict(), empty_scaler_state(0).to_dict(), empty_fold_summary().to_dict())
            clean_a = ingest.ingest(lot_a).samples
            scaler_a = norm.fit_scaler(clean_a, generation=0)
            fold_a = folder.fold_samples(norm.transform_samples(clean_a, scaler=scaler_a))
            grad.stage_fold(fold_a, expected_generation=0)
            grad.apply_proximal_step(expected_generation=0)
            gate_a = gate.evaluate_vat_folds({"VAT-ALL": fold_a}, expected_generation=0)
            hash_a, w_d, s_d, f_d = compute_payload_hash(lot_a), grad.snapshot_weights().to_dict(), scaler_a.to_dict(), fold_a.to_dict()

            r1 = ledger.commit_generation("B-A", hash_a, "KL-A-01", fold_a.sample_count, fold_a.fold_checksum, 0, grad.step_index, w_d, s_d, f_d, gate_a.baseline_bleed_score)
            norm.advance_generation(r1.generation); grad.advance_generation(r1.generation); gate.advance_generation(r1.generation, gate_a.baseline_bleed_score)

            rep = ledger.commit_generation("B-A", hash_a, "KL-A-01", fold_a.sample_count, fold_a.fold_checksum, 0, grad.step_index, w_d, s_d, f_d, gate_a.baseline_bleed_score)
            idem_ok = rep.idempotent_replay and rep.generation == 1

            conflict_ok = False
            try:
                ledger.commit_generation("B-A", compute_payload_hash(lot_b), "KL-B-01", len(lot_b), "bad", 1, 1, w_d, s_d, f_d, gate_a.baseline_bleed_score)
            except BatchKeyConflictError:
                conflict_ok = True

            scaled_b = norm.transform_samples(ingest.ingest(lot_b).samples, scaler=scaler_a)
            fold_b = folder.fold_samples(scaled_b)
            fold_ab = folder.merge_summaries([fold_a, fold_b])
            ret_ok = folder.apply_retraction(fold_ab, folder.build_retraction_delta(scaled_b)).fold_checksum == fold_a.fold_checksum

            grad.stage_fold(fold_b, expected_generation=1)
            r2 = ledger.commit_generation("B-B", compute_payload_hash(lot_b), "KL-B-01", fold_b.sample_count, fold_ab.fold_checksum, 1, grad.step_index, grad.snapshot_weights().to_dict(), s_d, fold_ab.to_dict(), gate_a.baseline_bleed_score)
            norm.advance_generation(r2.generation); grad.advance_generation(r2.generation); gate.advance_generation(r2.generation)

            rb = ledger.rollback_to_generation(1)
            snap = rb.restored_snapshot
            norm.reset_for_generation(1, RheologyScalerState.from_dict(snap.scaler_state))
            grad.rollback_to_generation(1, PolymerWeightState.from_dict(snap.weights_state))
            gate.reset_to_generation(1, snap.syneresis_baseline)
            wipe_ok = grad.staged_buffer().staged_samples == 0

            fenced_g, fenced_s = False, False
            try:
                grad.stage_fold(fold_b, expected_generation=2)
            except GenerationFenceError:
                fenced_g = True
            try:
                gate.evaluate_vat_folds({"VAT-ALL": fold_b}, expected_generation=2)
            except RecipeGenerationFenceError:
                fenced_s = True
            rb_ok = rb.target_generation == 1 and fenced_g and fenced_s

            return FaultReplayReport(
                all([parity.all_bit_identical, idem_ok, conflict_ok, ret_ok, rb_ok, wipe_ok]),
                parity.all_bit_identical, idem_ok, conflict_ok, ret_ok, rb_ok, wipe_ok,
                {"reference_checksum": parity.reference_checksum, "rolled_back_receipts": rb.rolled_back_receipts, "active_generation": ledger.get_active_snapshot().generation},
            )
        finally:
            ledger.close()

    def run_bounded_memory_benchmark(self, items: int = 400, batches: int = 20, seed: int = 1516) -> BenchmarkReport:
        """Measure streaming micro-batch throughput, P95 latency, and tracemalloc peak KiB."""
        if items < 1 or batches < 1:
            raise ValueError("items and batches must be >= 1")
        per_batch = max(1, items // batches)
        ingest, norm, folder, grad = KelpVatIngestService(), GelRheologyNormService(), CalcifyShardFolder(), PolymerGradAccumService()
        scaler = norm.fit_scaler(ingest.ingest(generate_synthetic_vat_batch(min(24, per_batch), seed)).samples, 0)

        tracemalloc.start()
        latencies, accum, processed, t0 = [], empty_fold_summary(), 0, time.perf_counter()
        for b in range(batches):
            bt = time.perf_counter()
            clean = ingest.ingest(generate_synthetic_vat_batch(per_batch, seed + b + 1, base_ts=1700000000.0 + b * 1000.0, lot_prefix=f"KL-BM{b:03d}")).samples
            part = folder.fold_samples(norm.transform_samples(clean, scaler=scaler))
            accum = folder.merge_summaries([accum, part])
            grad.stage_fold(part, expected_generation=0)
            grad.apply_proximal_step(expected_generation=0)
            processed += len(clean)
            latencies.append((time.perf_counter() - bt) * 1000.0)
        elapsed_s = max(time.perf_counter() - t0, 1e-9)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        latencies.sort()
        p95 = latencies[min(len(latencies) - 1, max(0, int(math.ceil(0.95 * len(latencies))) - 1))]
        return BenchmarkReport(
            processed, batches, round(elapsed_s * 1000.0, 3), round(processed / elapsed_s, 2),
            round(p95, 3), round(peak_bytes / 1024.0, 2), accum.fold_checksum,
        )
