"""Unit tests for L2-proximal micro-batch gradient accumulation and fencing."""

from __future__ import annotations

from decimal import Decimal
import unittest

from alginate_gel_viscosity.calcify_shard_fold import CalcifyShardFolder, empty_fold_summary
from alginate_gel_viscosity.gel_rheology_norm import GelRheologyNormService
from alginate_gel_viscosity.kelp_vat_ingest import (
    KelpVatIngestService,
    VatTelemetryReading,
)
from alginate_gel_viscosity.polymer_grad_accum import (
    GenerationFenceError,
    GradAccumConfig,
    PolymerGradAccumService,
    PolymerWeightState,
)


def _build_scaled(count: int = 16) -> tuple:
    raw = [
        VatTelemetryReading(
            vat_line=f"VAT-{'A' if i % 2 == 0 else 'B'}",
            kelp_lot="KL-01",
            sample_seq=i + 1,
            digest_ts=1700000000.0 + i * 5.0,
            digest_ph=9.2 + i * 0.06,
            ca_mmol_l=38.0 + i * 0.7,
            shear_rate_s1=22.0 + (i % 5) * 2.5,
            vat_temp_c=50.0 + (i % 4) * 1.8,
            viscosity_cp=600.0 + i * 9.5,
            sample_weight=1.0 + (i % 3) * 0.1,
        )
        for i in range(count)
    ]
    clean = KelpVatIngestService().ingest(raw).samples
    norm = GelRheologyNormService()
    scaler = norm.fit_scaler(clean, generation=0)
    return norm.transform_samples(clean, scaler)


class TestPolymerGradAccum(unittest.TestCase):
    """Verify micro-batch gradient equivalence, clipping, damping, and rollback wipe."""

    def setUp(self) -> None:
        self.folder = CalcifyShardFolder()
        self.scaled = _build_scaled(16)

    def test_single_micro_full_gradient_step_bit_identical(self) -> None:
        full_svc = PolymerGradAccumService()
        full_svc.stage_fold(self.folder.fold_samples(self.scaled), expected_generation=0)
        full_step = full_svc.apply_proximal_step(expected_generation=0)

        micro_svc = PolymerGradAccumService()
        for idx in range(0, len(self.scaled), 3):
            part = self.folder.fold_samples(self.scaled[idx : idx + 3])
            micro_svc.stage_fold(part, expected_generation=0)
        micro_step = micro_svc.apply_proximal_step(expected_generation=0)

        single_svc = PolymerGradAccumService()
        for item in self.scaled:
            single_svc.stage_fold(self.folder.fold_samples([item]), expected_generation=0)
        single_step = single_svc.apply_proximal_step(expected_generation=0)

        self.assertEqual(full_step.weights, micro_step.weights)
        self.assertEqual(full_step.weights, single_step.weights)
        self.assertEqual(full_step.bias, micro_step.bias)
        self.assertEqual(full_step.bias, single_step.bias)

    def test_gradient_norm_clipping_bounds_extreme_updates(self) -> None:
        cfg = GradAccumConfig(base_lr="0.1", l2_lambda="0.01", max_grad_norm="0.25")
        svc = PolymerGradAccumService(cfg)
        svc.stage_fold(self.folder.fold_samples(self.scaled), expected_generation=0)
        rep = svc.apply_proximal_step(expected_generation=0)
        self.assertTrue(rep.was_clipped)
        self.assertEqual(Decimal(rep.clipped_grad_norm), Decimal("0.25"))

    def test_thermal_damping_reduces_effective_lr_over_steps(self) -> None:
        svc = PolymerGradAccumService(GradAccumConfig(base_lr="0.1", thermal_damping="0.2"))
        fold = self.folder.fold_samples(self.scaled)
        svc.stage_fold(fold, expected_generation=0)
        rep1 = svc.apply_proximal_step(expected_generation=0)
        svc.stage_fold(fold, expected_generation=0)
        rep2 = svc.apply_proximal_step(expected_generation=0)
        self.assertGreater(Decimal(rep1.effective_lr), Decimal(rep2.effective_lr))
        self.assertEqual(rep2.step_index, 2)

    def test_generation_fencing_blocks_stale_stage_and_step(self) -> None:
        svc = PolymerGradAccumService()
        fold = self.folder.fold_samples(self.scaled)
        svc.advance_generation(2)
        with self.assertRaises(GenerationFenceError):
            svc.stage_fold(fold, expected_generation=1)
        with self.assertRaises(GenerationFenceError):
            svc.apply_proximal_step(expected_generation=1)

    def test_rollback_wipes_staged_gradient_buffers_completely(self) -> None:
        svc = PolymerGradAccumService()
        fold_a = self.folder.fold_samples(self.scaled[:8])
        fold_b = self.folder.fold_samples(self.scaled[8:])
        svc.stage_fold(fold_a, expected_generation=0)
        svc.apply_proximal_step(expected_generation=0)
        snap_gen1 = svc.snapshot_weights()
        svc.advance_generation(1)

        # Stage uncommitted micro-batch on generation 1 then roll back
        svc.stage_fold(fold_b, expected_generation=1)
        self.assertEqual(svc.staged_buffer().staged_samples, 8)
        svc.rollback_to_generation(0, snap_gen1)
        buf = svc.staged_buffer()
        self.assertEqual(buf.staged_samples, 0)
        self.assertEqual(Decimal(buf.staged_weight), Decimal(0))
        self.assertEqual(svc.active_generation, 0)
        self.assertEqual(svc.snapshot_weights().weights, snap_gen1.weights)

    def test_empty_staged_step_is_safe_noop(self) -> None:
        svc = PolymerGradAccumService()
        svc.stage_fold(empty_fold_summary(), expected_generation=0)
        rep = svc.apply_proximal_step(expected_generation=0)
        self.assertEqual(rep.applied_samples, 0)
        self.assertEqual(svc.step_index, 0)

    def test_weight_state_roundtrip_and_prediction(self) -> None:
        svc = PolymerGradAccumService()
        svc.stage_fold(self.folder.fold_samples(self.scaled), expected_generation=0)
        svc.apply_proximal_step(expected_generation=0)
        snap = svc.snapshot_weights()
        rebuilt = PolymerWeightState.from_dict(snap.to_dict())
        self.assertEqual(snap, rebuilt)
        pred = svc.predict_scaled(self.scaled[0].scaled_features)
        self.assertTrue(Decimal(pred).is_finite())


if __name__ == "__main__":
    unittest.main()
