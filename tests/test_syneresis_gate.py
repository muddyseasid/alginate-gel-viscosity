"""Unit tests for cross-batch gel syneresis drift gate and safe softmax weighting."""

from __future__ import annotations

import math
import unittest

from alginate_gel_viscosity.calcify_shard_fold import (
    CalcifyShardFolder,
    empty_fold_summary,
)
from alginate_gel_viscosity.gel_rheology_norm import ScaledVatSample
from alginate_gel_viscosity.syneresis_gate import (
    RecipeGenerationFenceError,
    SyneresisGateConfig,
    SyneresisGateService,
    safe_shifted_softmax,
)


def _fold_for_vat(vat: str, target_vals: list[float], feat_shift: float = 0.0):
    folder = CalcifyShardFolder()
    items = [
        ScaledVatSample(
            canonical_key=(vat, "KL-01", idx + 1),
            vat_line=vat,
            kelp_lot="KL-01",
            shard_id=0,
            scaled_features=(
                f"{feat_shift:.10f}",
                f"{feat_shift:.10f}",
                "0.0000000000",
                "0.0000000000",
            ),
            scaled_target=f"{val:.10f}",
            sample_weight="1.0000000000",
            raw_viscosity_cp=600.0 + val * 10.0,
        )
        for idx, val in enumerate(target_vals)
    ]
    return folder.fold_samples(items)


class TestSyneresisGate(unittest.TestCase):
    """Verify overflow-safe softmax, outlier quarantine, drift gate, and fencing."""

    def test_shifted_softmax_handles_extreme_positive_and_negative_logits(self) -> None:
        high_w = safe_shifted_softmax({"VAT-A": 1200.0, "VAT-B": 1199.0, "VAT-C": -1000.0})
        low_w = safe_shifted_softmax({"VAT-A": -1200.0, "VAT-B": -1201.0, "VAT-C": -1500.0})
        self.assertAlmostEqual(sum(high_w.values()), 1.0, places=9)
        self.assertAlmostEqual(sum(low_w.values()), 1.0, places=9)
        self.assertAlmostEqual(high_w["VAT-A"], low_w["VAT-A"], places=9)
        self.assertTrue(all(math.isfinite(v) for v in high_w.values()))
        self.assertEqual(high_w["VAT-C"], 0.0)

    def test_degraded_outlier_vat_is_quarantined_with_zero_weight(self) -> None:
        svc = SyneresisGateService(SyneresisGateConfig(quarantine_z_threshold=3.0))
        folds = {
            "VAT-A": _fold_for_vat("VAT-A", [0.1, 0.2, 0.15]),
            "VAT-B": _fold_for_vat("VAT-B", [0.12, 0.18, 0.14]),
            "VAT-C": _fold_for_vat("VAT-C", [0.11, 0.16, 0.13]),
            "VAT-BAD": _fold_for_vat("VAT-BAD", [8.5, 9.2, 8.9], feat_shift=4.0),
        }
        rep = svc.evaluate_vat_folds(folds, expected_generation=0)
        self.assertIn("VAT-BAD", rep.quarantined_vats)
        self.assertEqual(rep.vat_weights["VAT-BAD"], 0.0)
        healthy_sum = rep.vat_weights["VAT-A"] + rep.vat_weights["VAT-B"] + rep.vat_weights["VAT-C"]
        self.assertAlmostEqual(healthy_sum, 1.0, places=9)
        self.assertFalse(rep.all_quarantined)

    def test_all_vats_quarantined_fallback_is_safe(self) -> None:
        svc = SyneresisGateService(SyneresisGateConfig(quarantine_z_threshold=1.5))
        folds = {
            "VAT-1": _fold_for_vat("VAT-1", [5.0, 5.5]),
            "VAT-2": _fold_for_vat("VAT-2", [6.0, 6.2]),
        }
        rep = svc.evaluate_vat_folds(folds, expected_generation=0)
        self.assertTrue(rep.all_quarantined)
        self.assertEqual(rep.vat_weights["VAT-1"], 0.0)
        self.assertEqual(rep.vat_weights["VAT-2"], 0.0)
        self.assertTrue(math.isfinite(rep.batch_bleed_score))

    def test_cross_batch_syneresis_drift_detection(self) -> None:
        svc = SyneresisGateService(SyneresisGateConfig(drift_tolerance=0.4, quarantine_z_threshold=5.0))
        base_folds = {"VAT-A": _fold_for_vat("VAT-A", [0.1, 0.15, 0.12])}
        rep0 = svc.evaluate_vat_folds(base_folds, expected_generation=0)
        self.assertFalse(rep0.drift_breached)
        svc.advance_generation(1, rep0.baseline_bleed_score)

        drifted_folds = {"VAT-A": _fold_for_vat("VAT-A", [1.4, 1.6, 1.5])}
        rep1 = svc.evaluate_vat_folds(drifted_folds, expected_generation=1)
        self.assertTrue(rep1.drift_breached)
        self.assertGreater(rep1.drift_delta, 0.4)

    def test_recipe_generation_fencing_and_rollback_reset(self) -> None:
        svc = SyneresisGateService(SyneresisGateConfig(quarantine_z_threshold=2.0))
        folds = {"VAT-X": _fold_for_vat("VAT-X", [4.5, 4.8])}
        svc.evaluate_vat_folds(folds, expected_generation=0)
        self.assertEqual(svc.quarantined_vats, ("VAT-X",))
        svc.advance_generation(2, 0.25)

        with self.assertRaises(RecipeGenerationFenceError):
            svc.evaluate_vat_folds(folds, expected_generation=1)

        svc.reset_to_generation(1, 0.18)
        self.assertEqual(svc.active_generation, 1)
        self.assertEqual(svc.baseline_bleed_score, 0.18)
        self.assertEqual(svc.quarantined_vats, ())

    def test_empty_vat_folds_handled_without_error(self) -> None:
        svc = SyneresisGateService()
        rep = svc.evaluate_vat_folds({"VAT-EMPTY": empty_fold_summary()}, expected_generation=0)
        self.assertEqual(rep.vat_weights, {})
        self.assertFalse(rep.drift_breached)

    def test_non_finite_logit_rejected(self) -> None:
        with self.assertRaises(ValueError):
            safe_shifted_softmax({"VAT-A": math.nan})


if __name__ == "__main__":
    unittest.main()
