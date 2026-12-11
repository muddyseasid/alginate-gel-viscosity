"""Unit tests for trimmed-anchor shift-invariant gel rheology normalization."""

from __future__ import annotations

from decimal import Decimal
import random
import unittest

from alginate_gel_viscosity.gel_rheology_norm import (
    GelRheologyNormService,
    RheologyNormConfig,
    ScalerGenerationError,
)
from alginate_gel_viscosity.kelp_vat_ingest import CleanVatSample


def _sample(
    seq: int,
    ph: float,
    ca: float,
    shear: float,
    temp: float,
    visc: float,
    weight: float = 1.0,
) -> CleanVatSample:
    return CleanVatSample(
        canonical_key=("VAT-A", "KL-01", seq),
        vat_line="VAT-A",
        kelp_lot="KL-01",
        sample_seq=seq,
        shard_id=0,
        digest_ts=1000.0 + seq,
        features=(ph, ca, shear, temp),
        viscosity_cp=visc,
        sample_weight=weight,
    )


class TestGelRheologyNorm(unittest.TestCase):
    """Verify shift-invariance, zero-variance/empty guards, and generation fencing."""

    def test_large_offset_shift_invariance_prevents_cancellation(self) -> None:
        base_deltas = [0.001, 0.002, 0.003, 0.004, 0.005, 0.006]
        low_samples = [
            _sample(i, 9.0 + d, 40.0 + d, 20.0 + d, 50.0 + d, 600.0 + d)
            for i, d in enumerate(base_deltas, start=1)
        ]
        shift = 1_000_000_000.0
        high_samples = [
            _sample(i, 9.0 + d, 40.0 + d, 20.0 + d, 50.0 + d, shift + 600.0 + d)
            for i, d in enumerate(base_deltas, start=1)
        ]
        svc_low = GelRheologyNormService()
        svc_high = GelRheologyNormService()
        s_low = svc_low.fit_scaler(low_samples, generation=0)
        s_high = svc_high.fit_scaler(high_samples, generation=0)

        self.assertEqual(s_low.target_stats.variance, s_high.target_stats.variance)
        self.assertEqual(s_low.target_stats.std, s_high.target_stats.std)
        t_low = svc_low.transform_samples(low_samples, s_low)
        t_high = svc_high.transform_samples(high_samples, s_high)
        self.assertEqual(
            [x.scaled_target for x in t_low],
            [x.scaled_target for x in t_high],
        )

    def test_zero_variance_constant_channel_safe_guard(self) -> None:
        samples = [
            _sample(1, 9.5, 42.0, 25.0, 55.0, 620.0),
            _sample(2, 9.5, 44.0, 25.0, 55.0, 620.0),
            _sample(3, 9.5, 46.0, 25.0, 55.0, 620.0),
        ]
        svc = GelRheologyNormService()
        scaler = svc.fit_scaler(samples, generation=0)
        self.assertTrue(scaler.feature_stats[0].is_constant)
        self.assertEqual(scaler.feature_stats[0].std, "1.0000000000")
        self.assertTrue(scaler.target_stats.is_constant)
        scaled = svc.transform_samples(samples, scaler)
        for row in scaled:
            self.assertEqual(Decimal(row.scaled_features[0]), Decimal(0))
            self.assertEqual(Decimal(row.scaled_target), Decimal(0))

    def test_empty_vat_batch_returns_safe_identity_scaler(self) -> None:
        svc = GelRheologyNormService()
        scaler = svc.fit_scaler([], generation=0)
        self.assertTrue(scaler.is_empty)
        self.assertEqual(scaler.sample_count, 0)
        self.assertEqual(svc.transform_samples([], scaler), ())

    def test_permutation_invariance_under_trimmed_anchor(self) -> None:
        samples = [
            _sample(i, 9.1 + i * 0.12, 38.0 + i * 1.1, 20.0 + i * 0.8, 50.0 + i * 0.5, 600.0 + i * 12.0)
            for i in range(1, 13)
        ]
        shuffled = list(samples)
        random.Random(1516).shuffle(shuffled)
        s1 = GelRheologyNormService().fit_scaler(samples, generation=0)
        s2 = GelRheologyNormService().fit_scaler(shuffled, generation=0)
        self.assertEqual(s1, s2)

    def test_trimmed_anchor_resists_single_extreme_outlier(self) -> None:
        samples = [
            _sample(i, 9.5 + i * 0.01, 40.0 + i * 0.1, 25.0 + i * 0.1, 55.0 + i * 0.1, 610.0 + i)
            for i in range(1, 10)
        ]
        samples.append(_sample(10, 9.5, 40.0, 25.0, 55.0, 50000.0))
        svc = GelRheologyNormService(RheologyNormConfig(trim_ratio=0.1))
        scaler = svc.fit_scaler(samples, generation=0)
        self.assertLess(Decimal(scaler.target_stats.anchor), Decimal("630"))

    def test_generation_fence_and_rollback_reset(self) -> None:
        svc = GelRheologyNormService()
        samples = [_sample(1, 9.5, 40.0, 25.0, 55.0, 610.0), _sample(2, 9.8, 43.0, 27.0, 57.0, 640.0)]
        s0 = svc.fit_scaler(samples, generation=0)
        svc.advance_generation(1)
        with self.assertRaises(ScalerGenerationError):
            svc.fit_scaler(samples, generation=0)
        restored = svc.reset_for_generation(0, s0)
        self.assertEqual(svc.active_generation, 0)
        self.assertEqual(restored.target_stats.mean, s0.target_stats.mean)

    def test_scaler_state_roundtrip_serialization(self) -> None:
        svc = GelRheologyNormService()
        samples = [_sample(1, 9.4, 41.0, 22.0, 52.0, 605.0), _sample(2, 9.9, 45.0, 28.0, 58.0, 660.0)]
        scaler = svc.fit_scaler(samples, generation=0)
        rebuilt = type(scaler).from_dict(scaler.to_dict())
        self.assertEqual(scaler, rebuilt)


if __name__ == "__main__":
    unittest.main()
