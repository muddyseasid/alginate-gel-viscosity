"""Unit tests for radix-bucketed pairwise Decimal(prec=28) folding and retraction."""

from __future__ import annotations

import random
import unittest

from alginate_gel_viscosity.calcify_shard_fold import (
    CalcifyFoldSummary,
    CalcifyShardFolder,
    ShardFoldConfig,
    empty_fold_summary,
)
from alginate_gel_viscosity.gel_rheology_norm import GelRheologyNormService
from alginate_gel_viscosity.kelp_vat_ingest import (
    KelpVatIngestService,
    VatTelemetryReading,
)


def _make_scaled(count: int = 24, seed: int = 77) -> tuple:
    rng = random.Random(seed)
    raw = [
        VatTelemetryReading(
            vat_line=f"VAT-{chr(65 + (i % 4))}",
            kelp_lot=f"KL-{(i // 6) + 1:02d}",
            sample_seq=i + 1,
            digest_ts=1700000000.0 + i * 10.0,
            digest_ph=round(9.2 + rng.uniform(0.0, 1.2), 4),
            ca_mmol_l=round(35.0 + rng.uniform(0.0, 15.0), 4),
            shear_rate_s1=round(20.0 + rng.uniform(0.0, 12.0), 4),
            vat_temp_c=round(48.0 + rng.uniform(0.0, 12.0), 4),
            viscosity_cp=round(580.0 + rng.uniform(0.0, 140.0), 4),
            sample_weight=round(rng.uniform(0.7, 1.5), 3),
        )
        for i in range(count)
    ]
    ingest = KelpVatIngestService()
    clean = ingest.ingest(raw).samples
    norm = GelRheologyNormService()
    scaler = norm.fit_scaler(clean, generation=0)
    return norm.transform_samples(clean, scaler)


class TestCalcifyShardFold(unittest.TestCase):
    """Verify bit-identical equivalence across batch sizes, shuffles, shards, and retractions."""

    def setUp(self) -> None:
        self.folder = CalcifyShardFolder(ShardFoldConfig(radix_buckets=16, decimal_prec=28))
        self.scaled = _make_scaled(24)

    def test_single_micro_full_batch_bit_identical(self) -> None:
        full = self.folder.fold_samples(self.scaled)
        singles = [self.folder.fold_samples([item]) for item in self.scaled]
        merged_single = self.folder.merge_summaries(singles)
        micros = [
            self.folder.fold_samples(self.scaled[i : i + 5])
            for i in range(0, len(self.scaled), 5)
        ]
        merged_micro = self.folder.merge_summaries(micros)
        self.assertEqual(full.fold_checksum, merged_single.fold_checksum)
        self.assertEqual(full.fold_checksum, merged_micro.fold_checksum)
        self.assertEqual(full, merged_single)
        self.assertEqual(full, merged_micro)

    def test_permutation_invariance_across_random_shuffles(self) -> None:
        ref = self.folder.fold_samples(self.scaled)
        for seed in (1, 2, 3, 99):
            perm = list(self.scaled)
            random.Random(seed).shuffle(perm)
            cand = self.folder.fold_samples(perm)
            self.assertEqual(cand.fold_checksum, ref.fold_checksum)
            self.assertEqual(cand.xtx_upper, ref.xtx_upper)
            self.assertEqual(cand.xty, ref.xty)

    def test_sharded_partition_merge_matches_full_fold(self) -> None:
        ref = self.folder.fold_samples(self.scaled)
        by_shard: dict[int, list] = {}
        for item in self.scaled:
            by_shard.setdefault(item.shard_id, []).append(item)
        parts = [self.folder.fold_samples(by_shard[k]) for k in sorted(by_shard)]
        merged = self.folder.merge_summaries(parts)
        self.assertEqual(merged.fold_checksum, ref.fold_checksum)
        self.assertEqual(merged.key_ring_hash, ref.key_ring_hash)

    def test_late_vat_retraction_restores_exact_checksum(self) -> None:
        lot_keep = [s for s in self.scaled if s.kelp_lot != "KL-02"]
        lot_drop = [s for s in self.scaled if s.kelp_lot == "KL-02"]
        full_fold = self.folder.fold_samples(self.scaled)
        expected_keep = self.folder.fold_samples(lot_keep)
        delta = self.folder.build_retraction_delta(lot_drop, reason="ca_dosing_fault")
        retracted = self.folder.apply_retraction(full_fold, delta)
        self.assertEqual(retracted.fold_checksum, expected_keep.fold_checksum)
        self.assertEqual(retracted.sample_count, expected_keep.sample_count)
        self.assertEqual(retracted.key_ring_hash, expected_keep.key_ring_hash)

    def test_retracting_more_than_present_raises(self) -> None:
        small = self.folder.fold_samples(self.scaled[:2])
        big_delta = self.folder.build_retraction_delta(self.scaled[:5])
        with self.assertRaises(ValueError):
            self.folder.apply_retraction(small, big_delta)

    def test_empty_fold_and_merge_identity(self) -> None:
        zero = empty_fold_summary()
        full = self.folder.fold_samples(self.scaled)
        self.assertEqual(self.folder.fold_samples([]).fold_checksum, zero.fold_checksum)
        self.assertEqual(self.folder.merge_summaries([zero, full, zero]).fold_checksum, full.fold_checksum)

    def test_fold_summary_serialization_roundtrip(self) -> None:
        full = self.folder.fold_samples(self.scaled)
        restored = CalcifyFoldSummary.from_dict(full.to_dict())
        self.assertEqual(full, restored)


if __name__ == "__main__":
    unittest.main()
