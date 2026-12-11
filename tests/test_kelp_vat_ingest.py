"""Unit tests for kelp_vat_ingest intake guards, causal cutoff, and sharding."""

from __future__ import annotations

import math
import random
import unittest

from alginate_gel_viscosity.kelp_vat_ingest import (
    IngestConfig,
    KelpVatIngestService,
    VatTelemetryReading,
    compute_payload_hash,
    compute_shard_id,
)


def _reading(
    vat: str = "VAT-A",
    lot: str = "KL-01",
    seq: int = 1,
    ts: float = 1000.0,
    ph: float = 9.8,
    ca: float = 42.0,
    shear: float = 25.0,
    temp: float = 55.0,
    visc: float = 640.0,
    pad: bool = False,
    weight: float = 1.0,
) -> VatTelemetryReading:
    return VatTelemetryReading(
        vat_line=vat,
        kelp_lot=lot,
        sample_seq=seq,
        digest_ts=ts,
        digest_ph=ph,
        ca_mmol_l=ca,
        shear_rate_s1=shear,
        vat_temp_c=temp,
        viscosity_cp=visc,
        is_wash_pad=pad,
        sample_weight=weight,
    )


class TestKelpVatIngest(unittest.TestCase):
    """Verify intake sanitization, padding isolation, and causal cutoff."""

    def setUp(self) -> None:
        self.svc = KelpVatIngestService(IngestConfig(num_shards=4))

    def test_wash_water_padding_and_zero_weight_isolated(self) -> None:
        rows = [
            _reading(seq=1, visc=620.0),
            _reading(seq=2, visc=9999.0, pad=True),
            _reading(seq=3, visc=8888.0, weight=0.0),
            _reading(seq=4, visc=650.0, weight=1.2),
        ]
        res = self.svc.ingest(rows)
        self.assertEqual(res.stats.accepted, 2)
        self.assertEqual(res.stats.wash_pad_masked, 2)
        self.assertEqual([s.sample_seq for s in res.samples], [1, 4])

    def test_non_finite_sentinels_rejected(self) -> None:
        rows = [
            _reading(seq=1, ph=math.nan),
            _reading(seq=2, ca=math.inf),
            _reading(seq=3, visc=-math.inf),
            _reading(seq=4, temp=52.0),
        ]
        res = self.svc.ingest(rows)
        self.assertEqual(res.stats.non_finite_rejected, 3)
        self.assertEqual(res.stats.accepted, 1)
        self.assertEqual(res.samples[0].sample_seq, 4)

    def test_causal_digestion_lot_cutoff_prevents_future_leakage(self) -> None:
        rows = [
            _reading(seq=1, ts=1000.0, visc=600.0),
            _reading(seq=2, ts=1050.0, visc=620.0),
            _reading(seq=3, ts=1050.1, visc=950.0),
            _reading(seq=4, ts=1200.0, visc=980.0),
        ]
        res = self.svc.ingest(rows, cutoff_ts=1050.0)
        self.assertEqual(res.stats.future_cutoff_dropped, 2)
        self.assertEqual([s.sample_seq for s in res.samples], [1, 2])

    def test_canonical_sorting_and_deduplication_permutation_invariant(self) -> None:
        rows = [
            _reading(vat="VAT-B", lot="KL-02", seq=2, visc=610.0),
            _reading(vat="VAT-A", lot="KL-01", seq=1, visc=620.0),
            _reading(vat="VAT-A", lot="KL-01", seq=1, visc=625.0),
            _reading(vat="VAT-A", lot="KL-02", seq=1, visc=630.0),
        ]
        shuffled = list(rows)
        random.Random(42).shuffle(shuffled)
        r1 = self.svc.ingest(rows)
        r2 = self.svc.ingest(shuffled)
        self.assertEqual(r1.samples, r2.samples)
        self.assertEqual(r1.stats.duplicate_keys_skipped, 1)
        self.assertEqual(compute_payload_hash(rows), compute_payload_hash(shuffled))

    def test_physical_bounds_reject_invalid_reactor_readings(self) -> None:
        rows = [
            _reading(seq=1, ph=2.0),
            _reading(seq=2, ca=-5.0),
            _reading(seq=3, temp=140.0),
            _reading(seq=4, ph=10.2, ca=44.0, temp=58.0),
        ]
        res = self.svc.ingest(rows)
        self.assertEqual(res.stats.out_of_range_rejected, 3)
        self.assertEqual(res.stats.accepted, 1)

    def test_deterministic_shard_partitioning_and_vat_grouping(self) -> None:
        rows = [
            _reading(vat="VAT-A", lot="KL-01", seq=1),
            _reading(vat="VAT-B", lot="KL-02", seq=2),
            _reading(vat="VAT-A", lot="KL-01", seq=3),
        ]
        res = self.svc.ingest(rows)
        shards = self.svc.partition_by_shard(res.samples)
        self.assertEqual(sum(len(v) for v in shards.values()), 3)
        expected_shard = compute_shard_id("VAT-A", "KL-01", 4)
        self.assertEqual(res.samples[0].shard_id, expected_shard)
        vats = self.svc.group_by_vat_line(res.samples)
        self.assertEqual(list(vats.keys()), ["VAT-A", "VAT-B"])
        self.assertEqual(len(vats["VAT-A"]), 2)

    def test_non_finite_cutoff_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.svc.ingest([_reading()], cutoff_ts=math.inf)


if __name__ == "__main__":
    unittest.main()
