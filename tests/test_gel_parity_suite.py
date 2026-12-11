"""Unit tests for six-mode parity suite, fault replay, and O(N) memory benchmark."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from alginate_gel_viscosity.gel_parity_suite import (
    GelParitySuiteService,
    generate_synthetic_vat_batch,
)


class TestGelParitySuite(unittest.TestCase):
    """Verify six-mode parity, shift parity, fault replay, and bounded-memory benchmark."""

    def setUp(self) -> None:
        self.suite = GelParitySuiteService()

    def test_six_mode_parity_bit_identical(self) -> None:
        readings = generate_synthetic_vat_batch(count=32, seed=1516)
        report = self.suite.run_six_mode_parity(readings, micro_batch_size=5, num_shards=4)
        self.assertTrue(report.all_bit_identical)
        self.assertEqual(len(report.outcomes), 6)
        modes = {o.mode for o in report.outcomes}
        self.assertEqual(modes, {"full", "single", "micro", "shuffled", "sharded", "padded"})
        for outcome in report.outcomes:
            self.assertTrue(outcome.matches_reference)
            self.assertEqual(outcome.max_abs_diff, "0")
            self.assertEqual(outcome.fold_checksum, report.reference_checksum)

    def test_six_mode_parity_holds_under_high_offset_viscosity_readings(self) -> None:
        shifted = generate_synthetic_vat_batch(count=24, seed=91, offset_shift=1_000_000_000.0)
        report = self.suite.run_six_mode_parity(shifted, micro_batch_size=4)
        self.assertTrue(report.all_bit_identical)

    def test_six_mode_parity_respects_causal_cutoff_timestamp(self) -> None:
        readings = generate_synthetic_vat_batch(count=30, seed=55, base_ts=1700000000.0)
        cutoff = 1700000000.0 + 19 * 15.0
        report = self.suite.run_six_mode_parity(readings, cutoff_ts=cutoff)
        self.assertTrue(report.all_bit_identical)
        self.assertEqual(report.outcomes[0].sample_count, 20)

    def test_fault_replay_passes_all_invariants_in_memory(self) -> None:
        report = self.suite.run_fault_replay(db_path=":memory:")
        self.assertTrue(report.passed)
        self.assertTrue(report.six_mode_parity_ok)
        self.assertTrue(report.idempotent_replay_ok)
        self.assertTrue(report.conflict_rejected_ok)
        self.assertTrue(report.retraction_exact_ok)
        self.assertTrue(report.rollback_fenced_ok)
        self.assertTrue(report.staged_wipe_ok)

    def test_fault_replay_with_wal_file_and_json_mirror(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "replay.sqlite3")
            mirror_path = str(Path(tmp) / "replay_mirror.json")
            report = self.suite.run_fault_replay(db_path=db_path, mirror_path=mirror_path)
            self.assertTrue(report.passed)
            self.assertTrue(Path(mirror_path).exists())

    def test_bounded_memory_benchmark_reports_metrics(self) -> None:
        report = self.suite.run_bounded_memory_benchmark(items=80, batches=8, seed=1516)
        self.assertEqual(report.items_processed, 80)
        self.assertEqual(report.batches, 8)
        self.assertGreater(report.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(report.p95_batch_ms, 0.0)
        self.assertGreater(report.peak_memory_kib, 0.0)
        self.assertLess(report.peak_memory_kib, 16384.0)

    def test_benchmark_invalid_arguments_raise(self) -> None:
        with self.assertRaises(ValueError):
            self.suite.run_bounded_memory_benchmark(items=0, batches=5)


if __name__ == "__main__":
    unittest.main()
