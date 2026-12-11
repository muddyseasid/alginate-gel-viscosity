"""Unit tests for SQLite WAL ledger, optimistic locks, idempotency, and JSON mirror."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from alginate_gel_viscosity.alginate_wal_ledger import (
    AlginateWalLedger,
    BatchKeyConflictError,
    LedgerConfig,
    OptimisticGenerationConflictError,
    RollbackError,
)


def _dummy_states(tag: str = "g0") -> tuple[dict, dict, dict]:
    return (
        {"weights": ["0", "0", "0", "0"], "bias": "0", "tag": tag},
        {"is_empty": False, "tag": tag},
        {"sample_count": 4, "fold_checksum": f"ck-{tag}"},
    )


class TestAlginateWalLedger(unittest.TestCase):
    """Verify WAL durability, optimistic generation lock, idempotency, retraction, rollback."""

    def test_wal_journal_mode_and_atomic_json_mirror(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "alginate.sqlite3"
            mirror_file = Path(tmp) / "mirror.json"
            ledger = AlginateWalLedger(
                LedgerConfig(db_path=str(db_file), mirror_path=str(mirror_file))
            )
            try:
                self.assertEqual(ledger.journal_mode, "wal")
                w0, s0, f0 = _dummy_states("g0")
                ledger.bootstrap_genesis(w0, s0, f0, syneresis_baseline=0.12)
                self.assertTrue(mirror_file.exists())
                doc = json.loads(mirror_file.read_text(encoding="utf-8"))
                self.assertEqual(doc["generation"], 0)
                self.assertEqual(doc["syneresis_baseline"], 0.12)
            finally:
                ledger.close()

    def test_idempotent_batch_key_replay_does_not_advance_generation(self) -> None:
        ledger = AlginateWalLedger(LedgerConfig(db_path=":memory:"))
        try:
            w0, s0, f0 = _dummy_states("g0")
            ledger.bootstrap_genesis(w0, s0, f0)
            w1, s1, f1 = _dummy_states("g1")
            res1 = ledger.commit_generation(
                batch_key="LOT-KEY-1", payload_hash="hash-aaa", kelp_lot="KL-01",
                sample_count=10, fold_checksum="ck-1", expected_generation=0,
                step_index=1, weights_state=w1, scaler_state=s1, fold_state=f1,
                syneresis_baseline=0.2,
            )
            res2 = ledger.commit_generation(
                batch_key="LOT-KEY-1", payload_hash="hash-aaa", kelp_lot="KL-01",
                sample_count=10, fold_checksum="ck-1", expected_generation=0,
                step_index=1, weights_state=w1, scaler_state=s1, fold_state=f1,
                syneresis_baseline=0.2,
            )
            self.assertFalse(res1.idempotent_replay)
            self.assertTrue(res2.idempotent_replay)
            self.assertEqual(res2.generation, 1)
            self.assertEqual(ledger.get_active_snapshot().generation, 1)
        finally:
            ledger.close()

    def test_batch_key_conflict_with_different_payload_rejected(self) -> None:
        ledger = AlginateWalLedger(LedgerConfig(db_path=":memory:"))
        try:
            w0, s0, f0 = _dummy_states("g0")
            ledger.bootstrap_genesis(w0, s0, f0)
            ledger.commit_generation(
                batch_key="LOT-KEY-1", payload_hash="hash-aaa", kelp_lot="KL-01",
                sample_count=10, fold_checksum="ck-1", expected_generation=0,
                step_index=1, weights_state=w0, scaler_state=s0, fold_state=f0,
                syneresis_baseline=0.2,
            )
            with self.assertRaises(BatchKeyConflictError):
                ledger.commit_generation(
                    batch_key="LOT-KEY-1", payload_hash="hash-DIFFERENT", kelp_lot="KL-01",
                    sample_count=10, fold_checksum="ck-2", expected_generation=1,
                    step_index=2, weights_state=w0, scaler_state=s0, fold_state=f0,
                    syneresis_baseline=0.2,
                )
        finally:
            ledger.close()

    def test_optimistic_generation_lock_rejects_stale_commit(self) -> None:
        ledger = AlginateWalLedger(LedgerConfig(db_path=":memory:"))
        try:
            w0, s0, f0 = _dummy_states("g0")
            ledger.bootstrap_genesis(w0, s0, f0)
            ledger.commit_generation(
                batch_key="B1", payload_hash="h1", kelp_lot="KL-01",
                sample_count=5, fold_checksum="ck1", expected_generation=0,
                step_index=1, weights_state=w0, scaler_state=s0, fold_state=f0,
                syneresis_baseline=0.1,
            )
            with self.assertRaises(OptimisticGenerationConflictError):
                ledger.commit_generation(
                    batch_key="B2", payload_hash="h2", kelp_lot="KL-02",
                    sample_count=5, fold_checksum="ck2", expected_generation=0,
                    step_index=2, weights_state=w0, scaler_state=s0, fold_state=f0,
                    syneresis_baseline=0.1,
                )
        finally:
            ledger.close()

    def test_late_vat_retraction_updates_receipt_and_audit_table(self) -> None:
        ledger = AlginateWalLedger(LedgerConfig(db_path=":memory:"))
        try:
            w0, s0, f0 = _dummy_states("g0")
            ledger.bootstrap_genesis(w0, s0, f0)
            ledger.commit_generation(
                batch_key="B1", payload_hash="h1", kelp_lot="KL-01",
                sample_count=5, fold_checksum="ck1", expected_generation=0,
                step_index=1, weights_state=w0, scaler_state=s0, fold_state=f0,
                syneresis_baseline=0.1,
            )
            ret = ledger.record_retraction(
                batch_key="B1", kelp_lot="KL-01", delta_checksum="delta-ck",
                reason="water_bleed_spike", expected_generation=1, step_index=1,
                weights_state=w0, scaler_state=s0, fold_state=f0, syneresis_baseline=0.1,
            )
            self.assertEqual(ret.generation, 2)
            self.assertEqual(ledger.list_receipts()[0].status, "RETRACTED")
            self.assertEqual(len(ledger.list_retractions()), 1)
            self.assertEqual(ledger.list_retractions()[0].reason, "water_bleed_spike")
        finally:
            ledger.close()

    def test_rollback_restores_generation_invalidates_receipts_and_updates_mirror(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mirror_file = Path(tmp) / "mirror.json"
            ledger = AlginateWalLedger(
                LedgerConfig(db_path=str(Path(tmp) / "db.sqlite3"), mirror_path=str(mirror_file))
            )
            try:
                w0, s0, f0 = _dummy_states("g0")
                w1, s1, f1 = _dummy_states("g1")
                w2, s2, f2 = _dummy_states("g2")
                ledger.bootstrap_genesis(w0, s0, f0, syneresis_baseline=0.1)
                ledger.commit_generation(
                    "B1", "h1", "KL-01", 5, "ck1", 0, 1, w1, s1, f1, 0.2
                )
                ledger.commit_generation(
                    "B2", "h2", "KL-02", 5, "ck2", 1, 2, w2, s2, f2, 0.3
                )
                rb = ledger.rollback_to_generation(1)
                self.assertEqual(rb.previous_generation, 2)
                self.assertEqual(rb.target_generation, 1)
                self.assertEqual(rb.rolled_back_receipts, 1)
                self.assertEqual(ledger.get_active_snapshot().weights_state["tag"], "g1")
                doc = json.loads(mirror_file.read_text(encoding="utf-8"))
                self.assertEqual(doc["generation"], 1)
            finally:
                ledger.close()

    def test_rollback_to_nonexistent_generation_raises(self) -> None:
        ledger = AlginateWalLedger(LedgerConfig(db_path=":memory:"))
        try:
            w0, s0, f0 = _dummy_states("g0")
            ledger.bootstrap_genesis(w0, s0, f0)
            with self.assertRaises(RollbackError):
                ledger.rollback_to_generation(99)
        finally:
            ledger.close()


if __name__ == "__main__":
    unittest.main()
