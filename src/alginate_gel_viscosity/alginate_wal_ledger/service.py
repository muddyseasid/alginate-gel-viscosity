"""SQLite WAL transactional ledger and crash-safe atomic JSON mirror."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
from typing import Any, Iterator

from alginate_gel_viscosity.alginate_wal_ledger.contracts import (
    BatchKeyConflictError,
    CommitLedgerResult,
    GenerationSnapshot,
    LedgerConfig,
    OptimisticGenerationConflictError,
    RetractionLedgerResult,
    RetractionRecord,
    RollbackError,
    RollbackLedgerResult,
    VatReceipt,
)

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS alginate_generations ("
    "generation INTEGER PRIMARY KEY, step_index INTEGER NOT NULL, "
    "weights_json TEXT NOT NULL, scaler_json TEXT NOT NULL, fold_json TEXT NOT NULL, "
    "syneresis_baseline REAL, checksum TEXT NOT NULL, created_at REAL NOT NULL, active INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS vat_receipts ("
    "batch_key TEXT PRIMARY KEY, generation INTEGER NOT NULL, payload_hash TEXT NOT NULL, "
    "kelp_lot TEXT NOT NULL, sample_count INTEGER NOT NULL, fold_checksum TEXT NOT NULL, "
    "status TEXT NOT NULL, created_at REAL NOT NULL);"
    "CREATE TABLE IF NOT EXISTS retracted_vats ("
    "retraction_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_key TEXT NOT NULL, "
    "kelp_lot TEXT NOT NULL, retracted_at_gen INTEGER NOT NULL, delta_checksum TEXT NOT NULL, "
    "reason TEXT NOT NULL, created_at REAL NOT NULL);"
)


def _dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


class AlginateWalLedger:
    """Durable SQLite WAL checkpoint store with optimistic locking and JSON mirror."""

    def __init__(self, config: LedgerConfig | None = None) -> None:
        self._config = config or LedgerConfig()
        self._lock = threading.RLock()
        if self._config.db_path != ":memory:":
            Path(self._config.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            self._config.db_path, check_same_thread=False,
            isolation_level=None, timeout=self._config.busy_timeout_ms / 1000.0,
        )
        self._conn.row_factory = sqlite3.Row
        cur = self._conn.cursor()
        cur.execute(f"PRAGMA busy_timeout={int(self._config.busy_timeout_ms)}")
        row = cur.execute("PRAGMA journal_mode=WAL").fetchone()
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.execute("PRAGMA foreign_keys=ON")
        cur.executescript(_SCHEMA_SQL)
        self._journal_mode = str(row[0]).lower() if row else "unknown"

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    @property
    def mirror_path(self) -> str | None:
        return self._config.mirror_path

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Cursor]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                yield cur
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def _to_snap(self, row: sqlite3.Row) -> GenerationSnapshot:
        base = row["syneresis_baseline"]
        return GenerationSnapshot(
            int(row["generation"]), int(row["step_index"]),
            json.loads(row["weights_json"]), json.loads(row["scaler_json"]), json.loads(row["fold_json"]),
            None if base is None else float(base), str(row["checksum"]), float(row["created_at"]), bool(row["active"]),
        )

    def _to_rcpt(self, row: sqlite3.Row) -> VatReceipt:
        return VatReceipt(
            str(row["batch_key"]), int(row["generation"]), str(row["payload_hash"]),
            str(row["kelp_lot"]), int(row["sample_count"]), str(row["fold_checksum"]),
            str(row["status"]), float(row["created_at"]),
        )

    def _write_mirror(self, snap: GenerationSnapshot) -> None:
        if not self._config.mirror_path:
            return
        target = Path(self._config.mirror_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "generation": snap.generation, "step_index": snap.step_index, "checksum": snap.checksum,
            "syneresis_baseline": snap.syneresis_baseline, "weights_state": snap.weights_state,
            "scaler_state": snap.scaler_state, "fold_state": snap.fold_state, "updated_at": snap.created_at,
        }
        fd, tmp = tempfile.mkstemp(prefix=".alginate_", suffix=".tmp", dir=target.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(doc, fh, sort_keys=True, indent=2)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, target)
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    def _insert_gen(
        self, cur: sqlite3.Cursor, gen: int, step_index: int,
        weights_state: dict[str, Any], scaler_state: dict[str, Any], fold_state: dict[str, Any],
        syneresis_baseline: float | None, now: float,
    ) -> sqlite3.Row:
        w_j, s_j, f_j = _dumps(weights_state), _dumps(scaler_state), _dumps(fold_state)
        cksum = hashlib.sha256(
            _dumps({"g": gen, "s": step_index, "w": w_j, "sc": s_j, "f": f_j, "b": syneresis_baseline}).encode()
        ).hexdigest()
        cur.execute("UPDATE alginate_generations SET active = 0 WHERE active = 1")
        cur.execute(
            "INSERT INTO alginate_generations VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)",
            (gen, step_index, w_j, s_j, f_j, syneresis_baseline, cksum, now),
        )
        return cur.execute("SELECT * FROM alginate_generations WHERE generation = ?", (gen,)).fetchone()

    def _require_expected_gen(self, cur: sqlite3.Cursor, expected_generation: int) -> int:
        row = cur.execute("SELECT generation FROM alginate_generations WHERE active = 1").fetchone()
        if row is None:
            raise RuntimeError("ledger missing active generation")
        current = int(row["generation"])
        if current != expected_generation:
            raise OptimisticGenerationConflictError(f"expected generation {expected_generation}, active is {current}")
        return current

    def bootstrap_genesis(
        self, weights_state: dict[str, Any], scaler_state: dict[str, Any],
        fold_state: dict[str, Any], syneresis_baseline: float | None = None,
    ) -> GenerationSnapshot:
        """Insert generation 0 snapshot if the ledger has no generations yet."""
        with self._tx() as cur:
            row = cur.execute(
                "SELECT * FROM alginate_generations WHERE active = 1 ORDER BY generation DESC LIMIT 1"
            ).fetchone()
            if row is None:
                row = self._insert_gen(cur, 0, 0, weights_state, scaler_state, fold_state, syneresis_baseline, time.time())
            snap = self._to_snap(row)
        self._write_mirror(snap)
        return snap

    def get_active_snapshot(self) -> GenerationSnapshot:
        """Fetch the currently active generation checkpoint."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM alginate_generations WHERE active = 1 ORDER BY generation DESC LIMIT 1"
            ).fetchone()
            if row is None:
                raise RuntimeError("ledger has not been bootstrapped with generation 0")
            return self._to_snap(row)

    def get_snapshot(self, generation: int) -> GenerationSnapshot:
        """Fetch a specific generation checkpoint by number."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM alginate_generations WHERE generation = ?", (generation,)).fetchone()
            if row is None:
                raise RollbackError(f"generation {generation} not found")
            return self._to_snap(row)

    def inspect_batch_key(self, batch_key: str, payload_hash: str) -> VatReceipt | None:
        """Return existing receipt on idempotent replay or raise on payload conflict."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM vat_receipts WHERE batch_key = ?", (batch_key,)).fetchone()
            if row is None or str(row["status"]) == "ROLLED_BACK":
                return None
            if str(row["payload_hash"]) != payload_hash:
                raise BatchKeyConflictError(f"batch_key {batch_key!r} already committed with a different payload digest")
            return self._to_rcpt(row)

    def commit_generation(
        self, batch_key: str, payload_hash: str, kelp_lot: str, sample_count: int, fold_checksum: str,
        expected_generation: int, step_index: int, weights_state: dict[str, Any],
        scaler_state: dict[str, Any], fold_state: dict[str, Any], syneresis_baseline: float | None,
    ) -> CommitLedgerResult:
        """Commit a new generation atomically with optimistic locking and idempotency."""
        with self._tx() as cur:
            ex = cur.execute("SELECT * FROM vat_receipts WHERE batch_key = ?", (batch_key,)).fetchone()
            if ex is not None and str(ex["status"]) != "ROLLED_BACK":
                if str(ex["payload_hash"]) != payload_hash:
                    raise BatchKeyConflictError(f"batch_key {batch_key!r} payload digest mismatch")
                rcpt = self._to_rcpt(ex)
                s_row = cur.execute("SELECT * FROM alginate_generations WHERE generation = ?", (rcpt.generation,)).fetchone()
                return CommitLedgerResult(rcpt.generation, True, rcpt, self._to_snap(s_row))

            next_gen = self._require_expected_gen(cur, expected_generation) + 1
            now = time.time()
            s_row = self._insert_gen(cur, next_gen, step_index, weights_state, scaler_state, fold_state, syneresis_baseline, now)
            cur.execute(
                "INSERT OR REPLACE INTO vat_receipts VALUES (?, ?, ?, ?, ?, ?, 'COMMITTED', ?)",
                (batch_key, next_gen, payload_hash, kelp_lot, sample_count, fold_checksum, now),
            )
            r_row = cur.execute("SELECT * FROM vat_receipts WHERE batch_key = ?", (batch_key,)).fetchone()
            snap, rcpt = self._to_snap(s_row), self._to_rcpt(r_row)
        self._write_mirror(snap)
        return CommitLedgerResult(next_gen, False, rcpt, snap)

    def record_retraction(
        self, batch_key: str, kelp_lot: str, delta_checksum: str, reason: str,
        expected_generation: int, step_index: int, weights_state: dict[str, Any],
        scaler_state: dict[str, Any], fold_state: dict[str, Any], syneresis_baseline: float | None,
    ) -> RetractionLedgerResult:
        """Record a late-vat retraction and advance active generation atomically."""
        with self._tx() as cur:
            next_gen = self._require_expected_gen(cur, expected_generation) + 1
            now = time.time()
            s_row = self._insert_gen(cur, next_gen, step_index, weights_state, scaler_state, fold_state, syneresis_baseline, now)
            cur.execute("UPDATE vat_receipts SET status = 'RETRACTED' WHERE batch_key = ?", (batch_key,))
            cur.execute(
                "INSERT INTO retracted_vats (batch_key, kelp_lot, retracted_at_gen, delta_checksum, reason, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (batch_key, kelp_lot, next_gen, delta_checksum, reason, now),
            )
            rec = RetractionRecord(int(cur.lastrowid), batch_key, kelp_lot, next_gen, delta_checksum, reason, now)
            snap = self._to_snap(s_row)
        self._write_mirror(snap)
        return RetractionLedgerResult(next_gen, rec, snap)

    def rollback_to_generation(self, target_generation: int) -> RollbackLedgerResult:
        """Roll back ledger state atomically and invalidate receipts after target_generation."""
        with self._tx() as cur:
            active = cur.execute("SELECT generation FROM alginate_generations WHERE active = 1").fetchone()
            if active is None:
                raise RollbackError("ledger has no active generation")
            prev_gen = int(active["generation"])
            target = cur.execute("SELECT * FROM alginate_generations WHERE generation = ?", (target_generation,)).fetchone()
            if target is None or target_generation > prev_gen:
                raise RollbackError(f"cannot roll back from {prev_gen} to {target_generation}")
            cur.execute("DELETE FROM alginate_generations WHERE generation > ?", (target_generation,))
            cur.execute("DELETE FROM retracted_vats WHERE retracted_at_gen > ?", (target_generation,))
            rc = cur.execute(
                "UPDATE vat_receipts SET status = 'ROLLED_BACK' WHERE generation > ? AND status != 'ROLLED_BACK'",
                (target_generation,),
            ).rowcount
            cur.execute("UPDATE alginate_generations SET active = 0")
            cur.execute("UPDATE alginate_generations SET active = 1 WHERE generation = ?", (target_generation,))
            snap = self._to_snap(
                cur.execute("SELECT * FROM alginate_generations WHERE generation = ?", (target_generation,)).fetchone()
            )
        self._write_mirror(snap)
        return RollbackLedgerResult(prev_gen, target_generation, int(rc), snap)

    def list_receipts(self, limit: int = 50) -> list[VatReceipt]:
        """Return recent vat commit receipts ordered by generation descending."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM vat_receipts ORDER BY generation DESC, batch_key ASC LIMIT ?", (limit,)
            ).fetchall()
            return [self._to_rcpt(r) for r in rows]

    def list_retractions(self, limit: int = 50) -> list[RetractionRecord]:
        """Return recent late-vat retraction audit entries."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM retracted_vats ORDER BY retraction_id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [
                RetractionRecord(
                    int(r["retraction_id"]), str(r["batch_key"]), str(r["kelp_lot"]),
                    int(r["retracted_at_gen"]), str(r["delta_checksum"]), str(r["reason"]), float(r["created_at"]),
                )
                for r in rows
            ]
