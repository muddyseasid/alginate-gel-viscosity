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
from typing import Any, Iterator, Sequence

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
    "CREATE TABLE IF NOT EXISTS coord_submissions ("
    "batch_key TEXT PRIMARY KEY, payload_hash TEXT NOT NULL, raw_readings_json TEXT NOT NULL, "
    "cutoff_ts REAL, plan_json TEXT NOT NULL, received_at REAL NOT NULL);"
    "CREATE TABLE IF NOT EXISTS coord_groups ("
    "group_key TEXT PRIMARY KEY, strategy TEXT NOT NULL, status TEXT NOT NULL, "
    "group_scope TEXT NOT NULL, vat_lines_json TEXT NOT NULL, kelp_lots_json TEXT NOT NULL, "
    "ca_band TEXT NOT NULL, ca_min REAL, ca_max REAL, cutoff_ts REAL, seen_indices_json TEXT NOT NULL, "
    "received_shards INTEGER NOT NULL DEFAULT 0, accepted_samples INTEGER NOT NULL DEFAULT 0, "
    "expected_shards INTEGER, plan_json TEXT NOT NULL, flush_batch_key TEXT, flush_generation INTEGER, "
    "created_at REAL NOT NULL, updated_at REAL NOT NULL);"
    "CREATE TABLE IF NOT EXISTS coord_group_shards ("
    "group_key TEXT NOT NULL, batch_key TEXT NOT NULL, shard_index INTEGER, shard_count INTEGER, "
    "group_complete INTEGER NOT NULL DEFAULT 0, accepted_samples INTEGER NOT NULL DEFAULT 0, "
    "readings_json TEXT, attached_at REAL NOT NULL, PRIMARY KEY (group_key, batch_key));"
    "CREATE INDEX IF NOT EXISTS idx_coord_group_shards_group ON coord_group_shards(group_key);"
    "CREATE TABLE IF NOT EXISTS coord_committed_keys ("
    "canonical_key TEXT PRIMARY KEY, group_key TEXT NOT NULL, generation INTEGER NOT NULL, "
    "committed_at REAL NOT NULL);"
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
        self._migrate_coord_columns(cur)
        self._journal_mode = str(row[0]).lower() if row else "unknown"

    @staticmethod
    def _migrate_coord_columns(cur: sqlite3.Cursor) -> None:
        """Add columns introduced after the initial snapshot to older WAL files."""
        cols = {str(r[1]) for r in cur.execute("PRAGMA table_info(coord_group_shards)").fetchall()}
        if cols and "readings_json" not in cols:
            cur.execute("ALTER TABLE coord_group_shards ADD COLUMN readings_json TEXT")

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

    # ------------------------------------------------------------------
    # Batch-coordination (shard group) persistence
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_json(raw: Any, default: Any) -> Any:
        if raw is None:
            return default
        if isinstance(raw, (list, dict)):
            return raw
        return json.loads(raw)

    def coord_get_submission(self, batch_key: str) -> dict[str, Any] | None:
        """Fetch a persisted shard submission envelope by its commit batch_key."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM coord_submissions WHERE batch_key = ?", (batch_key,)
            ).fetchone()
        if row is None:
            return None
        return {
            "batch_key": str(row["batch_key"]),
            "payload_hash": str(row["payload_hash"]),
            "raw_readings_json": str(row["raw_readings_json"]),
            "cutoff_ts": row["cutoff_ts"],
            "plan_json": str(row["plan_json"]),
            "received_at": float(row["received_at"]),
        }

    def coord_get_group(self, group_key: str) -> dict[str, Any] | None:
        """Fetch a coordination group with decoded JSON fields."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM coord_groups WHERE group_key = ?", (group_key,)
            ).fetchone()
        return self._coord_group_row(row) if row is not None else None

    def coord_list_groups(self, status: str | None = None) -> list[dict[str, Any]]:
        """List coordination groups ordered by creation (optionally filtered by status)."""
        with self._lock:
            if status is None:
                rows = self._conn.execute(
                    "SELECT * FROM coord_groups ORDER BY created_at ASC, group_key ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM coord_groups WHERE status = ? "
                    "ORDER BY created_at ASC, group_key ASC",
                    (status,),
                ).fetchall()
        return [self._coord_group_row(r) for r in rows]

    def _coord_group_row(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "group_key": str(row["group_key"]),
            "strategy": str(row["strategy"]),
            "status": str(row["status"]),
            "group_scope": str(row["group_scope"]),
            "vat_lines": self._parse_json(row["vat_lines_json"], []),
            "kelp_lots": self._parse_json(row["kelp_lots_json"], []),
            "ca_band": str(row["ca_band"]),
            "ca_min": None if row["ca_min"] is None else float(row["ca_min"]),
            "ca_max": None if row["ca_max"] is None else float(row["ca_max"]),
            "cutoff_ts": None if row["cutoff_ts"] is None else float(row["cutoff_ts"]),
            "seen_indices": self._parse_json(row["seen_indices_json"], []),
            "received_shards": int(row["received_shards"]),
            "accepted_samples": int(row["accepted_samples"]),
            "expected_shards": None if row["expected_shards"] is None else int(row["expected_shards"]),
            "plan_json": str(row["plan_json"]),
            "flush_batch_key": row["flush_batch_key"],
            "flush_generation": None if row["flush_generation"] is None else int(row["flush_generation"]),
            "created_at": float(row["created_at"]),
            "updated_at": float(row["updated_at"]),
        }

    def coord_groups_for_submission(self, batch_key: str) -> list[dict[str, Any]]:
        """Return all coordination groups attached to one shard submission."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT g.* FROM coord_groups g "
                "JOIN coord_group_shards s ON s.group_key = g.group_key "
                "WHERE s.batch_key = ? ORDER BY g.created_at ASC, g.group_key ASC",
                (batch_key,),
            ).fetchall()
        return [self._coord_group_row(r) for r in rows]

    def coord_group_submissions(self, group_key: str) -> list[dict[str, Any]]:
        """Return all shard submission rows attached to a group in arrival order."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT s.batch_key AS batch_key, s.payload_hash AS payload_hash, "
                "s.raw_readings_json AS raw_readings_json, s.cutoff_ts AS cutoff_ts, "
                "s.plan_json AS plan_json, s.received_at AS received_at, "
                "g.shard_index AS shard_index, g.shard_count AS shard_count, "
                "g.group_complete AS group_complete, g.accepted_samples AS attachment_samples, "
                "g.readings_json AS group_readings_json "
                "FROM coord_group_shards g JOIN coord_submissions s ON s.batch_key = g.batch_key "
                "WHERE g.group_key = ? ORDER BY g.attached_at ASC, g.batch_key ASC",
                (group_key,),
            ).fetchall()
        return [dict(r) for r in rows]

    def coord_persist_submission(
        self,
        *,
        batch_key: str,
        payload_hash: str,
        readings_json: str,
        plan_json: str,
        cutoff_ts: float | None,
        attachments: list[dict[str, Any]],
        now: float | None = None,
    ) -> str:
        """Atomically store one shard submission and attach it to its decided groups.

        Returns ``"new"`` for a fresh submission or ``"replay"`` when the batch_key
        already exists with the same payload hash. A mismatched hash raises
        :class:`BatchKeyConflictError`.
        """
        ts = time.time() if now is None else float(now)
        with self._tx() as cur:
            existing = cur.execute(
                "SELECT payload_hash FROM coord_submissions WHERE batch_key = ?", (batch_key,)
            ).fetchone()
            if existing is not None:
                if str(existing["payload_hash"]) != payload_hash:
                    raise BatchKeyConflictError(
                        f"batch_key {batch_key!r} already stored with a different payload digest"
                    )
                return "replay"

            cur.execute(
                "INSERT INTO coord_submissions (batch_key, payload_hash, raw_readings_json, "
                "cutoff_ts, plan_json, received_at) VALUES (?, ?, ?, ?, ?, ?)",
                (batch_key, payload_hash, readings_json, cutoff_ts, plan_json, ts),
            )

            for att in attachments:
                gk = str(att["group_key"])
                grown = cur.execute(
                    "SELECT group_key FROM coord_groups WHERE group_key = ?", (gk,)
                ).fetchone()
                seen_indices = list(att.get("seen_indices", []))
                if grown is None:
                    cur.execute(
                        "INSERT INTO coord_groups (group_key, strategy, status, group_scope, "
                        "vat_lines_json, kelp_lots_json, ca_band, ca_min, ca_max, cutoff_ts, "
                        "seen_indices_json, received_shards, accepted_samples, expected_shards, "
                        "plan_json, created_at, updated_at) "
                        "VALUES (?, ?, 'ACCUMULATING', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            gk, str(att.get("strategy", "auto")), str(att.get("scope", "vat_lot")),
                            _dumps(list(att.get("vat_lines", []))),
                            _dumps(list(att.get("kelp_lots", []))),
                            str(att.get("ca_band", "unknown")),
                            att.get("ca_min"), att.get("ca_max"), att.get("cutoff_ts"),
                            _dumps(seen_indices),
                            int(att.get("received_shards", 1)),
                            int(att.get("accepted_samples", 0)),
                            att.get("expected_shards"),
                            str(att.get("group_plan_json", plan_json)), ts, ts,
                        ),
                    )
                else:
                    cur.execute(
                        "UPDATE coord_groups SET strategy = ?, group_scope = ?, vat_lines_json = ?, "
                        "kelp_lots_json = ?, ca_band = ?, ca_min = ?, ca_max = ?, cutoff_ts = ?, "
                        "seen_indices_json = ?, received_shards = ?, accepted_samples = ?, "
                        "expected_shards = ?, plan_json = ?, updated_at = ? WHERE group_key = ?",
                        (
                            str(att.get("strategy", "auto")), str(att.get("scope", "vat_lot")),
                            _dumps(list(att.get("vat_lines", []))),
                            _dumps(list(att.get("kelp_lots", []))),
                            str(att.get("ca_band", "unknown")),
                            att.get("ca_min"), att.get("ca_max"), att.get("cutoff_ts"),
                            _dumps(seen_indices),
                            int(att.get("received_shards", 1)),
                            int(att.get("accepted_samples", 0)),
                            att.get("expected_shards"),
                            str(att.get("group_plan_json", plan_json)), ts, gk,
                        ),
                    )
                cur.execute(
                    "INSERT OR REPLACE INTO coord_group_shards (group_key, batch_key, shard_index, "
                    "shard_count, group_complete, accepted_samples, readings_json, attached_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        gk, batch_key,
                        att.get("shard_index"), att.get("shard_count"),
                        1 if att.get("group_complete") else 0,
                        int(att.get("attachment_samples", att.get("accepted_samples", 0))),
                        att.get("readings_json"),
                        ts,
                    ),
                )
        return "new"

    def coord_finalize_group_flush(
        self,
        group_key: str,
        flush_batch_key: str,
        generation: int,
        committed_keys: Sequence[str],
        now: float | None = None,
    ) -> None:
        """Mark a group flushed and record its canonical keys as committed."""
        ts = time.time() if now is None else float(now)
        with self._tx() as cur:
            cur.execute(
                "UPDATE coord_groups SET status = 'FLUSHED', flush_batch_key = ?, "
                "flush_generation = ?, updated_at = ? WHERE group_key = ?",
                (flush_batch_key, int(generation), ts, group_key),
            )
            cur.executemany(
                "INSERT OR IGNORE INTO coord_committed_keys (canonical_key, group_key, "
                "generation, committed_at) VALUES (?, ?, ?, ?)",
                [(str(key), group_key, int(generation), ts) for key in committed_keys],
            )

    def coord_committed_keys_present(self, keys: Sequence[str]) -> set[str]:
        """Return the subset of canonical keys already booked by a coordinated flush."""
        if not keys:
            return set()
        with self._lock:
            found: set[str] = set()
            for start in range(0, len(keys), 500):
                chunk = [str(k) for k in keys[start : start + 500]]
                placeholders = ",".join("?" for _ in chunk)
                rows = self._conn.execute(
                    f"SELECT canonical_key FROM coord_committed_keys WHERE canonical_key IN ({placeholders})",
                    chunk,
                ).fetchall()
                found.update(str(r["canonical_key"]) for r in rows)
        return found

    def coord_reset_for_rollback(self, target_generation: int, now: float | None = None) -> None:
        """Reopen groups flushed after ``target_generation`` and forget their committed keys."""
        ts = time.time() if now is None else float(now)
        with self._tx() as cur:
            cur.execute(
                "UPDATE coord_groups SET status = 'ACCUMULATING', flush_batch_key = NULL, "
                "flush_generation = NULL, updated_at = ? "
                "WHERE flush_generation IS NOT NULL AND flush_generation > ?",
                (ts, int(target_generation)),
            )
            cur.execute(
                "DELETE FROM coord_committed_keys WHERE generation > ?", (int(target_generation),)
            )
