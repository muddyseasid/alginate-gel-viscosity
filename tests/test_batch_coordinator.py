"""Tests for the reactor-shard batch coordinator, restart equivalence, and scale.

These tests encode the night-shift incident contract:

* shards of one whole vat charge, however split / permuted / concurrently
  delivered, book exactly the weights of a one-shot whole-vat direct commit;
* a restart reopening the WAL file resumes to the same weights;
* empty-vat placeholders and stale/late readings never advance the ledger;
* divergent calcium regimes are grouped apart so the low-calcium gate is not
  distorted by high-calcium shards;
* the receipt carries a machine-readable ``batch_plan`` with explicit basis;
* a 1000-vat full load stays inside the repository's existing memory/latency
  budgets (16384 KiB tracemalloc peak, 100 ms P95).
"""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path

from alginate_gel_viscosity.alginate_wal_ledger import LedgerConfig
from alginate_gel_viscosity.batch_coordinator import (
    BatchCoordinationConfig,
    BatchCoordinator,
    BatchPlanner,
    ShardEnvelope,
    run_thousand_vat_load,
)
from alginate_gel_viscosity.batch_coordinator.scenarios import regime_rows, run_night_shift_replay
from alginate_gel_viscosity.http_api import AlginateApiDispatcher
from alginate_gel_viscosity.kelp_vat_ingest import KelpVatIngestService, VatTelemetryReading
from alginate_gel_viscosity.pipeline import AlginateViscosityPipeline, PipelineConfig


LOW_GK = "CHARGE::VAT-CAL-LOW::KL-CAL-LOW"


def _low_rows(n: int = 18, seed: int = 20261211):
    return regime_rows("VAT-CAL-LOW", "KL-CAL-LOW", n, ca_mean=13.0, seed=seed)


def _shards(rows, sizes=(5, 5, 4, 4)):
    out, start = [], 0
    for size in sizes:
        out.append(rows[start : start + size])
        start += size
    if start < len(rows):
        out.append(rows[start:])
    return out


def _file_config(db_path: str) -> PipelineConfig:
    return PipelineConfig(ledger=LedgerConfig(db_path=db_path))


class TestBatchPlannerPolicy(unittest.TestCase):
    """Pure grouping decisions and auditable rationale."""

    def setUp(self) -> None:
        self.ingest = KelpVatIngestService()
        self.planner = BatchPlanner(BatchCoordinationConfig())

    def _plan(self, rows, **envelope_kwargs):
        ing = self.ingest.ingest(rows)
        envelope = ShardEnvelope(batch_key="T", readings=rows, **envelope_kwargs)
        return self.planner.plan_envelope(envelope, ing, lambda _gk: None)

    def test_auto_splits_divergent_calcium_bands_with_basis(self) -> None:
        rows = _low_rows(12, seed=1) + regime_rows("VAT-HIGH", "KL-HIGH", 12, 88.0, seed=2)
        plan = self._plan(rows)
        self.assertEqual(plan.strategy, "auto")
        keys = {g.group_key for g in plan.groups}
        self.assertIn("vatlot::VAT-CAL-LOW::KL-CAL-LOW", keys)
        self.assertIn("vatlot::VAT-HIGH::KL-HIGH", keys)
        codes = {code for g in plan.groups for code in g.reason_codes}
        self.assertIn("CA_BAND_DIVERGENCE_SPLIT", codes)
        # Every receipt plan is JSON-serializable and carries human-readable basis.
        doc = plan.to_dict()
        encoded = json.dumps(doc, ensure_ascii=False)
        self.assertIn("钙", encoded)
        self.assertTrue(doc["rationale"])
        self.assertIn("decision_rule", doc["decision_basis"])
        self.assertEqual(len(doc["decision_basis"]["cluster_evidence"]), 2)

    def test_auto_coalesces_same_band_small_cohorts(self) -> None:
        rows = regime_rows("VAT-A", "KL-A", 8, 42.0, seed=3) + regime_rows(
            "VAT-B", "KL-B", 8, 44.0, seed=4
        )
        plan = self._plan(rows)
        self.assertEqual(len(plan.groups), 1)
        group = plan.groups[0]
        self.assertEqual(group.scope, "calcium_cohort")
        self.assertIn("SAME_CA_BAND_COALESCE", group.reason_codes)
        self.assertEqual(group.action, "accumulate")

    def test_explicit_group_key_is_honored(self) -> None:
        rows = _low_rows(6)
        plan = self._plan(rows, group_key="MY-CHARGE-7", shard_index=0, shard_count=1)
        self.assertEqual(plan.groups[0].group_key, "MY-CHARGE-7")
        self.assertEqual(plan.groups[0].action, "flush")  # index quorum for count=1

    def test_empty_placeholder_is_isolated(self) -> None:
        rows = [
            VatTelemetryReading(
                "VAT-EMPTY", "KL-E", 1, 1700000000.0, 9.5, 30.0, 20.0, 45.0,
                1.0, is_wash_pad=True, sample_weight=0.0,
            )
        ]
        plan = self._plan(rows)
        self.assertEqual(plan.groups[0].action, "ignored")
        self.assertIn("EMPTY_PLACEHOLDER_ISOLATED", plan.groups[0].reason_codes)

    def test_quorum_waits_for_all_indices_even_if_completion_marker_arrives_early(self) -> None:
        rows = _low_rows(4)
        # Last-index shard carrying the completion marker arrives first.
        plan_early = self._plan(
            rows, group_key=LOW_GK, shard_index=3, shard_count=4, group_complete=True
        )
        early = plan_early.groups[0]
        self.assertEqual(early.action, "accumulate")
        self.assertNotIn("SHARD_QUORUM", early.reason_codes)

        pending = {
            "status": "ACCUMULATING",
            "seen_indices": [0, 1, 3],
            "received_shards": 3,
            "accepted_samples": 15,
            "expected_shards": 4,
        }
        ing = self.ingest.ingest(rows)
        envelope = ShardEnvelope(
            batch_key="T2", readings=rows, group_key=LOW_GK, shard_index=2, shard_count=4
        )
        plan_late = self.planner.plan_envelope(envelope, ing, lambda _gk: pending)
        self.assertEqual(plan_late.groups[0].action, "flush")
        self.assertIn("SHARD_QUORUM", plan_late.groups[0].reason_codes)


class TestCoordinatorRestartParity(unittest.TestCase):
    """The core night-shift invariant: sharded resume == whole-vat direct."""

    def test_sharded_restart_resume_matches_direct_bit_for_bit(self) -> None:
        rows = _low_rows(18)
        shards = _shards(rows)

        reference = AlginateViscosityPipeline(PipelineConfig())
        try:
            direct = reference.commit_batch("DIRECT-LOW", rows, expected_generation=0)
        finally:
            reference.close()
        ref_w, ref_b, ref_ck = list(direct["weights"]), direct["bias"], direct["fold_checksum"]

        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "night.sqlite3")
            cfg = _file_config(db)

            p1 = AlginateViscosityPipeline(cfg)
            try:
                # Out-of-order delivery before the restart: shard 1 then shard 0.
                p1.commit_batch("LOW-SHARD-1", shards[1], coordinate=True,
                                 group_key=LOW_GK, shard_index=1, shard_count=4)
                p1.commit_batch("LOW-SHARD-0", shards[0], coordinate=True,
                                 group_key=LOW_GK, shard_index=0, shard_count=4)
                groups = {g["group_key"]: g for g in p1.coordinator.list_groups()}
                self.assertEqual(groups[LOW_GK]["status"], "ACCUMULATING")
                self.assertEqual(groups[LOW_GK]["received_shards"], 2)
                self.assertEqual(p1.get_state()["generation"], 0)
            finally:
                p1.close()

            # Night restart: brand-new pipeline over the same WAL file.
            p2 = AlginateViscosityPipeline(cfg)
            try:
                recovered = {g["group_key"]: g for g in p2.coordinator.list_groups()}
                self.assertEqual(recovered[LOW_GK]["received_shards"], 2)

                early = p2.commit_batch(
                    "LOW-SHARD-3", shards[3], coordinate=True, group_key=LOW_GK,
                    shard_index=3, shard_count=4, group_complete=True,
                )
                self.assertEqual(early["group_status"], "accumulating")

                flushed = p2.commit_batch(
                    "LOW-SHARD-2", shards[2], coordinate=True, group_key=LOW_GK,
                    shard_index=2, shard_count=4,
                )
                self.assertEqual(flushed["group_status"], "flushed")
                self.assertEqual(list(flushed["weights"]), ref_w)
                self.assertEqual(flushed["bias"], ref_b)
                self.assertEqual(flushed["fold_checksum"], ref_ck)
                self.assertEqual(flushed["generation"], 1)
                # The receipt carries the grouping basis.
                plan = flushed["batch_plan"]
                self.assertTrue(plan["rationale"])
                self.assertEqual(plan["groups"][0]["group_key"], LOW_GK)
                self.assertIn("SHARD_QUORUM", plan["groups"][0]["reason_codes"])

                replay = p2.commit_batch(
                    "LOW-SHARD-0", shards[0], coordinate=True, group_key=LOW_GK,
                    shard_index=0, shard_count=4,
                )
                self.assertTrue(replay["idempotent_replay"])
                self.assertEqual(replay["generation"], 1)
                self.assertEqual(list(replay["weights"]), ref_w)
            finally:
                p2.close()

    def test_concurrent_http_shards_all_accepted_and_match_direct(self) -> None:
        rows = regime_rows("VAT-CONC", "KL-CONC", 24, 16.0, seed=777)
        shards = [rows[i : i + 6] for i in range(0, 24, 6)]

        reference = AlginateViscosityPipeline(PipelineConfig())
        try:
            direct = reference.commit_batch("DIRECT-CONC", rows, expected_generation=0)
            ref_w, ref_b, ref_ck = list(direct["weights"]), direct["bias"], direct["fold_checksum"]
        finally:
            reference.close()

        pipeline = AlginateViscosityPipeline(PipelineConfig())
        dispatcher = AlginateApiDispatcher(pipeline)
        outcomes: list[tuple[int, int, dict]] = []
        lock = threading.Lock()

        def post(i: int) -> None:
            body = json.dumps({
                "batch_key": f"CONC-{i}",
                "readings": [r.to_dict() for r in shards[i]],
                "group_key": "CHARGE::VAT-CONC::KL-CONC",
                "shard_index": i,
                "shard_count": 4,
                "group_complete": i == 3,
            }).encode()
            status, payload = dispatcher.dispatch("POST", "/api/v1/vats/commit", body)
            with lock:
                outcomes.append((i, int(status), payload))

        threads = [threading.Thread(target=post, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        pipeline.close()

        self.assertEqual(sorted(s for _, s, _ in outcomes), [200, 200, 200, 200])
        flushed = [p for _, _, p in outcomes if p.get("group_status") == "flushed"]
        self.assertEqual(len(flushed), 1)
        final = flushed[0]
        self.assertEqual(list(final["weights"]), ref_w)
        self.assertEqual(final["bias"], ref_b)
        self.assertEqual(final["fold_checksum"], ref_ck)

    def test_empty_placeholder_and_late_reading_never_book(self) -> None:
        pipeline = AlginateViscosityPipeline(PipelineConfig())
        try:
            pads = [
                VatTelemetryReading(
                    "VAT-EMPTY", "KL-E", 1, 1700000000.0, 9.5, 30.0, 20.0, 45.0,
                    1.0, is_wash_pad=True, sample_weight=0.0,
                ),
                VatTelemetryReading(
                    "VAT-EMPTY", "KL-E", 2, 1700000015.0, 9.5, 30.0, 20.0, 45.0,
                    1.0, is_wash_pad=False, sample_weight=0.0,
                ),
            ]
            empty = pipeline.commit_batch("EMPTY-1", pads, coordinate=True)
            self.assertEqual(empty["group_status"], "isolated")
            self.assertFalse(empty["posted"])
            self.assertEqual(pipeline.get_state()["generation"], 0)

            rows = _low_rows(8)
            flushed = pipeline.commit_batch(
                "LOW-ONE", rows, coordinate=True, group_key=LOW_GK,
                shard_index=0, shard_count=1, group_complete=True,
            )
            self.assertEqual(flushed["generation"], 1)

            late = pipeline.commit_batch(
                "LATE-NEW-KEY", [rows[0]], coordinate=True, group_key=LOW_GK,
                shard_index=9, shard_count=10,
            )
            self.assertEqual(late["group_status"], "late_rejected")
            self.assertFalse(late["posted"])
            self.assertEqual(pipeline.get_state()["generation"], 1)
        finally:
            pipeline.close()

    def test_low_calcium_gate_stays_healthy_after_high_calcium_ordering(self) -> None:
        pipeline = AlginateViscosityPipeline(PipelineConfig())
        try:
            high = regime_rows("VAT-CAL-HIGH", "KL-CAL-HIGH", 12, 88.0, seed=12)
            high_shards = [high[i : i + 4] for i in range(0, 12, 4)]
            for i, shard in enumerate(high_shards):
                pipeline.commit_batch(
                    f"HIGH-{i}", shard, coordinate=True,
                    group_key="CHARGE::VAT-CAL-HIGH::KL-CAL-HIGH",
                    shard_index=i, shard_count=3, group_complete=(i == 2),
                )
            low = _low_rows(12)
            low_report = pipeline.commit_batch(
                "LOW-COMPLETE", low, coordinate=True, group_key=LOW_GK,
                shard_index=0, shard_count=1, group_complete=True,
            )
            metrics = {m["vat_line"]: m for m in low_report["syneresis_gate"]["vat_metrics"]}
            self.assertIn("VAT-CAL-LOW", metrics)
            self.assertFalse(metrics["VAT-CAL-LOW"]["quarantined"])
            self.assertLess(metrics["VAT-CAL-LOW"]["bleed_index"], 5.0)
        finally:
            pipeline.close()

    def test_rollback_reopens_coord_groups_and_drain_reproduces_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "rb.sqlite3")
            cfg = _file_config(db)
            p = AlginateViscosityPipeline(cfg)
            try:
                g1_rows = regime_rows("VAT-RB-1", "KL-RB-1", 8, 40.0, seed=21)
                g2_rows = regime_rows("VAT-RB-2", "KL-RB-2", 8, 45.0, seed=22)
                r1 = p.commit_batch("RB-G1-S", g1_rows, coordinate=True, group_key="RB-G1",
                                    shard_index=0, shard_count=1, group_complete=True)
                r2 = p.commit_batch("RB-G2-S", g2_rows, coordinate=True, group_key="RB-G2",
                                    shard_index=0, shard_count=1, group_complete=True)
                self.assertEqual((r1["generation"], r2["generation"]), (1, 2))
                expected_w = list(r2["weights"])
                expected_b = r2["bias"]

                rb = p.rollback(0)
                self.assertEqual(rb["target_generation"], 0)
                statuses = {g["group_key"]: g["status"] for g in p.coordinator.list_groups()}
                self.assertEqual(statuses["RB-G1"], "ACCUMULATING")
                self.assertEqual(statuses["RB-G2"], "ACCUMULATING")

                reports = p.drain_batch_groups()
                self.assertEqual([r["group_key"] for r in reports], ["RB-G1", "RB-G2"])
                self.assertEqual(p.get_state()["generation"], 2)
                self.assertEqual(list(p.grad.snapshot_weights().weights), expected_w)
                self.assertEqual(p.grad.snapshot_weights().bias, expected_b)
            finally:
                p.close()

    def test_multi_affinity_submission_is_scoped_per_group_on_drain(self) -> None:
        pipeline = AlginateViscosityPipeline(PipelineConfig())
        try:
            rows = _low_rows(6) + regime_rows("VAT-HIGH", "KL-HIGH", 6, 85.0, seed=31)
            ack = pipeline.commit_batch("SPLIT-1", rows, coordinate=True, strategy="auto")
            self.assertEqual(ack["group_status"], "accumulating")
            gkeys = {g["group_key"] for g in ack["groups"]}
            self.assertIn("vatlot::VAT-CAL-LOW::KL-CAL-LOW", gkeys)
            self.assertIn("vatlot::VAT-HIGH::KL-HIGH", gkeys)

            low_subs = pipeline.ledger.coord_group_submissions("vatlot::VAT-CAL-LOW::KL-CAL-LOW")
            low_raw = json.loads(low_subs[0]["group_readings_json"])
            self.assertTrue(all(r["vat_line"] == "VAT-CAL-LOW" for r in low_raw))

            reports = pipeline.drain_batch_groups()
            counts = {r["group_key"]: r["group_sample_count"] for r in reports}
            self.assertEqual(counts["vatlot::VAT-CAL-LOW::KL-CAL-LOW"], 6)
            self.assertEqual(counts["vatlot::VAT-HIGH::KL-HIGH"], 6)
            self.assertTrue(all(g["status"] == "FLUSHED" for g in pipeline.coordinator.list_groups()))
        finally:
            pipeline.close()

    def test_batch_plan_and_groups_http_routes(self) -> None:
        pipeline = AlginateViscosityPipeline(PipelineConfig())
        dispatcher = AlginateApiDispatcher(pipeline)
        try:
            rows = _low_rows(6) + regime_rows("VAT-HIGH", "KL-HIGH", 6, 85.0, seed=41)
            body = json.dumps({
                "readings": [r.to_dict() for r in rows],
                "strategy": "auto",
                "group_key": "PLAN-CHECK",
            }).encode()
            status, plan = dispatcher.dispatch("POST", "/api/v1/vats/batch-plan", body)
            self.assertEqual(status, 200)
            self.assertTrue(plan["rationale"])
            self.assertEqual(plan["groups"][0]["group_key"], "PLAN-CHECK")

            status, groups_doc = dispatcher.dispatch("GET", "/api/v1/vats/groups")
            self.assertEqual(status, 200)
            self.assertIn("groups", groups_doc)

            bad_status, bad = dispatcher.dispatch(
                "POST", "/api/v1/vats/groups/flush", b"{}"
            )
            self.assertEqual(bad_status, 400)
            self.assertIn("group_key", bad["error"])
        finally:
            pipeline.close()


class TestNightShiftScenarioAndScale(unittest.TestCase):
    """Full narrative runner plus the 1000-vat budget gate."""

    def test_night_shift_replay_scenario_passes_without_scale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = run_night_shift_replay(
                db_path=str(Path(tmp) / "night.sqlite3"), run_scale=False
            )
        self.assertTrue(report["passed"], msg=json.dumps(report["checks"], ensure_ascii=False))
        for name, ok in report["checks"].items():
            self.assertTrue(ok, msg=f"{name} failed")

    def test_thousand_vat_load_respects_existing_budgets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = run_thousand_vat_load(
                vats=1000, samples_per_vat=4,
                db_path=str(Path(tmp) / "scale.sqlite3"),
            )
        self.assertTrue(report.all_groups_flushed)
        self.assertEqual(report.total_samples, 4000)
        self.assertEqual(report.final_generation, 1000)
        self.assertLessEqual(report.peak_memory_kib, report.memory_limit_kib)
        self.assertLessEqual(report.p95_commit_ms, report.p95_limit_ms)
        self.assertTrue(report.within_limits, msg=json.dumps(report.to_dict()))


if __name__ == "__main__":
    unittest.main()
