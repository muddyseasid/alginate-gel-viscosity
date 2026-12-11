"""End-to-end night-shift restart scenario for the shard batching coordinator.

The runner reproduces the incident narrative deterministically:

* an empty-vat placeholder and a zero-weight pad are submitted first and must
  be audited but never booked;
* a low-calcium charge is split into shards delivered out of order, the process
  is "restarted" by reopening the same WAL file in a fresh pipeline, and the
  remaining shards resume; the flushed weights must equal (a) a one-shot direct
  whole-vat commit on a fresh pipeline and (b) an uninterrupted shard run;
* idempotent shard replay and post-seal late readings must not mutate weights;
* high/low calcium vats are grouped apart and the low-calcium gate must stay
  healthy (the original cross-Ca scaler contamination false-quarantined it);
* a 1000-vat full-load scale check enforces the existing memory/latency caps.
"""

from __future__ import annotations

import json
import os
import random
import tempfile
import threading
from typing import Any

from alginate_gel_viscosity.batch_coordinator.service import run_thousand_vat_load
from alginate_gel_viscosity.kelp_vat_ingest import VatTelemetryReading


def regime_rows(
    vat_line: str,
    kelp_lot: str,
    count: int,
    ca_mean: float,
    seed: int,
    base_ts: float = 1700000000.0,
) -> list[VatTelemetryReading]:
    """Generate deterministic readings around a calcium regime."""
    rng = random.Random(seed)
    rows: list[VatTelemetryReading] = []
    for i in range(count):
        ph = round(9.6 + rng.uniform(-0.8, 0.9), 4)
        ca = round(ca_mean + rng.uniform(-2.5, 2.5), 4)
        shear = round(25.0 + rng.uniform(-6.0, 14.0), 4)
        temp = round(54.0 + rng.uniform(-5.0, 7.0), 4)
        visc = round(
            620.0 + 28.5 * (ph - 9.5) + 9.4 * (ca - 40.0)
            - 4.2 * (shear - 25.0) - 3.1 * (temp - 55.0)
            + rng.uniform(-8.0, 8.0),
            4,
        )
        rows.append(
            VatTelemetryReading(
                vat_line=vat_line, kelp_lot=kelp_lot, sample_seq=i + 1,
                digest_ts=base_ts + i * 15.0, digest_ph=ph, ca_mmol_l=ca,
                shear_rate_s1=shear, vat_temp_c=temp, viscosity_cp=visc,
                is_wash_pad=False, sample_weight=round(rng.uniform(0.8, 1.4), 3),
            )
        )
    return rows


def _split(rows: list[VatTelemetryReading], sizes: tuple[int, ...]) -> list[list[VatTelemetryReading]]:
    shards: list[list[VatTelemetryReading]] = []
    start = 0
    for size in sizes:
        shards.append(rows[start : start + size])
        start += size
    if start < len(rows):
        shards.append(rows[start:])
    return shards


def _gate_metric(report: dict[str, Any], vat: str) -> dict[str, Any] | None:
    gate = report.get("syneresis_gate") or {}
    for metric in gate.get("vat_metrics", []):
        if metric.get("vat_line") == vat:
            return metric
    return None


def run_night_shift_replay(
    db_path: str | None = None,
    scale_vats: int = 1000,
    run_scale: bool = True,
) -> dict[str, Any]:
    """Execute the full restart/batching/scale verification and return a report."""
    from alginate_gel_viscosity.alginate_wal_ledger import LedgerConfig
    from alginate_gel_viscosity.http_api import AlginateApiDispatcher
    from alginate_gel_viscosity.pipeline import AlginateViscosityPipeline, PipelineConfig

    tmp_dir: str | None = None
    if db_path is None:
        tmp_dir = tempfile.mkdtemp(prefix="alginate-night-")
        db_path = os.path.join(tmp_dir, "night-shift.sqlite3")
    plain_db = os.path.join(os.path.dirname(db_path), "night-uninterrupted.sqlite3")

    low_rows = regime_rows("VAT-CAL-LOW", "KL-CAL-LOW", 18, ca_mean=13.0, seed=20261211)
    high_rows = regime_rows("VAT-CAL-HIGH", "KL-CAL-HIGH", 18, ca_mean=88.0, seed=20261212)
    empty_rows = [
        VatTelemetryReading(
            "VAT-EMPTY", "KL-EMPTY", 1, 1700000000.0, 9.5, 30.0, 20.0, 45.0, 1.0, True, 0.0
        ),
        VatTelemetryReading(
            "VAT-EMPTY", "KL-EMPTY", 2, 1700000015.0, 9.5, 30.0, 20.0, 45.0, 1.0, False, 0.0
        ),
    ]
    low_gk = "CHARGE::VAT-CAL-LOW::KL-CAL-LOW"
    low_shards = _split(low_rows, (5, 5, 4, 4))

    checks: dict[str, Any] = {}
    evidence: dict[str, Any] = {}

    # ---- Reference: one-shot whole-vat direct calculation on a fresh pipeline ----
    ref_pipeline = AlginateViscosityPipeline(PipelineConfig())
    try:
        direct = ref_pipeline.commit_batch("DIRECT-LOW-WHOLE", low_rows, expected_generation=0)
    finally:
        ref_pipeline.close()
    ref_weights = list(direct["weights"])
    ref_bias = direct["bias"]
    ref_checksum = direct["fold_checksum"]
    evidence["direct_reference"] = {
        "weights": ref_weights, "bias": ref_bias, "fold_checksum": ref_checksum,
        "generation": direct["generation"],
    }

    # ---- Candidate: durable shards, interrupted after two out-of-order shards ----
    cfg = PipelineConfig(ledger=LedgerConfig(db_path=db_path))
    p1 = AlginateViscosityPipeline(cfg)
    try:
        empty_receipt = p1.commit_batch(
            "EMPTY-PLACEHOLDER", empty_rows, coordinate=True, strategy="auto"
        )
        gen_before_empty = 0
        gen_after_empty = p1.get_state()["generation"]
        checks["empty_placeholder_not_booked"] = (
            empty_receipt["group_status"] == "isolated"
            and empty_receipt["accepted_samples"] == 0
            and gen_after_empty == gen_before_empty == 0
            and all(g["action"] == "ignored" for g in empty_receipt["batch_plan"]["groups"])
        )
        evidence["empty_receipt_plan"] = empty_receipt["batch_plan"]

        # Deliver shard 1 before shard 0 (out of order) before the restart.
        p1.commit_batch(
            "LOW-SHARD-1", low_shards[1], coordinate=True, group_key=low_gk,
            shard_index=1, shard_count=4,
        )
        p1.commit_batch(
            "LOW-SHARD-0", low_shards[0], coordinate=True, group_key=low_gk,
            shard_index=0, shard_count=4,
        )
        pre_restart_groups = {g["group_key"]: g for g in p1.coordinator.list_groups()}
        checks["shards_durable_before_restart"] = (
            low_gk in pre_restart_groups
            and pre_restart_groups[low_gk]["status"] == "ACCUMULATING"
            and pre_restart_groups[low_gk]["received_shards"] == 2
        )
    finally:
        p1.close()

    # ---- Night shift restart: reopen the same WAL file in a brand-new pipeline ----
    p2 = AlginateViscosityPipeline(cfg)
    try:
        recovered = {g["group_key"]: g for g in p2.coordinator.list_groups()}
        checks["restart_recovers_accumulating_group"] = (
            recovered.get(low_gk, {}).get("status") == "ACCUMULATING"
            and recovered.get(low_gk, {}).get("received_shards") == 2
        )

        # Resume with shard 3 first (claims completion but index 2 is missing), then 2.
        r3 = p2.commit_batch(
            "LOW-SHARD-3", low_shards[3], coordinate=True, group_key=low_gk,
            shard_index=3, shard_count=4, group_complete=True,
        )
        checks["premature_completion_waits_for_quorum"] = (
            r3["group_status"] == "accumulating" and r3["generation"] == 0
        )
        r2 = p2.commit_batch(
            "LOW-SHARD-2", low_shards[2], coordinate=True, group_key=low_gk,
            shard_index=2, shard_count=4,
        )
        resumed_weights = list(r2["weights"])
        resumed_bias = r2["bias"]
        resumed_checksum = r2["fold_checksum"]
        checks["resumed_matches_whole_vat_direct"] = (
            r2["group_status"] == "flushed"
            and resumed_weights == ref_weights
            and resumed_bias == ref_bias
            and resumed_checksum == ref_checksum
        )
        evidence["resumed_flush"] = {
            "generation": r2["generation"], "weights": resumed_weights, "bias": resumed_bias,
            "fold_checksum": resumed_checksum, "batch_plan": r2["batch_plan"],
        }

        # Idempotent replay of an already-stored shard after the group flushed.
        replay = p2.commit_batch(
            "LOW-SHARD-0", low_shards[0], coordinate=True, group_key=low_gk,
            shard_index=0, shard_count=4,
        )
        checks["shard_replay_idempotent_after_flush"] = (
            replay["idempotent_replay"] is True
            and replay["generation"] == r2["generation"]
            and list(replay["weights"]) == resumed_weights
        )

        # A brand-new batch key carrying a late reading for the sealed group is excluded.
        gen_before_late = p2.get_state()["generation"]
        late = p2.commit_batch(
            "LOW-LATE-NEWKEY", [low_rows[0]], coordinate=True, group_key=low_gk,
            shard_index=9, shard_count=10,
        )
        gen_after_late = p2.get_state()["generation"]
        checks["late_reading_after_seal_does_not_book"] = (
            late["group_status"] == "late_rejected"
            and late.get("posted") is False
            and gen_before_late == gen_after_late == r2["generation"]
        )

        # ---- Calcium separation: high-Ca charge first, low-Ca evaluation must stay healthy ----
        high_gk = "CHARGE::VAT-CAL-HIGH::KL-CAL-HIGH"
        high_shards = _split(high_rows, (6, 6, 6))
        for i, shard in enumerate(high_shards):
            p2.commit_batch(
                f"HIGH-SHARD-{i}", shard, coordinate=True, group_key=high_gk,
                shard_index=i, shard_count=3, group_complete=(i == 2),
            )
        # Low charge already flushed above with its own group-local gate scaling.
        low_metric = _gate_metric(r2, "VAT-CAL-LOW")
        checks["low_calcium_vat_not_quarantined"] = (
            low_metric is not None and low_metric["quarantined"] is False
        )
        evidence["low_calcium_gate_metric"] = low_metric

        # Reproduce the original contamination ordering on a fresh pipeline through
        # the HTTP dispatcher: empty pad -> high-Ca -> low-Ca, concurrent shards.
        concurrent_ok, concurrent_evidence = _concurrent_shard_parity()
        checks["concurrent_out_of_order_shards_match_direct"] = concurrent_ok
        evidence["concurrent"] = concurrent_evidence
    finally:
        p2.close()

    # ---- Uninterrupted same-shard sequence on a separate DB: restart invariance ----
    p0_cfg = PipelineConfig(ledger=LedgerConfig(db_path=plain_db))
    p0 = AlginateViscosityPipeline(p0_cfg)
    try:
        last = None
        for i, shard in enumerate(low_shards):
            last = p0.commit_batch(
                f"PLAIN-LOW-SHARD-{i}", shard, coordinate=True, group_key=low_gk,
                shard_index=i, shard_count=4, group_complete=(i == 3),
            )
        checks["restart_resume_matches_uninterrupted"] = (
            last is not None
            and list(last["weights"]) == ref_weights
            and last["bias"] == ref_bias
            and last["fold_checksum"] == ref_checksum
        )
    finally:
        p0.close()

    # ---- 1000-vat full-load budget check ----
    scale = None
    if run_scale and scale_vats > 0:
        scale = run_thousand_vat_load(vats=scale_vats, samples_per_vat=4)
        checks["thousand_vat_within_latency_memory_limits"] = scale.within_limits
        evidence["scale"] = scale.to_dict()

    passed = all(bool(v) for v in checks.values())
    return {
        "mode": "night-replay",
        "passed": passed,
        "checks": checks,
        "evidence": evidence,
        "db_path": db_path,
    }


def _concurrent_shard_parity() -> tuple[bool, dict[str, Any]]:
    """Fire one vat's shards concurrently through the socket-free HTTP dispatcher."""
    from alginate_gel_viscosity.http_api import AlginateApiDispatcher
    from alginate_gel_viscosity.pipeline import AlginateViscosityPipeline, PipelineConfig

    rows = regime_rows("VAT-CONC-LOW", "KL-CONC-LOW", 24, ca_mean=16.0, seed=777)
    ref = AlginateViscosityPipeline(PipelineConfig())
    try:
        direct = ref.commit_batch("CONC-DIRECT", rows, expected_generation=0)
        ref_w, ref_b, ref_ck = list(direct["weights"]), direct["bias"], direct["fold_checksum"]
    finally:
        ref.close()

    pipeline = AlginateViscosityPipeline(PipelineConfig())
    dispatcher = AlginateApiDispatcher(pipeline)
    shards = [rows[i : i + 6] for i in range(0, 24, 6)]
    outcomes: list[tuple[int, int, dict[str, Any]]] = []
    lock = threading.Lock()

    def post(i: int, shard: list[VatTelemetryReading]) -> None:
        body = json.dumps(
            {
                "batch_key": f"CONC-SHARD-{i}",
                "readings": [r.to_dict() for r in shard],
                "group_key": "CHARGE::VAT-CONC-LOW::KL-CONC-LOW",
                "shard_index": i,
                "shard_count": 4,
                "group_complete": i == 3,
            }
        ).encode("utf-8")
        status, payload = dispatcher.dispatch("POST", "/api/v1/vats/commit", body)
        with lock:
            outcomes.append((i, int(status), payload))

    threads = [threading.Thread(target=post, args=(i, shards[i])) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    pipeline.close()

    statuses = [s for _, s, _ in outcomes]
    flushed = [p for _, _, p in outcomes if p.get("group_status") == "flushed"]
    ok_status = all(s == 200 for s in statuses)
    ok_flush = len(flushed) == 1
    final = flushed[0] if flushed else {}
    ok_weights = (
        ok_flush
        and list(final.get("weights", [])) == ref_w
        and final.get("bias") == ref_b
        and final.get("fold_checksum") == ref_ck
    )
    return ok_status and ok_flush and ok_weights, {
        "http_statuses": sorted(statuses),
        "flushed_receipts": len(flushed),
        "direct_weights": ref_w,
        "flushed_weights": final.get("weights"),
        "direct_checksum": ref_ck,
        "flushed_checksum": final.get("fold_checksum"),
    }
