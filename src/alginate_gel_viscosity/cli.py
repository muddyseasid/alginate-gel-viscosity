"""Command-line interface for demo, benchmark, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
from typing import Sequence

from alginate_gel_viscosity.alginate_wal_ledger import LedgerConfig
from alginate_gel_viscosity.gel_parity_suite import (
    GelParitySuiteService,
    generate_synthetic_vat_batch,
)
from alginate_gel_viscosity.http_api import create_http_server
from alginate_gel_viscosity.pipeline import (
    AlginateViscosityPipeline,
    PipelineConfig,
    load_default_config,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="alginate_gel_viscosity",
        description="Deterministic micro-batch rheology control for sodium alginate gel viscosity.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run a multi-vat extraction & gelation demo")
    demo_p.add_argument("--count", type=int, default=40, help="Synthetic vat sample count")
    demo_p.add_argument("--seed", type=int, default=1516, help="Deterministic RNG seed")

    bench_p = sub.add_parser("bench", help="Run bounded-memory O(N) micro-batch benchmark")
    bench_p.add_argument("--items", type=int, default=400, help="Total telemetry items")
    bench_p.add_argument("--batches", type=int, default=20, help="Number of micro-batches")
    bench_p.add_argument("--seed", type=int, default=1516, help="Deterministic RNG seed")

    replay_p = sub.add_parser(
        "fault-replay",
        help="Verify six-mode parity, idempotency, late retraction, and rollback fencing",
    )
    replay_p.add_argument("--db-path", default=":memory:", help="SQLite ledger path")
    replay_p.add_argument("--mirror-path", default=None, help="Optional JSON mirror path")

    night_p = sub.add_parser(
        "night-replay",
        help="Verify night-shift restart shard coordination, calcium batching, and 1000-vat budgets",
    )
    night_p.add_argument("--db-path", default=None, help="SQLite ledger path (default: temp file)")
    night_p.add_argument("--scale-vats", type=int, default=1000, help="Full-load vat count for the scale check")
    night_p.add_argument("--no-scale", action="store_true", help="Skip the thousand-vat scale check")

    batch_p = sub.add_parser(
        "batch",
        help="Run the shard batching/restart/rationale scenario (alias of night-replay)",
    )
    batch_p.add_argument("--db-path", default=None, help="SQLite ledger path (default: temp file)")
    batch_p.add_argument("--scale-vats", type=int, default=1000, help="Full-load vat count for the scale check")
    batch_p.add_argument("--no-scale", action="store_true", help="Skip the thousand-vat scale check")

    scale_p = sub.add_parser("scale", help="Run the 1000-vat full-load latency/memory budget check")
    scale_p.add_argument("--vats", type=int, default=1000, help="Number of reactor vats")
    scale_p.add_argument("--samples-per-vat", type=int, default=4, help="Samples per vat")
    scale_p.add_argument("--seed", type=int, default=20261211, help="Deterministic RNG seed")
    scale_p.add_argument("--db-path", default=None, help="SQLite ledger path (default: temp file)")

    serve_p = sub.add_parser("serve", help="Start HTTP quality-control service")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_p.add_argument(
        "--db-path",
        default=os.environ.get("ALGINATE_DB_PATH", ":memory:"),
        help="SQLite WAL path",
    )
    serve_p.add_argument(
        "--mirror-path",
        default=os.environ.get("ALGINATE_MIRROR_PATH"),
        help="Optional atomic JSON mirror path",
    )
    return parser


def run_demo(count: int = 40, seed: int = 1516) -> dict[str, object]:
    """Execute a multi-lot alginate extraction and calcium gelation demo."""
    pipeline = AlginateViscosityPipeline(load_default_config())
    try:
        lot_1 = generate_synthetic_vat_batch(
            count=count // 2, seed=seed, include_wash_pads=True, lot_prefix="KL-DEMO-A"
        )
        lot_2 = generate_synthetic_vat_batch(
            count=count - (count // 2),
            seed=seed + 1,
            base_ts=1700005000.0,
            lot_prefix="KL-DEMO-B",
        )
        c1 = pipeline.commit_batch("DEMO-BATCH-1", lot_1, expected_generation=0)
        c2 = pipeline.commit_batch("DEMO-BATCH-2", lot_2, expected_generation=1)
        parity = pipeline.run_parity_check(lot_1 + lot_2)
        state = pipeline.get_state()
        return {
            "mode": "demo",
            "batch_1": {
                "generation": c1["generation"],
                "accepted_samples": c1["accepted_samples"],
                "wash_pad_masked": c1["wash_pad_masked"],
            },
            "batch_2": {
                "generation": c2["generation"],
                "accepted_samples": c2["accepted_samples"],
            },
            "six_mode_parity_ok": parity.all_bit_identical,
            "final_state": {
                "generation": state["generation"],
                "total_samples": state["total_samples"],
                "fold_checksum": state["fold_checksum"],
                "weights": state["weights"],
                "bias": state["bias"],
            },
        }
    finally:
        pipeline.close()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit status."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        report = run_demo(count=args.count, seed=args.seed)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["six_mode_parity_ok"] else 1

    if args.command == "bench":
        suite = GelParitySuiteService()
        report = suite.run_bounded_memory_benchmark(
            items=args.items,
            batches=args.batches,
            seed=args.seed,
        )
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        return 0

    if args.command == "fault-replay":
        suite = GelParitySuiteService()
        report = suite.run_fault_replay(
            db_path=args.db_path,
            mirror_path=args.mirror_path,
        )
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        return 0 if report.passed else 1

    if args.command in ("night-replay", "batch"):
        from alginate_gel_viscosity.batch_coordinator.scenarios import run_night_shift_replay

        report = run_night_shift_replay(
            db_path=args.db_path,
            scale_vats=args.scale_vats,
            run_scale=not args.no_scale,
        )
        print(json.dumps(report, indent=2, sort_keys=True, default=str))
        return 0 if report["passed"] else 1

    if args.command == "scale":
        from alginate_gel_viscosity.batch_coordinator.service import run_thousand_vat_load

        report = run_thousand_vat_load(
            vats=args.vats,
            samples_per_vat=args.samples_per_vat,
            seed=args.seed,
            db_path=args.db_path,
        )
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        return 0 if report.within_limits else 1

    if args.command == "serve":
        base = load_default_config()
        cfg = PipelineConfig(
            ingest=base.ingest,
            rheology_norm=base.rheology_norm,
            shard_fold=base.shard_fold,
            grad_accum=base.grad_accum,
            syneresis_gate=base.syneresis_gate,
            ledger=LedgerConfig(db_path=args.db_path, mirror_path=args.mirror_path),
            batch_coordination=base.batch_coordination,
        )
        pipeline = AlginateViscosityPipeline(cfg)
        server = create_http_server(args.host, args.port, pipeline)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
        finally:
            server.server_close()
            pipeline.close()
        return 0

    return 2
