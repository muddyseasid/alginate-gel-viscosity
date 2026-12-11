> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Alginate Gel Viscosity Control

Deterministic micro-batch feature reduction, rheology normalization, L2-proximal gradient accumulation, and SQLite WAL quality control for sodium alginate extraction and calcium-crosslinked gel viscosity.

Built strictly on the Python 3.11 standard library with zero third-party runtime dependencies.

## Local Python Quickstart & Verification

Run the full unit test suite directly from the project root using Python 3.11:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

If `pytest` is installed in your local environment, you can also run:

```bash
PYTHONPATH=src pytest -q
```

Run the CLI demonstration, bounded-memory benchmark, and fault-replay verification:

```bash
PYTHONPATH=src python3 -m alginate_gel_viscosity demo --count 40 --seed 1516
PYTHONPATH=src python3 -m alginate_gel_viscosity bench --items 400 --batches 20
PYTHONPATH=src python3 -m alginate_gel_viscosity fault-replay
PYTHONPATH=src python3 -m alginate_gel_viscosity night-replay --scale-vats 1000
PYTHONPATH=src python3 -m alginate_gel_viscosity scale --vats 1000
```

The `night-replay` scenario reproduces the night-shift restart incident end to end:
out-of-order concurrent shards of a low-calcium charge, a real WAL-file reopen
("restart"), empty-vat placeholder isolation, late-reading rejection, idempotent
replay, calcium-aware per-vat grouping, and the 1000-vat latency/memory budget gate.
Every commit receipt carries a `batch_plan` with the grouping decision and its basis.

Start the local HTTP quality-control server directly:

```bash
PYTHONPATH=src python3 -m alginate_gel_viscosity serve --host 127.0.0.1 --port 8000
```

## Domain Architecture & Modules

The codebase is organized into eight isolated subpackages under `src/alginate_gel_viscosity/` following a strict acyclic dependency graph:

- `kelp_vat_ingest`: Validates alkaline kelp digestion (`Na2CO3` pH, `Ca2+` crosslink mmol/L, shear rate `s^-1`, vat temperature `°C`, viscosity `cP`), isolates rinse/wash-water padding slots and non-finite sentinels, enforces causal digestion-lot cutoffs, and assigns deterministic `(vat_line, kelp_lot, sample_seq)` shard keys.
- `gel_rheology_norm`: Applies trimmed-anchor shift-invariant scaling in high-precision `Decimal` arithmetic to protect against high-offset sensor cancellation, constant-channel division by zero, and empty vat batches.
- `calcify_shard_fold`: Performs radix-bucketed pairwise `Decimal(prec=28)` reduction over canonical keys so single-item, micro-batch, full-batch, shuffled, sharded, and padded runs yield bit-identical sufficient statistics and exact late-vat retraction deltas.
- `polymer_grad_accum`: Accumulates micro-batch gel viscosity regression gradients with norm clipping, thermal damping schedule, L2-proximal weight updates, generation fencing, and full staged-gradient wiping on rollback.
- `syneresis_gate`: Scores cross-batch gel water-bleed drift, computes overflow/underflow-safe shifted softmax weights across healthy vats, quarantines degraded outlier vats, and enforces recipe-generation fencing.
- `alginate_wal_ledger`: Persists generation checkpoints, idempotent lot receipts, late-vat retractions, and durable shard-group state in SQLite WAL mode with `BEGIN IMMEDIATE` optimistic generation locks and an optional atomic JSON mirror.
- `gel_parity_suite`: Orchestrates six-mode numerical parity checks, end-to-end fault replay, and `tracemalloc` bounded-memory benchmarking.
- `batch_coordinator`: Decides reactor-shard grouping (`auto` calcium-regime aware affinity vs. same-calcium-cohort coalescing vs. explicit/per-request groups), persists shard groups for restart convergence, serializes concurrent commits, and emits the `batch_plan` rationale in every receipt. The `alginate_gel_viscosity.batching` facade re-exports its public API.

Top-level entrypoints: `pipeline.py` (orchestration), `http_api.py` (`ThreadingHTTPServer` + socket-free dispatcher), `cli.py`, and `__main__.py`.

## HTTP API & Configuration

Runtime defaults live in `config/defaults.json` and can be overridden via CLI flags or environment variables (`ALGINATE_DB_PATH`, `ALGINATE_MIRROR_PATH`).

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/healthz` | Liveness probe, active ledger generation, and SQLite journal mode |
| `GET` | `/routes` | JSON catalog of supported endpoints |
| `POST` | `/api/v1/vats/commit` | Commit a micro-batch of reactor readings with idempotency and generation locking; optional shard-group fields (`group_key`, `shard_index`/`shard_count`, `group_complete`, `strategy`) route through the durable coordinator, and every receipt includes `batch_plan` with the grouping basis |
| `POST` | `/api/v1/vats/batch-plan` | Dry-run the deterministic grouping policy and return the `BatchPlan`/rationale without persisting |
| `GET` | `/api/v1/vats/groups` | List durable shard coordination groups and flush status |
| `POST` | `/api/v1/vats/groups/flush` | Flush one accumulated shard group through the canonical whole-charge chain |
| `GET` | `/api/v1/vats/state` | Inspect active generation, regression weights, fold checksum, coordination groups, and recent receipts |
| `POST` | `/api/v1/vats/rollback` | Roll back to a prior generation and atomically fence downstream modules and coordinator groups |
| `POST` | `/api/v1/vats/parity` | Run six-mode bit-identical parity verification on submitted or synthetic telemetry |

## Phase-2 Evolution Hooks

The current implementation focuses on deterministic single-node execution and local WAL persistence. Clean extension points for future iterations include:

1. **Multi-reactor streaming transport**: Attach a pull-based consumer in front of `AlginateViscosityPipeline.commit_batch` to ingest continuous viscometer telemetry over industrial message queues while retaining existing batch-key idempotency.
2. **Non-linear viscosity kernels**: Extend `calcify_shard_fold` and `polymer_grad_accum` with spline or interaction feature expansions (such as `pH * Ca2+` cross-terms) without altering the canonical radix-bucketed fold contract.
3. **Replicated checkpoint snapshots**: Stream the atomic JSON mirror emitted by `alginate_wal_ledger` to remote object storage for cross-plant audit archiving.

## Optional Container Deployment

To run the HTTP service inside a container mapped to host port `18585`:

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18585/healthz
```

Stop and remove the stack with:

```bash
docker compose down
```
