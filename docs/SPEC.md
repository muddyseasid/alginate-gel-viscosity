# Technical Specification: Alginate Gel Viscosity Control

## Telemetry Record Schema

Each reactor telemetry input (`VatTelemetryReading`) contains:

- `vat_line` (`str`): Reactor line identifier (e.g., `VAT-A`).
- `kelp_lot` (`str`): Kelp digestion lot identifier (e.g., `KL-2026-01`).
- `sample_seq` (`int`): Sequence number within the lot.
- `digest_ts` (`float`): Unix timestamp (seconds) of extraction/gelation measurement.
- `digest_ph` (`float`): Alkaline `Na2CO3` digestion pH (`5.5` to `14.0`).
- `ca_mmol_l` (`float`): Calcium ion crosslink concentration (`>= 0.0`).
- `shear_rate_s1` (`float`): Viscometer shear rate (`>= 0.0`).
- `vat_temp_c` (`float`): Reactor vat temperature in Celsius (`0.0` to `110.0`).
- `viscosity_cp` (`float`): Measured gel viscosity in centipoise (regression target).
- `is_wash_pad` (`bool`, default `false`): Marks rinse/wash-water flush or padding slots excluded from modeling.
- `sample_weight` (`float`, default `1.0`): Positive observation weight; values `<= 0` are masked with wash pads.

Canonical sample ordering key: `(vat_line, kelp_lot, sample_seq)`.

## Numerical & Persistence Invariants

1. **Wash-water & Sentinel Isolation**: Readings with `is_wash_pad=true`, `sample_weight <= 0`, or non-finite numeric fields (`NaN`, `+Inf`, `-Inf`) are rejected at intake and never influence scaler statistics, folds, or gradients.
2. **Causal Cutoff**: When `cutoff_ts` is supplied, any reading with `digest_ts > cutoff_ts` is discarded prior to normalization and folding.
3. **Shift Invariance**: Adding a large constant offset (e.g., `+1e9`) to a channel produces identical variance, standard deviation, and scaled coordinates.
4. **Six-Mode Bit Equivalence**: `full`, `single`, `micro`, `shuffled`, `sharded`, and `padded` modes produce identical `fold_checksum`, regression `weights`, and `bias` (`max_abs_diff == "0"`).
5. **Exact Late Retraction**: Applying a `RetractionDelta` for lot `B` to `fold(A + B)` produces the exact same `fold_checksum` and `key_ring_hash` as `fold(A)`.
6. **Overflow/Underflow-Safe Weighting**: `safe_shifted_softmax` remains finite and normalized to `1.0` across extreme logit ranges (`[-1500, +1500]`).
7. **Transactional Fencing**:
   - Duplicate `batch_key` with identical `payload_hash` returns `idempotent_replay=true` without mutating state.
   - Duplicate `batch_key` with mismatched `payload_hash` fails with HTTP `409` (`BatchKeyConflictError`).
   - Stale `expected_generation` fails with HTTP `409` (`OptimisticGenerationConflictError` / `GenerationFenceError` / `RecipeGenerationFenceError`).
   - Rollback to `target_generation` deletes newer generations, marks newer receipts `ROLLED_BACK`, wipes staged gradient buffers, resets scaler and syneresis quarantine state, and atomically updates the JSON mirror.

## HTTP Interface Contract

All responses are JSON (`application/json; charset=utf-8`):

- `GET /healthz` -> `200 OK`: `{"generation": int, "journal_mode": str, "service": "alginate_gel_viscosity", "status": "ok"}`
- `GET /routes` -> `200 OK`: `{"routes": [...]}`
- `GET /api/v1/vats/state` -> `200 OK`: active generation, weights, bias, fold checksum, quarantined vats, recent receipts.
- `POST /api/v1/vats/commit` -> `200 OK` / `400 Bad Request` / `409 Conflict`: accepts `batch_key`, `readings`, optional `expected_generation`, `cutoff_ts`, `apply_step`.
- `POST /api/v1/vats/rollback` -> `200 OK` / `400 Bad Request`: accepts `target_generation`.
- `POST /api/v1/vats/parity` -> `200 OK` / `400 Bad Request`: accepts optional `readings` (or `count`, `seed`), `cutoff_ts`.

## CLI Contract

- `python3 -m alginate_gel_viscosity demo [--count N] [--seed S]`
- `python3 -m alginate_gel_viscosity bench [--items N] [--batches B] [--seed S]`
- `python3 -m alginate_gel_viscosity fault-replay [--db-path PATH] [--mirror-path PATH]`
- `python3 -m alginate_gel_viscosity night-replay [--db-path PATH] [--scale-vats N] [--no-scale]`
- `python3 -m alginate_gel_viscosity batch [--db-path PATH] [--scale-vats N] [--no-scale]` (alias of `night-replay`)
- `python3 -m alginate_gel_viscosity scale [--vats 1000] [--samples-per-vat 4] [--seed S] [--db-path PATH]`
- `python3 -m alginate_gel_viscosity serve [--host HOST] [--port PORT] [--db-path PATH] [--mirror-path PATH]`

## Batch Coordination Contract (Night-Shift Restart)

The reactor commit endpoint remains the single ingestion entry point. A request may
carry optional shard-coordination fields (all aliases accepted by the HTTP layer):

- group identity: `group_key` (`group_id` / `batch_group` / `batch_id` / `vat_batch` /
  `charge_id` / `shard_group` / `group`, or a nested `coordination` object);
- shard position: `shard_index` (0-based; `shard_no`/`shard_number` is 1-based),
  `shard_count` (`num_shards` / `total_shards` / `shard_total`);
- completion: `group_complete` (`complete` / `final_shard` / `is_final` / `last_shard`);
- policy: `strategy` ∈ `auto` (default) | `vat_lot` | `calcium_cohort` | `per_request`;
- `coordinate: true` opts into the durable coordinator even without shard metadata;
- `flush` / `force_flush` immediately flushes the affected group.

Invariants added by the coordinator (`batch_coordinator` subpackage):

8. **Whole-charge equivalence**: shards of one decided group are persisted in WAL tables
   (`coord_submissions`, `coord_groups`, `coord_group_shards`) and, when the group becomes
   ready (index/count quorum, completion marker without count, sample/shard window, or
   explicit flush/drain), are merged through the exact same
   `AlginateViscosityPipeline.canonical_commit` chain as a one-shot whole-vat direct
   commit. Booked `weights`, `bias`, and `fold_checksum` are therefore bit-identical
   regardless of shard split, concurrency, or arrival permutation.
9. **Restart convergence**: reopening the same SQLite file rebuilds `ACCUMULATING` groups
   from durable shard rows; a crash between canonical commit and group finalization is
   reconciled via the deterministic flush key `coord-flush::<group_key>` and the
   idempotent receipt. Resume after interruption yields the same weights as an
   uninterrupted run. Rollback reopens groups flushed above `target_generation` and forgets
   their committed keys; `drain` reproduces the rolled-forward trajectory.
10. **Placeholder/stale isolation**: submissions with zero accepted readings
    (wash pads, `sample_weight <= 0`, non-finite, out-of-range, cutoff-dropped) are audited
    as `action="ignored"` and never advance `generation` or mutate scaler/fold/weights.
    Shards arriving after a group is `FLUSHED` with a new `batch_key` are
    `late_rejected`; re-delivery of the same `batch_key` is `idempotent_replay`. Canonical
    keys already recorded in `coord_committed_keys` are excluded from later flushes and
    counted as `stale_committed_skipped`.
11. **Calcium-aware grouping with receipt basis**: `auto` groups by canonical
    `(vat_line, kelp_lot)` affinity; divergent calcium bands (`ca_low_max=25`,
    `ca_high_min=60` mmol/L) force per-vat-lot splitting (`CA_BAND_DIVERGENCE_SPLIT`) so
    high-Ca shards cannot distort low-Ca evaluation; homogeneous bands under
    `coalesce_max_samples=256` may coalesce (`SAME_CA_BAND_COALESCE`) to avoid per-vat
    barrier stalls. Every commit response contains `batch_plan` with deterministic
    `plan_id`, per-group `action`/`reason_codes`, structured `decision_basis`
    (thresholds and per-cluster Ca evidence), and human-readable `rationale`.
    Syneresis gate folds are additionally computed with a per-vat-local scaler so
    cross-calcium scaling cannot false-quarantine a low-Ca vat.
12. **Scale budgets**: at 1000 vats × 4 samples through the real commit+WAL path the
    reference machine measured P95 commit latency ≈ 5 ms (limit `scale_p95_limit_ms=100`)
    and tracemalloc peak ≈ 0.3 MiB (limit `scale_memory_limit_kib=16384`, inherited from
    the bounded-memory benchmark cap). `python3 -m alginate_gel_viscosity scale` and the
    `thousand_vat_within_latency_memory_limits` check enforce these gates.

Additional routes:

- `POST /api/v1/vats/batch-plan` -> `200`: dry-run `BatchPlan` for a payload (no state change).
- `GET /api/v1/vats/groups` -> `200`: durable coordination groups and statuses.
- `POST /api/v1/vats/groups/flush` (`{"group_key": ...}`) -> `200` / `400`: flush one group.

## Phase-2 Specification Notes

Future milestones may introduce authenticated API tokens for remote reactor gateways and batched retraction endpoints (`POST /api/v1/vats/retract`) reusing the existing `AlginateViscosityPipeline.retract_vat_batch` method.
