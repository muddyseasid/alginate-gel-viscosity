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
- `python3 -m alginate_gel_viscosity serve [--host HOST] [--port PORT] [--db-path PATH] [--mirror-path PATH]`

## Phase-2 Specification Notes

Future milestones may introduce authenticated API tokens for remote reactor gateways and batched retraction endpoints (`POST /api/v1/vats/retract`) reusing the existing `AlginateViscosityPipeline.retract_vat_batch` method.
