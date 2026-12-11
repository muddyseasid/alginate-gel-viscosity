# Design Overview: Alginate Gel Viscosity Control

## System Objectives

During industrial sodium alginate production, kelp biomass undergoes alkaline `Na2CO3` extraction followed by `CaCl2` ionic crosslinking across parallel reactor vat lines. Online rheology sensors report digestion pH, `Ca2+` concentration, viscometer shear rate, vat temperature, and resulting gel viscosity (`cP`).

Because reactor lines emit telemetry asynchronously in varying micro-batch sizes, shard splits, and arrival permutations, downstream regression calibration must guarantee:

1. **Execution-mode equivalence**: Single-sample, micro-batch, full-batch, shuffled, sharded, and wash-padded runs produce bit-identical fold checksums and regression weight updates.
2. **Numerical resilience**: Large sensor baseline offsets, constant channels, empty vat intervals, extreme quality logits, and non-finite sensor faults never corrupt model state.
3. **Transactional state coherence**: Optimistic generation locking, idempotent batch keys, late-vat retraction, and version rollback keep persistence and in-memory computational state fenced together.

## Module Dependency Graph

All seven subpackages interact strictly through their public `__init__.py`, `contracts.py`, and `service.py` boundaries in an acyclic hierarchy:

- **Layer 0**: `kelp_vat_ingest`, `alginate_wal_ledger`
- **Layer 1**: `gel_rheology_norm` -> `kelp_vat_ingest.contracts`
- **Layer 2**: `calcify_shard_fold` -> `kelp_vat_ingest.contracts`, `gel_rheology_norm.contracts`
- **Layer 3**:
  - `polymer_grad_accum` -> `calcify_shard_fold.contracts`
  - `syneresis_gate` -> `calcify_shard_fold.contracts`
- **Layer 4**: `gel_parity_suite` -> Layer 0..3 subpackages
- **Layer 5**: `batch_coordinator` (pure `BatchPlanner` + WAL-backed `BatchCoordinator`) -> `kelp_vat_ingest.contracts`, `alginate_wal_ledger`; it never imports `pipeline` (the pipeline injects its services and the shared `canonical_commit` chain)
- **Orchestration**: `pipeline.py` -> Layer 0..5 subpackages; `http_api.py` -> `pipeline.py`; `cli.py` -> `pipeline.py`, `http_api.py`, `gel_parity_suite`, `batch_coordinator.scenarios`

## Key Engineering Choices

### Shift-Invariant Normalization

Raw ADC strain-gauge offsets or cumulative thermal drift can shift readings to large magnitudes (`10^9 + delta`). `gel_rheology_norm` computes a trimmed interior anchor in 28-digit `Decimal` precision and subtracts that anchor from all channel samples before computing weighted mean shift and variance. Constant channels (`variance <= 1e-18`) fall back cleanly to unit scale with zeroed transformed coordinates, and empty vat slices emit a valid identity scaler snapshot.

### Radix-Bucketed Pairwise Folding and Exact Retraction

`calcify_shard_fold` quantizes each scaled sample's additive sufficient statistics (`total_weight`, `feature_sum`, `feature_sq_sum`, upper-triangular `X^T W X`, `X^T W y`, `target_sum`, `target_sq_sum`) to `1e-12` and reduces leaves via radix-bucketed balanced pairwise trees in `Decimal(prec=28)`. A modular 256-bit additive key ring digest tracks included canonical keys in `O(1)` space and supports exact subtraction when a late-invalidated kelp lot is retracted.

### L2-Proximal Micro-Batch Updates and Rollback Fencing

`polymer_grad_accum` reconstructs exact unnormalized MSE gradient numerators directly from staged sufficient statistics. Applying a step divides by staged total weight, clips L2 norm to `max_grad_norm`, applies thermal damping `base_lr / (1 + damping * step_index)`, and executes the closed-form L2-proximal weight contraction. Any rollback atomically restores checkpoint weights and wipes all staged sufficient-statistic buffers while fencing stale generation submissions.

### Syneresis Drift Gate and WAL Persistence

`syneresis_gate` evaluates per-vat water-bleed risk, isolates outlier vats using robust median/MAD and threshold rules, and weights healthy vats through shifted exponential normalization safe against extreme positive or negative logits. `alginate_wal_ledger` stores generation checkpoints, commit receipts, and retraction entries in SQLite WAL mode under `BEGIN IMMEDIATE` transactions, mirroring the active generation to disk via temporary-file `fsync` + atomic rename when configured.

### Calcium-Aware Shard Batching and Restart Convergence

The night-shift incident showed that splitting one whole reactor charge into concurrent, out-of-order commits (each applying its own optimizer step against a first-shard-fitted scaler) cannot reproduce whole-vat direct weights, and that pooling an empty placeholder or a high-calcium shard before a low-calcium vat distorts the latter's gate. `batch_coordinator` resolves this with a deterministic policy layer behind the unchanged commit endpoint:

1. `BatchPlanner` classifies each validated sample's calcium band and proposes groups. `auto` uses canonical `(vat_line, kelp_lot)` affinity; divergent bands force per-vat splitting (calcium guard), while homogeneous small cohorts may coalesce for throughput. Every decision carries reason codes and Chinese rationale into the receipt's `batch_plan`.
2. Shard envelopes and per-group scoped payloads are persisted in new WAL tables; readiness is quorum-based (shard indices/count, completion marker, sample/shard windows, explicit flush), so a completion marker arriving before its peers only waits.
3. A ready group is flushed by calling the pipeline's shared `canonical_commit` over the union of its persisted shards — the identical code path as a one-shot direct commit — giving bit-identical weights by construction. A process-wide `RLock` serializes the read-compute-commit section; the ledger `BEGIN IMMEDIATE` fence remains the cross-process guarantee.
4. On startup the coordinator rebuilds `ACCUMULATING` groups and reconciles crash-window flushes via the deterministic `coord-flush::<group_key>` receipt; rollback reopens groups past the target generation. Empty/filtered payloads never create a generation; sealed-group late keys and already-committed canonical keys are excluded.
5. Gate folds use a per-vat-local scaler so cross-calcium normalization cannot false-quarantine a low-calcium vat, while the booked regression statistics keep the canonical group scaler.

The 1000-vat load path streams one small group per vat through the same tables and commit chain; measured P95 latency is ~5 ms and `tracemalloc` peak is well under the repository's existing 16 MiB benchmark cap.

## Planned Phase-2 Extensions

- **Adaptive multi-lot scaler windows**: Support sliding generation windows for seasonal kelp composition shifts while preserving rollback-pinned scaler snapshots.
- **Distributed coordinator consensus**: Replace single-file WAL locking with lease-backed remote ledger coordination for multi-plant deployments.
- **Per-vat viscosity residual telemetry**: Expose per-vat prediction residual histograms through an additional read-only HTTP route.
