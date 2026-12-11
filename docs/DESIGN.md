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
- **Orchestration**: `pipeline.py` -> Layer 0..4 subpackages; `http_api.py` -> `pipeline.py`; `cli.py` -> `pipeline.py`, `http_api.py`, `gel_parity_suite`

## Key Engineering Choices

### Shift-Invariant Normalization

Raw ADC strain-gauge offsets or cumulative thermal drift can shift readings to large magnitudes (`10^9 + delta`). `gel_rheology_norm` computes a trimmed interior anchor in 28-digit `Decimal` precision and subtracts that anchor from all channel samples before computing weighted mean shift and variance. Constant channels (`variance <= 1e-18`) fall back cleanly to unit scale with zeroed transformed coordinates, and empty vat slices emit a valid identity scaler snapshot.

### Radix-Bucketed Pairwise Folding and Exact Retraction

`calcify_shard_fold` quantizes each scaled sample's additive sufficient statistics (`total_weight`, `feature_sum`, `feature_sq_sum`, upper-triangular `X^T W X`, `X^T W y`, `target_sum`, `target_sq_sum`) to `1e-12` and reduces leaves via radix-bucketed balanced pairwise trees in `Decimal(prec=28)`. A modular 256-bit additive key ring digest tracks included canonical keys in `O(1)` space and supports exact subtraction when a late-invalidated kelp lot is retracted.

### L2-Proximal Micro-Batch Updates and Rollback Fencing

`polymer_grad_accum` reconstructs exact unnormalized MSE gradient numerators directly from staged sufficient statistics. Applying a step divides by staged total weight, clips L2 norm to `max_grad_norm`, applies thermal damping `base_lr / (1 + damping * step_index)`, and executes the closed-form L2-proximal weight contraction. Any rollback atomically restores checkpoint weights and wipes all staged sufficient-statistic buffers while fencing stale generation submissions.

### Syneresis Drift Gate and WAL Persistence

`syneresis_gate` evaluates per-vat water-bleed risk, isolates outlier vats using robust median/MAD and threshold rules, and weights healthy vats through shifted exponential normalization safe against extreme positive or negative logits. `alginate_wal_ledger` stores generation checkpoints, commit receipts, and retraction entries in SQLite WAL mode under `BEGIN IMMEDIATE` transactions, mirroring the active generation to disk via temporary-file `fsync` + atomic rename when configured.

## Planned Phase-2 Extensions

- **Adaptive multi-lot scaler windows**: Support sliding generation windows for seasonal kelp composition shifts while preserving rollback-pinned scaler snapshots.
- **Distributed coordinator consensus**: Replace single-file WAL locking with lease-backed remote ledger coordination for multi-plant deployments.
- **Per-vat viscosity residual telemetry**: Expose per-vat prediction residual histograms through an additional read-only HTTP route.
