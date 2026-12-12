# Architecture Design: cathode-copper-accum

## 1. System Objectives

`cathode_copper_accum` models starter-sheet cathode nodule peel rates across multi-bank copper electrorefining tankhouses. The core engineering requirement is deterministic numerical equivalence regardless of how telemetry frames are chunked, shuffled, sharded across workers, or padded with offline/corrupted sensor frames, paired with crash-safe SQLite WAL epoch checkpointing and atomic cross-module rollback fencing.

## 2. Package Dependency Graph

All seven domain subpackages reside under `src/cathode_copper_accum/` and communicate strictly through public `__init__.py`, `contracts.py`, or `service.py` boundaries in an acyclic DAG:

```text
cellhouse_slice  tank_epoch_ledger
       |                |
       v                |
nodule_feature_norm     |
       |                |
       v                |
cathode_tree_sum        |
   /        \           |
  v          v          |
plating_grad_accum  dendrite_drift_gate
        \       |       /
         v      v      v
       copper_parity_probe
                |
                v
           pipeline.py -> http_api.py / cli.py
```

## 3. Numerical Invariance and Stability Design

### 3.1 Causal Windowing and Mask Isolation (`cellhouse_slice`)
- Every incoming reading is checked against `is_padding`, `cell_online`, `math.isfinite`, configured PLC error sentinels (`-9999.0`, `-999.0`, `999999.0`), and causal harvest cutoff (`harvest_ts <= cutoff_ts`).
- Rejected rows are recorded in an explicit audit tuple and excluded before normalization, reduction, or payload hashing.
- Active rows are sorted by `(cell_bank, cathode_slot, reading_id)` and hashed via SHA-256 over canonical formatted fields so `payload_hash` is invariant to input arrival order.

### 3.2 Shift-Anchored Normalization (`nodule_feature_norm`)
- Sensor channels with large constant baselines (for example, shifted current density or high-offset cell bus readings) suffer severe precision loss under naive second-moment formulas.
- `NoduleFeatureNormService` computes exact linear quartiles (`Q25`, `Q75`) in 32-digit decimal arithmetic, derives `anchor = (Q25 + Q75) / 2`, and subtracts `anchor` before computing mean offsets and squared deviations.
- Zero-variance channels clamp to safe unit scale with zero normalized output; empty cell banks yield an explicit `empty_bank=True` fallback profile without raising division errors.

### 3.3 Pairwise Binary-Tree Reduction (`cathode_tree_sum`)
- Each active normalized reading produces an exact quantized per-sample squared-loss gradient leaf (`1e-18` step in 32-digit decimal context).
- Leaves are canonically sorted and reduced via an iterative balanced pairwise binary tree.
- Micro-batch and shard outputs merge through the same pairwise binary tree, guaranteeing zero absolute divergence across single-item, micro-batch, full-batch, shuffled, sharded, and padded runs.
- Late-cell retraction computes the exact per-sample leaf delta and subtracts it directly from the reduced totals, matching full recomputation without that cell.

### 3.4 RMS-Damped Gradient Accumulation and Drift Gating
- `PlatingGradAccumService` stages pairwise-reduced micro-batches under `(epoch_id, fencing_token)` verification, computes exact mean gradients, applies L2 norm clipping, updates the RMS-damped second-moment buffer, and steps weights using a cycle-decay learning rate.
- `DendriteDriftGateService` computes per-bank dendrite severity scores and converts them to normalized bank weights by subtracting `max(score)` prior to scaled exponentiation, eliminating overflow and underflow on extreme score inputs while keeping weights invariant to constant score shifts.
- Banks exceeding `quarantine_threshold` are quarantined so outlier tank voltage spikes do not contaminate healthy fleet baseline averages.

## 4. Transactional Persistence and Cross-Module Rollback Fencing

- `TankEpochLedgerService` runs SQLite in WAL mode (`PRAGMA journal_mode=WAL`) and executes every write inside `BEGIN IMMEDIATE`.
- `cathode_batches` enforces `batch_key` idempotency: matching `payload_hash` returns a replayed receipt without double-updating parameters; mismatched `payload_hash` raises `BatchKeyConflictError`.
- `batch_payloads` persists the canonical first-version payload (active readings, `refit_norm`, `dosing_version`, `cutoff_ts`) of every committed batch in the same transaction as the epoch checkpoint. It is the sole deterministic replay source and the verifiable account of what was first admitted.
- `ledger_head` tracks `(active_epoch_id, fencing_token, next_epoch_seq)` for optimistic concurrency checks.
- On rollback (`rollback_to_epoch`), epochs and batches beyond `target_epoch_id` are marked `rolled_back` and `fencing_token` increments monotonically.
- `TankhousePipeline.rollback_epoch` atomically restores saved snapshots into `nodule_feature_norm`, `plating_grad_accum` (purging all uncommitted staged micro-batches), and `dendrite_drift_gate` (clearing post-rollback quarantines) under the new `fencing_token`, ensuring any delayed worker holding an older token is immediately fenced out.

## 5. Adjudicated Withdrawal Boundary and Deterministic Replay

A committed batch that fails recheck (copper nodules above limit) must be expunged without either (a) rolling the whole line back to genesis — which would re-jitter every plating parameter — or (b) merely fencing new batches — which would leave the old bias in the books. The system therefore adjudicates the minimal boundary itself:

1. **Boundary adjudication (one `BEGIN IMMEDIATE`)**: `withdraw_batch(batch_key)` resolves the boundary as the parent epoch of the withdrawn batch's epoch. The batch is marked `withdrawn` — terminal, so it can never be re-committed or replayed (`WithdrawnBatchError` on any re-delivery) — all active epochs and committed batches beyond the boundary are rolled back, the ledger head retreats to the boundary, and `fencing_token` increments to fence stale in-flight writers. Withdrawing an already-withdrawn batch returns the persisted adjudication idempotently.
2. **Deterministic suffix replay**: the pipeline restores normalization/gradient/drift snapshots from the boundary epoch, then replays the rolled-back suffix in epoch order from `batch_payloads` (first-version payloads), re-running the exact standard commit path (re-slice → optional norm refit under the same emptiness/flag condition → normalize → pairwise-tree reduce → RMS-damped commit → drift gate → adjudicated ledger re-commit). Because every stage is deterministic and the optimizer trajectory is restored at the boundary, the rebuilt chain is bit-identical to a chain that never contained the withdrawn batch — its gradient, RMS damping, drift EMA, and quarantine contributions can no longer bleed into new tanks, while benign suffix batches keep their exact first-version influence.
3. **Replay fencing and equivalence**: the adjudicated replay channel (`replay_batch_epoch`) re-admits only `rolled_back` batches whose payload hash equals the first committed version; any divergence raises `BatchKeyConflictError`. Ordinary commits of `rolled_back` batches raise `RolledBackBatchError`, so a late duplicate racing a rollback can never silently re-enter the chain, and out-of-order re-deliveries of still-committed batches return their first-version receipts idempotently.
4. **Verifiable evidence**: each withdrawal persists a `withdrawn_batches` audit record (boundary epoch, fencing token, reason) plus the replay map (old→new epoch ids, old→new gradient digests, payload-verification flags) and a SHA-256 `evidence_digest` over the canonical adjudication payload, exposed through `GET /api/v1/cells/withdrawals` and the ledger summary. Recomputing the digest from the persisted payloads independently verifies the account.
5. **Cost envelope**: the hot commit path adds one canonical JSON serialization plus one `INSERT` per batch; replay is `O(suffix)` exact decimal work with no re-ingestion beyond the persisted payloads, so high-concurrency commit latency and peak memory are unchanged (benchmark gate `linear_bound_ok` must stay green).

## 6. Phase-2 Extension Hooks

The current Phase-1 architecture intentionally leaves clean extension boundaries for future refinery integration:

1. **Multi-Site Refinery Federation**: `ReducedBatchStats` and `BankNormProfile` are fully JSON-serializable, enabling a Phase-2 coordinator to merge pairwise-reduced statistics across separate plants without moving raw telemetry.
2. **Live PLC / OPC-UA Stream Adapter**: `CellhouseSliceService.ingest_batch` accepts any iterable of mapping payloads, allowing a Phase-2 async transport adapter to feed real-time tankhouse frames directly into micro-batch staging.
3. **Non-Linear Peel-Rate Feature Expansion**: `FEATURE_NAMES` and `AccumConfig.feature_dim` parameterize vector width cleanly so Phase-2 spline or quadratic interaction channels can be appended without altering tree reduction or ledger schemas.
