# Technical Specification: cathode-copper-accum

## 1. Runtime and Dependency Contract

- **Language**: Python 3.11+ standard library only (`sqlite3`, `decimal`, `dataclasses`, `hashlib`, `json`, `math`, `http.server`, `argparse`, `tracemalloc`, `threading`, `unittest`).
- **Third-Party Packages**: None (`dependencies = []` in `pyproject.toml`).
- **Storage**: Embedded SQLite 3 database initialized with `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, and `PRAGMA foreign_keys=ON`.

## 2. Domain Data Contracts

### 2.1 CellReading (`cellhouse_slice`)
- `reading_id: str` — Unique sensor sample identifier.
- `cell_bank: str` — Electrolytic cell bank code (for example `BANK-A`).
- `cathode_slot: int` — Starter-sheet hanger slot index (`>= 0`).
- `harvest_ts: float` — Harvest cycle timestamp in seconds.
- `current_density: float` — Applied current density (A/m2).
- `cu_conc_gl: float` — Electrolyte Cu2+ concentration (g/L).
- `h2so4_conc_gl: float` — Electrolyte H2SO4 concentration (g/L).
- `additive_ratio: float` — Glue-to-thiourea dosing ratio.
- `cell_voltage_mv: float` — Measured cell terminal voltage (mV).
- `peel_rate: float` — Observed cathode nodule peel-rate target.
- `is_padding: bool` — Frame padding indicator (`True` rows are excluded).
- `cell_online: bool` — Active cell indicator (`False` rows are excluded).
- `dosing_version: str` — Active electrolyte additive recipe tag.

### 2.2 Numerical Invariants
1. **Six-Mode Equivalence**: `single`, `micro`, `full`, `shuffled`, `sharded`, and `padded` runs over the same cohort MUST yield `max_grad_abs_diff == 0` and `max_weight_abs_diff == 0`.
2. **Offset Shift Invariance**: Adding a constant shift `+1e9` to telemetry channels MUST preserve normalized feature values and scale statistics without cancellation loss.
3. **Zero-Variance and Empty-Bank Safety**: Constant channels MUST return normalized `0` without division errors; empty banks MUST return a valid fallback profile.
4. **Causal Cutoff Isolation**: Readings with `harvest_ts > cutoff_ts` MUST be rejected before normalization and reduction.
5. **Extreme Score Stability**: Bank severity scores spanning `[-1000, +1000]` MUST yield finite normalized weights summing to `1.0` without overflow or underflow, invariant to constant shifts.
6. **Exact Retraction**: Subtracting a retracted cell's `RetractionDelta` from `ReducedBatchStats` MUST match full recomputation without that cell (`grad_digest` identical).
7. **Atomic Rollback Fencing**: Rolling back from epoch `E` to `T < E` MUST increment `fencing_token`, purge uncommitted staged gradients, restore normalization/weights/drift state to `T`, and reject subsequent writes presenting stale tokens.
8. **Adjudicated Withdrawal Boundary**: Withdrawing a committed batch at epoch `E_w` MUST adjudicate the boundary as the parent epoch of `E_w` inside one `BEGIN IMMEDIATE` transaction, mark the batch `withdrawn` (terminal), roll back all active epochs and committed batches beyond the boundary, and increment `fencing_token`. The withdrawn batch MUST never be re-committed or replayed (`WithdrawnBatchError`), whatever payload is presented.
9. **Deterministic Suffix Replay**: After withdrawal, the rolled-back suffix MUST be replayed in epoch order from persisted first-version payloads through the standard commit path. The resulting weights, RMS state, drift EMA, and quarantine set MUST be bit-identical to a chain that never contained the withdrawn batch (clean-chain equivalence), so the withdrawn batch cannot bleed into new tanks.
10. **Out-of-Order Replay Equivalence**: Re-deliveries of old batches MUST be adjudicated deterministically: committed batches return their first-version receipt idempotently without state mutation; rolled-back batches are fenced (`RolledBackBatchError`) unless re-admitted through adjudicated replay with a payload hash equal to the first committed version; any hash divergence MUST raise `BatchKeyConflictError`.
11. **Verifiable Withdrawal Evidence**: Every withdrawal MUST persist an auditable record (boundary epoch, replay map, per-batch gradient digests, payload verification) plus a SHA-256 `evidence_digest` over the canonical adjudication payload, and repeated withdrawal of the same batch MUST return the persisted adjudication idempotently.

## 3. SQLite Schema (`tank_epoch_ledger`)

- `ledger_head(singleton_id, active_epoch_id, fencing_token, next_epoch_seq)`
- `tank_epochs(epoch_id, parent_epoch_id, fencing_token, dosing_version, weights_json, norm_json, drift_json, status, created_at)`
- `cathode_batches(batch_key, epoch_id, payload_hash, active_count, grad_digest, status, created_at)` — `status ∈ {committed, rolled_back, withdrawn}`
- `retracted_cells(retraction_id, batch_key, reading_key, epoch_id, reason, created_at)`
- `batch_payloads(batch_key, epoch_id, readings_json, refit_norm, dosing_version, cutoff_ts, created_at)` — persisted canonical first-version payload per committed batch, the sole replay source
- `withdrawn_batches(withdrawal_id, batch_key UNIQUE, epoch_id, boundary_epoch_id, payload_hash, grad_digest, reason, fencing_token, replayed_json, evidence_digest, created_at)` — adjudication and evidence record

All write transitions execute inside explicit `BEGIN IMMEDIATE` transactions.

## 4. CLI and HTTP Interface Specification

### 4.1 CLI (`python3 -m cathode_copper_accum`)
- `demo [--db-path PATH]` — Runs a two-epoch tankhouse cycle and six-mode parity verification; prints JSON summary.
- `bench [--items N] [--batches B] [--seed S]` — Benchmarks streaming throughput, P95 latency (ms), and `tracemalloc` peak memory (KiB).
- `fault-replay [--db-path PATH]` — Executes six-mode parity, idempotency, payload conflict, retraction, and cross-module fenced rollback checks.
- `serve [--host HOST] [--port PORT] [--db-path PATH]` — Starts `ThreadingHTTPServer`.

### 4.2 HTTP Status Codes
- `200 OK`: Successful health, route listing, commit (including idempotent replay), ledger query, rollback, withdrawal adjudication (including idempotent re-withdrawal), withdrawal evidence listing, or parity audit.
- `400 Bad Request`: Missing required JSON fields, invalid numeric types, or unknown `batch_key` on withdrawal.
- `404 Not Found`: Unknown HTTP method or path.
- `409 Conflict`: `BatchKeyConflictError`, `EpochConflictError`, `EpochFenceError`, `DosingFenceError`, `WithdrawnBatchError`, or `RolledBackBatchError`.

### 4.3 Withdrawal and Replay Endpoints
- `POST /api/v1/cells/withdraw` — Body: `{"batch_key": "...", "reason": "..."}`. Adjudicates the withdrawal boundary (parent epoch of the batch's epoch), marks the batch `withdrawn`, rolls back the suffix, restores boundary snapshots, deterministically replays rolled-back batches from persisted first-version payloads, and returns the auditable report (`boundary_epoch_id`, `replayed_batches` with old→new epoch map and per-batch `grad_digest`, `payload_verified` flags, `evidence_digest`). Re-withdrawing the same batch returns `already_withdrawn: true` with the persisted adjudication.
- `GET /api/v1/cells/withdrawals?limit=N` — Lists persisted withdrawal adjudication records (boundary, reason, fencing token, replay map, SHA-256 `evidence_digest`) as verifiable audit evidence.

## 5. Phase-2 Extension Contracts

- **Site-Scoped Keys**: Phase-2 multi-refinery deployment may extend canonical keys with a `site_id` prefix while preserving lexical ordering and SHA-256 payload digests.
- **Persistent Retraction Replay**: Phase-2 automated backfill may trigger epoch rollback and deterministic re-commit of non-retracted readings directly from `retracted_cells` audit entries, reusing the adjudicated replay channel (`replay_batch_epoch`) with first-version payload-hash proof.
