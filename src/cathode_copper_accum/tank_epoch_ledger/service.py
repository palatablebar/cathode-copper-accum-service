"""SQLite WAL tankhouse epoch ledger with BEGIN IMMEDIATE concurrency control."""

from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .contracts import (
    BatchKeyConflictError,
    BatchLedgerEntry,
    CommitLedgerReceipt,
    EpochConflictError,
    EpochRecord,
    LedgerStateSummary,
    RetractionRecord,
    RolledBackBatchError,
    RollbackLedgerResult,
    SuffixBatchPlan,
    WithdrawalLedgerPlan,
    WithdrawalRecord,
    WithdrawnBatchError,
)

_DDL_STATEMENTS: tuple[str, ...] = (
    "CREATE TABLE IF NOT EXISTS ledger_head ("
    "singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1), "
    "active_epoch_id INTEGER NOT NULL, fencing_token INTEGER NOT NULL, next_epoch_seq INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS tank_epochs ("
    "epoch_id INTEGER PRIMARY KEY, parent_epoch_id INTEGER, fencing_token INTEGER NOT NULL, "
    "dosing_version TEXT NOT NULL, weights_json TEXT NOT NULL, norm_json TEXT NOT NULL, "
    "drift_json TEXT NOT NULL, status TEXT NOT NULL, created_at REAL NOT NULL)",
    "CREATE TABLE IF NOT EXISTS cathode_batches ("
    "batch_key TEXT PRIMARY KEY, epoch_id INTEGER NOT NULL, payload_hash TEXT NOT NULL, "
    "active_count INTEGER NOT NULL, grad_digest TEXT NOT NULL, status TEXT NOT NULL, created_at REAL NOT NULL)",
    "CREATE TABLE IF NOT EXISTS retracted_cells ("
    "retraction_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_key TEXT NOT NULL, "
    "reading_key TEXT NOT NULL, epoch_id INTEGER NOT NULL, reason TEXT NOT NULL, "
    "created_at REAL NOT NULL, UNIQUE(batch_key, reading_key))",
    "CREATE TABLE IF NOT EXISTS batch_payloads ("
    "batch_key TEXT PRIMARY KEY, epoch_id INTEGER NOT NULL, readings_json TEXT NOT NULL, "
    "refit_norm INTEGER NOT NULL, dosing_version TEXT NOT NULL, cutoff_ts REAL, created_at REAL NOT NULL)",
    "CREATE TABLE IF NOT EXISTS withdrawn_batches ("
    "withdrawal_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_key TEXT NOT NULL UNIQUE, "
    "epoch_id INTEGER NOT NULL, boundary_epoch_id INTEGER NOT NULL, payload_hash TEXT NOT NULL, "
    "grad_digest TEXT NOT NULL, reason TEXT NOT NULL, fencing_token INTEGER NOT NULL, "
    "replayed_json TEXT NOT NULL, evidence_digest TEXT NOT NULL, created_at REAL NOT NULL)",
)


class TankEpochLedgerService:
    """Manages atomic epoch checkpoints, idempotent batch commits, and rollbacks."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._init_schema()

    @property
    def db_path(self) -> str:
        return self._db_path

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _immediate_tx(self) -> Iterator[None]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
                self._conn.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def _init_schema(self) -> str:
        with self._lock:
            mode_row = self._conn.execute("PRAGMA journal_mode=WAL").fetchone()
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            with self._immediate_tx():
                for stmt in _DDL_STATEMENTS:
                    self._conn.execute(stmt)
            return str(mode_row[0]) if mode_row else "unknown"

    def ensure_genesis_epoch(
        self, dosing_version: str, weights_json: str, norm_json: str, drift_json: str
    ) -> EpochRecord:
        """Idempotently initialize epoch 0 if the ledger is empty."""
        with self._immediate_tx():
            if self._conn.execute("SELECT 1 FROM ledger_head WHERE singleton_id = 1").fetchone() is None:
                self._conn.execute(
                    "INSERT INTO tank_epochs VALUES (0, NULL, 0, ?, ?, ?, ?, 'active', ?)",
                    (dosing_version, weights_json, norm_json, drift_json, time.time()),
                )
                self._conn.execute("INSERT INTO ledger_head VALUES (1, 0, 0, 1)")
            return self._row_to_epoch(
                self._conn.execute("SELECT * FROM tank_epochs WHERE epoch_id = 0").fetchone()
            )

    def get_head(self) -> tuple[int, int]:
        """Return current (active_epoch_id, fencing_token)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT active_epoch_id, fencing_token FROM ledger_head WHERE singleton_id = 1"
            ).fetchone()
            return (0, 0) if row is None else (int(row[0]), int(row[1]))

    def check_batch_idempotency(self, batch_key: str, payload_hash: str) -> CommitLedgerReceipt | None:
        """Return existing receipt on idempotent replay or raise on payload conflict.

        Withdrawn batches raise :class:`WithdrawnBatchError` and rolled-back batches
        raise :class:`RolledBackBatchError` so late or out-of-order re-deliveries can
        never silently re-enter the active epoch chain.
        """
        with self._lock:
            row = self._conn.execute("SELECT * FROM cathode_batches WHERE batch_key = ?", (batch_key,)).fetchone()
            if row is None:
                return None
            status = str(row["status"])
            if status == "withdrawn":
                raise WithdrawnBatchError(f"batch_key {batch_key!r} was withdrawn and is fenced out")
            if status == "rolled_back":
                raise RolledBackBatchError(
                    f"batch_key {batch_key!r} was rolled back; only adjudicated replay may re-admit it"
                )
            if str(row["payload_hash"]) != payload_hash:
                raise BatchKeyConflictError(f"batch_key {batch_key!r} payload_hash mismatch")
            return CommitLedgerReceipt(
                batch_key, int(row["epoch_id"]), self.get_head()[1], True,
                str(row["payload_hash"]), str(row["grad_digest"]),
            )

    def commit_batch_epoch(
        self, batch_key: str, payload_hash: str, active_count: int, grad_digest: str,
        expected_epoch_id: int, expected_fencing_token: int, dosing_version: str,
        weights_json: str, norm_json: str, drift_json: str,
        readings_json: str = "[]", refit_norm: bool = False, cutoff_ts: float | None = None,
    ) -> CommitLedgerReceipt:
        """Atomically persist a batch, its first-version payload, and its new epoch checkpoint."""
        with self._immediate_tx():
            existing = self._conn.execute(
                "SELECT * FROM cathode_batches WHERE batch_key = ?", (batch_key,)
            ).fetchone()
            if existing is not None:
                status = str(existing["status"])
                if status == "withdrawn":
                    raise WithdrawnBatchError(f"batch_key {batch_key!r} was withdrawn and is fenced out")
                if status == "rolled_back":
                    raise RolledBackBatchError(
                        f"batch_key {batch_key!r} was rolled back; only adjudicated replay may re-admit it"
                    )
                if str(existing["payload_hash"]) != payload_hash:
                    raise BatchKeyConflictError(f"batch_key {batch_key!r} conflict: payload hash mismatch")
                return CommitLedgerReceipt(
                    batch_key, int(existing["epoch_id"]), self.get_head()[1], True,
                    str(existing["payload_hash"]), str(existing["grad_digest"]),
                )

            head = self._conn.execute(
                "SELECT active_epoch_id, fencing_token, next_epoch_seq FROM ledger_head WHERE singleton_id = 1"
            ).fetchone()
            if head is None:
                raise EpochConflictError("ledger genesis epoch not initialized")
            cur_ep, cur_tok, next_ep = int(head[0]), int(head[1]), int(head[2])
            if cur_ep != expected_epoch_id or cur_tok != expected_fencing_token:
                raise EpochConflictError(
                    f"concurrency mismatch: ({expected_epoch_id}, {expected_fencing_token}) != ({cur_ep}, {cur_tok})"
                )

            now = time.time()
            self._conn.execute(
                "INSERT INTO tank_epochs VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?)",
                (next_ep, cur_ep, cur_tok, dosing_version, weights_json, norm_json, drift_json, now),
            )
            self._conn.execute(
                "INSERT INTO cathode_batches VALUES (?, ?, ?, ?, ?, 'committed', ?)",
                (batch_key, next_ep, payload_hash, active_count, grad_digest, now),
            )
            self._persist_payload(batch_key, next_ep, readings_json, refit_norm, cutoff_ts, now, dosing_version)
            self._conn.execute(
                "UPDATE ledger_head SET active_epoch_id = ?, next_epoch_seq = ? WHERE singleton_id = 1",
                (next_ep, next_ep + 1),
            )
            return CommitLedgerReceipt(batch_key, next_ep, cur_tok, False, payload_hash, grad_digest)

    def replay_batch_epoch(
        self, batch_key: str, payload_hash: str, active_count: int, grad_digest: str,
        expected_epoch_id: int, expected_fencing_token: int, dosing_version: str,
        weights_json: str, norm_json: str, drift_json: str,
        readings_json: str = "[]", refit_norm: bool = False, cutoff_ts: float | None = None,
    ) -> CommitLedgerReceipt:
        """Adjudicated re-admission of a rolled-back batch with first-version payload proof.

        The batch must currently be rolled back and the replayed payload hash must equal
        the hash of the first committed version; any divergence raises
        :class:`BatchKeyConflictError` so replay is exactly equivalent to the initial
        version. An already re-committed batch returns its receipt idempotently so a
        crashed adjudicated replay can be safely resumed.
        """
        with self._immediate_tx():
            existing = self._conn.execute(
                "SELECT * FROM cathode_batches WHERE batch_key = ?", (batch_key,)
            ).fetchone()
            if existing is None:
                raise EpochConflictError(f"batch_key {batch_key!r} has no rolled-back entry to replay")
            status = str(existing["status"])
            if status == "withdrawn":
                raise WithdrawnBatchError(f"batch_key {batch_key!r} was withdrawn and is fenced out")
            if status == "committed":
                if str(existing["payload_hash"]) != payload_hash:
                    raise BatchKeyConflictError(f"batch_key {batch_key!r} conflict: payload hash mismatch")
                return CommitLedgerReceipt(
                    batch_key, int(existing["epoch_id"]), self.get_head()[1], True,
                    str(existing["payload_hash"]), str(existing["grad_digest"]),
                )
            if str(existing["payload_hash"]) != payload_hash:
                raise BatchKeyConflictError(
                    f"batch_key {batch_key!r} replay payload diverges from first committed version"
                )

            head = self._conn.execute(
                "SELECT active_epoch_id, fencing_token, next_epoch_seq FROM ledger_head WHERE singleton_id = 1"
            ).fetchone()
            if head is None:
                raise EpochConflictError("ledger genesis epoch not initialized")
            cur_ep, cur_tok, next_ep = int(head[0]), int(head[1]), int(head[2])
            if cur_ep != expected_epoch_id or cur_tok != expected_fencing_token:
                raise EpochConflictError(
                    f"concurrency mismatch: ({expected_epoch_id}, {expected_fencing_token}) != ({cur_ep}, {cur_tok})"
                )

            now = time.time()
            self._conn.execute(
                "INSERT INTO tank_epochs VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?)",
                (next_ep, cur_ep, cur_tok, dosing_version, weights_json, norm_json, drift_json, now),
            )
            self._conn.execute(
                "UPDATE cathode_batches SET epoch_id = ?, payload_hash = ?, active_count = ?, "
                "grad_digest = ?, status = 'committed', created_at = ? WHERE batch_key = ?",
                (next_ep, payload_hash, active_count, grad_digest, now, batch_key),
            )
            self._persist_payload(batch_key, next_ep, readings_json, refit_norm, cutoff_ts, now, dosing_version)
            self._conn.execute(
                "UPDATE ledger_head SET active_epoch_id = ?, next_epoch_seq = ? WHERE singleton_id = 1",
                (next_ep, next_ep + 1),
            )
            return CommitLedgerReceipt(batch_key, next_ep, cur_tok, False, payload_hash, grad_digest)

    def withdraw_batch(self, batch_key: str, reason: str = "recheck_nodule_exceeded") -> WithdrawalLedgerPlan:
        """Adjudicate the withdrawal boundary for a committed batch in one transaction.

        The boundary is the parent epoch of the withdrawn batch's epoch. The batch is
        marked ``withdrawn`` (terminal: it can never be re-committed or replayed), all
        active epochs and committed batches beyond the boundary are rolled back, the
        ledger head retreats to the boundary, and the fencing token increments so any
        in-flight writer holding a stale token is fenced out. The returned plan carries
        the persisted first-version payloads of the rolled-back suffix, in epoch order,
        for deterministic adjudicated replay. Already-withdrawn batches return the
        persisted adjudication idempotently.
        """
        with self._immediate_tx():
            row = self._conn.execute(
                "SELECT * FROM cathode_batches WHERE batch_key = ?", (batch_key,)
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown batch_key {batch_key!r}")
            status = str(row["status"])
            if status == "withdrawn":
                rec = self._conn.execute(
                    "SELECT * FROM withdrawn_batches WHERE batch_key = ?", (batch_key,)
                ).fetchone()
                if rec is None:
                    raise EpochConflictError(f"withdrawal audit missing for {batch_key!r}")
                return WithdrawalLedgerPlan(
                    True, int(rec["withdrawal_id"]), batch_key, int(rec["epoch_id"]),
                    int(rec["boundary_epoch_id"]), int(rec["boundary_epoch_id"]),
                    int(rec["fencing_token"]), 0, 0, str(rec["reason"]), (),
                )
            if status != "committed":
                raise EpochConflictError(
                    f"batch_key {batch_key!r} is {status}; not in the active epoch chain"
                )

            epoch_row = self._conn.execute(
                "SELECT * FROM tank_epochs WHERE epoch_id = ? AND status = 'active'",
                (int(row["epoch_id"]),),
            ).fetchone()
            if epoch_row is None or epoch_row["parent_epoch_id"] is None:
                raise EpochConflictError(
                    f"withdrawal boundary unavailable for epoch {int(row['epoch_id'])}"
                )
            boundary = int(epoch_row["parent_epoch_id"])

            head = self._conn.execute(
                "SELECT active_epoch_id, fencing_token FROM ledger_head WHERE singleton_id = 1"
            ).fetchone()
            if head is None:
                raise EpochConflictError("ledger genesis epoch not initialized")
            prev_ep, new_tok = int(head[0]), int(head[1]) + 1

            now = time.time()
            self._conn.execute(
                "UPDATE cathode_batches SET status = 'withdrawn' WHERE batch_key = ?", (batch_key,)
            )
            suffix_rows = self._conn.execute(
                "SELECT c.batch_key, c.epoch_id, c.payload_hash, c.grad_digest, "
                "p.readings_json, p.refit_norm, p.dosing_version, p.cutoff_ts "
                "FROM cathode_batches c LEFT JOIN batch_payloads p ON p.batch_key = c.batch_key "
                "WHERE c.epoch_id > ? AND c.status = 'committed' ORDER BY c.epoch_id ASC",
                (boundary,),
            ).fetchall()
            missing = [str(r["batch_key"]) for r in suffix_rows if r["readings_json"] is None]
            if missing:
                raise EpochConflictError(
                    f"persisted first-version payload missing for suffix batches: {missing!r}"
                )
            suffix = tuple(
                SuffixBatchPlan(
                    str(r["batch_key"]), int(r["epoch_id"]), str(r["payload_hash"]),
                    str(r["grad_digest"]), str(r["readings_json"]),
                    bool(r["refit_norm"]), str(r["dosing_version"]),
                    None if r["cutoff_ts"] is None else float(r["cutoff_ts"]),
                )
                for r in suffix_rows
            )
            ep_cnt = self._conn.execute(
                "UPDATE tank_epochs SET status = 'rolled_back' WHERE epoch_id > ? AND status = 'active'",
                (boundary,),
            ).rowcount
            bt_cnt = self._conn.execute(
                "UPDATE cathode_batches SET status = 'rolled_back' WHERE epoch_id > ? AND status = 'committed'",
                (boundary,),
            ).rowcount
            self._conn.execute(
                "UPDATE ledger_head SET active_epoch_id = ?, fencing_token = ? WHERE singleton_id = 1",
                (boundary, new_tok),
            )
            cur = self._conn.execute(
                "INSERT INTO withdrawn_batches (batch_key, epoch_id, boundary_epoch_id, payload_hash, "
                "grad_digest, reason, fencing_token, replayed_json, evidence_digest, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, '[]', '', ?)",
                (batch_key, int(row["epoch_id"]), boundary, str(row["payload_hash"]),
                 str(row["grad_digest"]), reason, new_tok, now),
            )
            return WithdrawalLedgerPlan(
                False, int(cur.lastrowid or 0), batch_key, int(row["epoch_id"]), boundary,
                prev_ep, new_tok, ep_cnt, bt_cnt, reason, suffix,
            )

    def finalize_withdrawal(self, batch_key: str, replayed_json: str, evidence_digest: str) -> None:
        """Persist deterministic-replay evidence onto the withdrawal audit record."""
        with self._immediate_tx():
            self._conn.execute(
                "UPDATE withdrawn_batches SET replayed_json = ?, evidence_digest = ? WHERE batch_key = ?",
                (replayed_json, evidence_digest, batch_key),
            )

    def get_withdrawal(self, batch_key: str) -> WithdrawalRecord | None:
        """Return the persisted withdrawal adjudication record for a batch, if any."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM withdrawn_batches WHERE batch_key = ?", (batch_key,)
            ).fetchone()
            return None if row is None else self._row_to_withdrawal(row)

    def list_withdrawals(self, limit: int = 10) -> tuple[WithdrawalRecord, ...]:
        """List recent withdrawal adjudication records, newest first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM withdrawn_batches ORDER BY withdrawal_id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return tuple(self._row_to_withdrawal(r) for r in rows)

    @staticmethod
    def _row_to_withdrawal(row: sqlite3.Row) -> WithdrawalRecord:
        return WithdrawalRecord(
            int(row["withdrawal_id"]), str(row["batch_key"]), int(row["epoch_id"]),
            int(row["boundary_epoch_id"]), str(row["payload_hash"]), str(row["grad_digest"]),
            str(row["reason"]), int(row["fencing_token"]), str(row["replayed_json"]),
            str(row["evidence_digest"]), float(row["created_at"]),
        )

    def _persist_payload(
        self, batch_key: str, epoch_id: int, readings_json: str, refit_norm: bool,
        cutoff_ts: float | None, created_at: float, dosing_version: str,
    ) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO batch_payloads VALUES (?, ?, ?, ?, ?, ?, ?)",
            (batch_key, epoch_id, readings_json, 1 if refit_norm else 0,
             dosing_version, cutoff_ts, created_at),
        )

    def record_retraction(
        self, batch_key: str, reading_key: str, epoch_id: int, reason: str
    ) -> RetractionRecord:
        """Idempotently persist a late-cell retraction audit record."""
        with self._immediate_tx():
            existing = self._conn.execute(
                "SELECT * FROM retracted_cells WHERE batch_key = ? AND reading_key = ?",
                (batch_key, reading_key),
            ).fetchone()
            if existing is not None:
                return RetractionRecord(
                    int(existing[0]), str(existing[1]), str(existing[2]),
                    int(existing[3]), str(existing[4]), float(existing[5]), True,
                )
            now = time.time()
            cur = self._conn.execute(
                "INSERT INTO retracted_cells (batch_key, reading_key, epoch_id, reason, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (batch_key, reading_key, epoch_id, reason, now),
            )
            return RetractionRecord(int(cur.lastrowid or 0), batch_key, reading_key, epoch_id, reason, now, False)

    def rollback_to_epoch(
        self, target_epoch_id: int, reason: str = "operator_rollback"
    ) -> RollbackLedgerResult:
        """Roll back ledger head to target_epoch_id and increment fencing_token."""
        with self._immediate_tx():
            head = self._conn.execute(
                "SELECT active_epoch_id, fencing_token FROM ledger_head WHERE singleton_id = 1"
            ).fetchone()
            if head is None:
                raise EpochConflictError("ledger genesis epoch not initialized")
            prev_ep, new_tok = int(head[0]), int(head[1]) + 1
            target = self._conn.execute(
                "SELECT * FROM tank_epochs WHERE epoch_id = ? AND status = 'active'", (target_epoch_id,)
            ).fetchone()
            if target is None or target_epoch_id > prev_ep:
                raise EpochConflictError(f"target epoch {target_epoch_id} unavailable from {prev_ep}")

            ep_cnt = self._conn.execute(
                "UPDATE tank_epochs SET status = 'rolled_back' WHERE epoch_id > ? AND status = 'active'",
                (target_epoch_id,),
            ).rowcount
            bt_cnt = self._conn.execute(
                "UPDATE cathode_batches SET status = 'rolled_back' WHERE epoch_id > ? AND status = 'committed'",
                (target_epoch_id,),
            ).rowcount
            self._conn.execute(
                "UPDATE ledger_head SET active_epoch_id = ?, fencing_token = ? WHERE singleton_id = 1",
                (target_epoch_id, new_tok),
            )
            return RollbackLedgerResult(self._row_to_epoch(target), prev_ep, new_tok, ep_cnt, bt_cnt, reason)

    def get_epoch(self, epoch_id: int) -> EpochRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM tank_epochs WHERE epoch_id = ?", (epoch_id,)).fetchone()
            return None if row is None else self._row_to_epoch(row)

    def summarize(self, recent_limit: int = 10) -> LedgerStateSummary:
        """Return summary statistics and recent batch records."""
        with self._lock:
            active_ep, token = self.get_head()
            committed = int(self._conn.execute("SELECT COUNT(*) FROM cathode_batches WHERE status = 'committed'").fetchone()[0])
            rolled = int(self._conn.execute("SELECT COUNT(*) FROM tank_epochs WHERE status = 'rolled_back'").fetchone()[0])
            retracted = int(self._conn.execute("SELECT COUNT(*) FROM retracted_cells").fetchone()[0])
            withdrawn = int(self._conn.execute("SELECT COUNT(*) FROM cathode_batches WHERE status = 'withdrawn'").fetchone()[0])
            rows = self._conn.execute(
                "SELECT * FROM cathode_batches ORDER BY created_at DESC LIMIT ?", (recent_limit,)
            ).fetchall()
            recent = tuple(
                BatchLedgerEntry(str(r[0]), int(r[1]), str(r[2]), int(r[3]), str(r[4]), str(r[5]), float(r[6]))
                for r in rows
            )
            return LedgerStateSummary(active_ep, token, self._journal_mode, committed, rolled, retracted, recent, withdrawn)

    @staticmethod
    def _row_to_epoch(row: sqlite3.Row) -> EpochRecord:
        return EpochRecord(
            int(row[0]), None if row[1] is None else int(row[1]), int(row[2]),
            str(row[3]), str(row[4]), str(row[5]), str(row[6]), str(row[7]), float(row[8]),
        )
