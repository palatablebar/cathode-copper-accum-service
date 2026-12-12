"""End-to-end orchestration pipeline for tankhouse micro-batch gradient accumulation."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping, Sequence

from .cathode_tree_sum import CathodeTreeSumService, ReducedBatchStats
from .cellhouse_slice import CellReading, CellhouseSliceService, SliceConfig, SlicedBatch, parse_cell_reading
from .copper_parity_probe import CopperParityProbeService, generate_tankhouse_cohort
from .dendrite_drift_gate import DendriteDriftGateService, DriftGateConfig, DriftSnapshot
from .nodule_feature_norm import NoduleFeatureNormService, NormConfig, NormSnapshot
from .plating_grad_accum import AccumConfig, GradSnapshot, PlatingGradAccumService
from .tank_epoch_ledger import EpochConflictError, TankEpochLedgerService


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level tankhouse pipeline configuration."""

    db_path: str = ":memory:"
    default_dosing_version: str = "dose-v1.0"
    shard_count: int = 3
    base_lr: Decimal = Decimal("0.04")
    cycle_decay: Decimal = Decimal("0.05")
    rms_beta: Decimal = Decimal("0.9")
    max_grad_norm: Decimal = Decimal("5.0")
    quarantine_threshold: Decimal = Decimal("2.8")
    temperature: Decimal = Decimal("1.25")


def load_default_config(config_path: str | Path | None = None) -> PipelineConfig:
    """Load default pipeline configuration from config/defaults.json if available."""
    candidate = (
        Path(config_path)
        if config_path is not None
        else Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    )
    if not candidate.exists():
        return PipelineConfig()
    raw = json.loads(candidate.read_text(encoding="utf-8"))
    th, grad, drift = raw.get("tankhouse", {}), raw.get("gradient", {}), raw.get("drift_gate", {})
    return PipelineConfig(
        default_dosing_version=str(th.get("default_dosing_version", "dose-v1.0")),
        shard_count=int(th.get("max_shard_count", 3)),
        base_lr=Decimal(str(grad.get("base_lr", "0.04"))),
        cycle_decay=Decimal(str(grad.get("cycle_decay", "0.05"))),
        rms_beta=Decimal(str(grad.get("rms_beta", "0.9"))),
        max_grad_norm=Decimal(str(grad.get("max_grad_norm", "5.0"))),
        quarantine_threshold=Decimal(str(drift.get("quarantine_threshold", "2.8"))),
        temperature=Decimal(str(drift.get("temperature", "1.25"))),
    )


class TankhousePipeline:
    """Thread-safe coordinator binding slicing, normalization, reduction, gradient, drift, and ledger."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self._config = config or load_default_config()
        self._lock = threading.RLock()
        self._slicer = CellhouseSliceService(SliceConfig(shard_count=self._config.shard_count))
        self._norm = NoduleFeatureNormService(NormConfig())
        self._tree = CathodeTreeSumService()
        self._grad = PlatingGradAccumService(
            AccumConfig(
                base_lr=self._config.base_lr, cycle_decay=self._config.cycle_decay,
                rms_beta=self._config.rms_beta, max_grad_norm=self._config.max_grad_norm,
            ),
            dosing_version=self._config.default_dosing_version,
        )
        self._drift = DendriteDriftGateService(
            DriftGateConfig(
                temperature=self._config.temperature,
                quarantine_threshold=self._config.quarantine_threshold,
            ),
            dosing_version=self._config.default_dosing_version,
        )
        self._ledger = TankEpochLedgerService(self._config.db_path)
        self._probe = CopperParityProbeService()
        self._bootstrap_state()

    def _bootstrap_state(self) -> None:
        with self._lock:
            self._ledger.ensure_genesis_epoch(
                self._config.default_dosing_version,
                json.dumps(self._grad.snapshot().to_dict()),
                json.dumps(self._norm.snapshot().to_dict()),
                json.dumps(self._drift.snapshot().to_dict()),
            )
            active_epoch, token = self._ledger.get_head()
            rec = self._ledger.get_epoch(active_epoch)
            if rec is not None:
                self._norm.restore_snapshot(NormSnapshot.from_dict(json.loads(rec.norm_json)), token)
                self._grad.restore_snapshot(GradSnapshot.from_dict(json.loads(rec.weights_json)), token)
                self._drift.restore_snapshot(DriftSnapshot.from_dict(json.loads(rec.drift_json)), token)

    def close(self) -> None:
        with self._lock:
            self._ledger.close()

    def commit_cells(
        self,
        batch_key: str,
        readings: Sequence[CellReading | Mapping[str, object]],
        cutoff_ts: float | None = None,
        dosing_version: str | None = None,
        expected_epoch: int | None = None,
        expected_fencing_token: int | None = None,
        micro_batch_size: int = 4,
        refit_norm: bool = False,
        allow_dosing_upgrade: bool = False,
    ) -> dict[str, Any]:
        """Ingest, normalize, pairwise-reduce, stage, commit, drift-gate, and persist a batch."""
        with self._lock:
            sliced = self._slicer.ingest_batch(batch_key, readings, cutoff_ts=cutoff_ts)
            replay = self._ledger.check_batch_idempotency(batch_key, sliced.payload_hash)
            if replay is not None:
                return {
                    "batch_key": replay.batch_key, "epoch_id": replay.epoch_id,
                    "fencing_token": replay.fencing_token, "replayed": True,
                    "active_count": sliced.active_count, "rejected_count": sliced.rejected_count,
                    "grad_digest": replay.grad_digest, "params": self._grad.params.to_dict(),
                    "quarantined_banks": list(self._drift.quarantined_banks),
                }
            return self._commit_fresh(
                batch_key, sliced, dosing_version, expected_epoch, expected_fencing_token,
                micro_batch_size, refit_norm, allow_dosing_upgrade, adjudicated_replay=False,
            )

    def _commit_fresh(
        self,
        batch_key: str,
        sliced: SlicedBatch,
        dosing_version: str | None,
        expected_epoch: int | None,
        expected_fencing_token: int | None,
        micro_batch_size: int,
        refit_norm: bool,
        allow_dosing_upgrade: bool,
        adjudicated_replay: bool,
    ) -> dict[str, Any]:
        """Commit a fresh (or adjudicated-replay) batch through the standard pipeline path.

        Replay mode persists through :meth:`TankEpochLedgerService.replay_batch_epoch`,
        which requires the payload hash to equal the first committed version, so the
        re-admitted batch is exactly equivalent to its initial version.
        """
        cur_ep, cur_tok = self._ledger.get_head()
        exp_ep = cur_ep if expected_epoch is None else expected_epoch
        exp_tok = cur_tok if expected_fencing_token is None else expected_fencing_token
        if exp_ep != cur_ep or exp_tok != cur_tok:
            raise EpochConflictError(f"expected ({exp_ep}, {exp_tok}) != ledger ({cur_ep}, {cur_tok})")

        pre_norm, pre_grad, pre_drift = self._norm.snapshot(), self._grad.snapshot(), self._drift.snapshot()
        eff_dosing = dosing_version or self._drift.dosing_version
        try:
            if (pre_norm.global_profile.empty_bank or refit_norm) and sliced.active_readings:
                self._norm.fit_tankhouse_snapshot(sliced.active_readings, cur_ep, cur_tok)
            reduced_parts: list[ReducedBatchStats] = []
            for idx, chunk in enumerate(self._slicer.slice_micro_batches(sliced.active_readings, max(1, micro_batch_size))):
                norm_rows = self._norm.normalize_batch(chunk, use_global_profile=True)
                red = self._tree.reduce_normalized_batch(norm_rows, self._grad.params.bias, self._grad.params.weights)
                self._grad.stage_reduced_batch(f"{batch_key}#m{idx}", red, cur_ep, cur_tok)
                reduced_parts.append(red)

            merged = self._tree.merge_reduced_batches(reduced_parts)
            commit_res = self._grad.commit_step(cur_ep, cur_tok, cur_ep + 1, eff_dosing)
            verdict = self._drift.evaluate_reduced_batch(
                merged, eff_dosing, cur_ep, cur_tok, cur_ep + 1, allow_dosing_upgrade
            )
            readings_json = json.dumps(
                [r.to_dict() for r in sliced.active_readings], sort_keys=True, separators=(",", ":")
            )
            ledger_args = (
                batch_key, sliced.payload_hash, merged.active_count, merged.grad_digest,
                cur_ep, cur_tok, eff_dosing,
                json.dumps(self._grad.snapshot().to_dict()),
                json.dumps(self._norm.snapshot().to_dict()),
                json.dumps(self._drift.snapshot().to_dict()),
            )
            if adjudicated_replay:
                receipt = self._ledger.replay_batch_epoch(
                    *ledger_args, readings_json=readings_json, refit_norm=refit_norm,
                    cutoff_ts=sliced.cutoff_ts,
                )
            else:
                receipt = self._ledger.commit_batch_epoch(
                    *ledger_args, readings_json=readings_json, refit_norm=refit_norm,
                    cutoff_ts=sliced.cutoff_ts,
                )
            if receipt.epoch_id != cur_ep + 1:
                self._sync_epoch_id(receipt.epoch_id, receipt.fencing_token, eff_dosing)
        except Exception:
            self._norm.restore_snapshot(pre_norm, cur_tok)
            self._grad.restore_snapshot(pre_grad, cur_tok)
            self._drift.restore_snapshot(pre_drift, cur_tok)
            raise

        return {
            "batch_key": receipt.batch_key, "epoch_id": receipt.epoch_id,
            "fencing_token": receipt.fencing_token, "replayed": receipt.replayed,
            "active_count": merged.active_count, "rejected_count": sliced.rejected_count,
            "grad_digest": merged.grad_digest, "effective_lr": str(commit_res.effective_lr),
            "was_clipped": commit_res.was_clipped, "params": commit_res.updated_params.to_dict(),
            "drift_verdict": verdict.to_dict(),
        }

    def _sync_epoch_id(self, epoch_id: int, token: int, dosing_version: str) -> None:
        g_snap, d_snap = self._grad.snapshot(), self._drift.snapshot()
        self._grad.restore_snapshot(
            GradSnapshot(epoch_id, token, g_snap.cycle_index, dosing_version, g_snap.params, g_snap.rms_bias_sq, g_snap.rms_weight_sq),
            token,
        )
        self._drift.restore_snapshot(
            DriftSnapshot(epoch_id, token, dosing_version, d_snap.bank_ema, d_snap.quarantined_banks),
            token,
        )

    def retract_cell(
        self, batch_key: str, reading_key: str, reason: str = "late_assay_correction"
    ) -> dict[str, Any]:
        """Record a late-cell retraction audit entry in the WAL ledger."""
        with self._lock:
            cur_ep, _ = self._ledger.get_head()
            rec = self._ledger.record_retraction(batch_key, reading_key, cur_ep, reason)
            return {
                "retraction_id": rec.retraction_id, "batch_key": rec.batch_key,
                "reading_key": rec.reading_key, "epoch_id": rec.epoch_id,
                "reason": rec.reason, "already_retracted": rec.already_retracted,
            }

    def withdraw_batch(self, batch_key: str, reason: str = "recheck_nodule_exceeded") -> dict[str, Any]:
        """Adjudicate the withdrawal boundary, expunge the batch, and replay the suffix.

        The ledger adjudicates the boundary (the parent epoch of the withdrawn batch's
        epoch) atomically; the pipeline then restores normalization/gradient/drift state
        to the boundary snapshot and deterministically replays every rolled-back suffix
        batch from its persisted first-version payload through the standard commit path.
        The resulting state is exactly the state of a chain that never contained the
        withdrawn batch, so its gradient, RMS damping, drift EMA, and quarantine
        contributions can no longer contaminate new tanks. Replayed batches are
        re-admitted only with their first-version payload hash; late or out-of-order
        re-deliveries of the withdrawn batch are fenced out permanently. The returned
        report is the auditable account: boundary, replay map, per-batch digests, and a
        SHA-256 evidence digest over the canonical adjudication payload.
        """
        with self._lock:
            plan = self._ledger.withdraw_batch(batch_key, reason)
            if plan.already_withdrawn:
                record = self._ledger.get_withdrawal(batch_key)
                return {
                    "batch_key": batch_key, "already_withdrawn": True,
                    "withdrawal_id": plan.withdrawal_id,
                    "withdrawn_epoch_id": plan.withdrawn_epoch_id,
                    "boundary_epoch_id": plan.boundary_epoch_id,
                    "new_fencing_token": plan.new_fencing_token,
                    "reason": plan.reason, "replayed_batches": [],
                    "evidence_digest": "" if record is None else record.evidence_digest,
                    "params": self._grad.params.to_dict(),
                    "quarantined_banks": list(self._drift.quarantined_banks),
                }

            boundary_rec = self._ledger.get_epoch(plan.boundary_epoch_id)
            if boundary_rec is None:
                raise EpochConflictError(
                    f"boundary epoch {plan.boundary_epoch_id} snapshot missing"
                )
            self._norm.restore_snapshot(
                NormSnapshot.from_dict(json.loads(boundary_rec.norm_json)), plan.new_fencing_token
            )
            self._grad.restore_snapshot(
                GradSnapshot.from_dict(json.loads(boundary_rec.weights_json)), plan.new_fencing_token
            )
            self._drift.restore_snapshot(
                DriftSnapshot.from_dict(json.loads(boundary_rec.drift_json)), plan.new_fencing_token
            )

            replayed: list[dict[str, Any]] = []
            for item in plan.suffix:
                raw_rows = json.loads(item.readings_json)
                if not isinstance(raw_rows, list):
                    raise EpochConflictError(
                        f"persisted payload for {item.batch_key!r} is not a readings list"
                    )
                readings = [parse_cell_reading(dict(r)) for r in raw_rows]
                sliced = self._slicer.ingest_batch(item.batch_key, readings, cutoff_ts=item.cutoff_ts)
                if sliced.payload_hash != item.payload_hash:
                    raise EpochConflictError(
                        f"persisted payload for {item.batch_key!r} diverges from first version"
                    )
                outcome = self._commit_fresh(
                    item.batch_key, sliced, item.dosing_version, None, None, 4,
                    item.refit_norm, True, adjudicated_replay=True,
                )
                replayed.append({
                    "batch_key": item.batch_key,
                    "old_epoch_id": item.epoch_id,
                    "new_epoch_id": outcome["epoch_id"],
                    "old_grad_digest": item.grad_digest,
                    "new_grad_digest": outcome["grad_digest"],
                    "grad_digest_changed": outcome["grad_digest"] != item.grad_digest,
                    "payload_verified": True,
                    "active_count": outcome["active_count"],
                    "effective_lr": outcome["effective_lr"],
                    "was_clipped": outcome["was_clipped"],
                })

            evidence_material = {
                "batch_key": batch_key,
                "withdrawn_epoch_id": plan.withdrawn_epoch_id,
                "boundary_epoch_id": plan.boundary_epoch_id,
                "previous_epoch_id": plan.previous_epoch_id,
                "new_fencing_token": plan.new_fencing_token,
                "reason": plan.reason,
                "replayed": [
                    {
                        "batch_key": r["batch_key"], "old_epoch_id": r["old_epoch_id"],
                        "new_epoch_id": r["new_epoch_id"],
                        "old_grad_digest": r["old_grad_digest"],
                        "new_grad_digest": r["new_grad_digest"],
                    }
                    for r in replayed
                ],
                "final_params": self._grad.params.to_dict(),
            }
            evidence_digest = hashlib.sha256(
                json.dumps(evidence_material, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            self._ledger.finalize_withdrawal(
                batch_key, json.dumps(replayed, sort_keys=True), evidence_digest
            )
            return {
                "batch_key": batch_key, "already_withdrawn": False,
                "withdrawal_id": plan.withdrawal_id,
                "withdrawn_epoch_id": plan.withdrawn_epoch_id,
                "boundary_epoch_id": plan.boundary_epoch_id,
                "previous_epoch_id": plan.previous_epoch_id,
                "new_fencing_token": plan.new_fencing_token,
                "rolled_back_epochs": plan.rolled_back_epochs,
                "rolled_back_batches": plan.rolled_back_batches,
                "reason": plan.reason,
                "replayed_batches": replayed,
                "evidence_digest": evidence_digest,
                "params": self._grad.params.to_dict(),
                "quarantined_banks": list(self._drift.quarantined_banks),
            }

    def list_withdrawals(self, limit: int = 10) -> list[dict[str, Any]]:
        """List recent withdrawal adjudication records as verifiable audit evidence."""
        with self._lock:
            return [rec.to_dict() for rec in self._ledger.list_withdrawals(limit)]

    def rollback_epoch(self, target_epoch_id: int, reason: str = "operator_rollback") -> dict[str, Any]:
        """Atomically roll back ledger, normalization, gradient accumulator, and drift gate."""
        with self._lock:
            rb = self._ledger.rollback_to_epoch(target_epoch_id, reason=reason)
            self._norm.restore_snapshot(NormSnapshot.from_dict(json.loads(rb.restored_epoch.norm_json)), rb.new_fencing_token)
            purged = self._grad.restore_snapshot(GradSnapshot.from_dict(json.loads(rb.restored_epoch.weights_json)), rb.new_fencing_token)
            self._drift.restore_snapshot(DriftSnapshot.from_dict(json.loads(rb.restored_epoch.drift_json)), rb.new_fencing_token)
            return {
                "restored_epoch_id": rb.restored_epoch.epoch_id, "previous_epoch_id": rb.previous_epoch_id,
                "new_fencing_token": rb.new_fencing_token, "rolled_back_epochs": rb.rolled_back_epochs,
                "rolled_back_batches": rb.rolled_back_batches, "purged_staged_count": purged,
                "dosing_version": rb.restored_epoch.dosing_version, "params": self._grad.params.to_dict(),
                "quarantined_banks": list(self._drift.quarantined_banks), "reason": rb.reason,
            }

    def get_ledger_state(self, recent_limit: int = 10) -> dict[str, Any]:
        """Return current ledger head, audit counts, active weights, and quarantine list."""
        with self._lock:
            s = self._ledger.summarize(recent_limit=recent_limit)
            return {
                "active_epoch_id": s.active_epoch_id, "fencing_token": s.fencing_token,
                "journal_mode": s.journal_mode, "dosing_version": self._drift.dosing_version,
                "committed_batches": s.committed_batches, "rolled_back_epochs": s.rolled_back_epochs,
                "retracted_cells": s.retracted_cells, "staged_count": self._grad.staged_count,
                "params": self._grad.params.to_dict(), "quarantined_banks": list(self._drift.quarantined_banks),
                "recent_batches": [entry.to_dict() for entry in s.recent_batches],
                "withdrawn_batches": s.withdrawn_batches,
                "recent_withdrawals": [rec.to_dict() for rec in self._ledger.list_withdrawals(recent_limit)],
            }

    def run_parity_audit(
        self, readings: Sequence[CellReading | Mapping[str, object]] | None = None,
        cutoff_ts: float | None = None, seed: int = 1506,
    ) -> dict[str, Any]:
        """Run six-mode numerical parity verification across single/micro/full/shuffled/sharded/padded."""
        parsed = (
            list(self._slicer.ingest_batch("parity-in", readings, cutoff_ts=cutoff_ts).active_readings)
            if readings is not None
            else None
        )
        return self._probe.verify_six_mode_parity(parsed, self._grad.params, cutoff_ts, seed).to_dict()

    def run_demo_cycle(self) -> dict[str, Any]:
        """Execute a self-contained tankhouse demo with two epochs and parity audit."""
        cohort_1, cohort_2 = generate_tankhouse_cohort(18, 1506), generate_tankhouse_cohort(18, 1507)
        c1 = self.commit_cells("demo-batch-001", cohort_1, micro_batch_size=3, refit_norm=True)
        c2 = self.commit_cells("demo-batch-002", cohort_2, micro_batch_size=6)
        parity = self.run_parity_audit(cohort_2, seed=1507)
        return {
            "commit_1": c1, "commit_2": c2,
            "parity": {k: parity[k] for k in ("all_equivalent", "max_grad_abs_diff", "max_weight_abs_diff")},
            "ledger": self.get_ledger_state(recent_limit=5),
        }
