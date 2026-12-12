"""Withdrawal-boundary adjudication, deterministic replay, fencing, and evidence tests."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path

from cathode_copper_accum.copper_parity_probe import generate_tankhouse_cohort
from cathode_copper_accum.http_api import TankhouseHTTPDispatcher
from cathode_copper_accum.pipeline import PipelineConfig, TankhousePipeline
from cathode_copper_accum.tank_epoch_ledger import (
    BatchKeyConflictError,
    EpochConflictError,
    RolledBackBatchError,
    TankEpochLedgerService,
    WithdrawnBatchError,
)


def _cohorts() -> tuple[list, list, list, list]:
    clean_1 = generate_tankhouse_cohort(12, seed=4001)
    spiked = generate_tankhouse_cohort(
        12, seed=4002, voltage_offset_bank="BANK-B", voltage_spike_mv=170.0
    )
    clean_2 = generate_tankhouse_cohort(12, seed=4003)
    clean_3 = generate_tankhouse_cohort(12, seed=4004)
    return clean_1, spiked, clean_2, clean_3


class TestWithdrawalAdjudication(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = TankhousePipeline(PipelineConfig(db_path=":memory:"))

    def tearDown(self) -> None:
        self.pipeline.close()

    def _commit_chain(self, pipeline: TankhousePipeline) -> tuple[list, list, list, list]:
        clean_1, spiked, clean_2, clean_3 = _cohorts()
        pipeline.commit_cells("w-1", clean_1)
        pipeline.commit_cells("w-2", spiked)
        pipeline.commit_cells("w-3", clean_2)
        return clean_1, spiked, clean_2, clean_3

    def test_withdrawal_expunges_contamination_and_matches_clean_chain(self) -> None:
        clean_1, _, clean_2, clean_3 = self._commit_chain(self.pipeline)
        state_before = self.pipeline.get_ledger_state()
        self.assertIn("BANK-B", state_before["quarantined_banks"])

        report = self.pipeline.withdraw_batch("w-2", reason="copper_nodule_recheck_exceeded")
        self.assertFalse(report["already_withdrawn"])
        self.assertEqual(report["withdrawn_epoch_id"], 2)
        self.assertEqual(report["boundary_epoch_id"], 1)
        self.assertEqual([r["batch_key"] for r in report["replayed_batches"]], ["w-3"])
        self.assertTrue(all(r["payload_verified"] for r in report["replayed_batches"]))
        self.assertTrue(report["evidence_digest"])
        self.assertEqual(self.pipeline.get_ledger_state()["quarantined_banks"], [])

        # The withdrawn batch must no longer bleed into new tanks: commit a fresh
        # batch on the repaired chain and compare against a pipeline that never saw w-2.
        r_new = self.pipeline.commit_cells("w-4", clean_3)

        clean = TankhousePipeline(PipelineConfig(db_path=":memory:"))
        try:
            clean.commit_cells("w-1", clean_1)
            clean.commit_cells("w-3", clean_2)
            r_clean = clean.commit_cells("w-4", clean_3)
            clean_state = clean.get_ledger_state()
        finally:
            clean.close()

        repaired_state = self.pipeline.get_ledger_state()
        self.assertEqual(repaired_state["params"], clean_state["params"])
        self.assertEqual(repaired_state["quarantined_banks"], clean_state["quarantined_banks"])
        self.assertEqual(r_new["grad_digest"], r_clean["grad_digest"])
        self.assertEqual(r_new["effective_lr"], r_clean["effective_lr"])
        self.assertEqual(
            self.pipeline._norm.snapshot().global_profile.to_dict(),
            clean._norm.snapshot().global_profile.to_dict(),
        )
        self.assertEqual(
            self.pipeline._drift.snapshot().bank_ema, clean._drift.snapshot().bank_ema
        )

    def test_withdraw_is_idempotent_and_persists_verifiable_evidence(self) -> None:
        self._commit_chain(self.pipeline)
        first = self.pipeline.withdraw_batch("w-2")
        params_after_first = self.pipeline.get_ledger_state()["params"]

        second = self.pipeline.withdraw_batch("w-2", reason="duplicate_recheck_notice")
        self.assertTrue(second["already_withdrawn"])
        self.assertEqual(second["withdrawal_id"], first["withdrawal_id"])
        self.assertEqual(second["boundary_epoch_id"], first["boundary_epoch_id"])
        self.assertEqual(self.pipeline.get_ledger_state()["params"], params_after_first)

        state = self.pipeline.get_ledger_state()
        self.assertEqual(state["withdrawn_batches"], 1)
        self.assertEqual(len(state["recent_withdrawals"]), 1)
        rec = state["recent_withdrawals"][0]
        self.assertEqual(rec["batch_key"], "w-2")
        self.assertEqual(rec["boundary_epoch_id"], 1)
        self.assertEqual(rec["evidence_digest"], first["evidence_digest"])
        self.assertEqual(len(rec["replayed"]), 1)
        self.assertEqual(rec["replayed"][0]["batch_key"], "w-3")

    def test_out_of_order_replay_of_old_batches_is_fenced_or_idempotent(self) -> None:
        clean_1, spiked, clean_2, _ = self._commit_chain(self.pipeline)
        self.pipeline.withdraw_batch("w-2")
        params_after_repair = self.pipeline.get_ledger_state()["params"]

        # Out-of-order re-delivery of still-committed batches is an idempotent replay
        # of the first version: no double-apply, no state mutation.
        r3 = self.pipeline.commit_cells("w-3", clean_2)
        self.assertTrue(r3["replayed"])
        self.assertEqual(r3["epoch_id"], 4)
        r1 = self.pipeline.commit_cells("w-1", clean_1)
        self.assertTrue(r1["replayed"])
        self.assertEqual(r1["epoch_id"], 1)
        self.assertEqual(self.pipeline.get_ledger_state()["params"], params_after_repair)

        # The withdrawn batch is terminally fenced out, whatever the payload.
        with self.assertRaises(WithdrawnBatchError):
            self.pipeline.commit_cells("w-2", spiked)
        tampered = [dict(r.to_dict(), peel_rate=0.5) for r in spiked]
        with self.assertRaises(WithdrawnBatchError):
            self.pipeline.commit_cells("w-2", tampered)
        self.assertEqual(self.pipeline.get_ledger_state()["params"], params_after_repair)

    def test_rolled_back_batch_redelivery_is_fenced(self) -> None:
        clean_1, spiked, _, _ = _cohorts()
        self.pipeline.commit_cells("b-1", clean_1)
        self.pipeline.commit_cells("b-2", spiked)
        self.pipeline.rollback_epoch(1, reason="operator_rollback")
        with self.assertRaises(RolledBackBatchError):
            self.pipeline.commit_cells("b-2", spiked)
        with self.assertRaises(RolledBackBatchError):
            self.pipeline.commit_cells("b-2", [dict(r.to_dict(), peel_rate=0.9) for r in spiked])
        # A genuinely new batch still commits on the repaired head.
        res = self.pipeline.commit_cells("b-3", generate_tankhouse_cohort(9, seed=4010))
        self.assertFalse(res["replayed"])
        self.assertEqual(res["epoch_id"], 3)

    def test_concurrent_rollback_and_duplicate_replay_stay_consistent(self) -> None:
        cohorts = [generate_tankhouse_cohort(8, seed=4100 + i) for i in range(4)]
        keys = ["c-1", "c-2", "c-3", "c-4"]
        for key, rows in zip(keys, cohorts):
            self.pipeline.commit_cells(key, rows)

        errors: list[BaseException] = []
        lock = threading.Lock()

        def do_rollback() -> None:
            try:
                self.pipeline.rollback_epoch(1, reason="concurrent_repair")
            except BaseException as exc:  # noqa: BLE001 - collected for assertion
                with lock:
                    errors.append(exc)

        def do_replay(key: str, rows: list) -> None:
            try:
                self.pipeline.commit_cells(key, rows)
            except (RolledBackBatchError, WithdrawnBatchError, EpochConflictError):
                pass
            except BaseException as exc:  # noqa: BLE001
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=do_rollback) for _ in range(3)]
        threads += [
            threading.Thread(target=do_replay, args=(key, rows))
            for key, rows in zip(keys[1:], cohorts[1:])
            for _ in range(2)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)

        self.assertEqual(errors, [])
        state = self.pipeline.get_ledger_state()
        self.assertEqual(state["active_epoch_id"], 1)
        self.assertEqual(state["committed_batches"], 1)

        fresh = TankhousePipeline(PipelineConfig(db_path=":memory:"))
        try:
            fresh.commit_cells("c-1", cohorts[0])
            fresh_state = fresh.get_ledger_state()
        finally:
            fresh.close()
        self.assertEqual(state["params"], fresh_state["params"])

    def test_concurrent_distinct_commits_all_land_exactly_once(self) -> None:
        results: list[dict] = []
        lock = threading.Lock()

        def commit_one(idx: int) -> None:
            rows = generate_tankhouse_cohort(6, seed=4200 + idx)
            res = self.pipeline.commit_cells(f"m-{idx}", rows)
            with lock:
                results.append(res)

        threads = [threading.Thread(target=commit_one, args=(i,)) for i in range(24)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)

        self.assertEqual(len(results), 24)
        self.assertTrue(all(not r["replayed"] for r in results))
        state = self.pipeline.get_ledger_state()
        self.assertEqual(state["committed_batches"], 24)
        self.assertEqual(state["active_epoch_id"], 24)
        self.assertEqual(sorted(r["epoch_id"] for r in results), list(range(1, 25)))

    def test_http_withdraw_endpoints_and_fencing(self) -> None:
        dispatcher = TankhouseHTTPDispatcher(self.pipeline)
        clean_1, spiked, clean_2, _ = _cohorts()
        for key, rows in (("h-1", clean_1), ("h-2", spiked), ("h-3", clean_2)):
            body = json.dumps({"batch_key": key, "readings": [r.to_dict() for r in rows]}).encode()
            code, _ = dispatcher.dispatch("POST", "/api/v1/cells/commit", body)
            self.assertEqual(code, 200)

        code_w, report = dispatcher.dispatch(
            "POST", "/api/v1/cells/withdraw",
            json.dumps({"batch_key": "h-2", "reason": "nodule_recheck"}).encode(),
        )
        self.assertEqual(code_w, 200)
        self.assertFalse(report["already_withdrawn"])
        self.assertEqual(report["boundary_epoch_id"], 1)
        self.assertTrue(report["evidence_digest"])

        code_w2, report2 = dispatcher.dispatch(
            "POST", "/api/v1/cells/withdraw", json.dumps({"batch_key": "h-2"}).encode()
        )
        self.assertEqual(code_w2, 200)
        self.assertTrue(report2["already_withdrawn"])

        code_400, _ = dispatcher.dispatch(
            "POST", "/api/v1/cells/withdraw", json.dumps({"batch_key": "ghost"}).encode()
        )
        self.assertEqual(code_400, 400)

        code_409, _ = dispatcher.dispatch(
            "POST", "/api/v1/cells/commit",
            json.dumps({"batch_key": "h-2", "readings": [r.to_dict() for r in spiked]}).encode(),
        )
        self.assertEqual(code_409, 409)

        code_l, listing = dispatcher.dispatch("GET", "/api/v1/cells/withdrawals")
        self.assertEqual(code_l, 200)
        self.assertEqual(len(listing["withdrawals"]), 1)
        self.assertEqual(listing["withdrawals"][0]["batch_key"], "h-2")

        code_s, state = dispatcher.dispatch("GET", "/api/v1/cells/ledger")
        self.assertEqual(code_s, 200)
        self.assertEqual(state["withdrawn_batches"], 1)

    def test_withdrawal_survives_ledger_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "ledger.sqlite3"
            clean_1, spiked, clean_2, _ = _cohorts()
            p1 = TankhousePipeline(PipelineConfig(db_path=str(db_path)))
            p1.commit_cells("w-1", clean_1)
            p1.commit_cells("w-2", spiked)
            p1.commit_cells("w-3", clean_2)
            p1.withdraw_batch("w-2")
            params_p1 = p1.get_ledger_state()["params"]
            p1.close()

            p2 = TankhousePipeline(PipelineConfig(db_path=str(db_path)))
            try:
                state = p2.get_ledger_state()
                self.assertEqual(state["params"], params_p1)
                self.assertEqual(state["withdrawn_batches"], 1)
                with self.assertRaises(WithdrawnBatchError):
                    p2.commit_cells("w-2", spiked)
                r = p2.commit_cells("w-3", clean_2)
                self.assertTrue(r["replayed"])
            finally:
                p2.close()


class TestLedgerWithdrawalPrimitives(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "tank_ledger.sqlite3"
        self.ledger = TankEpochLedgerService(self.db_path)
        self.ledger.ensure_genesis_epoch("dose-v1.0", '{"b":0}', '{"n":0}', '{"d":0}')

    def tearDown(self) -> None:
        self.ledger.close()
        self.tmpdir.cleanup()

    def _commit(self, key: str, epoch: int, token: int, payload: str = "[]") -> None:
        self.ledger.commit_batch_epoch(
            key, f"hash-{key}", 4, f"digest-{key}", epoch, token, "dose-v1.0",
            "{}", "{}", "{}", readings_json=payload,
        )

    def test_withdraw_unknown_and_rolled_back_batches(self) -> None:
        with self.assertRaises(KeyError):
            self.ledger.withdraw_batch("ghost")
        self._commit("b-1", 0, 0)
        self._commit("b-2", 1, 0)
        self.ledger.rollback_to_epoch(1)
        with self.assertRaises(EpochConflictError):
            self.ledger.withdraw_batch("b-2")

    def test_withdrawal_boundary_suffix_plan_and_fencing(self) -> None:
        self._commit("b-1", 0, 0)
        self._commit("b-2", 1, 0)
        self._commit("b-3", 2, 0)
        plan = self.ledger.withdraw_batch("b-2", reason="recheck_exceeded")
        self.assertFalse(plan.already_withdrawn)
        self.assertEqual(plan.boundary_epoch_id, 1)
        self.assertEqual(plan.new_fencing_token, 1)
        self.assertEqual(plan.rolled_back_epochs, 2)
        self.assertEqual(plan.rolled_back_batches, 1)
        self.assertEqual([s.batch_key for s in plan.suffix], ["b-3"])
        self.assertEqual(plan.suffix[0].payload_hash, "hash-b-3")
        self.assertEqual(self.ledger.get_head(), (1, 1))

        again = self.ledger.withdraw_batch("b-2")
        self.assertTrue(again.already_withdrawn)
        self.assertEqual(again.withdrawal_id, plan.withdrawal_id)

        with self.assertRaises(WithdrawnBatchError):
            self.ledger.commit_batch_epoch("b-2", "hash-b-2", 4, "digest-b-2", 1, 1, "dose-v1.0", "{}", "{}", "{}")
        with self.assertRaises(RolledBackBatchError):
            self.ledger.commit_batch_epoch("b-3", "hash-b-3", 4, "digest-b-3", 1, 1, "dose-v1.0", "{}", "{}", "{}")

    def test_adjudicated_replay_requires_first_version_payload(self) -> None:
        self._commit("b-1", 0, 0)
        self._commit("b-2", 1, 0)
        self.ledger.rollback_to_epoch(1)
        with self.assertRaises(BatchKeyConflictError):
            self.ledger.replay_batch_epoch(
                "b-2", "tampered-hash", 4, "digest-b-2", 1, 1, "dose-v1.0", "{}", "{}", "{}"
            )
        with self.assertRaises(EpochConflictError):
            self.ledger.replay_batch_epoch(
                "b-2", "hash-b-2", 4, "digest-b-2", 1, 0, "dose-v1.0", "{}", "{}", "{}"
            )
        rec = self.ledger.replay_batch_epoch(
            "b-2", "hash-b-2", 4, "digest-b-2", 1, 1, "dose-v1.0", "{}", "{}", "{}",
            readings_json='[{"reading_id":"R1"}]',
        )
        self.assertFalse(rec.replayed)
        self.assertEqual(rec.epoch_id, 3)
        # Crash-safe idempotency: replaying again returns the persisted receipt.
        again = self.ledger.replay_batch_epoch(
            "b-2", "hash-b-2", 4, "digest-b-2", 3, 1, "dose-v1.0", "{}", "{}", "{}"
        )
        self.assertTrue(again.replayed)
        self.assertEqual(again.epoch_id, 3)
        with self.assertRaises(EpochConflictError):
            self.ledger.replay_batch_epoch("ghost", "h", 1, "d", 3, 1, "dose-v1.0", "{}", "{}", "{}")

    def test_summary_counts_withdrawals(self) -> None:
        self._commit("b-1", 0, 0)
        self._commit("b-2", 1, 0)
        self.ledger.withdraw_batch("b-2")
        summary = self.ledger.summarize(recent_limit=5)
        self.assertEqual(summary.withdrawn_batches, 1)
        self.assertEqual(summary.committed_batches, 1)
        rec = self.ledger.get_withdrawal("b-2")
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(rec.boundary_epoch_id, 1)
        self.assertEqual(len(self.ledger.list_withdrawals()), 1)


if __name__ == "__main__":
    unittest.main()
