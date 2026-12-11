from __future__ import annotations

import concurrent.futures
import json
import tempfile
import threading
import unittest
from pathlib import Path

from soda_carb.ammonia_feed.contracts import TowerSample, WindowSpec
from soda_carb.column_ledger.contracts import (
    LedgerConflictError,
    StaleVersionRejectedError,
)
from soda_carb.column_ledger.service import ColumnLedgerService
from soda_carb.http_api import SodaCarbApp
from soda_carb.pipeline import SodaCarbPipeline
from soda_carb.retest_guard.contracts import (
    BASIS_ORIGINAL_NOT_FOUND,
    BASIS_OUTSIDE_ENVELOPE,
    BASIS_PROSPECTIVE_CORRECTION,
    BASIS_RETEST_FAILED_GATE,
    BASIS_STALE_RULE_VERSION,
    BASIS_WITHIN_DEADBAND,
    DECISION_ADOPTED,
    DECISION_REJECTED,
)
from soda_carb.column_ledger.contracts import CarbRuleVersion


def _sample(uid: str, ts: int = 1765200100, **overrides) -> TowerSample:
    base = dict(
        sample_uid=uid,
        tower_no="T01",
        sampled_ts=ts,
        kiln_co2_pct=39.0,
        bottom_temp_c=31.5,
        titer_nd=102.5,
        brine_flow_m3h=38.0,
        observed_yield=0.75,
        is_idle_pad=False,
        shard_tag="sh-1",
    )
    base.update(overrides)
    return TowerSample(**base)


WINDOW = WindowSpec(window_start_ts=1765200000, window_end_ts=1765203600)


def _cross_process_worker(args: tuple[str, int]) -> dict:
    db_path, worker = args
    pipe = SodaCarbPipeline(db_path)
    try:
        samples = [
            _sample(
                f"P{worker}-{i}",
                ts=1765200100 + i,
                shard_tag=f"sh-p{worker}",
            )
            for i in range(5)
        ]
        result = pipe.process_batch(f"proc-{worker}", samples, WINDOW)
        return {"seq": result["checkpoint_seq"], "seen": result["samples_seen_total"]}
    finally:
        pipe.close()


class TestDuplicateUidDedup(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = SodaCarbPipeline(":memory:")
        self.app = SodaCarbApp(self.pipeline)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_duplicate_sample_number_counted_once(self) -> None:
        samples = [_sample(f"S-{i:03d}") for i in range(6)]
        samples.append(_sample("S-000", observed_yield=0.40))
        samples.append(_sample("S-000", observed_yield=0.55))
        result = self.pipeline.process_batch("b-dedup", samples, WINDOW)
        counts = result["feed_counts"]
        self.assertEqual(counts["submitted"], 8)
        self.assertEqual(counts["unique"], 6)
        self.assertEqual(counts["duplicate_uid_dropped"], 2)
        self.assertEqual(counts["active"], 6)
        self.assertEqual(result["update"]["active_count"], 6)
        self.assertEqual(result["samples_seen_total"], 6)
        self.assertEqual(len(result["adopted_sample_uids"]), 6)

    def test_dedup_is_deterministic_regardless_of_order(self) -> None:
        a = _sample("S-X", sampled_ts=1000, observed_yield=0.70)
        b = _sample("S-X", sampled_ts=2000, observed_yield=0.90)
        unique_ab, dropped_ab = self.pipeline.feed.deduplicate_sample_uids([a, b])
        unique_ba, dropped_ba = self.pipeline.feed.deduplicate_sample_uids([b, a])
        self.assertEqual(dropped_ab, 1)
        self.assertEqual(dropped_ba, 1)
        self.assertEqual(len(unique_ab), 1)
        self.assertEqual(unique_ab[0].sampled_ts, unique_ba[0].sampled_ts)
        # earliest sampled_ts wins under the deterministic tie-break
        self.assertEqual(unique_ab[0].sampled_ts, 1000)

    def test_micro_batch_matches_full_batch_with_duplicates(self) -> None:
        samples = [_sample(f"S-{i:03d}", ts=1765200100 + i) for i in range(9)]
        for idx in (0, 2, 4, 2):
            samples.append(_sample(f"S-{idx:03d}", ts=1765200100 + idx))

        def run(micro_size: int):
            pipe = SodaCarbPipeline(":memory:")
            res = pipe.process_batch("b", samples, WINDOW, micro_batch_size=micro_size)
            payload = (
                res["update"]["updated_weights"],
                res["update"]["updated_bias"],
                res["update"]["active_count"],
                res["samples_seen_total"],
            )
            pipe.close()
            return payload

        reference = run(10_000)
        for micro_size in (1, 2, 3, 4, 5, 7):
            self.assertEqual(run(micro_size), reference)
        self.assertEqual(reference[2], 9)  # only the nine unique uids count


class TestConcurrentBatches(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = SodaCarbPipeline(":memory:")

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_in_process_concurrent_batches_all_book_checkpoints(self) -> None:
        bid, _, base_samples = self.pipeline.load_sample_batch()
        del bid

        def submit(worker: int):
            shifted = []
            for sample in base_samples:
                data = sample.to_dict()
                data["sample_uid"] = f"{sample.sample_uid}-w{worker}"
                shifted.append(TowerSample(**data))
            return self.pipeline.process_batch(
                f"conc-{worker}", shifted, WINDOW, micro_batch_size=3
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
            results = list(pool.map(submit, range(10)))

        seq_nos = {r["checkpoint_seq"] for r in results}
        self.assertEqual(len(seq_nos), 10)
        self.assertEqual(self.pipeline.health_summary()["samples_seen"], 80)
        # every batch still reports its own eight adopted active samples
        self.assertTrue(all(r["update"]["active_count"] == 8 for r in results))

    def test_concurrent_same_batch_id_is_idempotent(self) -> None:
        samples = [_sample(f"S-{i}", ts=1765200100 + i) for i in range(5)]
        barrier = threading.Barrier(6)

        def submit(_idx: int):
            barrier.wait()
            return self.pipeline.process_batch("same-id", samples, WINDOW)

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(submit, range(6)))

        checkpoint_ids = {r["checkpoint_id"] for r in results}
        self.assertEqual(len(checkpoint_ids), 1)
        self.assertEqual(self.pipeline.health_summary()["samples_seen"], 5)
        first = next(r for r in results if not r["idempotent_replay"])
        self.assertEqual(sum(1 for r in results if r["idempotent_replay"]), 5)
        self.assertIsNotNone(first)

    def test_file_backed_cross_process_concurrency_books_every_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "ledger.sqlite3"
            bootstrap = SodaCarbPipeline(db_path)
            bootstrap.close()

            with concurrent.futures.ProcessPoolExecutor(max_workers=6) as pool:
                results = list(
                    pool.map(_cross_process_worker, [(str(db_path), w) for w in range(6)])
                )

            ledger = ColumnLedgerService(db_path)
            try:
                self.assertEqual(ledger.get_latest_checkpoint("carb-v1").samples_seen, 30)
                self.assertEqual(len(ledger.list_adopted_readings()), 30)
                self.assertEqual(len({r["seq"] for r in results}), 6)
            finally:
                ledger.close()


class TestStaleVersionRejection(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = SodaCarbPipeline(":memory:")
        self.app = SodaCarbApp(self.pipeline)
        self.samples = [_sample(f"V-{i}") for i in range(4)]

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_unknown_version_is_rejected(self) -> None:
        with self.assertRaises(StaleVersionRejectedError):
            self.pipeline.process_batch("b-old", self.samples, WINDOW, version_id="carb-v0")

    def test_old_version_rejected_after_new_version_activates(self) -> None:
        v2 = CarbRuleVersion(
            version_id="carb-v2",
            revision=2,
            co2_ref=39.0,
            temp_ref=31.5,
            titer_ref=103.0,
            feature_scales=(4.0, 6.0, 8.0),
        )
        self.pipeline.ledger.register_rule_version(v2, expected_revision=1)
        with self.assertRaises(StaleVersionRejectedError):
            self.pipeline.process_batch("b-old", self.samples, WINDOW, version_id="carb-v1")

    def test_active_version_ingest_still_accepted(self) -> None:
        result = self.pipeline.process_batch("b-ok", self.samples, WINDOW, version_id="carb-v1")
        self.assertEqual(result["version_id"], "carb-v1")

    def test_http_maps_stale_version_to_conflict(self) -> None:
        payload = json.dumps(
            {
                "batch_id": "b-http-old",
                "window_start_ts": WINDOW.window_start_ts,
                "window_end_ts": WINDOW.window_end_ts,
                "version_id": "carb-v9",
                "samples": [s.to_dict() for s in self.samples],
            }
        ).encode("utf-8")
        status, body = self.app.dispatch("POST", "/v1/towers/ingest", payload)
        self.assertEqual(status, 409)
        self.assertEqual(body["code"], "STALE_VERSION_REJECTED")


class TestAdoptedReadingsAndReconcile(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = SodaCarbPipeline(":memory:")
        self.app = SodaCarbApp(self.pipeline)
        self.batch_id, self.window, self.samples = self.pipeline.load_sample_batch()
        self.pipeline.process_batch(self.batch_id, self.samples, self.window)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_adopted_readings_persisted_one_row_per_uid(self) -> None:
        rows = self.pipeline.ledger.list_adopted_readings(batch_id=self.batch_id)
        # 8 active + 1 padded slot; the future sample never enters the window
        self.assertEqual(len(rows), 9)
        self.assertEqual(len({row.sample_uid for row in rows}), 9)
        self.assertTrue(all(row.source == "INGEST" for row in rows))
        active = [row for row in rows if row.gate_reason == "ACTIVE"]
        self.assertEqual(len(active), 8)

    def test_reconcile_uses_adopted_readings(self) -> None:
        report = self.pipeline.reconcile_adopted([self.batch_id])
        self.assertEqual(report["source"], "ADOPTED_LEDGER")
        self.assertEqual(report["active_count"], 8)
        self.assertTrue(report["parity_passed"])
        self.assertEqual(
            report["per_batch_adopted"][self.batch_id],
            {"adopted_total": 9, "adopted_active": 8},
        )

    def test_reconcile_adopted_ignores_raw_duplicate_submissions(self) -> None:
        dup_samples = list(self.samples) + [self.samples[0], self.samples[1]]
        self.pipeline.process_batch("b-dup", dup_samples, self.window)
        report = self.pipeline.reconcile_adopted(["b-dup"])
        self.assertEqual(report["active_count"], 8)

    def test_http_reconcile_adopted_endpoint(self) -> None:
        payload = json.dumps({"batch_ids": [self.batch_id]}).encode("utf-8")
        status, body = self.app.dispatch("POST", "/v1/towers/reconcile", payload)
        self.assertEqual(status, 200)
        self.assertEqual(body["source"], "ADOPTED_LEDGER")
        self.assertEqual(body["active_count"], 8)

    def test_reconcile_unknown_batch_returns_not_found(self) -> None:
        status, body = self.app.dispatch(
            "POST",
            "/v1/towers/reconcile",
            json.dumps({"batch_ids": ["no-such-batch"]}).encode("utf-8"),
        )
        self.assertEqual(status, 404)
        self.assertEqual(body["code"], "NOT_FOUND")

    def test_retraction_removes_adopted_readings(self) -> None:
        self.pipeline.retract_shard("sh-east-a", reason="test")
        rows = self.pipeline.ledger.list_adopted_readings(batch_id=self.batch_id)
        self.assertEqual(rows, [])


class TestRetestAdjudication(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = SodaCarbPipeline(":memory:")
        self.app = SodaCarbApp(self.pipeline)
        self.batch_id, self.window, self.samples = self.pipeline.load_sample_batch()
        self.pipeline.process_batch(self.batch_id, self.samples, self.window)
        self.original = next(s for s in self.samples if s.sample_uid == "S-001")

    def tearDown(self) -> None:
        self.pipeline.close()

    def _retest(self, **overrides) -> TowerSample:
        data = self.original.to_dict()
        data.update(overrides)
        return TowerSample(**data)

    def test_material_change_is_adopted_prospectively(self) -> None:
        retest = self._retest(observed_yield=0.95, kiln_co2_pct=42.0)
        before_receipt = json.dumps(
            self.pipeline.ledger.lookup_receipt(self.batch_id).response_json,
            sort_keys=True,
        )
        result = self.pipeline.submit_retest(retest, self.batch_id)
        self.assertEqual(result["adjudication"]["decision"], DECISION_ADOPTED)
        self.assertEqual(
            result["adjudication"]["basis_code"], BASIS_PROSPECTIVE_CORRECTION
        )
        self.assertTrue(result["published_receipt_unchanged"])
        self.assertTrue(result["adopted_reading_replaced"])

        # the published receipt is byte-for-byte unchanged
        after_receipt = json.dumps(
            self.pipeline.ledger.lookup_receipt(self.batch_id).response_json,
            sort_keys=True,
        )
        self.assertEqual(before_receipt, after_receipt)

        effective = self.pipeline.ledger.get_adopted_reading(self.batch_id, "S-001")
        self.assertEqual(effective.observed_yield, 0.95)
        self.assertEqual(effective.source, "RETEST")

        # future reconciliation picks up the replacement without changing counts
        report = self.pipeline.reconcile_adopted([self.batch_id])
        self.assertEqual(report["active_count"], 8)

    def test_deadband_change_is_rejected_and_original_kept(self) -> None:
        retest = self._retest(observed_yield=0.768 + 0.001)
        result = self.pipeline.submit_retest(retest, self.batch_id)
        self.assertEqual(result["adjudication"]["decision"], DECISION_REJECTED)
        self.assertEqual(result["adjudication"]["basis_code"], BASIS_WITHIN_DEADBAND)
        self.assertFalse(result["adopted_reading_replaced"])
        effective = self.pipeline.ledger.get_adopted_reading(self.batch_id, "S-001")
        self.assertEqual(effective.observed_yield, 0.768)
        self.assertEqual(effective.source, "INGEST")

    def test_physical_envelope_violation_rejected(self) -> None:
        retest = self._retest(observed_yield=5.0)
        result = self.pipeline.submit_retest(retest, self.batch_id)
        self.assertEqual(result["adjudication"]["decision"], DECISION_REJECTED)
        self.assertEqual(result["adjudication"]["basis_code"], BASIS_OUTSIDE_ENVELOPE)

    def test_ingest_gate_failure_rejected(self) -> None:
        retest = self._retest(brine_flow_m3h=0.0)
        result = self.pipeline.submit_retest(retest, self.batch_id)
        self.assertEqual(result["adjudication"]["decision"], DECISION_REJECTED)
        self.assertEqual(result["adjudication"]["basis_code"], BASIS_RETEST_FAILED_GATE)

    def test_unknown_sample_rejected(self) -> None:
        retest = self._retest(sample_uid="S-GHOST")
        result = self.pipeline.submit_retest(retest, self.batch_id)
        self.assertEqual(result["adjudication"]["decision"], DECISION_REJECTED)
        self.assertEqual(result["adjudication"]["basis_code"], BASIS_ORIGINAL_NOT_FOUND)

    def test_stale_version_retest_rejected(self) -> None:
        v2 = CarbRuleVersion(
            version_id="carb-v2",
            revision=2,
            co2_ref=39.0,
            temp_ref=31.5,
            titer_ref=103.0,
            feature_scales=(4.0, 6.0, 8.0),
        )
        self.pipeline.ledger.register_rule_version(v2, expected_revision=1)
        retest = self._retest(observed_yield=0.95)
        result = self.pipeline.submit_retest(retest, self.batch_id)
        self.assertEqual(result["adjudication"]["decision"], DECISION_REJECTED)
        self.assertEqual(result["adjudication"]["basis_code"], BASIS_STALE_RULE_VERSION)

    def test_decisions_are_persisted_with_basis(self) -> None:
        self.pipeline.submit_retest(self._retest(observed_yield=0.95), self.batch_id)
        # second retest is inside the deadband relative to the adopted 0.95 value
        self.pipeline.submit_retest(
            self._retest(observed_yield=0.955), self.batch_id
        )
        decisions = self.pipeline.ledger.list_retest_decisions()
        self.assertEqual(len(decisions), 2)
        codes = {d.basis_code for d in decisions}
        self.assertIn(BASIS_PROSPECTIVE_CORRECTION, codes)
        self.assertIn(BASIS_WITHIN_DEADBAND, codes)

    def test_http_retest_endpoint_and_validation(self) -> None:
        payload = json.dumps(
            {**self.original.to_dict(), "batch_id": self.batch_id, "observed_yield": 0.95}
        ).encode("utf-8")
        status, body = self.app.dispatch("POST", "/v1/towers/retest", payload)
        self.assertEqual(status, 200)
        self.assertEqual(body["adjudication"]["decision"], DECISION_ADOPTED)

        bad_status, bad_body = self.app.dispatch(
            "POST",
            "/v1/towers/retest",
            json.dumps({"batch_id": self.batch_id}).encode("utf-8"),
        )
        self.assertEqual(bad_status, 400)
        self.assertEqual(bad_body["code"], "VALIDATION_ERROR")

    def test_routes_advertise_retest_endpoint(self) -> None:
        status, body = self.app.dispatch("GET", "/routes", b"")
        self.assertEqual(status, 200)
        paths = {route["path"] for route in body["routes"]}
        self.assertIn("/v1/towers/retest", paths)


class TestLedgerOptimisticCommit(unittest.TestCase):
    def test_concurrency_conflict_raised_when_parent_moves(self) -> None:
        ledger = ColumnLedgerService(":memory:")
        try:
            rule = CarbRuleVersion(
                version_id="carb-v1",
                revision=1,
                co2_ref=38.5,
                temp_ref=32.0,
                titer_ref=102.0,
                feature_scales=(4.0, 6.0, 8.0),
            )
            ledger.register_rule_version(rule)
            seed = ledger.get_latest_checkpoint("carb-v1")
            first = ledger.commit_checkpoint(
                batch_id="b-1",
                version_id="carb-v1",
                shard_tags=("sh-a",),
                weights=(0.2, 0.2, 0.2),
                bias=0.7,
                samples_seen=4,
                payload_digest=ledger.compute_digest({"b": 1}),
                response_summary={},
                expected_parent_checkpoint_id=seed.checkpoint_id,
            )
            with self.assertRaises(LedgerConflictError):
                ledger.commit_checkpoint(
                    batch_id="b-2",
                    version_id="carb-v1",
                    shard_tags=("sh-b",),
                    weights=(0.3, 0.3, 0.3),
                    bias=0.8,
                    samples_seen=8,
                    payload_digest=ledger.compute_digest({"b": 2}),
                    response_summary={},
                    # stale parent: the seed is no longer the latest checkpoint
                    expected_parent_checkpoint_id=seed.checkpoint_id,
                )
            # retrying against the real parent succeeds and books both batches
            second = ledger.commit_checkpoint(
                batch_id="b-2",
                version_id="carb-v1",
                shard_tags=("sh-b",),
                weights=(0.3, 0.3, 0.3),
                bias=0.8,
                samples_seen=8,
                payload_digest=ledger.compute_digest({"b": 2}),
                response_summary={},
                expected_parent_checkpoint_id=first.checkpoint_id,
            )
            self.assertEqual(second.parent_checkpoint_id, first.checkpoint_id)
            self.assertEqual(ledger.get_latest_checkpoint("carb-v1").samples_seen, 8)
        finally:
            ledger.close()


if __name__ == "__main__":
    unittest.main()
