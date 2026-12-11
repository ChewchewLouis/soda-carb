from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from soda_carb.column_ledger.contracts import CarbRuleVersion, LedgerConflictError
from soda_carb.column_ledger.service import ColumnLedgerService


def _make_rule(version_id: str = "carb-v1", revision: int = 1) -> CarbRuleVersion:
    return CarbRuleVersion(
        version_id=version_id,
        revision=revision,
        co2_ref=38.5,
        temp_ref=32.0,
        titer_ref=102.0,
        feature_scales=(4.0, 6.0, 8.0),
    )


class TestColumnLedger(unittest.TestCase):
    def test_wal_persistence_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "ledger.sqlite3"
            svc = ColumnLedgerService(db_file)
            svc.register_rule_version(_make_rule("carb-v1", 1))
            svc.commit_checkpoint(
                batch_id="b-wal-1",
                version_id="carb-v1",
                shard_tags=("sh-1",),
                weights=(0.18, -0.08, 0.12),
                bias=0.73,
                samples_seen=10,
                payload_digest=svc.compute_digest({"id": 1}),
                response_summary={"ok": True},
            )
            svc.close()

            reopened = ColumnLedgerService(db_file)
            try:
                active = reopened.get_active_version()
                ckpt = reopened.get_latest_checkpoint("carb-v1")
                self.assertEqual(active.version_id, "carb-v1")
                self.assertEqual(ckpt.samples_seen, 10)
                self.assertEqual(ckpt.weights, (0.18, -0.08, 0.12))
            finally:
                reopened.close()

    def test_optimistic_lock_version_conflict(self) -> None:
        svc = ColumnLedgerService(":memory:")
        try:
            svc.register_rule_version(_make_rule("carb-v1", 1))
            with self.assertRaises(LedgerConflictError):
                svc.register_rule_version(_make_rule("carb-v2", 2), expected_revision=0)
            v2 = svc.register_rule_version(_make_rule("carb-v2", 2), expected_revision=1)
            self.assertEqual(v2.revision, 2)
            self.assertEqual(svc.get_active_version().version_id, "carb-v2")
        finally:
            svc.close()

    def test_idempotent_duplicate_batch_and_payload_conflict(self) -> None:
        svc = ColumnLedgerService(":memory:")
        try:
            svc.register_rule_version(_make_rule())
            digest = svc.compute_digest({"samples": [1, 2]})
            c1 = svc.commit_checkpoint(
                batch_id="batch-dup",
                version_id="carb-v1",
                shard_tags=("sh-a",),
                weights=(0.2, -0.1, 0.1),
                bias=0.71,
                samples_seen=5,
                payload_digest=digest,
                response_summary={"count": 5},
            )
            c2 = svc.commit_checkpoint(
                batch_id="batch-dup",
                version_id="carb-v1",
                shard_tags=("sh-a",),
                weights=(0.2, -0.1, 0.1),
                bias=0.71,
                samples_seen=5,
                payload_digest=digest,
                response_summary={"count": 5},
            )
            self.assertEqual(c1.checkpoint_id, c2.checkpoint_id)
            receipt = svc.lookup_receipt("batch-dup")
            self.assertIsNotNone(receipt)
            assert receipt is not None
            self.assertEqual(receipt.checkpoint_id, c1.checkpoint_id)

            with self.assertRaises(LedgerConflictError):
                svc.commit_checkpoint(
                    batch_id="batch-dup",
                    version_id="carb-v1",
                    shard_tags=("sh-a",),
                    weights=(0.3, -0.1, 0.1),
                    bias=0.75,
                    samples_seen=6,
                    payload_digest=svc.compute_digest({"samples": [9]}),
                    response_summary={"count": 6},
                )
        finally:
            svc.close()

    def test_late_shard_retraction_rolls_back_dirty_state(self) -> None:
        svc = ColumnLedgerService(":memory:")
        try:
            svc.register_rule_version(_make_rule())
            c1 = svc.commit_checkpoint(
                batch_id="b-1",
                version_id="carb-v1",
                shard_tags=("sh-clean",),
                weights=(0.15, -0.09, 0.12),
                bias=0.725,
                samples_seen=4,
                payload_digest=svc.compute_digest({"b": 1}),
                response_summary={"step": 1},
            )
            svc.commit_checkpoint(
                batch_id="b-2",
                version_id="carb-v1",
                shard_tags=("sh-late-bad",),
                weights=(0.88, 0.44, -0.55),
                bias=0.95,
                samples_seen=8,
                payload_digest=svc.compute_digest({"b": 2}),
                response_summary={"step": 2},
            )
            svc.commit_checkpoint(
                batch_id="b-3",
                version_id="carb-v1",
                shard_tags=("sh-downstream",),
                weights=(0.91, 0.41, -0.51),
                bias=0.96,
                samples_seen=12,
                payload_digest=svc.compute_digest({"b": 3}),
                response_summary={"step": 3},
            )
            res = svc.retract_shard("sh-late-bad", reason="delayed_sensor_drift")
            self.assertEqual(len(res.retracted_checkpoints), 2)
            self.assertEqual(res.restored_checkpoint.checkpoint_id, c1.checkpoint_id)
            self.assertEqual(svc.get_latest_checkpoint("carb-v1").weights, c1.weights)
            self.assertIsNone(svc.lookup_receipt("b-2"))
            self.assertIsNone(svc.lookup_receipt("b-3"))
        finally:
            svc.close()

    def test_quarantine_record_and_listing(self) -> None:
        svc = ColumnLedgerService(":memory:")
        try:
            svc.register_rule_version(_make_rule())
            rec = svc.record_quarantine(
                shard_tag="sh-crust-9",
                tower_no="T09",
                version_id="carb-v1",
                reason_code="SEVERE_CRUST_FOULING",
                residual_score=7.25,
                action="QUARANTINE",
            )
            items = svc.list_quarantine(limit=10)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].quarantine_id, rec.quarantine_id)
            self.assertEqual(items[0].tower_no, "T09")
        finally:
            svc.close()

    def test_audit_log_captures_lifecycle(self) -> None:
        svc = ColumnLedgerService(":memory:")
        try:
            svc.register_rule_version(_make_rule())
            svc.commit_checkpoint(
                batch_id="b-audit",
                version_id="carb-v1",
                shard_tags=("sh-aud",),
                weights=(0.14, -0.09, 0.11),
                bias=0.72,
                samples_seen=2,
                payload_digest=svc.compute_digest({"a": 1}),
                response_summary={},
            )
            events = svc.list_audit_events(limit=10)
            event_types = {e.event_type for e in events}
            self.assertIn("VERSION_ACTIVATED", event_types)
            self.assertIn("CHECKPOINT_COMMITTED", event_types)
        finally:
            svc.close()

    def test_unknown_version_and_shard_errors(self) -> None:
        svc = ColumnLedgerService(":memory:")
        try:
            with self.assertRaises(LookupError):
                svc.get_active_version()
            svc.register_rule_version(_make_rule())
            with self.assertRaises(LookupError):
                svc.get_version("carb-missing")
            with self.assertRaises(LookupError):
                svc.retract_shard("sh-nonexistent", reason="test")
        finally:
            svc.close()


if __name__ == "__main__":
    unittest.main()
