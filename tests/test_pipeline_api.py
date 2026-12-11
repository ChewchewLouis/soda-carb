from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from urllib.request import urlopen

from soda_carb.cli import main as cli_main
from soda_carb.column_ledger.contracts import LedgerConflictError
from soda_carb.http_api import SodaCarbApp, create_http_server
from soda_carb.pipeline import SodaCarbPipeline


class TestPipelineAndApi(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = SodaCarbPipeline(db_path=":memory:")
        self.app = SodaCarbApp(self.pipeline)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_end_to_end_ingest_and_idempotent_replay(self) -> None:
        batch_id, window, samples = self.pipeline.load_sample_batch()
        first = self.pipeline.process_batch(batch_id, samples, window, micro_batch_size=3)
        self.assertFalse(first["idempotent_replay"])
        self.assertEqual(first["feed_counts"]["active"], 8)
        self.assertEqual(first["feed_counts"]["padded"], 1)
        self.assertEqual(first["feed_counts"]["future_dropped"], 1)

        second = self.pipeline.process_batch(batch_id, samples, window, micro_batch_size=2)
        self.assertTrue(second["idempotent_replay"])
        self.assertEqual(second["checkpoint_id"], first["checkpoint_id"])

    def test_conflicting_duplicate_batch_id_raises(self) -> None:
        batch_id, window, samples = self.pipeline.load_sample_batch()
        self.pipeline.process_batch(batch_id, samples, window)
        with self.assertRaises(LedgerConflictError):
            self.pipeline.process_batch(batch_id, samples[:3], window)

    def test_http_dispatch_health_routes_and_version(self) -> None:
        s1, b1 = self.app.dispatch("GET", "/healthz")
        self.assertEqual(s1, 200)
        self.assertEqual(b1["status"], "ok")
        self.assertEqual(b1["active_version"], "carb-v1")

        s2, b2 = self.app.dispatch("GET", "/routes")
        self.assertEqual(s2, 200)
        paths = {r["path"] for r in b2["routes"]}
        self.assertIn("/v1/towers/ingest", paths)
        self.assertIn("/v1/towers/reconcile", paths)
        self.assertIn("/v1/towers/retract", paths)

        s3, b3 = self.app.dispatch("GET", "/v1/versions/current")
        self.assertEqual(s3, 200)
        self.assertEqual(b3["version_id"], "carb-v1")

    def test_http_dispatch_ingest_reconcile_retract_and_quarantine(self) -> None:
        batch_id, window, samples = self.pipeline.load_sample_batch()
        payload = json.dumps(
            {
                "batch_id": batch_id,
                "window_start_ts": window.window_start_ts,
                "window_end_ts": window.window_end_ts,
                "samples": [s.to_dict() for s in samples],
                "micro_batch_size": 3,
            }
        ).encode("utf-8")
        st_in, body_in = self.app.dispatch("POST", "/v1/towers/ingest", payload)
        self.assertEqual(st_in, 200)
        self.assertEqual(body_in["version_id"], "carb-v1")

        st_rec, body_rec = self.app.dispatch("POST", "/v1/towers/reconcile", payload)
        self.assertEqual(st_rec, 200)
        self.assertTrue(body_rec["parity_passed"])

        retract_payload = json.dumps({"shard_tag": "sh-east-a", "reason": "api_test"}).encode("utf-8")
        st_ret, body_ret = self.app.dispatch("POST", "/v1/towers/retract", retract_payload)
        self.assertEqual(st_ret, 200)
        self.assertEqual(body_ret["restored_checkpoint"]["samples_seen"], 0)

        st_q, body_q = self.app.dispatch("GET", "/v1/quarantine")
        self.assertEqual(st_q, 200)
        self.assertIn("items", body_q)

    def test_http_dispatch_error_codes(self) -> None:
        st404, _ = self.app.dispatch("GET", "/v1/does-not-exist")
        self.assertEqual(st404, 404)
        st400, _ = self.app.dispatch("POST", "/v1/towers/ingest", b"{broken")
        self.assertEqual(st400, 400)

    def test_ephemeral_http_server_smoke(self) -> None:
        server = create_http_server(self.app, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 200)
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_cli_demo_bench_and_fault_replay(self) -> None:
        for args in (["demo"], ["bench", "--items", "60", "--batches", "3"], ["fault-replay"]):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(args)
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["command"], args[0])


if __name__ == "__main__":
    unittest.main()
