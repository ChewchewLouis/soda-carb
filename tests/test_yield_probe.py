from __future__ import annotations

import unittest

from soda_carb.ammonia_feed.contracts import TowerSample, WindowSpec
from soda_carb.column_ledger.contracts import CarbRuleVersion
from soda_carb.column_ledger.service import ColumnLedgerService
from soda_carb.yield_probe.service import YieldProbeService


class TestYieldProbe(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = ColumnLedgerService(":memory:")
        self.ledger.register_rule_version(
            CarbRuleVersion(
                version_id="carb-v1",
                revision=1,
                co2_ref=38.5,
                temp_ref=32.0,
                titer_ref=102.0,
                feature_scales=(4.0, 6.0, 8.0),
            )
        )
        self.probe = YieldProbeService(self.ledger)
        self.window = WindowSpec(window_start_ts=1765200000, window_end_ts=1765203600)
        self.samples = [
            TowerSample(
                sample_uid=f"P-{i:03d}",
                tower_no=f"T{(i % 5) + 1:02d}",
                sampled_ts=1765200100 + i * 60,
                kiln_co2_pct=38.0 + (i % 6) * 0.45,
                bottom_temp_c=31.0 + (i % 4) * 0.55,
                titer_nd=100.8 + (i % 5) * 0.9,
                brine_flow_m3h=34.0 + (i % 4) * 3.8,
                observed_yield=0.70 + (i % 6) * 0.022,
                shard_tag=f"sh-{i % 3}",
            )
            for i in range(12)
        ]

    def tearDown(self) -> None:
        self.ledger.close()

    def test_five_mode_parity_passes_strict_tolerance(self) -> None:
        report = self.probe.verify_five_mode_parity(self.samples, self.window)
        self.assertTrue(report.passed)
        self.assertEqual(len(report.modes_checked), 5)
        self.assertLessEqual(report.max_weight_diff, 1e-12)
        self.assertLessEqual(report.max_bias_diff, 1e-12)
        self.assertLessEqual(report.max_mean_diff, 1e-12)
        self.assertLessEqual(report.max_var_diff, 1e-12)

    def test_reconcile_batch_reduces_mse_and_verifies_parity(self) -> None:
        rec = self.probe.reconcile_batch(self.samples, self.window)
        self.assertTrue(rec.parity_passed)
        self.assertEqual(rec.active_count, 12)
        self.assertLessEqual(rec.post_mse, rec.pre_mse)

    def test_fault_replay_passes_all_scenarios(self) -> None:
        summary = self.probe.run_fault_replay(self.samples, self.window)
        self.assertTrue(summary.five_mode_passed)
        self.assertLess(summary.offset_variance_error, 1e-12)
        self.assertTrue(summary.extreme_scale_finite)
        self.assertTrue(summary.rollback_clean)
        self.assertTrue(summary.version_reset_enforced)
        self.assertTrue(summary.all_passed)

    def test_benchmark_reports_positive_throughput_and_memory(self) -> None:
        metrics = self.probe.run_benchmark(total_items=120, num_batches=6)
        self.assertEqual(metrics.total_items, 120)
        self.assertEqual(metrics.num_batches, 6)
        self.assertGreater(metrics.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(metrics.p95_batch_ms, 0.0)
        self.assertGreater(metrics.peak_memory_kb, 0.0)

    def test_benchmark_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            self.probe.run_benchmark(total_items=0, num_batches=4)
        with self.assertRaises(ValueError):
            self.probe.run_benchmark(total_items=100, num_batches=0)

    def test_parity_holds_with_mixed_future_and_idle_records(self) -> None:
        noisy = list(self.samples) + [
            TowerSample("P-FUT", "T09", 1765209999, 50.0, 20.0, 120.0, 40.0, 0.99, False, "sh-fut"),
            TowerSample("P-PAD", "PAD", 1765201000, 99.0, -99.0, 0.0, 0.0, 0.0, True, "sh-pad"),
        ]
        report = self.probe.verify_five_mode_parity(noisy, self.window)
        self.assertTrue(report.passed)
        self.assertEqual(report.max_weight_diff, 0.0)


if __name__ == "__main__":
    unittest.main()
