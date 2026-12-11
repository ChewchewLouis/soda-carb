from __future__ import annotations

import unittest

from soda_carb.ammonia_feed.contracts import TowerSample, WindowSpec
from soda_carb.ammonia_feed.service import AmmoniaFeedService
from soda_carb.bicarb_norm.service import BicarbNormService
from soda_carb.column_ledger.contracts import CarbRuleVersion
from soda_carb.column_ledger.service import ColumnLedgerService
from soda_carb.crust_guard.service import CrustGuardService


class TestCrustGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = ColumnLedgerService(":memory:")
        self.rule = CarbRuleVersion(
            version_id="carb-v1",
            revision=1,
            co2_ref=38.5,
            temp_ref=32.0,
            titer_ref=102.0,
            feature_scales=(4.0, 6.0, 8.0),
            crust_z_limit=3.0,
            high_load_flow_min=42.0,
        )
        self.ledger.register_rule_version(self.rule)
        self.feed = AmmoniaFeedService(self.ledger)
        self.norm = BicarbNormService(self.ledger)
        self.guard = CrustGuardService(self.ledger)
        self.window = WindowSpec(window_start_ts=1000, window_end_ts=3000)

    def tearDown(self) -> None:
        self.ledger.close()

    def _base_healthy_samples(self) -> list[TowerSample]:
        return [
            TowerSample(
                sample_uid=f"H-{i}",
                tower_no=f"T0{i + 1}",
                sampled_ts=1200 + i * 10,
                kiln_co2_pct=38.5 + (i % 3) * 0.2,
                bottom_temp_c=32.0 - (i % 2) * 0.2,
                titer_nd=102.0 + (i % 3) * 0.3,
                brine_flow_m3h=35.0,
                observed_yield=0.73,
                shard_tag=f"sh-norm-{i % 2}",
            )
            for i in range(6)
        ]

    def test_healthy_shards_all_accepted(self) -> None:
        fed = self.feed.ingest_window(self._base_healthy_samples(), self.window)
        normed = self.norm.normalize_batch(fed)
        dec = self.guard.evaluate_shards(normed.samples, self.rule.initial_weights, self.rule.initial_bias)
        self.assertEqual(dec.quarantined_shards, ())
        self.assertEqual(dec.downweighted_shards, ())
        self.assertTrue(all(m == 1.0 for m in dec.shard_multipliers.values()))

    def test_severe_crust_fouling_quarantined_and_persisted(self) -> None:
        samples = self._base_healthy_samples() + [
            TowerSample(
                sample_uid="CRUST-1",
                tower_no="T09",
                sampled_ts=1300,
                kiln_co2_pct=38.6,
                bottom_temp_c=31.9,
                titer_nd=102.2,
                brine_flow_m3h=34.0,
                observed_yield=0.18,
                shard_tag="sh-crust-bad",
            )
        ]
        fed = self.feed.ingest_window(samples, self.window)
        normed = self.norm.normalize_batch(fed)
        dec = self.guard.evaluate_shards(
            normed.samples,
            self.rule.initial_weights,
            self.rule.initial_bias,
            persist_quarantine=True,
        )
        self.assertIn("sh-crust-bad", dec.quarantined_shards)
        self.assertEqual(dec.shard_multipliers["sh-crust-bad"], 0.0)
        persisted = self.ledger.list_quarantine()
        self.assertEqual(len(persisted), 1)
        self.assertEqual(persisted[0].shard_tag, "sh-crust-bad")

    def test_moderate_crust_drift_downweighted(self) -> None:
        samples = self._base_healthy_samples() + [
            TowerSample(
                sample_uid="DRIFT-1",
                tower_no="T08",
                sampled_ts=1310,
                kiln_co2_pct=38.5,
                bottom_temp_c=32.0,
                titer_nd=102.0,
                brine_flow_m3h=34.0,
                observed_yield=0.64,
                shard_tag="sh-drift",
            )
        ]
        fed = self.feed.ingest_window(samples, self.window)
        normed = self.norm.normalize_batch(fed)
        dec = self.guard.evaluate_shards(normed.samples, self.rule.initial_weights, self.rule.initial_bias)
        self.assertIn("sh-drift", dec.downweighted_shards)
        self.assertGreater(dec.shard_multipliers["sh-drift"], 0.0)
        self.assertLess(dec.shard_multipliers["sh-drift"], 1.0)

    def test_high_load_operating_regime_is_protected(self) -> None:
        samples = self._base_healthy_samples() + [
            TowerSample(
                sample_uid="HIGH-1",
                tower_no="T07",
                sampled_ts=1320,
                kiln_co2_pct=41.5,
                bottom_temp_c=30.0,
                titer_nd=106.0,
                brine_flow_m3h=48.5,
                observed_yield=0.79,
                shard_tag="sh-high-load",
            )
        ]
        fed = self.feed.ingest_window(samples, self.window)
        normed = self.norm.normalize_batch(fed)
        dec = self.guard.evaluate_shards(normed.samples, self.rule.initial_weights, self.rule.initial_bias)
        self.assertIn("sh-high-load", dec.protected_high_load_shards)
        self.assertEqual(dec.shard_multipliers["sh-high-load"], 1.0)
        self.assertNotIn("sh-high-load", dec.quarantined_shards)

    def test_empty_samples_returns_clean_decision(self) -> None:
        dec = self.guard.evaluate_shards((), self.rule.initial_weights, self.rule.initial_bias)
        self.assertEqual(dec.verdicts, ())
        self.assertEqual(dec.shard_multipliers, {})

    def test_version_mismatch_in_samples_raises(self) -> None:
        v2 = CarbRuleVersion(
            version_id="carb-v2",
            revision=2,
            co2_ref=38.5,
            temp_ref=32.0,
            titer_ref=102.0,
            feature_scales=(4.0, 6.0, 8.0),
        )
        self.ledger.register_rule_version(v2, expected_revision=1)
        fed_v1 = self.feed.ingest_window(self._base_healthy_samples()[:2], self.window, version_id="carb-v1")
        norm_v1 = self.norm.normalize_batch(fed_v1, version_id="carb-v1")
        with self.assertRaises(ValueError):
            self.guard.evaluate_shards(norm_v1.samples, v2.initial_weights, v2.initial_bias, rule=v2)


if __name__ == "__main__":
    unittest.main()
