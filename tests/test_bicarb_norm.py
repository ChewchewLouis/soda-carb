from __future__ import annotations

from decimal import Decimal
import math
import unittest

from soda_carb.ammonia_feed.contracts import TowerSample, WindowSpec
from soda_carb.ammonia_feed.service import AmmoniaFeedService
from soda_carb.bicarb_norm.service import BicarbNormService
from soda_carb.column_ledger.contracts import CarbRuleVersion
from soda_carb.column_ledger.service import ColumnLedgerService


class TestBicarbNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = ColumnLedgerService(":memory:")
        self.rule = CarbRuleVersion(
            version_id="carb-v1",
            revision=1,
            co2_ref=38.5,
            temp_ref=32.0,
            titer_ref=102.0,
            feature_scales=(4.0, 6.0, 8.0),
        )
        self.ledger.register_rule_version(self.rule)
        self.feed = AmmoniaFeedService(self.ledger)
        self.norm = BicarbNormService(self.ledger)
        self.window = WindowSpec(window_start_ts=1000, window_end_ts=2000)

    def tearDown(self) -> None:
        self.ledger.close()

    def test_versioned_feature_scaling_accuracy(self) -> None:
        sample = TowerSample(
            sample_uid="N-1",
            tower_no="T01",
            sampled_ts=1500,
            kiln_co2_pct=42.5,
            bottom_temp_c=29.0,
            titer_nd=110.0,
            brine_flow_m3h=40.0,
            observed_yield=0.80,
        )
        fed = self.feed.ingest_window([sample], self.window)
        out = self.norm.normalize_batch(fed)
        self.assertEqual(out.active_count, 1)
        f = out.samples[0].norm_features
        self.assertAlmostEqual(f[0], 1.0, places=12)
        self.assertAlmostEqual(f[1], -0.5, places=12)
        self.assertAlmostEqual(f[2], 1.0, places=12)

    def test_zero_variance_channel_guarded_without_div_zero(self) -> None:
        sample = TowerSample(
            sample_uid="N-zv",
            tower_no="T02",
            sampled_ts=1500,
            kiln_co2_pct=41.0,
            bottom_temp_c=33.0,
            titer_nd=105.0,
            brine_flow_m3h=40.0,
            observed_yield=0.74,
        )
        fed = self.feed.ingest_window([sample], self.window)
        out = self.norm.normalize_batch(fed, override_scales=(0.0, 1e-15, 8.0))
        self.assertEqual(out.zero_var_guarded_channels, (0, 1))
        self.assertEqual(out.samples[0].norm_features[0], 0.0)
        self.assertEqual(out.samples[0].norm_features[1], 0.0)
        self.assertAlmostEqual(out.samples[0].norm_features[2], 0.375, places=12)

    def test_huge_offset_centering_avoids_cancellation(self) -> None:
        anchor, shifted = self.norm.center_with_offset_guard([1e9 + 1.25, 1e9 + 2.5, 1e9 + 3.75])
        self.assertEqual(anchor, Decimal("1000000001.25"))
        self.assertEqual(shifted, (Decimal("0"), Decimal("1.25"), Decimal("2.5")))

    def test_extreme_scale_magnitudes_stay_finite(self) -> None:
        sample = TowerSample(
            sample_uid="N-ext",
            tower_no="T03",
            sampled_ts=1500,
            kiln_co2_pct=1e120,
            bottom_temp_c=1e-120,
            titer_nd=102.0,
            brine_flow_m3h=40.0,
            observed_yield=0.72,
        )
        fed = self.feed.ingest_window([sample], self.window)
        out = self.norm.normalize_batch(fed, override_scales=(1e118, 1e-118, 8.0))
        self.assertEqual(out.extreme_scale_count, 1)
        self.assertTrue(all(math.isfinite(v) for v in out.samples[0].norm_features))
        self.assertAlmostEqual(out.samples[0].norm_features[0], 100.0, places=9)

    def test_masked_records_remain_strictly_zero(self) -> None:
        sample = TowerSample(
            sample_uid="N-pad",
            tower_no="PAD",
            sampled_ts=1500,
            kiln_co2_pct=99.0,
            bottom_temp_c=99.0,
            titer_nd=99.0,
            brine_flow_m3h=0.0,
            observed_yield=1.0,
            is_idle_pad=True,
        )
        fed = self.feed.ingest_window([sample], self.window)
        out = self.norm.normalize_batch(fed)
        self.assertEqual(out.active_count, 0)
        self.assertEqual(out.masked_count, 1)
        self.assertEqual(out.samples[0].norm_features, (0.0, 0.0, 0.0))
        self.assertEqual(out.samples[0].exact_weight, "0")

    def test_version_mismatch_rejected(self) -> None:
        v2 = CarbRuleVersion(
            version_id="carb-v2",
            revision=2,
            co2_ref=39.0,
            temp_ref=31.0,
            titer_ref=103.0,
            feature_scales=(4.0, 6.0, 8.0),
        )
        self.ledger.register_rule_version(v2, expected_revision=1)
        sample = TowerSample(
            sample_uid="N-ver",
            tower_no="T01",
            sampled_ts=1500,
            kiln_co2_pct=39.0,
            bottom_temp_c=31.0,
            titer_nd=103.0,
            brine_flow_m3h=40.0,
            observed_yield=0.75,
        )
        fed_v1 = self.feed.ingest_window([sample], self.window, version_id="carb-v1")
        with self.assertRaises(ValueError):
            self.norm.normalize_batch(fed_v1, version_id="carb-v2")


if __name__ == "__main__":
    unittest.main()
