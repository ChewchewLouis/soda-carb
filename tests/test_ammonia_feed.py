from __future__ import annotations

import math
import unittest

from soda_carb.ammonia_feed.contracts import TowerSample, WindowSpec
from soda_carb.ammonia_feed.service import AmmoniaFeedService
from soda_carb.column_ledger.contracts import CarbRuleVersion
from soda_carb.column_ledger.service import ColumnLedgerService


def _sample(uid: str, ts: int, **overrides) -> TowerSample:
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


class TestAmmoniaFeed(unittest.TestCase):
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
                high_load_flow_min=42.0,
            )
        )
        self.feed = AmmoniaFeedService(self.ledger)
        self.window = WindowSpec(window_start_ts=1000, window_end_ts=2000)

    def tearDown(self) -> None:
        self.ledger.close()

    def test_future_and_stale_window_boundary_filtering(self) -> None:
        samples = [
            _sample("S-stale", 999),
            _sample("S-start", 1000),
            _sample("S-end", 2000),
            _sample("S-future", 2001),
        ]
        report = self.feed.ingest_window(samples, self.window)
        self.assertEqual(report.stale_dropped_count, 1)
        self.assertEqual(report.future_dropped_count, 1)
        self.assertEqual(report.active_count, 2)
        uids = [r.sample_uid for r in report.records]
        self.assertEqual(uids, ["S-end", "S-start"])

    def test_idle_and_zero_flow_towers_get_zero_mask(self) -> None:
        samples = [
            _sample("S-ok", 1200, brine_flow_m3h=40.0),
            _sample("S-pad", 1201, is_idle_pad=True, kiln_co2_pct=99.0),
            _sample("S-maint", 1202, tower_no="MAINT", brine_flow_m3h=35.0),
            _sample("S-zero", 1203, brine_flow_m3h=0.0),
        ]
        report = self.feed.ingest_window(samples, self.window)
        self.assertEqual(report.active_count, 1)
        self.assertEqual(report.padded_count, 3)
        by_uid = {r.sample_uid: r for r in report.records}
        self.assertGreater(by_uid["S-ok"].mask_weight, 0.0)
        for uid in ("S-pad", "S-maint", "S-zero"):
            self.assertEqual(by_uid[uid].mask_weight, 0.0)
            self.assertEqual(by_uid[uid].kiln_co2_pct, 0.0)

    def test_non_finite_and_sentinel_readings_are_masked(self) -> None:
        samples = [
            _sample("S-nan", 1200, kiln_co2_pct=math.nan),
            _sample("S-inf", 1201, bottom_temp_c=math.inf),
            _sample("S-sent", 1202, titer_nd=-999.0),
        ]
        report = self.feed.ingest_window(samples, self.window)
        self.assertEqual(report.active_count, 0)
        self.assertEqual(report.invalid_numeric_count, 3)
        self.assertTrue(all(r.mask_weight == 0.0 for r in report.records))

    def test_high_load_regime_tagging(self) -> None:
        samples = [
            _sample("S-norm", 1300, brine_flow_m3h=36.0),
            _sample("S-high", 1301, brine_flow_m3h=45.0),
        ]
        report = self.feed.ingest_window(samples, self.window)
        by_uid = {r.sample_uid: r for r in report.records}
        self.assertFalse(by_uid["S-norm"].high_load_regime)
        self.assertTrue(by_uid["S-high"].high_load_regime)

    def test_partition_and_pad_to_multiple(self) -> None:
        samples = [_sample(f"S-{i}", 1100 + i) for i in range(5)]
        chunks = self.feed.partition_micro_batches(samples, 2)
        self.assertEqual([len(c) for c in chunks], [2, 2, 1])
        padded = self.feed.pad_to_multiple(samples, multiple=4, anchor_ts=1500)
        self.assertEqual(len(padded), 8)
        report = self.feed.ingest_window(padded, self.window)
        self.assertEqual(report.active_count, 5)
        self.assertEqual(report.padded_count, 3)

    def test_invalid_window_or_batch_size_raises(self) -> None:
        bad_win = WindowSpec(window_start_ts=2000, window_end_ts=1000)
        with self.assertRaises(ValueError):
            self.feed.ingest_window([], bad_win)
        with self.assertRaises(ValueError):
            self.feed.partition_micro_batches([], 0)


if __name__ == "__main__":
    unittest.main()
