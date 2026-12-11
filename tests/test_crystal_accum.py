from __future__ import annotations

import math
import unittest

from soda_carb.ammonia_feed.contracts import TowerSample, WindowSpec
from soda_carb.ammonia_feed.service import AmmoniaFeedService
from soda_carb.bicarb_norm.service import BicarbNormService
from soda_carb.column_ledger.contracts import CarbRuleVersion
from soda_carb.column_ledger.service import ColumnLedgerService
from soda_carb.crystal_accum.contracts import VersionMismatchError
from soda_carb.crystal_accum.service import CrystalAccumService
from soda_carb.tower_reduce.service import TowerReduceService


class TestCrystalAccum(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = ColumnLedgerService(":memory:")
        self.rule_v1 = CarbRuleVersion(
            version_id="carb-v1",
            revision=1,
            co2_ref=38.5,
            temp_ref=32.0,
            titer_ref=102.0,
            feature_scales=(4.0, 6.0, 8.0),
            learning_rate=0.1,
            grad_clip_norm=1.2,
        )
        self.ledger.register_rule_version(self.rule_v1)
        self.feed = AmmoniaFeedService(self.ledger)
        self.norm = BicarbNormService(self.ledger)
        self.reducer = TowerReduceService()
        self.accum = CrystalAccumService(self.ledger, self.reducer)
        self.window = WindowSpec(window_start_ts=1000, window_end_ts=3000)

    def tearDown(self) -> None:
        self.ledger.close()

    def test_micro_batch_and_full_batch_parameter_update_match(self) -> None:
        samples = [
            TowerSample(
                sample_uid=f"A-{i:02d}",
                tower_no=f"T{(i % 3) + 1}",
                sampled_ts=1200 + i * 20,
                kiln_co2_pct=38.0 + i * 0.3,
                bottom_temp_c=31.0 + (i % 4) * 0.5,
                titer_nd=101.0 + i * 0.4,
                brine_flow_m3h=38.0,
                observed_yield=0.71 + i * 0.012,
                shard_tag=f"sh-{i % 2}",
            )
            for i in range(9)
        ]
        st_full = self.accum.init_state("carb-v1")
        fed_all = self.feed.ingest_window(samples, self.window)
        norm_all = self.norm.normalize_batch(fed_all)
        b_all = self.reducer.build_shard_bundle(
            norm_all.samples, st_full.base_weights, st_full.base_bias, "carb-v1"
        )
        upd_full = self.accum.apply_update(self.accum.accumulate_bundle(st_full, b_all))

        st_micro = self.accum.init_state("carb-v1")
        for chunk in self.feed.partition_micro_batches(samples, 2):
            fed_c = self.feed.ingest_window(chunk, self.window)
            norm_c = self.norm.normalize_batch(fed_c)
            b_c = self.reducer.build_shard_bundle(
                norm_c.samples, st_micro.base_weights, st_micro.base_bias, "carb-v1"
            )
            st_micro = self.accum.accumulate_bundle(st_micro, b_c)
        upd_micro = self.accum.apply_update(st_micro)

        self.assertAlmostEqual(upd_micro.updated_bias, upd_full.updated_bias, places=14)
        for i in range(3):
            self.assertAlmostEqual(upd_micro.updated_weights[i], upd_full.updated_weights[i], places=14)

    def test_version_change_rejects_stale_accumulator_and_resets(self) -> None:
        v2 = CarbRuleVersion(
            version_id="carb-v2",
            revision=2,
            co2_ref=39.0,
            temp_ref=31.5,
            titer_ref=103.0,
            feature_scales=(4.0, 6.0, 8.0),
        )
        self.ledger.register_rule_version(v2, expected_revision=1)
        st_v1 = self.accum.init_state("carb-v1")

        sample = TowerSample(
            sample_uid="V2-1",
            tower_no="T01",
            sampled_ts=1500,
            kiln_co2_pct=39.5,
            bottom_temp_c=31.0,
            titer_nd=104.0,
            brine_flow_m3h=40.0,
            observed_yield=0.77,
        )
        fed_v2 = self.feed.ingest_window([sample], self.window, version_id="carb-v2")
        norm_v2 = self.norm.normalize_batch(fed_v2, version_id="carb-v2")
        bundle_v2 = self.reducer.build_shard_bundle(
            norm_v2.samples, st_v1.base_weights, st_v1.base_bias, "carb-v2"
        )
        with self.assertRaises(VersionMismatchError):
            self.accum.accumulate_bundle(st_v1, bundle_v2)

        reset_state, did_reset = self.accum.sync_or_reset_for_version(st_v1, "carb-v2")
        self.assertTrue(did_reset)
        self.assertEqual(reset_state.version_id, "carb-v2")
        self.assertEqual(reset_state.accumulated_steps, 0)
        absorbed = self.accum.accumulate_bundle(reset_state, bundle_v2)
        self.assertEqual(absorbed.active_count(), 1)

    def test_extreme_large_gradient_clipping_no_overflow(self) -> None:
        clipped, _, applied_norm, was_clipped = CrystalAccumService.clip_gradient_vector(
            (3e120, -4e120, 0.0, 0.0),
            clip_norm=2.0,
        )
        self.assertTrue(was_clipped)
        self.assertTrue(all(math.isfinite(v) for v in clipped))
        self.assertAlmostEqual(applied_norm, 2.0, places=12)
        self.assertAlmostEqual(clipped[0], 1.2, places=12)
        self.assertAlmostEqual(clipped[1], -1.6, places=12)

    def test_extreme_tiny_gradient_clipping_no_underflow(self) -> None:
        clipped, raw_norm, applied_norm, was_clipped = CrystalAccumService.clip_gradient_vector(
            (3e-120, 4e-120, 0.0, 0.0),
            clip_norm=1.0,
        )
        self.assertFalse(was_clipped)
        self.assertAlmostEqual(raw_norm / 1e-120, 5.0, places=9)
        self.assertEqual(applied_norm, raw_norm)
        self.assertEqual(clipped[0], 3e-120)

    def test_empty_accumulator_returns_unchanged_weights(self) -> None:
        st = self.accum.init_state("carb-v1")
        res = self.accum.apply_update(st)
        self.assertEqual(res.updated_weights, st.base_weights)
        self.assertEqual(res.updated_bias, st.base_bias)
        self.assertEqual(res.active_count, 0)

    def test_predict_yield_linear_formula(self) -> None:
        pred = CrystalAccumService.predict_yield((1.0, -0.5, 2.0), (0.2, 0.4, 0.1), 0.7)
        self.assertAlmostEqual(pred, 0.7 + 0.2 - 0.2 + 0.2, places=12)


if __name__ == "__main__":
    unittest.main()
