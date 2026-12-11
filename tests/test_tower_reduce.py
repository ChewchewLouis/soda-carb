from __future__ import annotations

import random
import unittest

from soda_carb.ammonia_feed.contracts import TowerSample, WindowSpec
from soda_carb.ammonia_feed.service import AmmoniaFeedService
from soda_carb.bicarb_norm.service import BicarbNormService
from soda_carb.column_ledger.contracts import CarbRuleVersion
from soda_carb.column_ledger.service import ColumnLedgerService
from soda_carb.tower_reduce.service import TowerReduceService


class TestTowerReduce(unittest.TestCase):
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
        self.reducer = TowerReduceService()
        self.window = WindowSpec(window_start_ts=1000, window_end_ts=5000)
        self.weights = (0.14, -0.09, 0.11)
        self.bias = 0.72
        self.samples = [
            TowerSample(
                sample_uid=f"R-{i:03d}",
                tower_no=f"T{(i % 4) + 1:02d}",
                sampled_ts=1100 + i * 15,
                kiln_co2_pct=37.5 + (i % 7) * 0.45,
                bottom_temp_c=30.5 + (i % 5) * 0.6,
                titer_nd=100.0 + (i % 6) * 0.85,
                brine_flow_m3h=34.0 + (i % 4) * 3.2,
                observed_yield=0.69 + (i % 7) * 0.019,
                shard_tag=f"sh-{i % 3}",
            )
            for i in range(15)
        ]

    def tearDown(self) -> None:
        self.ledger.close()

    def _normed(self, subset):
        fed = self.feed.ingest_window(subset, self.window)
        return self.norm.normalize_batch(fed).samples

    def test_single_micro_and_full_batch_equivalence(self) -> None:
        full = self.reducer.reduce_samples(self._normed(self.samples), self.weights, self.bias, "carb-v1")

        single_bundles = [
            self.reducer.build_shard_bundle(self._normed([s]), self.weights, self.bias, "carb-v1")
            for s in self.samples
        ]
        from_single = self.reducer.finalize_bundle(self.reducer.tree_merge_bundles(single_bundles))

        micro_bundles = [
            self.reducer.build_shard_bundle(self._normed(chunk), self.weights, self.bias, "carb-v1")
            for chunk in self.feed.partition_micro_batches(self.samples, 4)
        ]
        from_micro = self.reducer.finalize_bundle(self.reducer.tree_merge_bundles(micro_bundles))

        for candidate in (from_single, from_micro):
            self.assertEqual(candidate.active_count, full.active_count)
            self.assertAlmostEqual(candidate.total_weight, full.total_weight, places=14)
            self.assertAlmostEqual(candidate.yield_mean, full.yield_mean, places=14)
            self.assertAlmostEqual(candidate.yield_var, full.yield_var, places=14)
            self.assertAlmostEqual(candidate.bias_grad, full.bias_grad, places=14)
            for idx in range(3):
                self.assertAlmostEqual(candidate.feature_means[idx], full.feature_means[idx], places=14)
                self.assertAlmostEqual(candidate.feature_vars[idx], full.feature_vars[idx], places=14)
                self.assertAlmostEqual(candidate.grad_vector[idx], full.grad_vector[idx], places=14)

    def test_arbitrary_permutation_invariance(self) -> None:
        ref = self.reducer.reduce_samples(self._normed(self.samples), self.weights, self.bias, "carb-v1")
        rng = random.Random(42)
        for _ in range(4):
            perm = list(self.samples)
            rng.shuffle(perm)
            chunks = self.feed.partition_micro_batches(perm, 3)
            bundles = [
                self.reducer.build_shard_bundle(self._normed(c), self.weights, self.bias, "carb-v1")
                for c in chunks
            ]
            rng.shuffle(bundles)
            got = self.reducer.finalize_bundle(self.reducer.tree_merge_bundles(bundles))
            self.assertAlmostEqual(got.yield_var, ref.yield_var, places=14)
            for idx in range(3):
                self.assertAlmostEqual(got.grad_vector[idx], ref.grad_vector[idx], places=14)

    def test_padded_slots_contribute_strictly_zero(self) -> None:
        base = self.reducer.reduce_samples(self._normed(self.samples), self.weights, self.bias, "carb-v1")
        padded = self.feed.pad_to_multiple(self.samples, multiple=32, anchor_ts=1500)
        with_pad = self.reducer.reduce_samples(self._normed(padded), self.weights, self.bias, "carb-v1")
        self.assertEqual(with_pad.active_count, base.active_count)
        self.assertEqual(with_pad.total_weight, base.total_weight)
        self.assertEqual(with_pad.feature_means, base.feature_means)
        self.assertEqual(with_pad.feature_vars, base.feature_vars)
        self.assertEqual(with_pad.grad_vector, base.grad_vector)

    def test_huge_offset_variance_preserves_precision(self) -> None:
        offset_rule = CarbRuleVersion(
            version_id="carb-off",
            revision=2,
            co2_ref=0.0,
            temp_ref=0.0,
            titer_ref=0.0,
            feature_scales=(1.0, 1.0, 1.0),
        )
        self.ledger.register_rule_version(offset_rule, expected_revision=1)
        deltas = (1.0, 2.0, 3.0, 4.0)
        offset_samples = [
            TowerSample(
                sample_uid=f"O-{idx}",
                tower_no="T01",
                sampled_ts=1200 + idx,
                kiln_co2_pct=1e9 + d,
                bottom_temp_c=1e9 + 2.0 * d,
                titer_nd=1e9 + 3.0 * d,
                brine_flow_m3h=40.0,
                observed_yield=0.75,
            )
            for idx, d in enumerate(deltas)
        ]
        fed = self.feed.ingest_window(offset_samples, self.window, version_id="carb-off")
        normed = self.norm.normalize_batch(fed, version_id="carb-off")
        stats = self.reducer.reduce_samples(normed.samples, (0.0, 0.0, 0.0), 0.75, "carb-off")
        self.assertAlmostEqual(stats.feature_means[0], 1e9 + 2.5, places=6)
        self.assertAlmostEqual(stats.feature_vars[0], 1.25, places=12)
        self.assertAlmostEqual(stats.feature_vars[1], 5.0, places=12)

    def test_associative_merge_left_vs_right_fold(self) -> None:
        bundles = [
            self.reducer.build_shard_bundle(self._normed(chunk), self.weights, self.bias, "carb-v1")
            for chunk in self.feed.partition_micro_batches(self.samples, 3)
        ]
        left_acc = bundles[0]
        for b in bundles[1:]:
            left_acc = self.reducer.merge_two_bundles(left_acc, b)
        right_acc = bundles[-1]
        for b in reversed(bundles[:-1]):
            right_acc = self.reducer.merge_two_bundles(b, right_acc)
        s_left = self.reducer.finalize_bundle(left_acc)
        s_right = self.reducer.finalize_bundle(right_acc)
        self.assertAlmostEqual(s_left.mse_loss, s_right.mse_loss, places=14)
        self.assertAlmostEqual(s_left.bias_grad, s_right.bias_grad, places=14)

    def test_shard_multiplier_excludes_quarantined_shard(self) -> None:
        normed = self._normed(self.samples)
        stats_drop = self.reducer.reduce_samples(
            normed,
            self.weights,
            self.bias,
            "carb-v1",
            shard_multipliers={"sh-0": 0.0, "sh-1": 1.0, "sh-2": 1.0},
        )
        self.assertEqual(stats_drop.active_count, 10)
        self.assertNotIn("sh-0", stats_drop.shard_tags)

    def test_empty_samples_returns_zero_stats(self) -> None:
        empty = self.reducer.reduce_samples((), self.weights, self.bias, "carb-v1")
        self.assertEqual(empty.active_count, 0)
        self.assertEqual(empty.total_weight, 0.0)
        self.assertEqual(empty.grad_vector, (0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
