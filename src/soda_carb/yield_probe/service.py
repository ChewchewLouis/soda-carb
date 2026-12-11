from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from soda_carb.ammonia_feed.contracts import TowerSample, WindowSpec
from soda_carb.ammonia_feed.service import AmmoniaFeedService
from soda_carb.bicarb_norm.service import BicarbNormService
from soda_carb.column_ledger.contracts import CarbRuleVersion
from soda_carb.column_ledger.service import ColumnLedgerService
from soda_carb.crust_guard.service import CrustGuardService
from soda_carb.crystal_accum.service import CrystalAccumService
from soda_carb.tower_reduce.service import TowerReduceService
from soda_carb.yield_probe.contracts import (
    BenchMetrics,
    FaultReplaySummary,
    FiveModeParityReport,
    ReconcileReport,
)


class YieldProbeService:
    """Pre/post yield reconciliation, 5-mode equivalence verification, and O(N) benchmark probe."""

    def __init__(
        self,
        ledger: ColumnLedgerService,
        feed: AmmoniaFeedService | None = None,
        norm: BicarbNormService | None = None,
        reducer: TowerReduceService | None = None,
        accum: CrystalAccumService | None = None,
        guard: CrustGuardService | None = None,
    ) -> None:
        self._ledger = ledger
        self._feed = feed or AmmoniaFeedService(ledger)
        self._norm = norm or BicarbNormService(ledger)
        self._reducer = reducer or TowerReduceService()
        self._accum = accum or CrystalAccumService(ledger, self._reducer)
        self._guard = guard or CrustGuardService(ledger)

    def _run_partitioned(
        self,
        samples: Sequence[TowerSample],
        window: WindowSpec,
        batch_size: int,
        version_id: str,
        multipliers: dict[str, float] | None = None,
    ) -> tuple[tuple[float, float, float], float, tuple[float, float, float], tuple[float, float, float]]:
        rule = self._ledger.get_version(version_id)
        state = self._accum.init_state(version_id)
        chunks = self._feed.partition_micro_batches(samples, batch_size)
        for chunk in chunks:
            fed = self._feed.ingest_window(chunk, window, version_id=version_id)
            normed = self._norm.normalize_batch(fed, version_id=version_id)
            bundle = self._reducer.build_shard_bundle(
                normed.samples,
                weights=state.base_weights,
                bias=state.base_bias,
                version_id=version_id,
                shard_multipliers=multipliers,
            )
            state = self._accum.accumulate_bundle(state, bundle)
        update = self._accum.apply_update(state, rule=rule)
        stats = self._reducer.finalize_bundle(state.merged_bundle) if state.merged_bundle else None
        f_means = stats.feature_means if stats else (0.0, 0.0, 0.0)
        f_vars = stats.feature_vars if stats else (0.0, 0.0, 0.0)
        return update.updated_weights, update.updated_bias, f_means, f_vars

    def verify_five_mode_parity(
        self,
        samples: Sequence[TowerSample],
        window: WindowSpec,
        version_id: str | None = None,
        tol: float = 1e-12,
    ) -> FiveModeParityReport:
        active_vid = version_id or self._ledger.get_active_version().version_id
        fed_full = self._feed.ingest_window(samples, window, version_id=active_vid)
        norm_full = self._norm.normalize_batch(fed_full, version_id=active_vid)
        ckpt = self._ledger.get_latest_checkpoint(active_vid)
        guard_dec = self._guard.evaluate_shards(
            norm_full.samples,
            weights=ckpt.weights,
            bias=ckpt.bias,
            rule=self._ledger.get_version(active_vid),
            persist_quarantine=False,
        )
        mults = guard_dec.shard_multipliers

        rng = random.Random(20261209)
        shuffled = list(samples)
        rng.shuffle(shuffled)
        padded = self._feed.pad_to_multiple(samples, multiple=max(4, len(samples) + 3), anchor_ts=window.window_start_ts)

        modes = {
            "single": self._run_partitioned(samples, window, 1, active_vid, mults),
            "micro_batch": self._run_partitioned(samples, window, 3, active_vid, mults),
            "full_batch": self._run_partitioned(samples, window, max(1, len(samples)), active_vid, mults),
            "shuffled": self._run_partitioned(shuffled, window, 2, active_vid, mults),
            "padded": self._run_partitioned(padded, window, 4, active_vid, mults),
        }
        ref_w, ref_b, ref_m, ref_v = modes["full_batch"]
        max_w = 0.0
        max_b = 0.0
        max_m = 0.0
        max_v = 0.0
        for w, b, m, v in modes.values():
            max_w = max(max_w, *(abs(w[i] - ref_w[i]) for i in range(3)))
            max_b = max(max_b, abs(b - ref_b))
            max_m = max(max_m, *(abs(m[i] - ref_m[i]) for i in range(3)))
            max_v = max(max_v, *(abs(v[i] - ref_v[i]) for i in range(3)))

        passed = max(max_w, max_b, max_m, max_v) <= tol
        return FiveModeParityReport(
            version_id=active_vid,
            modes_checked=tuple(modes.keys()),
            max_weight_diff=max_w,
            max_bias_diff=max_b,
            max_mean_diff=max_m,
            max_var_diff=max_v,
            passed=passed,
            reference_weights=ref_w,
            reference_bias=ref_b,
        )

    def reconcile_batch(
        self,
        samples: Sequence[TowerSample],
        window: WindowSpec,
        version_id: str | None = None,
    ) -> ReconcileReport:
        active_vid = version_id or self._ledger.get_active_version().version_id
        rule = self._ledger.get_version(active_vid)
        ckpt = self._ledger.get_latest_checkpoint(active_vid)
        fed = self._feed.ingest_window(samples, window, version_id=active_vid)
        normed = self._norm.normalize_batch(fed, version_id=active_vid)
        guard_dec = self._guard.evaluate_shards(
            normed.samples,
            weights=ckpt.weights,
            bias=ckpt.bias,
            rule=rule,
            persist_quarantine=False,
        )
        pre_stats = self._reducer.reduce_samples(
            normed.samples,
            weights=ckpt.weights,
            bias=ckpt.bias,
            version_id=active_vid,
            shard_multipliers=guard_dec.shard_multipliers,
        )
        state = self._accum.init_state(active_vid)
        state = self._accum.accumulate_bundle(state, pre_stats.moment_bundle)
        upd = self._accum.apply_update(state, rule=rule)
        post_stats = self._reducer.reduce_samples(
            normed.samples,
            weights=upd.updated_weights,
            bias=upd.updated_bias,
            version_id=active_vid,
            shard_multipliers=guard_dec.shard_multipliers,
        )
        parity = self.verify_five_mode_parity(samples, window, version_id=active_vid)
        max_diff = max(parity.max_weight_diff, parity.max_bias_diff, parity.max_mean_diff, parity.max_var_diff)
        return ReconcileReport(
            version_id=active_vid,
            active_count=pre_stats.active_count,
            pre_mse=pre_stats.mse_loss,
            post_mse=post_stats.mse_loss,
            yield_mean=pre_stats.yield_mean,
            yield_var=pre_stats.yield_var,
            delta_weights=tuple(upd.updated_weights[i] - ckpt.weights[i] for i in range(3)),
            delta_bias=upd.updated_bias - ckpt.bias,
            quarantined_shards=guard_dec.quarantined_shards,
            parity_passed=parity.passed,
            max_mode_diff=max_diff,
        )

    def run_fault_replay(self, samples: Sequence[TowerSample], window: WindowSpec) -> FaultReplaySummary:
        parity = self.verify_five_mode_parity(samples, window)
        max_diff = max(parity.max_weight_diff, parity.max_bias_diff, parity.max_mean_diff, parity.max_var_diff)

        # Huge offset catastrophic cancellation replay (1e9 + delta)
        iso_ledger = ColumnLedgerService(":memory:")
        try:
            offset_rule = CarbRuleVersion(
                version_id="offset-probe-v1",
                revision=1,
                co2_ref=0.0,
                temp_ref=0.0,
                titer_ref=0.0,
                feature_scales=(1.0, 1.0, 1.0),
            )
            iso_ledger.register_rule_version(offset_rule)
            iso_feed = AmmoniaFeedService(iso_ledger)
            iso_norm = BicarbNormService(iso_ledger)
            base_deltas = (1.0, 2.0, 3.0, 4.0)
            offset_samples = [
                TowerSample(
                    sample_uid=f"OFF-{idx}",
                    tower_no=f"T{idx}",
                    sampled_ts=window.window_start_ts + idx,
                    kiln_co2_pct=1e9 + d,
                    bottom_temp_c=1e9 + d * 2.0,
                    titer_nd=1e9 + d * 0.5,
                    brine_flow_m3h=40.0,
                    observed_yield=0.75 + 0.01 * d,
                    shard_tag="sh-offset",
                )
                for idx, d in enumerate(base_deltas)
            ]
            fed = iso_feed.ingest_window(offset_samples, window, version_id="offset-probe-v1")
            normed = iso_norm.normalize_batch(fed, version_id="offset-probe-v1")
            stats = self._reducer.reduce_samples(
                normed.samples,
                weights=(0.0, 0.0, 0.0),
                bias=0.75,
                version_id="offset-probe-v1",
            )
            # True population variance of (1, 2, 3, 4) is 1.25
            offset_var_err = abs(stats.feature_vars[0] - 1.25)

            clipped, _, app_norm, was_clipped = CrystalAccumService.clip_gradient_vector(
                (1e120, -2e120, 3e120, 1e-120),
                clip_norm=1.5,
            )
            extreme_finite = all(math.isfinite(c) for c in clipped) and was_clipped and abs(app_norm - 1.5) < 1e-9

            # Retraction rollback cleanliness replay
            seed_ckpt = iso_ledger.get_latest_checkpoint("offset-probe-v1")
            iso_ledger.commit_checkpoint(
                batch_id="b-retract-1",
                version_id="offset-probe-v1",
                shard_tags=("sh-good",),
                weights=(0.2, -0.1, 0.15),
                bias=0.73,
                samples_seen=4,
                payload_digest=iso_ledger.compute_digest({"b": 1}),
                response_summary={"ok": True},
            )
            ckpt_good = iso_ledger.get_latest_checkpoint("offset-probe-v1")
            iso_ledger.commit_checkpoint(
                batch_id="b-retract-2",
                version_id="offset-probe-v1",
                shard_tags=("sh-bad-late",),
                weights=(0.9, 0.9, 0.9),
                bias=0.99,
                samples_seen=8,
                payload_digest=iso_ledger.compute_digest({"b": 2}),
                response_summary={"ok": True},
            )
            retract_res = iso_ledger.retract_shard("sh-bad-late", reason="fault-replay", version_id="offset-probe-v1")
            rollback_clean = (
                retract_res.restored_checkpoint.checkpoint_id == ckpt_good.checkpoint_id
                and retract_res.restored_checkpoint.weights == ckpt_good.weights
                and seed_ckpt.samples_seen == 0
            )

            # Version bump accumulator reset replay
            v2_rule = CarbRuleVersion(
                version_id="offset-probe-v2",
                revision=2,
                co2_ref=38.0,
                temp_ref=32.0,
                titer_ref=100.0,
                feature_scales=(4.0, 5.0, 6.0),
            )
            iso_ledger.register_rule_version(v2_rule, expected_revision=1)
            iso_accum = CrystalAccumService(iso_ledger, self._reducer)
            st1 = iso_accum.init_state("offset-probe-v1")
            st2, did_reset = iso_accum.sync_or_reset_for_version(st1, "offset-probe-v2")
            ver_reset_ok = did_reset and st2.version_id == "offset-probe-v2" and st2.accumulated_steps == 0
        finally:
            iso_ledger.close()

        all_ok = (
            parity.passed
            and offset_var_err < 1e-12
            and extreme_finite
            and rollback_clean
            and ver_reset_ok
        )
        return FaultReplaySummary(
            five_mode_passed=parity.passed,
            max_five_mode_diff=max_diff,
            offset_variance_error=offset_var_err,
            extreme_scale_finite=extreme_finite,
            rollback_clean=rollback_clean,
            version_reset_enforced=ver_reset_ok,
            all_passed=all_ok,
        )

    def run_benchmark(self, total_items: int = 1200, num_batches: int = 12) -> BenchMetrics:
        if total_items <= 0 or num_batches <= 0:
            raise ValueError("total_items and num_batches must be positive")
        vid = self._ledger.get_active_version().version_id
        window = WindowSpec(window_start_ts=1765200000, window_end_ts=1765299999)
        synthetic = [
            TowerSample(
                sample_uid=f"BENCH-{i:06d}",
                tower_no=f"T{(i % 8) + 1:02d}",
                sampled_ts=1765200000 + i,
                kiln_co2_pct=38.5 + ((i % 13) - 6) * 0.25,
                bottom_temp_c=32.0 + ((i % 9) - 4) * 0.3,
                titer_nd=102.0 + ((i % 11) - 5) * 0.4,
                brine_flow_m3h=36.0 + (i % 5) * 2.5,
                observed_yield=0.72 + ((i % 7) - 3) * 0.015,
                is_idle_pad=(i % 19 == 0),
                shard_tag=f"sh-{(i % num_batches):02d}",
            )
            for i in range(total_items)
        ]
        batch_size = max(1, (total_items + num_batches - 1) // num_batches)
        chunks = self._feed.partition_micro_batches(synthetic, batch_size)

        tracemalloc.start()
        t0 = time.perf_counter()
        batch_latencies: list[float] = []
        state = self._accum.init_state(vid)
        for chunk in chunks:
            bt0 = time.perf_counter()
            fed = self._feed.ingest_window(chunk, window, version_id=vid)
            normed = self._norm.normalize_batch(fed, version_id=vid)
            bundle = self._reducer.build_shard_bundle(
                normed.samples,
                weights=state.base_weights,
                bias=state.base_bias,
                version_id=vid,
            )
            state = self._accum.accumulate_bundle(state, bundle)
            batch_latencies.append((time.perf_counter() - bt0) * 1000.0)
        _ = self._accum.apply_update(state)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        sorted_lat = sorted(batch_latencies)
        p95_idx = min(len(sorted_lat) - 1, int(math.ceil(0.95 * len(sorted_lat))) - 1)
        throughput = (total_items / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
        return BenchMetrics(
            total_items=total_items,
            num_batches=len(chunks),
            elapsed_ms=round(elapsed_ms, 3),
            throughput_items_per_sec=round(throughput, 1),
            p95_batch_ms=round(sorted_lat[p95_idx], 3),
            peak_memory_kb=round(peak_bytes / 1024.0, 2),
        )
