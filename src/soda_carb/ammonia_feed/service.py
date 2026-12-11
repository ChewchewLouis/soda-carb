from __future__ import annotations

import math
from typing import Iterable, Sequence

from soda_carb.ammonia_feed.contracts import (
    FeedBatchReport,
    GatedTowerRecord,
    TowerSample,
    WindowSpec,
)
from soda_carb.column_ledger.contracts import CarbRuleVersion
from soda_carb.column_ledger.service import ColumnLedgerService

IDLE_TOWER_TOKENS = frozenset({"PAD", "IDLE", "MAINT", "NULL", ""})
SENTINEL_READINGS = (-999.0, -9999.0, 999999.0)


class AmmoniaFeedService:
    """Ingests multi-tower ammoniated brine micro-batches with window and padding gates."""

    def __init__(self, ledger: ColumnLedgerService) -> None:
        self._ledger = ledger

    def ingest_window(
        self,
        samples: Sequence[TowerSample],
        window: WindowSpec,
        version_id: str | None = None,
    ) -> FeedBatchReport:
        if window.window_end_ts < window.window_start_ts:
            raise ValueError("window_end_ts must be >= window_start_ts")
        rule = (
            self._ledger.get_version(version_id)
            if version_id is not None
            else self._ledger.get_active_version()
        )
        # Repeated sampling numbers inside one batch are a single logical sample:
        # the first reading under a deterministic total order is adopted and any
        # further copies are dropped before gating so they can never inflate
        # counts, weights or gradients (micro-batches stay identical to the
        # full batch because both run on the deduplicated set).
        unique_samples, duplicate_dropped = self.deduplicate_sample_uids(samples)
        gated: list[GatedTowerRecord] = []
        active_count = 0
        padded_count = 0
        future_dropped = 0
        stale_dropped = 0
        invalid_numeric = 0
        active_shards: set[str] = set()

        for sample in unique_samples:
            if sample.sampled_ts > window.window_end_ts or (
                not window.allow_equal_end and sample.sampled_ts == window.window_end_ts
            ):
                future_dropped += 1
                continue
            if sample.sampled_ts < window.window_start_ts:
                stale_dropped += 1
                continue

            pad_flag, reason = self.classify_slot(sample)
            if pad_flag == "INVALID":
                invalid_numeric += 1
                gated.append(self._make_masked_record(sample, rule, reason))
                continue
            if pad_flag == "PAD":
                padded_count += 1
                gated.append(self._make_masked_record(sample, rule, reason))
                continue

            weight = self._compute_flow_weight(sample.brine_flow_m3h)
            high_load = sample.brine_flow_m3h >= rule.high_load_flow_min
            active_count += 1
            active_shards.add(sample.shard_tag)
            gated.append(
                GatedTowerRecord(
                    sample_uid=sample.sample_uid,
                    tower_no=sample.tower_no,
                    sampled_ts=sample.sampled_ts,
                    shard_tag=sample.shard_tag,
                    version_id=rule.version_id,
                    kiln_co2_pct=sample.kiln_co2_pct,
                    bottom_temp_c=sample.bottom_temp_c,
                    titer_nd=sample.titer_nd,
                    brine_flow_m3h=sample.brine_flow_m3h,
                    observed_yield=sample.observed_yield,
                    mask_weight=weight,
                    high_load_regime=high_load,
                    gate_reason="ACTIVE",
                )
            )

        canonical_records = tuple(sorted(gated, key=lambda rec: (rec.sample_uid, rec.sampled_ts)))
        return FeedBatchReport(
            version_id=rule.version_id,
            window=window,
            records=canonical_records,
            active_count=active_count,
            padded_count=padded_count,
            future_dropped_count=future_dropped,
            stale_dropped_count=stale_dropped,
            invalid_numeric_count=invalid_numeric,
            shard_tags=tuple(sorted(active_shards)),
            duplicate_uid_dropped_count=duplicate_dropped,
        )

    @staticmethod
    def deduplicate_sample_uids(
        samples: Sequence[TowerSample],
    ) -> tuple[tuple[TowerSample, ...], int]:
        """Collapse repeated sample_uid values onto one deterministically chosen reading.

        The tie-break key uses every reading field, so the surviving record does
        not depend on network arrival order or list ordering; the result is
        therefore identical across single-stream, micro-batch, full-batch and
        shuffled executions.
        """
        chosen: dict[str, TowerSample] = {}
        for sample in samples:
            incumbent = chosen.get(sample.sample_uid)
            if incumbent is None or AmmoniaFeedService._dedup_rank(sample) < AmmoniaFeedService._dedup_rank(
                incumbent
            ):
                chosen[sample.sample_uid] = sample
        unique = tuple(sorted(chosen.values(), key=lambda item: (item.sample_uid, item.sampled_ts)))
        return unique, len(samples) - len(unique)

    @staticmethod
    def _dedup_rank(sample: TowerSample) -> tuple[Any, ...]:
        return (
            sample.sampled_ts,
            sample.tower_no,
            sample.shard_tag,
            sample.kiln_co2_pct,
            sample.bottom_temp_c,
            sample.titer_nd,
            sample.brine_flow_m3h,
            sample.observed_yield,
            sample.is_idle_pad,
        )

    def partition_micro_batches(
        self,
        samples: Sequence[TowerSample],
        batch_size: int,
    ) -> list[tuple[TowerSample, ...]]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        return [tuple(samples[idx : idx + batch_size]) for idx in range(0, len(samples), batch_size)]

    def pad_to_multiple(
        self,
        samples: Sequence[TowerSample],
        multiple: int,
        anchor_ts: int,
    ) -> tuple[TowerSample, ...]:
        if multiple <= 0:
            raise ValueError("multiple must be positive")
        rem = len(samples) % multiple
        extra = 0 if rem == 0 else multiple - rem
        padded = list(samples)
        for idx in range(extra):
            padded.append(
                TowerSample(
                    sample_uid=f"__PAD_SLOT_{idx:04d}__",
                    tower_no="PAD",
                    sampled_ts=anchor_ts,
                    kiln_co2_pct=999999.0,
                    bottom_temp_c=-999.0,
                    titer_nd=-9999.0,
                    brine_flow_m3h=0.0,
                    observed_yield=99.0,
                    is_idle_pad=True,
                    shard_tag="sh-pad-filler",
                )
            )
        return tuple(padded)

    @staticmethod
    def parse_payload_samples(raw_items: Iterable[dict]) -> tuple[TowerSample, ...]:
        return tuple(TowerSample.from_dict(item) for item in raw_items)

    def classify_slot(self, sample: TowerSample) -> tuple[str, str]:
        """Public gate classification: ("ACTIVE"|"PAD"|"INVALID", reason code)."""
        return self._classify_slot(sample)

    def _classify_slot(self, sample: TowerSample) -> tuple[str, str]:
        if sample.is_idle_pad or sample.tower_no.strip().upper() in IDLE_TOWER_TOKENS:
            return "PAD", "IDLE_TOWER_MASKED"
        if sample.brine_flow_m3h <= 0.0:
            return "PAD", "ZERO_FLOW_MASKED"
        vals = (
            sample.kiln_co2_pct,
            sample.bottom_temp_c,
            sample.titer_nd,
            sample.brine_flow_m3h,
            sample.observed_yield,
        )
        for val in vals:
            if not math.isfinite(val):
                return "INVALID", "NON_FINITE_SENSOR"
            if val in SENTINEL_READINGS:
                return "INVALID", "SENTINEL_SENSOR"
        return "ACTIVE", "ACTIVE"

    @staticmethod
    def _compute_flow_weight(brine_flow_m3h: float) -> float:
        bounded = min(max(brine_flow_m3h / 40.0, 0.25), 2.5)
        return round(bounded, 6)

    @staticmethod
    def _make_masked_record(
        sample: TowerSample,
        rule: CarbRuleVersion,
        reason: str,
    ) -> GatedTowerRecord:
        return GatedTowerRecord(
            sample_uid=sample.sample_uid,
            tower_no=sample.tower_no,
            sampled_ts=sample.sampled_ts,
            shard_tag=sample.shard_tag,
            version_id=rule.version_id,
            kiln_co2_pct=0.0,
            bottom_temp_c=0.0,
            titer_nd=0.0,
            brine_flow_m3h=0.0,
            observed_yield=0.0,
            mask_weight=0.0,
            high_load_regime=False,
            gate_reason=reason,
        )
