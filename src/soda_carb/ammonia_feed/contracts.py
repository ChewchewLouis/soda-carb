from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class WindowSpec:
    window_start_ts: int
    window_end_ts: int
    allow_equal_end: bool = True

    def contains(self, ts: int) -> bool:
        if ts < self.window_start_ts:
            return False
        return ts <= self.window_end_ts if self.allow_equal_end else ts < self.window_end_ts


@dataclass(frozen=True)
class TowerSample:
    sample_uid: str
    tower_no: str
    sampled_ts: int
    kiln_co2_pct: float
    bottom_temp_c: float
    titer_nd: float
    brine_flow_m3h: float
    observed_yield: float
    is_idle_pad: bool = False
    shard_tag: str = "sh-default"

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TowerSample:
        return cls(
            sample_uid=str(payload["sample_uid"]),
            tower_no=str(payload["tower_no"]),
            sampled_ts=int(payload["sampled_ts"]),
            kiln_co2_pct=float(payload["kiln_co2_pct"]),
            bottom_temp_c=float(payload["bottom_temp_c"]),
            titer_nd=float(payload["titer_nd"]),
            brine_flow_m3h=float(payload["brine_flow_m3h"]),
            observed_yield=float(payload["observed_yield"]),
            is_idle_pad=bool(payload.get("is_idle_pad", False)),
            shard_tag=str(payload.get("shard_tag", "sh-default")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_uid": self.sample_uid,
            "tower_no": self.tower_no,
            "sampled_ts": self.sampled_ts,
            "kiln_co2_pct": self.kiln_co2_pct,
            "bottom_temp_c": self.bottom_temp_c,
            "titer_nd": self.titer_nd,
            "brine_flow_m3h": self.brine_flow_m3h,
            "observed_yield": self.observed_yield,
            "is_idle_pad": self.is_idle_pad,
            "shard_tag": self.shard_tag,
        }


@dataclass(frozen=True)
class GatedTowerRecord:
    sample_uid: str
    tower_no: str
    sampled_ts: int
    shard_tag: str
    version_id: str
    kiln_co2_pct: float
    bottom_temp_c: float
    titer_nd: float
    brine_flow_m3h: float
    observed_yield: float
    mask_weight: float
    high_load_regime: bool
    gate_reason: str


@dataclass(frozen=True)
class FeedBatchReport:
    version_id: str
    window: WindowSpec
    records: tuple[GatedTowerRecord, ...]
    active_count: int
    padded_count: int
    future_dropped_count: int
    stale_dropped_count: int
    invalid_numeric_count: int
    shard_tags: tuple[str, ...]
    duplicate_uid_dropped_count: int = 0
