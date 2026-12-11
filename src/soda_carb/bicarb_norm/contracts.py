from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class NormalizedTowerSample:
    sample_uid: str
    tower_no: str
    shard_tag: str
    version_id: str
    norm_features: tuple[float, float, float]
    exact_features: tuple[str, str, str]
    exact_yield: str
    observed_yield: float
    mask_weight: float
    exact_weight: str
    high_load_regime: bool
    scale_guarded: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_uid": self.sample_uid,
            "tower_no": self.tower_no,
            "shard_tag": self.shard_tag,
            "version_id": self.version_id,
            "norm_features": list(self.norm_features),
            "observed_yield": self.observed_yield,
            "mask_weight": self.mask_weight,
            "high_load_regime": self.high_load_regime,
            "scale_guarded": self.scale_guarded,
        }


@dataclass(frozen=True)
class NormBatchSummary:
    version_id: str
    samples: tuple[NormalizedTowerSample, ...]
    active_count: int
    masked_count: int
    zero_var_guarded_channels: tuple[int, ...]
    extreme_scale_count: int
    effective_scales: tuple[float, float, float]

    def active_samples(self) -> tuple[NormalizedTowerSample, ...]:
        return tuple(item for item in self.samples if item.mask_weight > 0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "zero_var_guarded_channels": list(self.zero_var_guarded_channels),
            "extreme_scale_count": self.extreme_scale_count,
            "effective_scales": list(self.effective_scales),
        }
