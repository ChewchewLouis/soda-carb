from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ShardVerdict:
    shard_tag: str
    tower_nos: tuple[str, ...]
    sample_count: int
    mean_abs_residual: float
    robust_z: float
    high_load_ratio: float
    multiplier: float
    action: str
    reason_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_tag": self.shard_tag,
            "tower_nos": list(self.tower_nos),
            "sample_count": self.sample_count,
            "mean_abs_residual": self.mean_abs_residual,
            "robust_z": self.robust_z,
            "high_load_ratio": self.high_load_ratio,
            "multiplier": self.multiplier,
            "action": self.action,
            "reason_code": self.reason_code,
        }


@dataclass(frozen=True)
class CrustGuardDecision:
    version_id: str
    verdicts: tuple[ShardVerdict, ...]
    shard_multipliers: dict[str, float]
    quarantined_shards: tuple[str, ...]
    downweighted_shards: tuple[str, ...]
    protected_high_load_shards: tuple[str, ...]
    median_residual: float
    mad_scale: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "verdicts": [v.to_dict() for v in self.verdicts],
            "shard_multipliers": dict(self.shard_multipliers),
            "quarantined_shards": list(self.quarantined_shards),
            "downweighted_shards": list(self.downweighted_shards),
            "protected_high_load_shards": list(self.protected_high_load_shards),
            "median_residual": self.median_residual,
            "mad_scale": self.mad_scale,
        }
