from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from soda_carb.tower_reduce.contracts import ShardMomentSummary


class VersionMismatchError(ValueError):
    """Raised when an accumulator receives a shard from a different carbonation rule version."""


@dataclass(frozen=True)
class AccumulatorState:
    version_id: str
    base_weights: tuple[float, float, float]
    base_bias: float
    accumulated_steps: int
    merged_bundle: ShardMomentSummary | None

    def active_count(self) -> int:
        return 0 if self.merged_bundle is None else self.merged_bundle.active_count

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "base_weights": list(self.base_weights),
            "base_bias": self.base_bias,
            "accumulated_steps": self.accumulated_steps,
            "active_count": self.active_count(),
        }


@dataclass(frozen=True)
class CrystalUpdateResult:
    version_id: str
    previous_weights: tuple[float, float, float]
    previous_bias: float
    updated_weights: tuple[float, float, float]
    updated_bias: float
    raw_grad_norm: float
    applied_grad_norm: float
    was_clipped: bool
    active_count: int
    total_weight: float
    mse_loss: float
    shard_tags: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "previous_weights": list(self.previous_weights),
            "previous_bias": self.previous_bias,
            "updated_weights": list(self.updated_weights),
            "updated_bias": self.updated_bias,
            "raw_grad_norm": self.raw_grad_norm,
            "applied_grad_norm": self.applied_grad_norm,
            "was_clipped": self.was_clipped,
            "active_count": self.active_count,
            "total_weight": self.total_weight,
            "mse_loss": self.mse_loss,
            "shard_tags": list(self.shard_tags),
        }
