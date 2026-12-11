from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AnchorMomentNode:
    """Associative anchor-shifted Decimal sufficient statistics for a single scalar channel."""

    weight_sum: str
    anchor: str
    s1: str
    s2: str

    def to_dict(self) -> dict[str, str]:
        return {
            "weight_sum": self.weight_sum,
            "anchor": self.anchor,
            "s1": self.s1,
            "s2": self.s2,
        }


@dataclass(frozen=True)
class ShardMomentSummary:
    version_id: str
    shard_tags: tuple[str, ...]
    active_count: int
    total_weight: str
    feature_nodes: tuple[AnchorMomentNode, AnchorMomentNode, AnchorMomentNode]
    yield_node: AnchorMomentNode
    grad_weighted_sum: tuple[str, str, str]
    bias_weighted_sum: str
    sq_residual_sum: str

    def is_empty(self) -> bool:
        return self.active_count == 0


@dataclass(frozen=True)
class TowerReducedStats:
    version_id: str
    shard_tags: tuple[str, ...]
    active_count: int
    total_weight: float
    feature_means: tuple[float, float, float]
    feature_vars: tuple[float, float, float]
    yield_mean: float
    yield_var: float
    grad_vector: tuple[float, float, float]
    bias_grad: float
    mse_loss: float
    moment_bundle: ShardMomentSummary

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "shard_tags": list(self.shard_tags),
            "active_count": self.active_count,
            "total_weight": self.total_weight,
            "feature_means": list(self.feature_means),
            "feature_vars": list(self.feature_vars),
            "yield_mean": self.yield_mean,
            "yield_var": self.yield_var,
            "grad_vector": list(self.grad_vector),
            "bias_grad": self.bias_grad,
            "mse_loss": self.mse_loss,
        }
