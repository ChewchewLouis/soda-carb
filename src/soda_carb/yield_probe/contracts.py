from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ReconcileReport:
    version_id: str
    active_count: int
    pre_mse: float
    post_mse: float
    yield_mean: float
    yield_var: float
    delta_weights: tuple[float, float, float]
    delta_bias: float
    quarantined_shards: tuple[str, ...]
    parity_passed: bool
    max_mode_diff: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "active_count": self.active_count,
            "pre_mse": self.pre_mse,
            "post_mse": self.post_mse,
            "yield_mean": self.yield_mean,
            "yield_var": self.yield_var,
            "delta_weights": list(self.delta_weights),
            "delta_bias": self.delta_bias,
            "quarantined_shards": list(self.quarantined_shards),
            "parity_passed": self.parity_passed,
            "max_mode_diff": self.max_mode_diff,
        }


@dataclass(frozen=True)
class FiveModeParityReport:
    version_id: str
    modes_checked: tuple[str, ...]
    max_weight_diff: float
    max_bias_diff: float
    max_mean_diff: float
    max_var_diff: float
    passed: bool
    reference_weights: tuple[float, float, float]
    reference_bias: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "modes_checked": list(self.modes_checked),
            "max_weight_diff": self.max_weight_diff,
            "max_bias_diff": self.max_bias_diff,
            "max_mean_diff": self.max_mean_diff,
            "max_var_diff": self.max_var_diff,
            "passed": self.passed,
            "reference_weights": list(self.reference_weights),
            "reference_bias": self.reference_bias,
        }


@dataclass(frozen=True)
class BenchMetrics:
    total_items: int
    num_batches: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kb: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_items": self.total_items,
            "num_batches": self.num_batches,
            "elapsed_ms": self.elapsed_ms,
            "throughput_items_per_sec": self.throughput_items_per_sec,
            "p95_batch_ms": self.p95_batch_ms,
            "peak_memory_kb": self.peak_memory_kb,
        }


@dataclass(frozen=True)
class FaultReplaySummary:
    five_mode_passed: bool
    max_five_mode_diff: float
    offset_variance_error: float
    extreme_scale_finite: bool
    rollback_clean: bool
    version_reset_enforced: bool
    all_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "five_mode_passed": self.five_mode_passed,
            "max_five_mode_diff": self.max_five_mode_diff,
            "offset_variance_error": self.offset_variance_error,
            "extreme_scale_finite": self.extreme_scale_finite,
            "rollback_clean": self.rollback_clean,
            "version_reset_enforced": self.version_reset_enforced,
            "all_passed": self.all_passed,
        }
