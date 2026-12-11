from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Sequence

from soda_carb.column_ledger.contracts import CarbRuleVersion
from soda_carb.column_ledger.service import ColumnLedgerService
from soda_carb.crystal_accum.contracts import (
    AccumulatorState,
    CrystalUpdateResult,
    VersionMismatchError,
)
from soda_carb.tower_reduce.contracts import ShardMomentSummary
from soda_carb.tower_reduce.service import TowerReduceService

ACCUM_PREC = 56


class CrystalAccumService:
    """Micro-batch weight accumulator with version-generation binding and scale-safe norm clipping."""

    def __init__(
        self,
        ledger: ColumnLedgerService,
        reducer: TowerReduceService | None = None,
    ) -> None:
        self._ledger = ledger
        self._reducer = reducer or TowerReduceService()

    def init_state(self, version_id: str | None = None) -> AccumulatorState:
        rule = (
            self._ledger.get_version(version_id)
            if version_id is not None
            else self._ledger.get_active_version()
        )
        ckpt = self._ledger.get_latest_checkpoint(rule.version_id)
        return AccumulatorState(
            version_id=rule.version_id,
            base_weights=ckpt.weights,
            base_bias=ckpt.bias,
            accumulated_steps=0,
            merged_bundle=None,
        )

    def sync_or_reset_for_version(
        self,
        state: AccumulatorState,
        target_version_id: str,
    ) -> tuple[AccumulatorState, bool]:
        """Resets accumulator cleanly when the active rule version advances."""
        if state.version_id == target_version_id:
            return state, False
        return self.init_state(target_version_id), True

    def accumulate_bundle(
        self,
        state: AccumulatorState,
        shard_bundle: ShardMomentSummary,
    ) -> AccumulatorState:
        if shard_bundle.version_id != state.version_id:
            raise VersionMismatchError(
                f"stale accumulator version {state.version_id} cannot absorb shard version {shard_bundle.version_id}"
            )
        if shard_bundle.is_empty():
            return state
        merged = (
            shard_bundle
            if state.merged_bundle is None
            else self._reducer.merge_two_bundles(state.merged_bundle, shard_bundle)
        )
        return AccumulatorState(
            version_id=state.version_id,
            base_weights=state.base_weights,
            base_bias=state.base_bias,
            accumulated_steps=state.accumulated_steps + 1,
            merged_bundle=merged,
        )

    def accumulate_sequence(
        self,
        state: AccumulatorState,
        bundles: Sequence[ShardMomentSummary],
    ) -> AccumulatorState:
        current = state
        for bundle in bundles:
            current = self.accumulate_bundle(current, bundle)
        return current

    def apply_update(
        self,
        state: AccumulatorState,
        rule: CarbRuleVersion | None = None,
    ) -> CrystalUpdateResult:
        active_rule = rule or self._ledger.get_version(state.version_id)
        if active_rule.version_id != state.version_id:
            raise VersionMismatchError(
                f"rule version {active_rule.version_id} != accumulator version {state.version_id}"
            )
        if state.merged_bundle is None or state.merged_bundle.is_empty():
            return CrystalUpdateResult(
                version_id=state.version_id,
                previous_weights=state.base_weights,
                previous_bias=state.base_bias,
                updated_weights=state.base_weights,
                updated_bias=state.base_bias,
                raw_grad_norm=0.0,
                applied_grad_norm=0.0,
                was_clipped=False,
                active_count=0,
                total_weight=0.0,
                mse_loss=0.0,
                shard_tags=(),
            )

        reduced = self._reducer.finalize_bundle(state.merged_bundle)
        raw_grad = (
            reduced.grad_vector[0],
            reduced.grad_vector[1],
            reduced.grad_vector[2],
            reduced.bias_grad,
        )
        clipped_grad, raw_norm, applied_norm, was_clipped = self.clip_gradient_vector(
            raw_grad,
            active_rule.grad_clip_norm,
        )
        with localcontext() as ctx:
            ctx.prec = ACCUM_PREC
            lr = Decimal(str(active_rule.learning_rate))
            new_w = tuple(
                float(Decimal(str(state.base_weights[i])) - lr * Decimal(str(clipped_grad[i])))
                for i in range(3)
            )
            new_b = float(Decimal(str(state.base_bias)) - lr * Decimal(str(clipped_grad[3])))

        return CrystalUpdateResult(
            version_id=state.version_id,
            previous_weights=state.base_weights,
            previous_bias=state.base_bias,
            updated_weights=(new_w[0], new_w[1], new_w[2]),
            updated_bias=new_b,
            raw_grad_norm=raw_norm,
            applied_grad_norm=applied_norm,
            was_clipped=was_clipped,
            active_count=reduced.active_count,
            total_weight=reduced.total_weight,
            mse_loss=reduced.mse_loss,
            shard_tags=reduced.shard_tags,
        )

    @staticmethod
    def clip_gradient_vector(
        grad: tuple[float, ...],
        clip_norm: float,
    ) -> tuple[tuple[float, ...], float, float, bool]:
        """Scale-invariant L2 norm clipping resistant to 1e120 overflow and 1e-120 underflow."""
        if clip_norm <= 0.0:
            raise ValueError("grad_clip_norm must be positive")
        max_abs = max((abs(g) for g in grad), default=0.0)
        if max_abs == 0.0 or not math.isfinite(max_abs):
            return tuple(0.0 for _ in grad), 0.0, 0.0, False

        scaled = [g / max_abs for g in grad]
        unit_norm = math.sqrt(math.fsum(v * v for v in scaled))
        if max_abs > 1e150:
            raw_norm = float("inf")
        else:
            raw_norm = max_abs * unit_norm

        if raw_norm <= clip_norm:
            return tuple(grad), raw_norm, raw_norm, False

        factor = clip_norm / unit_norm
        clipped = tuple((g / max_abs) * factor for g in grad)
        return clipped, raw_norm, clip_norm, True

    @staticmethod
    def predict_yield(
        norm_features: tuple[float, float, float],
        weights: tuple[float, float, float],
        bias: float,
    ) -> float:
        return math.fsum(
            [
                bias,
                weights[0] * norm_features[0],
                weights[1] * norm_features[1],
                weights[2] * norm_features[2],
            ]
        )
