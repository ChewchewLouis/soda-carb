from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Mapping, Sequence

from soda_carb.bicarb_norm.contracts import NormalizedTowerSample
from soda_carb.tower_reduce.contracts import (
    AnchorMomentNode,
    ShardMomentSummary,
    TowerReducedStats,
)

REDUCE_PREC = 56


class TowerReduceService:
    """Anchor-shifted Decimal binary-tree reduction for order- and partition-invariant stats."""

    def reduce_samples(
        self,
        samples: Sequence[NormalizedTowerSample],
        weights: tuple[float, float, float],
        bias: float,
        version_id: str,
        shard_multipliers: Mapping[str, float] | None = None,
    ) -> TowerReducedStats:
        bundle = self.build_shard_bundle(
            samples=samples,
            weights=weights,
            bias=bias,
            version_id=version_id,
            shard_multipliers=shard_multipliers,
        )
        return self.finalize_bundle(bundle)

    def build_shard_bundle(
        self,
        samples: Sequence[NormalizedTowerSample],
        weights: tuple[float, float, float],
        bias: float,
        version_id: str,
        shard_multipliers: Mapping[str, float] | None = None,
    ) -> ShardMomentSummary:
        active = [s for s in samples if s.mask_weight > 0.0]
        for s in active:
            if s.version_id != version_id:
                raise ValueError(f"sample {s.sample_uid} version {s.version_id} != {version_id}")

        if not active:
            return self._empty_bundle(version_id)

        ordered = sorted(active, key=lambda item: (item.sample_uid, item.shard_tag, item.tower_no))
        leaves: list[ShardMomentSummary] = []
        with localcontext() as ctx:
            ctx.prec = REDUCE_PREC
            w_dec = tuple(Decimal(str(val)) for val in weights)
            b_dec = Decimal(str(bias))
            for item in ordered:
                mult = Decimal(str(shard_multipliers.get(item.shard_tag, 1.0))) if shard_multipliers else Decimal(1)
                eff_w = Decimal(item.exact_weight) * mult
                if eff_w <= 0:
                    continue
                leaves.append(self._leaf_bundle(item, eff_w, w_dec, b_dec, version_id))

        if not leaves:
            return self._empty_bundle(version_id)
        return self.tree_merge_bundles(leaves)

    def tree_merge_bundles(self, bundles: Sequence[ShardMomentSummary]) -> ShardMomentSummary:
        non_empty = [b for b in bundles if not b.is_empty()]
        if not non_empty:
            if bundles:
                return self._empty_bundle(bundles[0].version_id)
            raise ValueError("cannot merge empty bundle sequence without version_id")
        version_id = non_empty[0].version_id
        for b in non_empty[1:]:
            if b.version_id != version_id:
                raise ValueError(f"cannot merge mismatched versions: {b.version_id} != {version_id}")

        level = list(non_empty)
        while len(level) > 1:
            next_level: list[ShardMomentSummary] = []
            idx = 0
            while idx < len(level):
                if idx + 1 < len(level):
                    next_level.append(self.merge_two_bundles(level[idx], level[idx + 1]))
                else:
                    next_level.append(level[idx])
                idx += 2
            level = next_level
        return level[0]

    def merge_two_bundles(
        self,
        left: ShardMomentSummary,
        right: ShardMomentSummary,
    ) -> ShardMomentSummary:
        if left.version_id != right.version_id:
            raise ValueError(f"bundle version mismatch: {left.version_id} != {right.version_id}")
        if left.is_empty():
            return right
        if right.is_empty():
            return left

        with localcontext() as ctx:
            ctx.prec = REDUCE_PREC
            total_w = Decimal(left.total_weight) + Decimal(right.total_weight)
            merged_features = tuple(
                self._merge_anchor_nodes(left.feature_nodes[i], right.feature_nodes[i])
                for i in range(3)
            )
            merged_yield = self._merge_anchor_nodes(left.yield_node, right.yield_node)
            merged_grad = tuple(
                self._fmt(Decimal(left.grad_weighted_sum[i]) + Decimal(right.grad_weighted_sum[i]))
                for i in range(3)
            )
            merged_bias_g = self._fmt(Decimal(left.bias_weighted_sum) + Decimal(right.bias_weighted_sum))
            merged_sq_res = self._fmt(Decimal(left.sq_residual_sum) + Decimal(right.sq_residual_sum))

        merged_tags = tuple(sorted(set(left.shard_tags) | set(right.shard_tags)))
        return ShardMomentSummary(
            version_id=left.version_id,
            shard_tags=merged_tags,
            active_count=left.active_count + right.active_count,
            total_weight=self._fmt(total_w),
            feature_nodes=(merged_features[0], merged_features[1], merged_features[2]),
            yield_node=merged_yield,
            grad_weighted_sum=(merged_grad[0], merged_grad[1], merged_grad[2]),
            bias_weighted_sum=merged_bias_g,
            sq_residual_sum=merged_sq_res,
        )

    def finalize_bundle(self, bundle: ShardMomentSummary) -> TowerReducedStats:
        if bundle.is_empty():
            return TowerReducedStats(
                version_id=bundle.version_id,
                shard_tags=(),
                active_count=0,
                total_weight=0.0,
                feature_means=(0.0, 0.0, 0.0),
                feature_vars=(0.0, 0.0, 0.0),
                yield_mean=0.0,
                yield_var=0.0,
                grad_vector=(0.0, 0.0, 0.0),
                bias_grad=0.0,
                mse_loss=0.0,
                moment_bundle=bundle,
            )

        with localcontext() as ctx:
            ctx.prec = REDUCE_PREC
            w_tot = Decimal(bundle.total_weight)
            f_means: list[float] = []
            f_vars: list[float] = []
            for node in bundle.feature_nodes:
                mean_d, var_d = self._extract_mean_var(node)
                f_means.append(self._dec_to_float(mean_d))
                f_vars.append(max(0.0, self._dec_to_float(var_d)))
            y_mean_d, y_var_d = self._extract_mean_var(bundle.yield_node)
            grad_vec = tuple(
                self._dec_to_float(Decimal(bundle.grad_weighted_sum[i]) / w_tot)
                for i in range(3)
            )
            bias_g = self._dec_to_float(Decimal(bundle.bias_weighted_sum) / w_tot)
            mse_loss = self._dec_to_float(Decimal(bundle.sq_residual_sum) / w_tot)
            total_w_f = self._dec_to_float(w_tot)

        return TowerReducedStats(
            version_id=bundle.version_id,
            shard_tags=bundle.shard_tags,
            active_count=bundle.active_count,
            total_weight=total_w_f,
            feature_means=(f_means[0], f_means[1], f_means[2]),
            feature_vars=(f_vars[0], f_vars[1], f_vars[2]),
            yield_mean=self._dec_to_float(y_mean_d),
            yield_var=max(0.0, self._dec_to_float(y_var_d)),
            grad_vector=(grad_vec[0], grad_vec[1], grad_vec[2]),
            bias_grad=bias_g,
            mse_loss=max(0.0, mse_loss),
            moment_bundle=bundle,
        )

    def _leaf_bundle(
        self,
        item: NormalizedTowerSample,
        eff_w: Decimal,
        w_dec: tuple[Decimal, Decimal, Decimal],
        b_dec: Decimal,
        version_id: str,
    ) -> ShardMomentSummary:
        x_dec = tuple(Decimal(item.exact_features[i]) for i in range(3))
        y_dec = Decimal(item.exact_yield)
        pred = b_dec + w_dec[0] * x_dec[0] + w_dec[1] * x_dec[1] + w_dec[2] * x_dec[2]
        err = pred - y_dec
        two_w_err = Decimal(2) * eff_w * err
        feat_nodes = tuple(
            AnchorMomentNode(
                weight_sum=self._fmt(eff_w),
                anchor=self._fmt(x_dec[i]),
                s1="0",
                s2="0",
            )
            for i in range(3)
        )
        y_node = AnchorMomentNode(
            weight_sum=self._fmt(eff_w),
            anchor=self._fmt(y_dec),
            s1="0",
            s2="0",
        )
        return ShardMomentSummary(
            version_id=version_id,
            shard_tags=(item.shard_tag,),
            active_count=1,
            total_weight=self._fmt(eff_w),
            feature_nodes=(feat_nodes[0], feat_nodes[1], feat_nodes[2]),
            yield_node=y_node,
            grad_weighted_sum=(
                self._fmt(two_w_err * x_dec[0]),
                self._fmt(two_w_err * x_dec[1]),
                self._fmt(two_w_err * x_dec[2]),
            ),
            bias_weighted_sum=self._fmt(two_w_err),
            sq_residual_sum=self._fmt(eff_w * err * err),
        )

    def _merge_anchor_nodes(
        self,
        left: AnchorMomentNode,
        right: AnchorMomentNode,
    ) -> AnchorMomentNode:
        w_l = Decimal(left.weight_sum)
        w_r = Decimal(right.weight_sum)
        if w_l == 0:
            return right
        if w_r == 0:
            return left
        a_l = Decimal(left.anchor)
        a_r = Decimal(right.anchor)
        s1_l = Decimal(left.s1)
        s1_r = Decimal(right.s1)
        s2_l = Decimal(left.s2)
        s2_r = Decimal(right.s2)

        common_anchor = a_l if a_l <= a_r else a_r
        dl = a_l - common_anchor
        dr = a_r - common_anchor

        shifted_s1_l = s1_l + w_l * dl
        shifted_s1_r = s1_r + w_r * dr
        shifted_s2_l = s2_l + Decimal(2) * dl * s1_l + w_l * dl * dl
        shifted_s2_r = s2_r + Decimal(2) * dr * s1_r + w_r * dr * dr

        return AnchorMomentNode(
            weight_sum=self._fmt(w_l + w_r),
            anchor=self._fmt(common_anchor),
            s1=self._fmt(shifted_s1_l + shifted_s1_r),
            s2=self._fmt(shifted_s2_l + shifted_s2_r),
        )

    @staticmethod
    def _extract_mean_var(node: AnchorMomentNode) -> tuple[Decimal, Decimal]:
        w = Decimal(node.weight_sum)
        if w == 0:
            return Decimal(0), Decimal(0)
        a = Decimal(node.anchor)
        s1 = Decimal(node.s1)
        s2 = Decimal(node.s2)
        mean_shift = s1 / w
        mean = a + mean_shift
        var = (s2 / w) - (mean_shift * mean_shift)
        if var < 0:
            var = Decimal(0)
        return mean, var

    @staticmethod
    def _empty_bundle(version_id: str) -> ShardMomentSummary:
        zero_node = AnchorMomentNode(weight_sum="0", anchor="0", s1="0", s2="0")
        return ShardMomentSummary(
            version_id=version_id,
            shard_tags=(),
            active_count=0,
            total_weight="0",
            feature_nodes=(zero_node, zero_node, zero_node),
            yield_node=zero_node,
            grad_weighted_sum=("0", "0", "0"),
            bias_weighted_sum="0",
            sq_residual_sum="0",
        )

    @staticmethod
    def _fmt(val: Decimal) -> str:
        if val == 0:
            return "0"
        return format(val.normalize(), "E")

    @staticmethod
    def _dec_to_float(val: Decimal) -> float:
        if val == 0:
            return 0.0
        exp = val.adjusted()
        if exp > 300:
            return math.copysign(1e300, float(val.copy_sign(Decimal(1))))
        if exp < -300:
            return 0.0
        out = float(val)
        return out if math.isfinite(out) else 0.0
