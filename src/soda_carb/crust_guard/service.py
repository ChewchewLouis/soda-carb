from __future__ import annotations

import math
from statistics import median
from typing import Sequence

from soda_carb.bicarb_norm.contracts import NormalizedTowerSample
from soda_carb.column_ledger.contracts import CarbRuleVersion
from soda_carb.column_ledger.service import ColumnLedgerService
from soda_carb.crust_guard.contracts import CrustGuardDecision, ShardVerdict
from soda_carb.crystal_accum.service import CrystalAccumService

MAD_NORMAL_FACTOR = 1.4826
MIN_RESIDUAL_FLOOR = 0.015
HIGH_LOAD_RESIDUAL_CAP = 0.22


class CrustGuardService:
    """Detects tower wall scaling/fouling outlier shards while preserving high-load regimes."""

    def __init__(self, ledger: ColumnLedgerService) -> None:
        self._ledger = ledger

    def evaluate_shards(
        self,
        samples: Sequence[NormalizedTowerSample],
        weights: tuple[float, float, float],
        bias: float,
        rule: CarbRuleVersion | None = None,
        persist_quarantine: bool = False,
    ) -> CrustGuardDecision:
        active_rule = rule or self._ledger.get_active_version()
        active = [s for s in samples if s.mask_weight > 0.0]
        if not active:
            return CrustGuardDecision(
                version_id=active_rule.version_id,
                verdicts=(),
                shard_multipliers={},
                quarantined_shards=(),
                downweighted_shards=(),
                protected_high_load_shards=(),
                median_residual=0.0,
                mad_scale=MIN_RESIDUAL_FLOOR,
            )

        grouped: dict[str, list[tuple[NormalizedTowerSample, float]]] = {}
        all_residuals: list[float] = []
        for item in active:
            if item.version_id != active_rule.version_id:
                raise ValueError(
                    f"sample {item.sample_uid} version {item.version_id} != {active_rule.version_id}"
                )
            pred = CrystalAccumService.predict_yield(item.norm_features, weights, bias)
            abs_res = abs(pred - item.observed_yield)
            all_residuals.append(abs_res)
            grouped.setdefault(item.shard_tag, []).append((item, abs_res))

        med_res = float(median(all_residuals))
        abs_devs = [abs(r - med_res) for r in all_residuals]
        raw_mad = float(median(abs_devs)) * MAD_NORMAL_FACTOR
        scale = max(raw_mad, MIN_RESIDUAL_FLOOR)

        verdicts: list[ShardVerdict] = []
        multipliers: dict[str, float] = {}
        quarantined: list[str] = []
        downweighted: list[str] = []
        protected_high_load: list[str] = []

        for shard_tag in sorted(grouped):
            entries = grouped[shard_tag]
            towers = tuple(sorted({entry[0].tower_no for entry in entries}))
            mean_res = math.fsum(entry[1] for entry in entries) / len(entries)
            robust_z = (mean_res - med_res) / scale if mean_res > med_res else 0.0
            high_load_hits = sum(1 for entry in entries if entry[0].high_load_regime)
            high_load_ratio = high_load_hits / len(entries)
            max_feat_mag = max(
                max(abs(v) for v in entry[0].norm_features)
                for entry in entries
            )

            action, mult, reason = self._decide_shard_action(
                mean_res=mean_res,
                robust_z=robust_z,
                high_load_ratio=high_load_ratio,
                max_feat_mag=max_feat_mag,
                z_limit=active_rule.crust_z_limit,
            )
            multipliers[shard_tag] = mult
            if action == "QUARANTINE":
                quarantined.append(shard_tag)
                if persist_quarantine:
                    self._ledger.record_quarantine(
                        shard_tag=shard_tag,
                        tower_no=",".join(towers),
                        version_id=active_rule.version_id,
                        reason_code=reason,
                        residual_score=robust_z,
                        action=action,
                    )
            elif action == "DOWNWEIGHT":
                downweighted.append(shard_tag)
                if persist_quarantine:
                    self._ledger.record_quarantine(
                        shard_tag=shard_tag,
                        tower_no=",".join(towers),
                        version_id=active_rule.version_id,
                        reason_code=reason,
                        residual_score=robust_z,
                        action=action,
                    )
            elif action == "PROTECTED_HIGH_LOAD":
                protected_high_load.append(shard_tag)

            verdicts.append(
                ShardVerdict(
                    shard_tag=shard_tag,
                    tower_nos=towers,
                    sample_count=len(entries),
                    mean_abs_residual=round(mean_res, 8),
                    robust_z=round(robust_z, 6),
                    high_load_ratio=round(high_load_ratio, 4),
                    multiplier=mult,
                    action=action,
                    reason_code=reason,
                )
            )

        return CrustGuardDecision(
            version_id=active_rule.version_id,
            verdicts=tuple(verdicts),
            shard_multipliers=multipliers,
            quarantined_shards=tuple(quarantined),
            downweighted_shards=tuple(downweighted),
            protected_high_load_shards=tuple(protected_high_load),
            median_residual=round(med_res, 8),
            mad_scale=round(scale, 8),
        )

    @staticmethod
    def _decide_shard_action(
        mean_res: float,
        robust_z: float,
        high_load_ratio: float,
        max_feat_mag: float,
        z_limit: float,
    ) -> tuple[str, float, str]:
        if robust_z <= z_limit and mean_res < 0.25:
            return "ACCEPT", 1.0, "WITHIN_ENVELOPE"

        # High-load tower operating smoothly inside physical thermal envelope must be preserved.
        if (
            high_load_ratio >= 0.5
            and mean_res <= HIGH_LOAD_RESIDUAL_CAP
            and max_feat_mag <= 4.5
        ):
            return "PROTECTED_HIGH_LOAD", 1.0, "HIGH_LOAD_REGIME_PRESERVED"

        if robust_z >= z_limit * 1.8 or mean_res >= 0.35:
            return "QUARANTINE", 0.0, "SEVERE_CRUST_FOULING"

        downweight = round(max(0.15, min(0.5, z_limit / max(robust_z, z_limit))), 4)
        return "DOWNWEIGHT", downweight, "MODERATE_CRUST_DRIFT"
