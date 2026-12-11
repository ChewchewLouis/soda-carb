from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Sequence

from soda_carb.ammonia_feed.contracts import FeedBatchReport, GatedTowerRecord
from soda_carb.bicarb_norm.contracts import NormBatchSummary, NormalizedTowerSample
from soda_carb.column_ledger.contracts import CarbRuleVersion
from soda_carb.column_ledger.service import ColumnLedgerService

DECIMAL_PREC = 50
EXTREME_EXP_THRESHOLD = 40


class BicarbNormService:
    """Versioned feature scaling for carbonation tower parameters with cancellation and zero-var guards."""

    def __init__(self, ledger: ColumnLedgerService) -> None:
        self._ledger = ledger

    def normalize_batch(
        self,
        feed_report: FeedBatchReport,
        version_id: str | None = None,
        override_scales: tuple[float, float, float] | None = None,
    ) -> NormBatchSummary:
        target_vid = version_id or feed_report.version_id
        rule = self._ledger.get_version(target_vid)
        if feed_report.version_id != rule.version_id:
            raise ValueError(
                f"feed batch version {feed_report.version_id} != requested rule version {rule.version_id}"
            )
        return self.normalize_records(feed_report.records, rule, override_scales=override_scales)

    def normalize_records(
        self,
        records: Sequence[GatedTowerRecord],
        rule: CarbRuleVersion,
        override_scales: tuple[float, float, float] | None = None,
    ) -> NormBatchSummary:
        raw_scales = override_scales if override_scales is not None else rule.feature_scales
        refs = (
            Decimal(str(rule.co2_ref)),
            Decimal(str(rule.temp_ref)),
            Decimal(str(rule.titer_ref)),
        )
        guarded_channels: list[int] = []
        dec_scales: list[Decimal] = []
        eff_scales: list[float] = []
        for idx, scale in enumerate(raw_scales):
            if not math.isfinite(scale) or abs(scale) <= rule.zero_var_floor:
                guarded_channels.append(idx)
                dec_scales.append(Decimal(0))
                eff_scales.append(0.0)
            else:
                dec_scales.append(Decimal(str(abs(scale))))
                eff_scales.append(abs(float(scale)))

        normalized: list[NormalizedTowerSample] = []
        active_count = 0
        masked_count = 0
        extreme_count = 0

        for rec in records:
            if rec.version_id != rule.version_id:
                raise ValueError(
                    f"record {rec.sample_uid} version {rec.version_id} != rule {rule.version_id}"
                )
            if rec.mask_weight <= 0.0:
                masked_count += 1
                normalized.append(self._zero_masked_sample(rec, rule.version_id))
                continue

            active_count += 1
            raw_vals = (rec.kiln_co2_pct, rec.bottom_temp_c, rec.titer_nd)
            norm_floats: list[float] = []
            exact_strs: list[str] = []
            record_extreme = False

            with localcontext() as ctx:
                ctx.prec = DECIMAL_PREC
                for idx in range(3):
                    d_val = Decimal(str(raw_vals[idx]))
                    d_scale = dec_scales[idx]
                    if d_scale == 0:
                        scaled_dec = Decimal(0)
                    else:
                        centered = d_val - refs[idx]
                        scaled_dec, was_extreme = self._safe_scale_decimal(centered, d_scale)
                        if was_extreme:
                            record_extreme = True
                    exact_strs.append(format(scaled_dec.normalize(), "E"))
                    norm_floats.append(self._to_safe_float(scaled_dec))

                y_dec = Decimal(str(rec.observed_yield))
                w_dec = Decimal(str(rec.mask_weight))

            if record_extreme:
                extreme_count += 1
            normalized.append(
                NormalizedTowerSample(
                    sample_uid=rec.sample_uid,
                    tower_no=rec.tower_no,
                    shard_tag=rec.shard_tag,
                    version_id=rule.version_id,
                    norm_features=(norm_floats[0], norm_floats[1], norm_floats[2]),
                    exact_features=(exact_strs[0], exact_strs[1], exact_strs[2]),
                    exact_yield=format(y_dec.normalize(), "E"),
                    observed_yield=rec.observed_yield,
                    mask_weight=rec.mask_weight,
                    exact_weight=format(w_dec.normalize(), "E"),
                    high_load_regime=rec.high_load_regime,
                    scale_guarded=bool(guarded_channels) or record_extreme,
                )
            )

        return NormBatchSummary(
            version_id=rule.version_id,
            samples=tuple(normalized),
            active_count=active_count,
            masked_count=masked_count,
            zero_var_guarded_channels=tuple(guarded_channels),
            extreme_scale_count=extreme_count,
            effective_scales=(eff_scales[0], eff_scales[1], eff_scales[2]),
        )

    def center_with_offset_guard(self, values: Sequence[float]) -> tuple[Decimal, tuple[Decimal, ...]]:
        """Centers raw readings around the exact Decimal minimum anchor to avoid cancellation."""
        if not values:
            return Decimal(0), ()
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            decimals = [Decimal(str(v)) for v in values]
            anchor = min(decimals)
            shifted = tuple(d - anchor for d in decimals)
        return anchor, shifted

    @staticmethod
    def _safe_scale_decimal(centered: Decimal, d_scale: Decimal) -> tuple[Decimal, bool]:
        if centered == 0:
            return Decimal(0), False
        val_exp = centered.adjusted()
        scale_exp = d_scale.adjusted()
        rel_exp = abs(val_exp - scale_exp)
        is_extreme = abs(val_exp) >= EXTREME_EXP_THRESHOLD or abs(scale_exp) >= EXTREME_EXP_THRESHOLD
        quot = centered / d_scale
        if rel_exp > 150:
            return quot, True
        return quot, is_extreme

    @staticmethod
    def _to_safe_float(val: Decimal) -> float:
        if val == 0:
            return 0.0
        exp = val.adjusted()
        if exp > 300:
            return math.copysign(1e300, float(val.copy_sign(Decimal(1))))
        if exp < -300:
            return 0.0
        result = float(val)
        return result if math.isfinite(result) else 0.0

    @staticmethod
    def _zero_masked_sample(rec: GatedTowerRecord, version_id: str) -> NormalizedTowerSample:
        return NormalizedTowerSample(
            sample_uid=rec.sample_uid,
            tower_no=rec.tower_no,
            shard_tag=rec.shard_tag,
            version_id=version_id,
            norm_features=(0.0, 0.0, 0.0),
            exact_features=("0", "0", "0"),
            exact_yield="0",
            observed_yield=0.0,
            mask_weight=0.0,
            exact_weight="0",
            high_load_regime=False,
            scale_guarded=False,
        )
