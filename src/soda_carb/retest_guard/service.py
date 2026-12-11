from __future__ import annotations

import math
from typing import Sequence

from soda_carb.ammonia_feed.contracts import TowerSample
from soda_carb.ammonia_feed.service import AmmoniaFeedService
from soda_carb.column_ledger.contracts import AdoptedReading, CarbRuleVersion
from soda_carb.column_ledger.service import ColumnLedgerService
from soda_carb.retest_guard.contracts import (
    BASIS_BAD_REQUEST,
    BASIS_ORIGINAL_NOT_FOUND,
    BASIS_OUTSIDE_ENVELOPE,
    BASIS_PROSPECTIVE_CORRECTION,
    BASIS_RETEST_FAILED_GATE,
    BASIS_STALE_RULE_VERSION,
    BASIS_WITHIN_DEADBAND,
    DECISION_ADOPTED,
    DECISION_REJECTED,
    RetestAdjudication,
)

# A re-test indistinguishable from the original reading (instrument repeatability
# band) must not churn the ledger: keeping the original value is the faithful choice.
DEADBAND_RELATIVE = 0.02
# Sensor/process plausibility envelope. Readings beyond it look like a faulty
# re-test probe rather than a better measurement, so they cannot overwrite history.
CO2_PCT_RANGE = (0.0, 100.0)
TEMP_C_RANGE = (-20.0, 120.0)
TITER_ND_RANGE = (0.0, 300.0)
FLOW_M3H_RANGE = (0.0, 1000.0)
YIELD_RANGE = (0.0, 1.0)
OUTLIER_RELATIVE_LIMIT = 0.50

_NUMERIC_FIELDS = (
    "kiln_co2_pct",
    "bottom_temp_c",
    "titer_nd",
    "brine_flow_m3h",
    "observed_yield",
)


class RetestGuardService:
    """Rule-based arbiter for late re-test readings.

    Design contract:
      * published batch receipts and checkpoints are immutable — an adopted
        re-test only replaces the *effective* reading used by future
        reconciliation; it never rewrites an already returned result;
      * every adjudication is deterministic and persisted with an explicit
        basis code, so operators can see why the system accepted or refused
        the late value;
      * only readings bound to the currently active rule version can be
        adopted, keeping accumulator generations from mixing.
    """

    def __init__(self, ledger: ColumnLedgerService, feed: AmmoniaFeedService) -> None:
        self._ledger = ledger
        self._feed = feed

    def adjudicate(
        self,
        retest: TowerSample,
        batch_id: str,
        active_rule: CarbRuleVersion,
    ) -> RetestAdjudication:
        original = self._ledger.get_adopted_reading(batch_id, retest.sample_uid)
        if original is None:
            return RetestAdjudication(
                sample_uid=retest.sample_uid,
                batch_id=batch_id,
                version_id=active_rule.version_id,
                decision=DECISION_REJECTED,
                basis_code=BASIS_ORIGINAL_NOT_FOUND,
                basis_detail=(
                    "sample_uid is not part of any committed adopted reading in the "
                    f"batch; late re-test for unknown sample {retest.sample_uid} cannot be anchored"
                ),
                max_relative_delta=0.0,
                original_yield=None,
                retest_yield=retest.observed_yield,
            )

        if original.version_id != active_rule.version_id:
            return RetestAdjudication(
                sample_uid=retest.sample_uid,
                batch_id=batch_id,
                version_id=active_rule.version_id,
                decision=DECISION_REJECTED,
                basis_code=BASIS_STALE_RULE_VERSION,
                basis_detail=(
                    f"adopted reading is bound to {original.version_id} but active rule "
                    f"version is {active_rule.version_id}; cross-generation correction rejected"
                ),
                max_relative_delta=0.0,
                original_yield=original.observed_yield,
                retest_yield=retest.observed_yield,
            )

        flag, gate_reason = self._feed.classify_slot(retest)
        if flag != "ACTIVE":
            return RetestAdjudication(
                sample_uid=retest.sample_uid,
                batch_id=batch_id,
                version_id=active_rule.version_id,
                decision=DECISION_REJECTED,
                basis_code=BASIS_RETEST_FAILED_GATE,
                basis_detail=(
                    f"re-test reading fails the same ingest gate as new samples ({gate_reason}); "
                    "an invalid/padded reading cannot replace an adopted one"
                ),
                max_relative_delta=self._max_relative_delta(original, retest),
                original_yield=original.observed_yield,
                retest_yield=retest.observed_yield,
            )

        delta = self._max_relative_delta(original, retest)
        if not self._within_physical_envelope(retest):
            return RetestAdjudication(
                sample_uid=retest.sample_uid,
                batch_id=batch_id,
                version_id=active_rule.version_id,
                decision=DECISION_REJECTED,
                basis_code=BASIS_OUTSIDE_ENVELOPE,
                basis_detail=(
                    "re-test reading exceeds the physical sensor plausibility envelope; "
                    "treating it as a faulty probe and retaining the original value"
                ),
                max_relative_delta=delta,
                original_yield=original.observed_yield,
                retest_yield=retest.observed_yield,
            )

        if delta <= DEADBAND_RELATIVE:
            return RetestAdjudication(
                sample_uid=retest.sample_uid,
                batch_id=batch_id,
                version_id=active_rule.version_id,
                decision=DECISION_REJECTED,
                basis_code=BASIS_WITHIN_DEADBAND,
                basis_detail=(
                    f"max relative delta {delta:.6f} <= deadband {DEADBAND_RELATIVE:.6f}; "
                    "difference is inside instrument repeatability, original reading retained"
                ),
                max_relative_delta=delta,
                original_yield=original.observed_yield,
                retest_yield=retest.observed_yield,
            )

        if delta > OUTLIER_RELATIVE_LIMIT:
            return RetestAdjudication(
                sample_uid=retest.sample_uid,
                batch_id=batch_id,
                version_id=active_rule.version_id,
                decision=DECISION_REJECTED,
                basis_code=BASIS_OUTSIDE_ENVELOPE,
                basis_detail=(
                    f"max relative delta {delta:.6f} exceeds outlier limit {OUTLIER_RELATIVE_LIMIT:.6f}; "
                    "unverified swing cannot overwrite the adopted reading"
                ),
                max_relative_delta=delta,
                original_yield=original.observed_yield,
                retest_yield=retest.observed_yield,
            )

        return RetestAdjudication(
            sample_uid=retest.sample_uid,
            batch_id=batch_id,
            version_id=active_rule.version_id,
            decision=DECISION_ADOPTED,
            basis_code=BASIS_PROSPECTIVE_CORRECTION,
            basis_detail=(
                f"re-test passes the ingest gate and physical envelope and differs by "
                f"{delta:.6f}, beyond the {DEADBAND_RELATIVE:.6f} deadband but inside the "
                f"{OUTLIER_RELATIVE_LIMIT:.6f} outlier limit; adopted prospectively for future "
                "reconciliation while published receipts stay unchanged"
            ),
            max_relative_delta=delta,
            original_yield=original.observed_yield,
            retest_yield=retest.observed_yield,
        )

    def build_adopted_reading(
        self,
        adjudication: RetestAdjudication,
        retest: TowerSample,
    ) -> AdoptedReading:
        if not adjudication.adopted:
            raise ValueError("only ADOPTED adjudications can produce a replacement reading")
        return AdoptedReading(
            batch_id=adjudication.batch_id,
            version_id=adjudication.version_id,
            sample_uid=retest.sample_uid,
            tower_no=retest.tower_no,
            sampled_ts=retest.sampled_ts,
            kiln_co2_pct=retest.kiln_co2_pct,
            bottom_temp_c=retest.bottom_temp_c,
            titer_nd=retest.titer_nd,
            brine_flow_m3h=retest.brine_flow_m3h,
            observed_yield=retest.observed_yield,
            is_idle_pad=retest.is_idle_pad,
            shard_tag=retest.shard_tag,
            source="RETEST",
            gate_reason=BASIS_PROSPECTIVE_CORRECTION,
        )

    @staticmethod
    def validate_request_fields(payload: dict[str, object]) -> None:
        missing = [
            key
            for key in ("batch_id", "sample_uid", "tower_no", "sampled_ts")
            if key not in payload
        ]
        if missing:
            raise ValueError(f"retest request missing required fields: {', '.join(sorted(missing))}")
        for key in _NUMERIC_FIELDS:
            if key not in payload:
                raise ValueError(f"retest request missing required field: {key}")
            value = payload[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(
                float(value)
            ):
                raise ValueError(f"retest field {key} must be a finite number")

    @staticmethod
    def _max_relative_delta(original: AdoptedReading, retest: TowerSample) -> float:
        pairs: Sequence[tuple[float, float]] = tuple(
            (getattr(original, field), getattr(retest, field)) for field in _NUMERIC_FIELDS
        )
        worst = 0.0
        for old, new in pairs:
            scale = max(abs(old), abs(new), 1.0)
            worst = max(worst, abs(new - old) / scale)
        return worst

    @staticmethod
    def _within_physical_envelope(sample: TowerSample) -> bool:
        checks = (
            (sample.kiln_co2_pct, CO2_PCT_RANGE),
            (sample.bottom_temp_c, TEMP_C_RANGE),
            (sample.titer_nd, TITER_ND_RANGE),
            (sample.brine_flow_m3h, FLOW_M3H_RANGE),
            (sample.observed_yield, YIELD_RANGE),
        )
        return all(math.isfinite(value) and low <= value <= high for value, (low, high) in checks)


def bad_request_adjudication(
    sample_uid: str,
    batch_id: str,
    version_id: str,
    detail: str,
) -> RetestAdjudication:
    return RetestAdjudication(
        sample_uid=sample_uid,
        batch_id=batch_id,
        version_id=version_id,
        decision=DECISION_REJECTED,
        basis_code=BASIS_BAD_REQUEST,
        basis_detail=detail,
        max_relative_delta=0.0,
        original_yield=None,
        retest_yield=None,
    )
