from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Decision markers returned to callers.
DECISION_ADOPTED = "ADOPTED"
DECISION_REJECTED = "REJECTED"

# Basis codes explain *why* the system adopted or rejected a late re-test.
BASIS_ORIGINAL_NOT_FOUND = "ORIGINAL_NOT_FOUND"
BASIS_STALE_RULE_VERSION = "STALE_RULE_VERSION"
BASIS_RETEST_FAILED_GATE = "RETEST_FAILED_GATE"
BASIS_WITHIN_DEADBAND = "WITHIN_DEADBAND"
BASIS_OUTSIDE_ENVELOPE = "OUTSIDE_ENVELOPE"
BASIS_PROSPECTIVE_CORRECTION = "PROSPECTIVE_CORRECTION"
BASIS_BAD_REQUEST = "BAD_REQUEST"


@dataclass(frozen=True)
class RetestAdjudication:
    """Deterministic adjudication of one late re-test reading."""

    sample_uid: str
    batch_id: str
    version_id: str
    decision: str
    basis_code: str
    basis_detail: str
    max_relative_delta: float
    original_yield: float | None
    retest_yield: float | None

    @property
    def adopted(self) -> bool:
        return self.decision == DECISION_ADOPTED

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_uid": self.sample_uid,
            "batch_id": self.batch_id,
            "version_id": self.version_id,
            "decision": self.decision,
            "basis_code": self.basis_code,
            "basis_detail": self.basis_detail,
            "max_relative_delta": self.max_relative_delta,
            "original_yield": self.original_yield,
            "retest_yield": self.retest_yield,
        }
