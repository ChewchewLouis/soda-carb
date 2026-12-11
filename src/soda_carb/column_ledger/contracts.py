from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class LedgerConflictError(RuntimeError):
    """Raised when an optimistic-lock version update or ledger transition conflicts."""


class LedgerConcurrencyConflict(LedgerConflictError):
    """Raised when a batch commits against a checkpoint another writer already advanced.

    Callers are expected to re-read the latest checkpoint, recompute the batch
    against the fresh state and retry, rather than silently overwriting counts.
    """


class StaleVersionRejectedError(RuntimeError):
    """Raised when an ingest/retest request explicitly targets a non-active rule version."""


@dataclass(frozen=True)
class CarbRuleVersion:
    version_id: str
    revision: int
    co2_ref: float
    temp_ref: float
    titer_ref: float
    feature_scales: tuple[float, float, float]
    zero_var_floor: float = 1e-12
    learning_rate: float = 0.08
    grad_clip_norm: float = 1.5
    crust_z_limit: float = 3.0
    high_load_flow_min: float = 42.0
    initial_weights: tuple[float, float, float] = (0.14, -0.09, 0.11)
    initial_bias: float = 0.72

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "revision": self.revision,
            "co2_ref": self.co2_ref,
            "temp_ref": self.temp_ref,
            "titer_ref": self.titer_ref,
            "feature_scales": list(self.feature_scales),
            "zero_var_floor": self.zero_var_floor,
            "learning_rate": self.learning_rate,
            "grad_clip_norm": self.grad_clip_norm,
            "crust_z_limit": self.crust_z_limit,
            "high_load_flow_min": self.high_load_flow_min,
            "initial_weights": list(self.initial_weights),
            "initial_bias": self.initial_bias,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CarbRuleVersion:
        scales = tuple(float(v) for v in payload["feature_scales"])
        weights = tuple(float(v) for v in payload.get("initial_weights", (0.14, -0.09, 0.11)))
        if len(scales) != 3 or len(weights) != 3:
            raise ValueError("feature_scales and initial_weights must have length 3")
        return cls(
            version_id=str(payload["version_id"]),
            revision=int(payload["revision"]),
            co2_ref=float(payload["co2_ref"]),
            temp_ref=float(payload["temp_ref"]),
            titer_ref=float(payload["titer_ref"]),
            feature_scales=(scales[0], scales[1], scales[2]),
            zero_var_floor=float(payload.get("zero_var_floor", 1e-12)),
            learning_rate=float(payload.get("learning_rate", 0.08)),
            grad_clip_norm=float(payload.get("grad_clip_norm", 1.5)),
            crust_z_limit=float(payload.get("crust_z_limit", 3.0)),
            high_load_flow_min=float(payload.get("high_load_flow_min", 42.0)),
            initial_weights=(weights[0], weights[1], weights[2]),
            initial_bias=float(payload.get("initial_bias", 0.72)),
        )


@dataclass(frozen=True)
class CheckpointSnapshot:
    checkpoint_id: str
    seq_no: int
    version_id: str
    batch_id: str
    shard_tags: tuple[str, ...]
    weights: tuple[float, float, float]
    bias: float
    samples_seen: int
    status: str = "COMMITTED"
    parent_checkpoint_id: str | None = None
    created_ts: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "seq_no": self.seq_no,
            "version_id": self.version_id,
            "batch_id": self.batch_id,
            "shard_tags": list(self.shard_tags),
            "weights": list(self.weights),
            "bias": self.bias,
            "samples_seen": self.samples_seen,
            "status": self.status,
            "parent_checkpoint_id": self.parent_checkpoint_id,
            "created_ts": self.created_ts,
        }


@dataclass(frozen=True)
class IdempotencyReceipt:
    batch_id: str
    payload_digest: str
    checkpoint_id: str
    response_json: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class QuarantineRecord:
    quarantine_id: int
    shard_tag: str
    tower_no: str
    version_id: str
    reason_code: str
    residual_score: float
    action: str
    recorded_ts: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "quarantine_id": self.quarantine_id,
            "shard_tag": self.shard_tag,
            "tower_no": self.tower_no,
            "version_id": self.version_id,
            "reason_code": self.reason_code,
            "residual_score": self.residual_score,
            "action": self.action,
            "recorded_ts": self.recorded_ts,
        }


@dataclass(frozen=True)
class RetractionResult:
    shard_tag: str
    retracted_checkpoints: tuple[str, ...]
    restored_checkpoint: CheckpointSnapshot
    reason: str


@dataclass(frozen=True)
class AuditEvent:
    event_id: int
    event_type: str
    ref_id: str
    version_id: str
    detail: dict[str, Any]
    event_ts: int


@dataclass(frozen=True)
class AdoptedReading:
    """The single reading adopted for a sample_uid within a committed batch.

    Reconciliation must reconstruct batches from these rows so that duplicate
    sample numbers and prospective retest corrections cannot change the counts
    or residuals of an already published result.
    """

    batch_id: str
    version_id: str
    sample_uid: str
    tower_no: str
    sampled_ts: int
    kiln_co2_pct: float
    bottom_temp_c: float
    titer_nd: float
    brine_flow_m3h: float
    observed_yield: float
    is_idle_pad: bool
    shard_tag: str
    source: str  # "INGEST" | "RETEST"
    gate_reason: str

    def to_sample_dict(self) -> dict[str, Any]:
        return {
            "sample_uid": self.sample_uid,
            "tower_no": self.tower_no,
            "sampled_ts": self.sampled_ts,
            "kiln_co2_pct": self.kiln_co2_pct,
            "bottom_temp_c": self.bottom_temp_c,
            "titer_nd": self.titer_nd,
            "brine_flow_m3h": self.brine_flow_m3h,
            "observed_yield": self.observed_yield,
            "is_idle_pad": self.is_idle_pad,
            "shard_tag": self.shard_tag,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self.to_sample_dict()
        payload.update(
            {
                "batch_id": self.batch_id,
                "version_id": self.version_id,
                "source": self.source,
                "gate_reason": self.gate_reason,
            }
        )
        return payload


@dataclass(frozen=True)
class RetestDecisionRecord:
    """Immutable audit record of a late re-test adjudication."""

    decision_id: int
    sample_uid: str
    batch_id: str
    version_id: str
    decision: str  # "ADOPTED" | "REJECTED"
    basis_code: str
    basis_detail: str
    max_relative_delta: float
    original_yield: float | None
    retest_yield: float | None
    recorded_ts: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "sample_uid": self.sample_uid,
            "batch_id": self.batch_id,
            "version_id": self.version_id,
            "decision": self.decision,
            "basis_code": self.basis_code,
            "basis_detail": self.basis_detail,
            "max_relative_delta": self.max_relative_delta,
            "original_yield": self.original_yield,
            "retest_yield": self.retest_yield,
            "recorded_ts": self.recorded_ts,
        }
