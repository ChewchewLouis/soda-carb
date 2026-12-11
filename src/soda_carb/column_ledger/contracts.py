from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class LedgerConflictError(RuntimeError):
    """Raised when an optimistic-lock version update or ledger transition conflicts."""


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
