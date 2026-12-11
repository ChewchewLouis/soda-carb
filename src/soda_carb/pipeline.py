from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from soda_carb.ammonia_feed.contracts import TowerSample, WindowSpec
from soda_carb.ammonia_feed.service import AmmoniaFeedService
from soda_carb.bicarb_norm.service import BicarbNormService
from soda_carb.column_ledger.contracts import CarbRuleVersion, LedgerConflictError
from soda_carb.column_ledger.service import ColumnLedgerService
from soda_carb.crust_guard.service import CrustGuardService
from soda_carb.crystal_accum.service import CrystalAccumService
from soda_carb.tower_reduce.service import TowerReduceService
from soda_carb.yield_probe.service import YieldProbeService


def default_data_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "data"


class SodaCarbPipeline:
    """End-to-end carbonation tower micro-batch numerical alignment coordinator."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        policy_path: str | Path | None = None,
    ) -> None:
        self.ledger = ColumnLedgerService(db_path=db_path)
        self.feed = AmmoniaFeedService(self.ledger)
        self.norm = BicarbNormService(self.ledger)
        self.reducer = TowerReduceService()
        self.accum = CrystalAccumService(self.ledger, self.reducer)
        self.guard = CrustGuardService(self.ledger)
        self.probe = YieldProbeService(
            ledger=self.ledger,
            feed=self.feed,
            norm=self.norm,
            reducer=self.reducer,
            accum=self.accum,
            guard=self.guard,
        )
        self._ensure_default_policy(policy_path)

    def _ensure_default_policy(self, policy_path: str | Path | None) -> None:
        try:
            self.ledger.get_active_version()
            return
        except LookupError:
            pass
        resolved = Path(policy_path) if policy_path is not None else default_data_dir() / "carb_policy.json"
        if resolved.is_file():
            raw = json.loads(resolved.read_text(encoding="utf-8"))
            rule = CarbRuleVersion.from_dict(raw)
        else:
            rule = CarbRuleVersion(
                version_id="carb-v1",
                revision=1,
                co2_ref=38.5,
                temp_ref=32.0,
                titer_ref=102.0,
                feature_scales=(4.0, 6.0, 8.0),
            )
        self.ledger.register_rule_version(rule)

    def close(self) -> None:
        self.ledger.close()

    def load_sample_batch(
        self,
        batch_path: str | Path | None = None,
    ) -> tuple[str, WindowSpec, tuple[TowerSample, ...]]:
        resolved = Path(batch_path) if batch_path is not None else default_data_dir() / "tower_batches.json"
        payload = json.loads(resolved.read_text(encoding="utf-8"))
        window = WindowSpec(
            window_start_ts=int(payload["window_start_ts"]),
            window_end_ts=int(payload["window_end_ts"]),
        )
        samples = self.feed.parse_payload_samples(payload["samples"])
        return str(payload["batch_id"]), window, samples

    def process_batch(
        self,
        batch_id: str,
        samples: Sequence[TowerSample],
        window: WindowSpec,
        micro_batch_size: int = 4,
        version_id: str | None = None,
    ) -> dict[str, Any]:
        rule = (
            self.ledger.get_version(version_id)
            if version_id is not None
            else self.ledger.get_active_version()
        )
        canonical_payload = {
            "version_id": rule.version_id,
            "window_start_ts": window.window_start_ts,
            "window_end_ts": window.window_end_ts,
            "samples": sorted(
                (s.to_dict() for s in samples),
                key=lambda d: (d["sample_uid"], d["sampled_ts"]),
            ),
        }
        digest = self.ledger.compute_digest(canonical_payload)
        existing = self.ledger.lookup_receipt(batch_id)
        if existing is not None:
            if existing.payload_digest != digest:
                raise LedgerConflictError(
                    f"duplicate batch_id {batch_id} received with conflicting payload"
                )
            replay_resp = dict(existing.response_json)
            replay_resp["idempotent_replay"] = True
            return replay_resp

        ckpt_before = self.ledger.get_latest_checkpoint(rule.version_id)
        fed_full = self.feed.ingest_window(samples, window, version_id=rule.version_id)
        norm_full = self.norm.normalize_batch(fed_full, version_id=rule.version_id)
        guard_decision = self.guard.evaluate_shards(
            norm_full.samples,
            weights=ckpt_before.weights,
            bias=ckpt_before.bias,
            rule=rule,
            persist_quarantine=True,
        )

        state = self.accum.init_state(rule.version_id)
        chunks = self.feed.partition_micro_batches(samples, micro_batch_size)
        for chunk in chunks:
            fed_chunk = self.feed.ingest_window(chunk, window, version_id=rule.version_id)
            norm_chunk = self.norm.normalize_batch(fed_chunk, version_id=rule.version_id)
            bundle = self.reducer.build_shard_bundle(
                norm_chunk.samples,
                weights=state.base_weights,
                bias=state.base_bias,
                version_id=rule.version_id,
                shard_multipliers=guard_decision.shard_multipliers,
            )
            state = self.accum.accumulate_bundle(state, bundle)

        update_res = self.accum.apply_update(state, rule=rule)
        reduced_stats = (
            self.reducer.finalize_bundle(state.merged_bundle)
            if state.merged_bundle is not None
            else self.reducer.reduce_samples((), state.base_weights, state.base_bias, rule.version_id)
        )
        new_samples_seen = ckpt_before.samples_seen + update_res.active_count
        summary: dict[str, Any] = {
            "batch_id": batch_id,
            "version_id": rule.version_id,
            "idempotent_replay": False,
            "feed_counts": {
                "active": fed_full.active_count,
                "padded": fed_full.padded_count,
                "future_dropped": fed_full.future_dropped_count,
                "stale_dropped": fed_full.stale_dropped_count,
                "invalid_numeric": fed_full.invalid_numeric_count,
            },
            "reduced_stats": reduced_stats.to_dict(),
            "update": update_res.to_dict(),
            "crust_guard": guard_decision.to_dict(),
            "samples_seen_total": new_samples_seen,
        }
        ckpt_after = self.ledger.commit_checkpoint(
            batch_id=batch_id,
            version_id=rule.version_id,
            shard_tags=update_res.shard_tags,
            weights=update_res.updated_weights,
            bias=update_res.updated_bias,
            samples_seen=new_samples_seen,
            payload_digest=digest,
            response_summary=summary,
        )
        summary["checkpoint_id"] = ckpt_after.checkpoint_id
        summary["checkpoint_seq"] = ckpt_after.seq_no
        return summary

    def retract_shard(self, shard_tag: str, reason: str) -> dict[str, Any]:
        result = self.ledger.retract_shard(shard_tag=shard_tag, reason=reason)
        return {
            "shard_tag": result.shard_tag,
            "reason": result.reason,
            "retracted_checkpoints": list(result.retracted_checkpoints),
            "restored_checkpoint": result.restored_checkpoint.to_dict(),
        }

    def health_summary(self) -> dict[str, Any]:
        rule = self.ledger.get_active_version()
        ckpt = self.ledger.get_latest_checkpoint(rule.version_id)
        return {
            "status": "ok",
            "service": "soda_carb",
            "active_version": rule.version_id,
            "active_revision": rule.revision,
            "checkpoint_id": ckpt.checkpoint_id,
            "checkpoint_seq": ckpt.seq_no,
            "samples_seen": ckpt.samples_seen,
        }
