from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Sequence

from soda_carb.ammonia_feed.contracts import TowerSample, WindowSpec
from soda_carb.ammonia_feed.service import AmmoniaFeedService
from soda_carb.bicarb_norm.service import BicarbNormService
from soda_carb.column_ledger.contracts import (
    AdoptedReading,
    CarbRuleVersion,
    LedgerConcurrencyConflict,
    LedgerConflictError,
    StaleVersionRejectedError,
)
from soda_carb.column_ledger.service import ColumnLedgerService
from soda_carb.crust_guard.service import CrustGuardService
from soda_carb.crystal_accum.service import CrystalAccumService
from soda_carb.retest_guard.service import RetestGuardService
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
        self.retest_guard = RetestGuardService(self.ledger, self.feed)
        self.probe = YieldProbeService(
            ledger=self.ledger,
            feed=self.feed,
            norm=self.norm,
            reducer=self.reducer,
            accum=self.accum,
            guard=self.guard,
        )
        # The HTTP host runs a ThreadingHTTPServer: serialize state-mutating
        # batch work so concurrent tower batches each commit their own ordered
        # checkpoint instead of racing on one shared latest-checkpoint pointer.
        self._batch_lock = threading.RLock()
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
        with self._batch_lock:
            return self._process_batch_locked(
                batch_id=batch_id,
                samples=samples,
                window=window,
                micro_batch_size=micro_batch_size,
                version_id=version_id,
            )

    def _resolve_ingest_rule(self, version_id: str | None) -> CarbRuleVersion:
        active = self.ledger.get_active_version()
        if version_id is not None and str(version_id) != active.version_id:
            # Explicitly pinning an ingest to a non-active (old) rule version would
            # feed a retired accumulator generation; refuse rather than silently
            # binding samples to the wrong model lineage.
            raise StaleVersionRejectedError(
                f"ingest targets rule version {version_id} but active version is "
                f"{active.version_id}; stale process version rejected"
            )
        return active

    def _process_batch_locked(
        self,
        batch_id: str,
        samples: Sequence[TowerSample],
        window: WindowSpec,
        micro_batch_size: int,
        version_id: str | None,
    ) -> dict[str, Any]:
        rule = self._resolve_ingest_rule(version_id)

        # Collapse repeated sampling numbers before any gating or partitioning:
        # every execution form (single / micro / full / shuffled) then operates
        # on exactly the same deduplicated reading set.
        unique_samples, duplicate_dropped = self.feed.deduplicate_sample_uids(samples)
        canonical_payload = {
            "version_id": rule.version_id,
            "window_start_ts": window.window_start_ts,
            "window_end_ts": window.window_end_ts,
            "samples": sorted(
                (s.to_dict() for s in unique_samples),
                key=lambda d: (d["sample_uid"], d["sampled_ts"]),
            ),
        }
        digest = self.ledger.compute_digest(canonical_payload)

        # Optimistic concurrency: another process may commit a batch while we
        # compute. The ledger rejects a commit whose parent checkpoint moved,
        # so we recompute against the fresh checkpoint and retry. In-process
        # callers are already serialized by _batch_lock; this guards processes.
        max_attempts = 8
        while True:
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
            fed_full = self.feed.ingest_window(unique_samples, window, version_id=rule.version_id)
            norm_full = self.norm.normalize_batch(fed_full, version_id=rule.version_id)
            guard_decision = self.guard.evaluate_shards(
                norm_full.samples,
                weights=ckpt_before.weights,
                bias=ckpt_before.bias,
                rule=rule,
                persist_quarantine=True,
            )

            state = self.accum.init_state(rule.version_id)
            chunks = self.feed.partition_micro_batches(unique_samples, micro_batch_size)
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
                else self.reducer.reduce_samples(
                    (), state.base_weights, state.base_bias, rule.version_id
                )
            )
            new_samples_seen = ckpt_before.samples_seen + update_res.active_count

            # Persist exactly the readings this batch adopted (one row per sample_uid);
            # reconciliation must rebuild from these rather than from raw submissions.
            unique_by_uid = {s.sample_uid: s for s in unique_samples}
            adopted_readings = tuple(
                self._reading_to_adopted(
                    batch_id, rule.version_id, unique_by_uid[rec.sample_uid], rec.gate_reason
                )
                for rec in fed_full.records
            )
            adopted_uids = {reading.sample_uid for reading in adopted_readings}

            summary: dict[str, Any] = {
                "batch_id": batch_id,
                "version_id": rule.version_id,
                "idempotent_replay": False,
                "feed_counts": {
                    "submitted": len(samples),
                    "unique": len(unique_samples),
                    "duplicate_uid_dropped": duplicate_dropped,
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
                "adopted_sample_uids": sorted(adopted_uids),
            }
            try:
                ckpt_after = self.ledger.commit_checkpoint(
                    batch_id=batch_id,
                    version_id=rule.version_id,
                    shard_tags=update_res.shard_tags,
                    weights=update_res.updated_weights,
                    bias=update_res.updated_bias,
                    samples_seen=new_samples_seen,
                    payload_digest=digest,
                    response_summary=summary,
                    adopted_readings=adopted_readings,
                    expected_parent_checkpoint_id=ckpt_before.checkpoint_id,
                )
            except LedgerConcurrencyConflict:
                max_attempts -= 1
                if max_attempts <= 0:
                    raise
                continue
            summary["checkpoint_id"] = ckpt_after.checkpoint_id
            summary["checkpoint_seq"] = ckpt_after.seq_no
            return summary

    @staticmethod
    def _reading_to_adopted(
        batch_id: str,
        version_id: str,
        sample: TowerSample,
        gate_reason: str,
    ) -> AdoptedReading:
        return AdoptedReading(
            batch_id=batch_id,
            version_id=version_id,
            sample_uid=sample.sample_uid,
            tower_no=sample.tower_no,
            sampled_ts=sample.sampled_ts,
            kiln_co2_pct=sample.kiln_co2_pct,
            bottom_temp_c=sample.bottom_temp_c,
            titer_nd=sample.titer_nd,
            brine_flow_m3h=sample.brine_flow_m3h,
            observed_yield=sample.observed_yield,
            is_idle_pad=sample.is_idle_pad,
            shard_tag=sample.shard_tag,
            source="INGEST",
            gate_reason=gate_reason,
        )

    def reconcile_adopted(
        self,
        batch_ids: Sequence[str],
        window: WindowSpec | None = None,
    ) -> dict[str, Any]:
        """Reconcile strictly from the readings each batch actually adopted."""
        with self._batch_lock:
            selected: list[AdoptedReading] = []
            per_batch: dict[str, dict[str, int]] = {}
            for batch_id in batch_ids:
                rows = self.ledger.list_adopted_readings(batch_id=batch_id)
                if not rows:
                    raise LookupError(f"no adopted readings found for batch {batch_id}")
                active = sum(1 for row in rows if row.gate_reason == "ACTIVE")
                per_batch[batch_id] = {"adopted_total": len(rows), "adopted_active": active}
                selected.extend(rows)

            samples = tuple(
                TowerSample(
                    sample_uid=row.sample_uid,
                    tower_no=row.tower_no,
                    sampled_ts=row.sampled_ts,
                    kiln_co2_pct=row.kiln_co2_pct,
                    bottom_temp_c=row.bottom_temp_c,
                    titer_nd=row.titer_nd,
                    brine_flow_m3h=row.brine_flow_m3h,
                    observed_yield=row.observed_yield,
                    is_idle_pad=row.is_idle_pad,
                    shard_tag=row.shard_tag,
                )
                for row in selected
            )
            if window is None:
                start = min(row.sampled_ts for row in selected)
                end = max(row.sampled_ts for row in selected)
                window = WindowSpec(window_start_ts=start, window_end_ts=end)
            report = self.probe.reconcile_batch(samples=samples, window=window)
            payload = report.to_dict()
            payload["source"] = "ADOPTED_LEDGER"
            payload["batch_ids"] = list(batch_ids)
            payload["per_batch_adopted"] = per_batch
            return payload

    def submit_retest(
        self,
        retest: TowerSample,
        batch_id: str,
        version_id: str | None = None,
    ) -> dict[str, Any]:
        """Adjudicate a late re-test and apply it prospectively when the rules accept it."""
        with self._batch_lock:
            rule = self._resolve_ingest_rule(version_id)
            adjudication = self.retest_guard.adjudicate(
                retest=retest,
                batch_id=batch_id,
                active_rule=rule,
            )
            record = self.ledger.record_retest_decision(
                sample_uid=adjudication.sample_uid,
                batch_id=adjudication.batch_id,
                version_id=adjudication.version_id,
                decision=adjudication.decision,
                basis_code=adjudication.basis_code,
                basis_detail=adjudication.basis_detail,
                max_relative_delta=adjudication.max_relative_delta,
                original_yield=adjudication.original_yield,
                retest_yield=adjudication.retest_yield,
            )
            response: dict[str, Any] = {
                "adjudication": adjudication.to_dict(),
                "decision_id": record.decision_id,
                "published_receipt_unchanged": True,
                "adopted_reading_replaced": False,
            }
            if adjudication.adopted:
                replacement = self.retest_guard.build_adopted_reading(adjudication, retest)
                self.ledger.replace_adopted_reading(replacement)
                response["adopted_reading_replaced"] = True
                response["effective_from_note"] = (
                    "replacement applies to future reconciliation only; "
                    "the original checkpoint and ingest receipt are immutable"
                )
            return response

    def retract_shard(self, shard_tag: str, reason: str) -> dict[str, Any]:
        with self._batch_lock:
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
