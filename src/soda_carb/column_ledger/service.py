from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

from soda_carb.column_ledger.contracts import (
    AdoptedReading,
    AuditEvent,
    CarbRuleVersion,
    CheckpointSnapshot,
    IdempotencyReceipt,
    LedgerConcurrencyConflict,
    LedgerConflictError,
    QuarantineRecord,
    RetestDecisionRecord,
    RetractionResult,
)


class ColumnLedgerService:
    """SQLite WAL ledger for carbonation rule versions, checkpoints, receipts, and retractions."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._configure_wal()
        self._bootstrap_schema()

    def _configure_wal(self) -> None:
        # Cross-process writers (e.g. two server workers) must wait instead of
        # failing immediately when another batch holds the write lock.
        self._conn.execute("PRAGMA busy_timeout=5000;")
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        """Serialize writers at the transaction boundary.

        ``BEGIN IMMEDIATE`` acquires the WAL write lock up front, so two
        concurrent batches cannot both read the same checkpoint and then
        clobber each other's samples_seen on commit; blocked writers retry
        after busy_timeout and observe the winner's committed snapshot.
        """
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield self._conn
        except Exception:
            self._conn.rollback()
            raise
        else:
            self._conn.commit()

    def _bootstrap_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS carb_rule_versions (
                version_id TEXT PRIMARY KEY,
                revision INTEGER NOT NULL,
                is_active INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                updated_ts INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS carb_checkpoints (
                seq_no INTEGER PRIMARY KEY AUTOINCREMENT,
                checkpoint_id TEXT UNIQUE NOT NULL,
                version_id TEXT NOT NULL,
                batch_id TEXT NOT NULL,
                shard_tags_json TEXT NOT NULL,
                weights_json TEXT NOT NULL,
                bias REAL NOT NULL,
                samples_seen INTEGER NOT NULL,
                status TEXT NOT NULL,
                parent_checkpoint_id TEXT,
                created_ts INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS carb_idempotency (
                batch_id TEXT PRIMARY KEY,
                payload_digest TEXT NOT NULL,
                checkpoint_id TEXT NOT NULL,
                response_json TEXT NOT NULL,
                created_ts INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS carb_quarantine (
                quarantine_id INTEGER PRIMARY KEY AUTOINCREMENT,
                shard_tag TEXT NOT NULL,
                tower_no TEXT NOT NULL,
                version_id TEXT NOT NULL,
                reason_code TEXT NOT NULL,
                residual_score REAL NOT NULL,
                action TEXT NOT NULL,
                recorded_ts INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS carb_audit_log (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                ref_id TEXT NOT NULL,
                version_id TEXT NOT NULL,
                detail_json TEXT NOT NULL,
                event_ts INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS carb_adopted_readings (
                row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id TEXT NOT NULL,
                version_id TEXT NOT NULL,
                sample_uid TEXT NOT NULL,
                tower_no TEXT NOT NULL,
                sampled_ts INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                source TEXT NOT NULL,
                gate_reason TEXT NOT NULL,
                recorded_ts INTEGER NOT NULL,
                UNIQUE(batch_id, sample_uid)
            );
            CREATE INDEX IF NOT EXISTS idx_adopted_uid
                ON carb_adopted_readings(sample_uid);
            CREATE TABLE IF NOT EXISTS carb_retest_decisions (
                decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                sample_uid TEXT NOT NULL,
                batch_id TEXT NOT NULL,
                version_id TEXT NOT NULL,
                decision TEXT NOT NULL,
                basis_code TEXT NOT NULL,
                basis_detail TEXT NOT NULL,
                max_relative_delta REAL NOT NULL,
                original_yield REAL,
                retest_yield REAL,
                recorded_ts INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_retest_uid
                ON carb_retest_decisions(sample_uid);
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def register_rule_version(
        self,
        rule: CarbRuleVersion,
        expected_revision: int | None = None,
        activate: bool = True,
    ) -> CarbRuleVersion:
        now = int(time.time())
        with self._write_tx():
            cur = self._conn.execute(
                "SELECT version_id, revision FROM carb_rule_versions WHERE is_active = 1"
            ).fetchone()
            current_rev = int(cur["revision"]) if cur is not None else 0
            if expected_revision is not None and current_rev != expected_revision:
                raise LedgerConflictError(
                    f"optimistic lock mismatch: expected rev {expected_revision}, actual {current_rev}"
                )
            existing = self._conn.execute(
                "SELECT revision FROM carb_rule_versions WHERE version_id = ?",
                (rule.version_id,),
            ).fetchone()
            if existing is not None and int(existing["revision"]) >= rule.revision:
                raise LedgerConflictError(
                    f"version {rule.version_id} already at revision {existing['revision']}"
                )
            if activate:
                self._conn.execute("UPDATE carb_rule_versions SET is_active = 0 WHERE is_active = 1")
            self._conn.execute(
                """
                INSERT OR REPLACE INTO carb_rule_versions
                    (version_id, revision, is_active, payload_json, updated_ts)
                VALUES (?, ?, ?, ?, ?)
                """,
                (rule.version_id, rule.revision, 1 if activate else 0, json.dumps(rule.to_dict()), now),
            )
            self._append_audit_in_tx(
                "VERSION_ACTIVATED" if activate else "VERSION_STORED",
                rule.version_id,
                rule.version_id,
                {"revision": rule.revision},
                now,
            )
            seed_ckpt = self._conn.execute(
                "SELECT 1 FROM carb_checkpoints WHERE version_id = ? AND status = 'COMMITTED' LIMIT 1",
                (rule.version_id,),
            ).fetchone()
            if seed_ckpt is None:
                ckpt_id = f"ckpt-seed-{rule.version_id}-r{rule.revision}"
                self._conn.execute(
                    """
                    INSERT INTO carb_checkpoints
                        (checkpoint_id, version_id, batch_id, shard_tags_json, weights_json,
                         bias, samples_seen, status, parent_checkpoint_id, created_ts)
                    VALUES (?, ?, ?, ?, ?, ?, ?, 'COMMITTED', NULL, ?)
                    """,
                    (
                        ckpt_id,
                        rule.version_id,
                        f"seed:{rule.version_id}",
                        "[]",
                        json.dumps(list(rule.initial_weights)),
                        rule.initial_bias,
                        0,
                        now,
                    ),
                )
        return rule

    def get_active_version(self) -> CarbRuleVersion:
        row = self._conn.execute(
            "SELECT payload_json FROM carb_rule_versions WHERE is_active = 1"
        ).fetchone()
        if row is None:
            raise LookupError("no active carbonation rule version registered")
        return CarbRuleVersion.from_dict(json.loads(row["payload_json"]))

    def get_version(self, version_id: str) -> CarbRuleVersion:
        row = self._conn.execute(
            "SELECT payload_json FROM carb_rule_versions WHERE version_id = ?",
            (version_id,),
        ).fetchone()
        if row is None:
            raise LookupError(f"unknown carbonation rule version: {version_id}")
        return CarbRuleVersion.from_dict(json.loads(row["payload_json"]))

    def get_latest_checkpoint(self, version_id: str | None = None) -> CheckpointSnapshot:
        target_vid = version_id or self.get_active_version().version_id
        row = self._conn.execute(
            """
            SELECT * FROM carb_checkpoints
            WHERE version_id = ? AND status = 'COMMITTED'
            ORDER BY seq_no DESC LIMIT 1
            """,
            (target_vid,),
        ).fetchone()
        if row is None:
            raise LookupError(f"no committed checkpoint found for version {target_vid}")
        return self._row_to_checkpoint(row)

    @staticmethod
    def compute_digest(payload: Any) -> str:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def lookup_receipt(self, batch_id: str) -> IdempotencyReceipt | None:
        row = self._conn.execute(
            "SELECT batch_id, payload_digest, checkpoint_id, response_json FROM carb_idempotency WHERE batch_id = ?",
            (batch_id,),
        ).fetchone()
        if row is None:
            return None
        return IdempotencyReceipt(
            batch_id=str(row["batch_id"]),
            payload_digest=str(row["payload_digest"]),
            checkpoint_id=str(row["checkpoint_id"]),
            response_json=json.loads(row["response_json"]),
        )

    def commit_checkpoint(
        self,
        batch_id: str,
        version_id: str,
        shard_tags: tuple[str, ...],
        weights: tuple[float, float, float],
        bias: float,
        samples_seen: int,
        payload_digest: str,
        response_summary: dict[str, Any],
        adopted_readings: Sequence[AdoptedReading] = (),
        expected_parent_checkpoint_id: str | None = None,
    ) -> CheckpointSnapshot:
        now = int(time.time())
        with self._write_tx():
            prior = self._conn.execute(
                "SELECT payload_digest, checkpoint_id FROM carb_idempotency WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()
            if prior is not None:
                if str(prior["payload_digest"]) != payload_digest:
                    raise LedgerConflictError(
                        f"batch_id {batch_id} already committed with different payload digest"
                    )
                existing_row = self._conn.execute(
                    "SELECT * FROM carb_checkpoints WHERE checkpoint_id = ?",
                    (str(prior["checkpoint_id"]),),
                ).fetchone()
                if existing_row is not None:
                    return self._row_to_checkpoint(existing_row)

            parent = self._conn.execute(
                """
                SELECT checkpoint_id FROM carb_checkpoints
                WHERE version_id = ? AND status = 'COMMITTED'
                ORDER BY seq_no DESC LIMIT 1
                """,
                (version_id,),
            ).fetchone()
            parent_id = str(parent["checkpoint_id"]) if parent is not None else None
            if (
                expected_parent_checkpoint_id is not None
                and parent_id != expected_parent_checkpoint_id
            ):
                # Another writer committed first; the caller's gradient/count
                # math is based on a stale parent and must be recomputed.
                raise LedgerConcurrencyConflict(
                    f"checkpoint parent moved: expected {expected_parent_checkpoint_id}, "
                    f"latest is {parent_id}; retry batch {batch_id} against the fresh checkpoint"
                )
            ckpt_id = f"ckpt-{version_id}-{batch_id}-{payload_digest[:8]}"
            canonical_tags = sorted(set(shard_tags))
            self._conn.execute(
                """
                INSERT INTO carb_checkpoints
                    (checkpoint_id, version_id, batch_id, shard_tags_json, weights_json,
                     bias, samples_seen, status, parent_checkpoint_id, created_ts)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'COMMITTED', ?, ?)
                """,
                (
                    ckpt_id,
                    version_id,
                    batch_id,
                    json.dumps(canonical_tags),
                    json.dumps(list(weights)),
                    float(bias),
                    int(samples_seen),
                    parent_id,
                    now,
                ),
            )
            merged_resp = dict(response_summary)
            merged_resp["checkpoint_id"] = ckpt_id
            self._conn.execute(
                """
                INSERT INTO carb_idempotency
                    (batch_id, payload_digest, checkpoint_id, response_json, created_ts)
                VALUES (?, ?, ?, ?, ?)
                """,
                (batch_id, payload_digest, ckpt_id, json.dumps(merged_resp), now),
            )
            for reading in adopted_readings:
                self._conn.execute(
                    """
                    INSERT INTO carb_adopted_readings
                        (batch_id, version_id, sample_uid, tower_no, sampled_ts,
                         payload_json, source, gate_reason, recorded_ts)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        reading.batch_id,
                        reading.version_id,
                        reading.sample_uid,
                        reading.tower_no,
                        int(reading.sampled_ts),
                        json.dumps(reading.to_sample_dict()),
                        reading.source,
                        reading.gate_reason,
                        now,
                    ),
                )
            self._append_audit_in_tx(
                "CHECKPOINT_COMMITTED",
                ckpt_id,
                version_id,
                {"batch_id": batch_id, "shards": canonical_tags, "samples_seen": samples_seen},
                now,
            )
            row = self._conn.execute(
                "SELECT * FROM carb_checkpoints WHERE checkpoint_id = ?", (ckpt_id,)
            ).fetchone()
        return self._row_to_checkpoint(row)

    def retract_shard(self, shard_tag: str, reason: str, version_id: str | None = None) -> RetractionResult:
        target_vid = version_id or self.get_active_version().version_id
        now = int(time.time())
        with self._write_tx():
            rows = self._conn.execute(
                """
                SELECT * FROM carb_checkpoints
                WHERE version_id = ? AND status = 'COMMITTED'
                ORDER BY seq_no ASC
                """,
                (target_vid,),
            ).fetchall()
            first_hit_seq: int | None = None
            for row in rows:
                tags = json.loads(row["shard_tags_json"])
                if shard_tag in tags:
                    first_hit_seq = int(row["seq_no"])
                    break
            if first_hit_seq is None:
                raise LookupError(f"shard_tag {shard_tag} not found in committed checkpoints")
            retracted_ids: list[str] = []
            retracted_batches: list[str] = []
            for row in rows:
                if int(row["seq_no"]) >= first_hit_seq:
                    retracted_ids.append(str(row["checkpoint_id"]))
                    retracted_batches.append(str(row["batch_id"]))
            self._conn.execute(
                """
                UPDATE carb_checkpoints
                SET status = 'RETRACTED'
                WHERE version_id = ? AND seq_no >= ? AND status = 'COMMITTED'
                """,
                (target_vid, first_hit_seq),
            )
            for bid in retracted_batches:
                self._conn.execute("DELETE FROM carb_idempotency WHERE batch_id = ?", (bid,))
                self._conn.execute(
                    "DELETE FROM carb_adopted_readings WHERE batch_id = ?",
                    (bid,),
                )
            restored_row = self._conn.execute(
                """
                SELECT * FROM carb_checkpoints
                WHERE version_id = ? AND status = 'COMMITTED'
                ORDER BY seq_no DESC LIMIT 1
                """,
                (target_vid,),
            ).fetchone()
            if restored_row is None:
                raise LedgerConflictError(f"cannot rollback version {target_vid}: seed snapshot missing")
            self._append_audit_in_tx(
                "SHARD_RETRACTED",
                shard_tag,
                target_vid,
                {"retracted": retracted_ids, "restored": str(restored_row["checkpoint_id"]), "reason": reason},
                now,
            )
        return RetractionResult(
            shard_tag=shard_tag,
            retracted_checkpoints=tuple(retracted_ids),
            restored_checkpoint=self._row_to_checkpoint(restored_row),
            reason=reason,
        )

    def record_quarantine(
        self,
        shard_tag: str,
        tower_no: str,
        version_id: str,
        reason_code: str,
        residual_score: float,
        action: str,
    ) -> QuarantineRecord:
        now = int(time.time())
        with self._write_tx():
            cur = self._conn.execute(
                """
                INSERT INTO carb_quarantine
                    (shard_tag, tower_no, version_id, reason_code, residual_score, action, recorded_ts)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (shard_tag, tower_no, version_id, reason_code, float(residual_score), action, now),
            )
            qid = int(cur.lastrowid)
            self._append_audit_in_tx(
                "SHARD_QUARANTINED",
                shard_tag,
                version_id,
                {"tower_no": tower_no, "reason_code": reason_code, "action": action},
                now,
            )
        return QuarantineRecord(
            quarantine_id=qid,
            shard_tag=shard_tag,
            tower_no=tower_no,
            version_id=version_id,
            reason_code=reason_code,
            residual_score=float(residual_score),
            action=action,
            recorded_ts=now,
        )

    def list_quarantine(self, limit: int = 50) -> list[QuarantineRecord]:
        rows = self._conn.execute(
            "SELECT * FROM carb_quarantine ORDER BY quarantine_id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        return [
            QuarantineRecord(
                quarantine_id=int(r["quarantine_id"]),
                shard_tag=str(r["shard_tag"]),
                tower_no=str(r["tower_no"]),
                version_id=str(r["version_id"]),
                reason_code=str(r["reason_code"]),
                residual_score=float(r["residual_score"]),
                action=str(r["action"]),
                recorded_ts=int(r["recorded_ts"]),
            )
            for r in rows
        ]

    def list_audit_events(self, limit: int = 50) -> list[AuditEvent]:
        rows = self._conn.execute(
            "SELECT * FROM carb_audit_log ORDER BY event_id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        return [
            AuditEvent(
                event_id=int(r["event_id"]),
                event_type=str(r["event_type"]),
                ref_id=str(r["ref_id"]),
                version_id=str(r["version_id"]),
                detail=json.loads(r["detail_json"]),
                event_ts=int(r["event_ts"]),
            )
            for r in rows
        ]

    def list_adopted_readings(
        self,
        batch_id: str | None = None,
        sample_uid: str | None = None,
    ) -> list[AdoptedReading]:
        clauses: list[str] = []
        params: list[Any] = []
        if batch_id is not None:
            clauses.append("batch_id = ?")
            params.append(batch_id)
        if sample_uid is not None:
            clauses.append("sample_uid = ?")
            params.append(sample_uid)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM carb_adopted_readings{where} ORDER BY row_id ASC",
            tuple(params),
        ).fetchall()
        return [self._row_to_adopted_reading(row) for row in rows]

    def get_adopted_reading(self, batch_id: str, sample_uid: str) -> AdoptedReading | None:
        row = self._conn.execute(
            """
            SELECT * FROM carb_adopted_readings
            WHERE batch_id = ? AND sample_uid = ?
            """,
            (batch_id, sample_uid),
        ).fetchone()
        return None if row is None else self._row_to_adopted_reading(row)

    def replace_adopted_reading(self, reading: AdoptedReading) -> None:
        """Prospectively overwrite one adopted reading; callers must never mutate receipts."""
        now = int(time.time())
        with self._write_tx():
            cur = self._conn.execute(
                "SELECT row_id FROM carb_adopted_readings WHERE batch_id = ? AND sample_uid = ?",
                (reading.batch_id, reading.sample_uid),
            ).fetchone()
            if cur is None:
                raise LookupError(
                    f"no adopted reading for sample {reading.sample_uid} in batch {reading.batch_id}"
                )
            self._conn.execute(
                """
                UPDATE carb_adopted_readings
                SET version_id = ?, tower_no = ?, sampled_ts = ?, payload_json = ?,
                    source = ?, gate_reason = ?, recorded_ts = ?
                WHERE batch_id = ? AND sample_uid = ?
                """,
                (
                    reading.version_id,
                    reading.tower_no,
                    int(reading.sampled_ts),
                    json.dumps(reading.to_sample_dict()),
                    reading.source,
                    reading.gate_reason,
                    now,
                    reading.batch_id,
                    reading.sample_uid,
                ),
            )
            self._append_audit_in_tx(
                "RETEST_ADOPTED",
                reading.sample_uid,
                reading.version_id,
                {"batch_id": reading.batch_id, "source": reading.source},
                now,
            )

    def record_retest_decision(
        self,
        sample_uid: str,
        batch_id: str,
        version_id: str,
        decision: str,
        basis_code: str,
        basis_detail: str,
        max_relative_delta: float,
        original_yield: float | None,
        retest_yield: float | None,
    ) -> RetestDecisionRecord:
        now = int(time.time())
        with self._write_tx():
            cur = self._conn.execute(
                """
                INSERT INTO carb_retest_decisions
                    (sample_uid, batch_id, version_id, decision, basis_code, basis_detail,
                     max_relative_delta, original_yield, retest_yield, recorded_ts)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sample_uid,
                    batch_id,
                    version_id,
                    decision,
                    basis_code,
                    basis_detail,
                    float(max_relative_delta),
                    None if original_yield is None else float(original_yield),
                    None if retest_yield is None else float(retest_yield),
                    now,
                ),
            )
            decision_id = int(cur.lastrowid)
            self._append_audit_in_tx(
                "RETEST_DECIDED",
                sample_uid,
                version_id,
                {
                    "batch_id": batch_id,
                    "decision": decision,
                    "basis_code": basis_code,
                    "max_relative_delta": float(max_relative_delta),
                },
                now,
            )
        return RetestDecisionRecord(
            decision_id=decision_id,
            sample_uid=sample_uid,
            batch_id=batch_id,
            version_id=version_id,
            decision=decision,
            basis_code=basis_code,
            basis_detail=basis_detail,
            max_relative_delta=float(max_relative_delta),
            original_yield=original_yield,
            retest_yield=retest_yield,
            recorded_ts=now,
        )

    def list_retest_decisions(self, limit: int = 50) -> list[RetestDecisionRecord]:
        rows = self._conn.execute(
            "SELECT * FROM carb_retest_decisions ORDER BY decision_id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        return [
            RetestDecisionRecord(
                decision_id=int(r["decision_id"]),
                sample_uid=str(r["sample_uid"]),
                batch_id=str(r["batch_id"]),
                version_id=str(r["version_id"]),
                decision=str(r["decision"]),
                basis_code=str(r["basis_code"]),
                basis_detail=str(r["basis_detail"]),
                max_relative_delta=float(r["max_relative_delta"]),
                original_yield=None if r["original_yield"] is None else float(r["original_yield"]),
                retest_yield=None if r["retest_yield"] is None else float(r["retest_yield"]),
                recorded_ts=int(r["recorded_ts"]),
            )
            for r in rows
        ]

    @staticmethod
    def _row_to_adopted_reading(row: sqlite3.Row) -> AdoptedReading:
        payload = json.loads(row["payload_json"])
        return AdoptedReading(
            batch_id=str(row["batch_id"]),
            version_id=str(row["version_id"]),
            sample_uid=str(row["sample_uid"]),
            tower_no=str(payload["tower_no"]),
            sampled_ts=int(payload["sampled_ts"]),
            kiln_co2_pct=float(payload["kiln_co2_pct"]),
            bottom_temp_c=float(payload["bottom_temp_c"]),
            titer_nd=float(payload["titer_nd"]),
            brine_flow_m3h=float(payload["brine_flow_m3h"]),
            observed_yield=float(payload["observed_yield"]),
            is_idle_pad=bool(payload["is_idle_pad"]),
            shard_tag=str(payload["shard_tag"]),
            source=str(row["source"]),
            gate_reason=str(row["gate_reason"]),
        )

    def _append_audit_in_tx(
        self,
        event_type: str,
        ref_id: str,
        version_id: str,
        detail: dict[str, Any],
        ts: int,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO carb_audit_log (event_type, ref_id, version_id, detail_json, event_ts)
            VALUES (?, ?, ?, ?, ?)
            """,
            (event_type, ref_id, version_id, json.dumps(detail), ts),
        )

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> CheckpointSnapshot:
        w = json.loads(row["weights_json"])
        tags = json.loads(row["shard_tags_json"])
        return CheckpointSnapshot(
            checkpoint_id=str(row["checkpoint_id"]),
            seq_no=int(row["seq_no"]),
            version_id=str(row["version_id"]),
            batch_id=str(row["batch_id"]),
            shard_tags=tuple(str(t) for t in tags),
            weights=(float(w[0]), float(w[1]), float(w[2])),
            bias=float(row["bias"]),
            samples_seen=int(row["samples_seen"]),
            status=str(row["status"]),
            parent_checkpoint_id=row["parent_checkpoint_id"],
            created_ts=int(row["created_ts"]),
        )
