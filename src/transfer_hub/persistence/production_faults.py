from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..feedback import METRIC_JOB_KIND, METRIC_WINDOWS
from ..models import Candidate, CandidateState, Creator, Prediction, utc_now


class ProductionFaultStoreMixin:
    def enqueue_job_with_production_limit(
        self,
        *,
        job_id: str,
        kind: str,
        payload: dict[str, Any],
        idempotency_key: str,
        queue_limit: int,
        priority: int = 0,
        max_attempts: int = 3,
        available_at: str | None = None,
        replace_selection_job_id: str = "",
    ) -> dict[str, Any] | None:
        """Atomically enqueue one global production queue occupant.

        Candidate DAG roots and campaign-selection jobs both consume one slot.
        A running selection can atomically exchange its slot for the selected
        candidate, preventing concurrent campaign ticks from exceeding the
        configured global limit.
        """

        if kind not in {
            "candidate.production",
            "candidate.production.dag",
            "candidate.production.audio_rework",
            "production.campaign.selection",
        }:
            raise ValueError("bounded production enqueue only accepts queue roots")
        normalized_limit = max(1, min(100, int(queue_limit)))
        now = utc_now()
        ready_at = available_at or now
        candidate_id = str(payload.get("candidate_id") or "")
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT * FROM jobs WHERE idempotency_key=?",
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                return self._job_row(existing)
            excluded_selection_id = replace_selection_job_id.strip()
            candidate_rows = connection.execute(
                """SELECT DISTINCT json_extract(payload,'$.candidate_id') AS candidate_id
                FROM jobs
                WHERE status IN ('queued','running')
                AND (kind='candidate.production'
                     OR kind LIKE 'candidate.production.%')
                AND COALESCE(json_extract(payload,'$.candidate_id'),'')<>''"""
            ).fetchall()
            active_candidate_ids = {
                str(row["candidate_id"] or "") for row in candidate_rows
            }
            active_selection_count = int(
                connection.execute(
                    """SELECT COUNT(*) AS count FROM jobs
                    WHERE kind='production.campaign.selection'
                    AND status IN ('queued','running')
                    AND id<>?""",
                    (excluded_selection_id,),
                ).fetchone()["count"]
            )
            occupies_new_slot = not candidate_id or (
                candidate_id not in active_candidate_ids
            )
            occupied = len(active_candidate_ids) + active_selection_count
            if occupies_new_slot and occupied >= normalized_limit:
                return None
            connection.execute(
                """INSERT INTO jobs(
                  id,kind,status,payload,result,priority,attempts,max_attempts,
                  available_at,idempotency_key,created_at,updated_at
                ) VALUES(?,?,'queued',?,'{}',?,0,?,?,?,?,?)""",
                (
                    job_id,
                    kind,
                    json.dumps(payload, ensure_ascii=False),
                    priority,
                    max_attempts,
                    ready_at,
                    idempotency_key,
                    now,
                    now,
                ),
            )
            self._add_job_event(
                connection,
                job_id,
                "queued",
                {
                    "kind": kind,
                    "production_queue_limit": normalized_limit,
                    "production_queue_occupied_before": occupied,
                    "replaced_selection_job_id": excluded_selection_id,
                },
            )
            row = connection.execute(
                "SELECT * FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
        return self._job_row(row)

    def production_queue_snapshot(self) -> dict[str, Any]:
            """Return the global queue occupancy used by the hard capacity gate."""

            with self.connect() as connection:
                candidate_rows = connection.execute(
                    """SELECT DISTINCT json_extract(payload,'$.candidate_id') AS candidate_id
                    FROM jobs
                    WHERE status IN ('queued','running')
                    AND (kind='candidate.production'
                         OR kind LIKE 'candidate.production.%')
                    AND COALESCE(json_extract(payload,'$.candidate_id'),'')<>''
                    ORDER BY candidate_id"""
                ).fetchall()
                selection_rows = connection.execute(
                    """SELECT id FROM jobs
                    WHERE kind='production.campaign.selection'
                    AND status IN ('queued','running') ORDER BY created_at"""
                ).fetchall()
            candidate_ids = [str(row["candidate_id"]) for row in candidate_rows]
            selection_job_ids = [str(row["id"]) for row in selection_rows]
            return {
                "count": len(candidate_ids) + len(selection_job_ids),
                "candidate_ids": candidate_ids,
                "selection_job_ids": selection_job_ids,
            }

    def _archive_production_fault(
            self,
            connection: sqlite3.Connection,
            failed_job: sqlite3.Row,
            *,
            error: str,
            now: str,
        ) -> bool:
            kind = str(failed_job["kind"] or "")
            payload = json.loads(failed_job["payload"] or "{}")
            candidate_id = str(payload.get("candidate_id") or "")
            if not candidate_id or not (
                kind == "candidate.production"
                or kind.startswith("candidate.production.")
            ):
                return False
            existing = connection.execute(
                "SELECT id,status FROM production_faults WHERE failed_job_id=?",
                (failed_job["id"],),
            ).fetchone()
            if existing is not None and existing["status"] == "open":
                return False
            candidate_row = connection.execute(
                "SELECT state,payload FROM candidates WHERE id=?",
                (candidate_id,),
            ).fetchone()
            candidate = (
                json.loads(candidate_row["payload"])
                if candidate_row is not None
                else {}
            )
            active_rows = connection.execute(
                """SELECT id,kind,status,attempts,max_attempts,last_error,
                created_at,updated_at FROM jobs
                WHERE id<>? AND status IN ('queued','running','blocked')
                AND (kind='candidate.production'
                     OR kind LIKE 'candidate.production.%')
                AND json_extract(payload,'$.candidate_id')=?""",
                (failed_job["id"], candidate_id),
            ).fetchall()
            cancelled_job_ids: list[str] = []
            for row in active_rows:
                connection.execute(
                    """UPDATE jobs SET status='cancelled',lease_owner='',
                    lease_until='',updated_at=? WHERE id=?""",
                    (now, row["id"]),
                )
                cancelled_job_ids.append(str(row["id"]))
                self._add_job_event(
                    connection,
                    str(row["id"]),
                    "archived_to_fault_library",
                    {
                        "failed_job_id": str(failed_job["id"]),
                        "failed_stage": str(payload.get("stage_id") or kind),
                    },
                )
            artifacts = [
                dict(row)
                for row in connection.execute(
                    """SELECT kind,path,metadata,created_at FROM artifacts
                    WHERE candidate_id=? ORDER BY created_at""",
                    (candidate_id,),
                )
            ]
            receipts = [
                dict(row)
                for row in connection.execute(
                    """SELECT stage,status,input_hash,payload,started_at,finished_at
                    FROM stage_receipts WHERE candidate_id=? ORDER BY id""",
                    (candidate_id,),
                )
            ]
            job_history = [
                dict(row)
                for row in connection.execute(
                    """SELECT id,kind,status,attempts,max_attempts,last_error,
                    created_at,updated_at FROM jobs
                    WHERE json_extract(payload,'$.candidate_id')=?
                    ORDER BY created_at""",
                    (candidate_id,),
                )
            ]
            failed_stage = str(payload.get("stage_id") or kind)
            fault_id = str(failed_job["id"])
            snapshot = {
                "protocol": "production-fault-snapshot-v1",
                "candidate": candidate,
                "candidate_state_before_fault": str(
                    candidate_row["state"] if candidate_row is not None else ""
                ),
                "failed_job": {
                    "id": str(failed_job["id"]),
                    "kind": kind,
                    "status": "dead",
                    "attempts": int(failed_job["attempts"] or 0),
                    "max_attempts": int(failed_job["max_attempts"] or 0),
                },
                "cancelled_job_ids": cancelled_job_ids,
                "artifacts": artifacts,
                "stage_receipts": receipts,
                "job_history": job_history,
            }
            if existing is None:
                connection.execute(
                    """INSERT INTO production_faults(
                    id,candidate_id,campaign_id,campaign_round,dag_job_id,
                    failed_job_id,failed_stage,error,status,snapshot,created_at,updated_at
                    ) VALUES(?,?,?,?,?,?,?,?, 'open',?,?,?)""",
                    (
                        fault_id,
                        candidate_id,
                        str(payload.get("campaign_id") or ""),
                        int(payload.get("campaign_round") or 0),
                        str(payload.get("dag_job_id") or ""),
                        str(failed_job["id"]),
                        failed_stage,
                        error[-3000:],
                        json.dumps(snapshot, ensure_ascii=False),
                        now,
                        now,
                    ),
                )
            else:
                connection.execute(
                    """UPDATE production_faults SET failed_stage=?,error=?,
                    status='open',snapshot=?,updated_at=?,resolved_at=''
                    WHERE id=?""",
                    (
                        failed_stage,
                        error[-3000:],
                        json.dumps(snapshot, ensure_ascii=False),
                        now,
                        fault_id,
                    ),
                )
            if candidate_row is not None:
                metadata = dict(candidate.get("metadata") or {})
                metadata["production_fault"] = {
                    "id": fault_id,
                    "status": "open",
                    "failed_stage": failed_stage,
                    "failed_job_id": str(failed_job["id"]),
                    "error": error[-1000:],
                    "archived_at": now,
                }
                candidate["metadata"] = metadata
                candidate["state"] = CandidateState.FAILED.value
                connection.execute(
                    "UPDATE candidates SET state=?,payload=? WHERE id=?",
                    (
                        CandidateState.FAILED.value,
                        json.dumps(candidate, ensure_ascii=False),
                        candidate_id,
                    ),
                )
            self._add_job_event(
                connection,
                str(failed_job["id"]),
                "production_fault_archived",
                {
                    "fault_id": fault_id,
                    "candidate_id": candidate_id,
                    "failed_stage": failed_stage,
                    "cancelled_job_count": len(cancelled_job_ids),
                },
            )
            return True

    def archive_existing_production_faults(self) -> dict[str, Any]:
            """Backfill terminal production failures into the fault library."""

            now = utc_now()
            archived: list[str] = []
            with self.connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                rows = connection.execute(
                    """SELECT * FROM jobs WHERE status='dead'
                    AND (kind='candidate.production'
                         OR kind LIKE 'candidate.production.%')
                    AND COALESCE(json_extract(payload,'$.candidate_id'),'')<>''
                    ORDER BY updated_at"""
                ).fetchall()
                for row in rows:
                    if self._archive_production_fault(
                        connection,
                        row,
                        error=str(row["last_error"] or "terminal production failure"),
                        now=now,
                    ):
                        archived.append(str(row["id"]))
            return {
                "archived_count": len(archived),
                "fault_ids": archived,
                "queue": self.production_queue_snapshot(),
            }

    def list_production_faults(
            self, status: str | None = None, limit: int = 100
        ) -> list[dict[str, Any]]:
            query = "SELECT * FROM production_faults"
            params: list[Any] = []
            if status:
                query += " WHERE status=?"
                params.append(status)
            query += " ORDER BY updated_at DESC LIMIT ?"
            params.append(max(1, min(int(limit), 500)))
            with self.connect() as connection:
                rows = connection.execute(query, tuple(params)).fetchall()
            result: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["snapshot"] = json.loads(item["snapshot"] or "{}")
                result.append(item)
            return result

    def retry_production_fault(
            self, fault_id: str, *, queue_limit: int = 8
        ) -> dict[str, Any]:
            now = utc_now()
            with self.connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                fault = connection.execute(
                    "SELECT * FROM production_faults WHERE id=?", (fault_id,)
                ).fetchone()
                if fault is None:
                    raise KeyError(f"production fault not found: {fault_id}")
                if fault["status"] not in {"open", "retrying"}:
                    raise ValueError(
                        f"production fault cannot be retried from status={fault['status']}"
                    )
                active_candidate_ids = {
                    str(row["candidate_id"] or "")
                    for row in connection.execute(
                        """SELECT DISTINCT json_extract(payload,'$.candidate_id') AS candidate_id
                        FROM jobs WHERE status IN ('queued','running')
                        AND (kind='candidate.production'
                             OR kind LIKE 'candidate.production.%')
                        AND COALESCE(json_extract(payload,'$.candidate_id'),'')<>''"""
                    )
                }
                active_selection_count = int(
                    connection.execute(
                        """SELECT COUNT(*) AS count FROM jobs
                        WHERE kind='production.campaign.selection'
                        AND status IN ('queued','running')"""
                    ).fetchone()["count"]
                )
                occupied = len(active_candidate_ids) + active_selection_count
                normalized_limit = max(1, min(100, int(queue_limit)))
                if (
                    str(fault["candidate_id"]) not in active_candidate_ids
                    and occupied >= normalized_limit
                ):
                    raise ValueError(
                        f"global production queue is full: {occupied}/{normalized_limit}"
                    )
                snapshot = json.loads(fault["snapshot"] or "{}")
                failed_job_id = str(fault["failed_job_id"])
                connection.execute(
                    """UPDATE jobs SET status='queued',attempts=0,available_at=?,
                    lease_owner='',lease_until='',last_error='',updated_at=?
                    WHERE id=?""",
                    (now, now, failed_job_id),
                )
                restored_ids = [failed_job_id]
                for job_id in snapshot.get("cancelled_job_ids") or []:
                    cursor = connection.execute(
                        """UPDATE jobs SET status='queued',attempts=0,available_at=?,
                        lease_owner='',lease_until='',last_error='',updated_at=?
                        WHERE id=? AND status='cancelled'""",
                        (now, now, str(job_id)),
                    )
                    if cursor.rowcount:
                        restored_ids.append(str(job_id))
                candidate_row = connection.execute(
                    "SELECT payload FROM candidates WHERE id=?",
                    (fault["candidate_id"],),
                ).fetchone()
                if candidate_row is not None:
                    candidate = json.loads(candidate_row["payload"])
                    metadata = dict(candidate.get("metadata") or {})
                    production_fault = dict(metadata.get("production_fault") or {})
                    production_fault.update({"status": "retrying", "retried_at": now})
                    metadata["production_fault"] = production_fault
                    candidate["metadata"] = metadata
                    restored_state = str(
                        snapshot.get("candidate_state_before_fault") or "approved"
                    )
                    candidate["state"] = restored_state
                    connection.execute(
                        "UPDATE candidates SET state=?,payload=? WHERE id=?",
                        (
                            restored_state,
                            json.dumps(candidate, ensure_ascii=False),
                            fault["candidate_id"],
                        ),
                    )
                connection.execute(
                    """UPDATE production_faults SET status='retrying',updated_at=?
                    WHERE id=?""",
                    (now, fault_id),
                )
                self._add_job_event(
                    connection,
                    failed_job_id,
                    "production_fault_retried",
                    {"fault_id": fault_id, "restored_job_ids": restored_ids},
                )
            return {
                "fault_id": fault_id,
                "candidate_id": str(fault["candidate_id"]),
                "status": "retrying",
                "restored_job_ids": restored_ids,
            }
