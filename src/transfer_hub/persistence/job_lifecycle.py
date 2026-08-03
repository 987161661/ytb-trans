from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..feedback import METRIC_JOB_KIND, METRIC_WINDOWS
from ..models import Candidate, CandidateState, Creator, Prediction, utc_now


class JobLifecycleStoreMixin:
    def complete_job(
        self,
        job_id: str,
        result: dict[str, Any],
        *,
        worker_id: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        with self.connect() as connection:
            query = """UPDATE jobs SET status='succeeded',result=?,lease_owner='',
                lease_until='',last_error='',updated_at=? WHERE id=?"""
            params: tuple[Any, ...] = (
                json.dumps(result, ensure_ascii=False),
                now,
                job_id,
            )
            if worker_id is not None:
                query += " AND status='running' AND lease_owner=?"
                params += (worker_id,)
            cursor = connection.execute(
                query,
                params,
            )
            if cursor.rowcount == 1:
                self._add_job_event(connection, job_id, "succeeded", result)
                completed_row = connection.execute(
                    "SELECT kind,payload FROM jobs WHERE id=?", (job_id,)
                ).fetchone()
                if (
                    completed_row is not None
                    and completed_row["kind"]
                    == "candidate.production.stage.publish"
                ):
                    completed_payload = json.loads(
                        completed_row["payload"] or "{}"
                    )
                    candidate_id = str(
                        completed_payload.get("candidate_id") or ""
                    )
                    connection.execute(
                        """UPDATE production_faults SET status='resolved',
                        updated_at=?,resolved_at=?
                        WHERE candidate_id=? AND status='retrying'""",
                        (now, now, candidate_id),
                    )
            elif worker_id is not None:
                self._add_job_event(
                    connection,
                    job_id,
                    "completion_discarded",
                    {"worker_id": worker_id, "reason": "lease ownership lost"},
                )
        return self.get_job(job_id)

    def fail_job(
            self,
            job_id: str,
            error: str,
            *,
            retryable: bool,
            delay_seconds: int,
            worker_id: str | None = None,
        ) -> dict[str, Any]:
            from datetime import datetime, timedelta, timezone

            job = self.get_job(job_id)
            if (
                worker_id is not None
                and (job["status"] != "running" or job["lease_owner"] != worker_id)
            ):
                with self.connect() as connection:
                    self._add_job_event(
                        connection,
                        job_id,
                        "failure_discarded",
                        {"worker_id": worker_id, "reason": "lease ownership lost"},
                    )
                return self.get_job(job_id)
            retry = retryable and job["attempts"] < job["max_attempts"]
            now_dt = datetime.now(timezone.utc)
            status = "queued" if retry else "dead"
            available = (now_dt + timedelta(seconds=delay_seconds)).isoformat()
            with self.connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                query = """UPDATE jobs SET status=?,available_at=?,lease_owner='',
                    lease_until='',last_error=?,updated_at=? WHERE id=?"""
                params: tuple[Any, ...] = (
                    status,
                    available,
                    error[-3000:],
                    now_dt.isoformat(),
                    job_id,
                )
                if worker_id is not None:
                    query += " AND status='running' AND lease_owner=?"
                    params += (worker_id,)
                cursor = connection.execute(query, params)
                if cursor.rowcount == 1:
                    self._add_job_event(
                        connection,
                        job_id,
                        "retry_scheduled" if retry else "dead",
                        {
                            "error": error[-3000:],
                            "delay_seconds": delay_seconds if retry else 0,
                        },
                    )
                    if not retry:
                        failed_row = connection.execute(
                            "SELECT * FROM jobs WHERE id=?", (job_id,)
                        ).fetchone()
                        self._archive_production_fault(
                            connection,
                            failed_row,
                            error=error,
                            now=now_dt.isoformat(),
                        )
                elif worker_id is not None:
                    self._add_job_event(
                        connection,
                        job_id,
                        "failure_discarded",
                        {"worker_id": worker_id, "reason": "lease ownership lost"},
                    )
            return self.get_job(job_id)

    def defer_job(
            self,
            job_id: str,
            error: str,
            *,
            delay_seconds: int,
            worker_id: str,
        ) -> dict[str, Any]:
            if delay_seconds < 1 or delay_seconds > 6 * 60 * 60:
                raise ValueError("delay_seconds must be between 1 and 21600")
            now_dt = datetime.now(timezone.utc)
            available_at = (
                now_dt + timedelta(seconds=delay_seconds)
            ).isoformat()
            with self.connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT status,lease_owner FROM jobs WHERE id=?", (job_id,)
                ).fetchone()
                if not row:
                    raise KeyError(f"job not found: {job_id}")
                if row["status"] != "running" or row["lease_owner"] != worker_id:
                    self._add_job_event(
                        connection,
                        job_id,
                        "deferral_discarded",
                        {"worker_id": worker_id, "reason": "lease ownership lost"},
                    )
                    return self.get_job(job_id)
                connection.execute(
                    """UPDATE jobs SET status='queued',
                    attempts=CASE WHEN attempts>0 THEN attempts-1 ELSE 0 END,
                    available_at=?,lease_owner='',lease_until='',last_error=?,
                    updated_at=? WHERE id=?""",
                    (
                        available_at,
                        error[-3000:],
                        now_dt.isoformat(),
                        job_id,
                    ),
                )
                self._add_job_event(
                    connection,
                    job_id,
                    "deferred",
                    {
                        "error": error[-3000:],
                        "delay_seconds": delay_seconds,
                    },
                )
            return self.get_job(job_id)

    def retry_job(self, job_id: str, delay_seconds: int = 0) -> dict[str, Any]:
            if delay_seconds < 0 or delay_seconds > 6 * 60 * 60:
                raise ValueError("delay_seconds must be between 0 and 21600")
            now_dt = datetime.now(timezone.utc)
            now = now_dt.isoformat()
            available_at = (
                now_dt + timedelta(seconds=delay_seconds)
            ).isoformat()
            with self.connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT * FROM jobs WHERE id=?", (job_id,)
                ).fetchone()
                if not row:
                    raise KeyError(f"job not found: {job_id}")
                if row["status"] not in {"dead", "cancelled", "blocked"}:
                    raise ValueError(
                        f"job cannot be retried from status={row['status']}"
                    )
                connection.execute(
                    """UPDATE jobs SET status='queued',attempts=0,available_at=?,
                    lease_owner='',lease_until='',last_error='',updated_at=? WHERE id=?""",
                    (available_at, now, job_id),
                )
                self._add_job_event(
                    connection,
                    job_id,
                    "manually_retried",
                    {"delay_seconds": delay_seconds},
                )
                self._unblock_job_descendants(connection, job_id, now)
            return self.get_job(job_id)

    def cancel_job(self, job_id: str) -> dict[str, Any]:
            with self.connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT * FROM jobs WHERE id=?", (job_id,)
                ).fetchone()
                if not row:
                    raise KeyError(f"job not found: {job_id}")
                if row["status"] not in {
                    "queued",
                    "running",
                    "dead",
                    "blocked",
                }:
                    raise ValueError(
                        f"job cannot be cancelled from status={row['status']}"
                    )
                connection.execute(
                    """UPDATE jobs SET status='cancelled',lease_owner='',lease_until='',
                    updated_at=? WHERE id=?""",
                    (utc_now(), job_id),
                )
                self._add_job_event(
                    connection,
                    job_id,
                    "cancelled",
                    {"previous_status": row["status"]},
                )
            return self.get_job(job_id)

    def job_events(self, job_id: str) -> list[dict[str, Any]]:
            with self.connect() as connection:
                rows = connection.execute(
                    "SELECT event,payload,created_at FROM job_events WHERE job_id=? ORDER BY id",
                    (job_id,),
                ).fetchall()
            return [
                {
                    "event": row["event"],
                    "payload": json.loads(row["payload"]),
                    "created_at": row["created_at"],
                }
                for row in rows
            ]

    def job_dependencies(self, job_id: str) -> list[dict[str, Any]]:
            with self.connect() as connection:
                rows = connection.execute(
                    """SELECT dependency.id,dependency.kind,dependency.status,
                    dependency.updated_at
                    FROM job_dependencies AS link
                    JOIN jobs AS dependency ON dependency.id=link.dependency_job_id
                    WHERE link.job_id=? ORDER BY link.created_at,dependency.id""",
                    (job_id,),
                ).fetchall()
            return [dict(row) for row in rows]

    def add_job_stage_event(
            self,
            job_id: str,
            stage: str,
            status: str,
            payload: dict[str, Any] | None = None,
        ) -> None:
            normalized = "running" if status == "started" else status
            if normalized not in {
                "running",
                "succeeded",
                "failed",
                "deferred",
            }:
                raise ValueError(f"unsupported job stage status: {status}")
            with self.connect() as connection:
                self._add_job_event(
                    connection,
                    job_id,
                    f"stage_{normalized}",
                    {
                        **(payload or {}),
                        "stage": stage,
                        "status": normalized,
                    },
                )

    def job_receipt(self, job_id: str) -> dict[str, Any]:
            """Return a self-contained operational receipt for one job run."""
            from datetime import datetime

            job = self.get_job(job_id)
            events = self.job_events(job_id)
            started = [event for event in events if event["event"] == "started"]
            retries = [
                event for event in events if event["event"] == "retry_scheduled"
            ]
            try:
                elapsed_seconds = max(
                    0.0,
                    (
                        datetime.fromisoformat(job["updated_at"])
                        - datetime.fromisoformat(job["created_at"])
                    ).total_seconds(),
                )
            except (TypeError, ValueError):
                elapsed_seconds = None
            return {
                "job": job,
                "dependencies": self.job_dependencies(job_id),
                "summary": {
                    "attempts_started": len(started),
                    "retries_scheduled": len(retries),
                    "heartbeats": sum(
                        event["event"] == "heartbeat" for event in events
                    ),
                    "elapsed_seconds": elapsed_seconds,
                    "terminal": job["status"]
                    in {"succeeded", "dead", "cancelled", "blocked"},
                },
                "events": events,
            }

    def job_metrics(self, now: str | None = None) -> dict[str, Any]:
            """Aggregate queue health without exposing job payloads."""
            from datetime import datetime, timedelta, timezone

            now_value = now or utc_now()
            cutoff = (
                datetime.now(timezone.utc) - timedelta(hours=24)
            ).isoformat()
            with self.connect() as connection:
                status_rows = connection.execute(
                    "SELECT status,COUNT(*) AS count FROM jobs GROUP BY status"
                ).fetchall()
                totals = connection.execute(
                    """SELECT COUNT(*) AS total,COALESCE(SUM(attempts),0) AS attempts
                    FROM jobs"""
                ).fetchone()
                queued = connection.execute(
                    """SELECT
                    SUM(CASE WHEN child.available_at<=? AND NOT EXISTS (
                      SELECT 1 FROM job_dependencies AS link
                      JOIN jobs AS dependency ON dependency.id=link.dependency_job_id
                      WHERE link.job_id=child.id AND dependency.status<>'succeeded'
                    ) THEN 1 ELSE 0 END) AS ready,
                    SUM(CASE WHEN child.available_at>? THEN 1 ELSE 0 END) AS delayed,
                    SUM(CASE WHEN child.available_at<=? AND EXISTS (
                      SELECT 1 FROM job_dependencies AS link
                      JOIN jobs AS dependency ON dependency.id=link.dependency_job_id
                      WHERE link.job_id=child.id AND dependency.status<>'succeeded'
                    ) THEN 1 ELSE 0 END) AS waiting_dependencies
                    FROM jobs AS child WHERE child.status='queued'""",
                    (now_value, now_value, now_value),
                ).fetchone()
                expired = connection.execute(
                    """SELECT COUNT(*) AS count FROM jobs
                    WHERE status='running' AND lease_until<>'' AND lease_until<?""",
                    (now_value,),
                ).fetchone()
                recent = connection.execute(
                    """SELECT status,COUNT(*) AS count FROM jobs
                    WHERE updated_at>=? AND status IN ('succeeded','dead')
                    GROUP BY status""",
                    (cutoff,),
                ).fetchall()
                retries = connection.execute(
                    "SELECT COUNT(*) AS count FROM job_events WHERE event='retry_scheduled'"
                ).fetchone()
            by_status = {row["status"]: row["count"] for row in status_rows}
            recent_by_status = {row["status"]: row["count"] for row in recent}
            return {
                "generated_at": now_value,
                "total": totals["total"],
                "by_status": by_status,
                "attempts_total": totals["attempts"],
                "queued_ready": queued["ready"] or 0,
                "queued_delayed": queued["delayed"] or 0,
                "queued_waiting_dependencies": (
                    queued["waiting_dependencies"] or 0
                ),
                "running_expired": expired["count"],
                "retries_scheduled": retries["count"],
                "completed_last_24h": {
                    "succeeded": recent_by_status.get("succeeded", 0),
                    "dead": recent_by_status.get("dead", 0),
                },
            }

    @staticmethod
    def _unblock_job_descendants(
            connection: sqlite3.Connection, job_id: str, now: str
        ) -> None:
            frontier = [job_id]
            seen: set[str] = set()
            while frontier:
                dependency_job_id = frontier.pop()
                if dependency_job_id in seen:
                    continue
                seen.add(dependency_job_id)
                rows = connection.execute(
                    """SELECT child.id FROM job_dependencies AS link
                    JOIN jobs AS child ON child.id=link.job_id
                    WHERE link.dependency_job_id=?""",
                    (dependency_job_id,),
                ).fetchall()
                for row in rows:
                    child_job_id = str(row["id"])
                    cursor = connection.execute(
                        """UPDATE jobs SET status='queued',last_error='',
                        available_at=?,updated_at=?
                        WHERE id=? AND status='blocked'""",
                        (now, now, child_job_id),
                    )
                    if cursor.rowcount == 1:
                        JobLifecycleStoreMixin._add_job_event(
                            connection,
                            child_job_id,
                            "dependency_unblocked",
                            {"retried_dependency_job_id": job_id},
                        )
                    frontier.append(child_job_id)

    @staticmethod
    def _job_row(row: sqlite3.Row) -> dict[str, Any]:
            data = dict(row)
            data["payload"] = json.loads(data["payload"])
            data["result"] = json.loads(data["result"])
            return data

    @staticmethod
    def _add_job_event(
            connection: sqlite3.Connection,
            job_id: str,
            event: str,
            payload: dict[str, Any],
        ) -> None:
            connection.execute(
                "INSERT INTO job_events(job_id,event,payload,created_at) VALUES(?,?,?,?)",
                (job_id, event, json.dumps(payload, ensure_ascii=False), utc_now()),
            )
