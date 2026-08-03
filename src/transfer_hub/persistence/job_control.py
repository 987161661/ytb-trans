from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..feedback import METRIC_JOB_KIND, METRIC_WINDOWS
from ..models import Candidate, CandidateState, Creator, Prediction, utc_now


class JobControlStoreMixin:
    def enqueue_job(
        self,
        *,
        job_id: str,
        kind: str,
        payload: dict[str, Any],
        idempotency_key: str,
        priority: int = 0,
        max_attempts: int = 3,
        available_at: str | None = None,
        depends_on: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        now = utc_now()
        ready_at = available_at or now
        with self.connect() as connection:
            connection.execute(
                """INSERT OR IGNORE INTO jobs(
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
            row = connection.execute(
                "SELECT * FROM jobs WHERE idempotency_key=?", (idempotency_key,)
            ).fetchone()
            actual_job_id = str(row["id"])
            for dependency_job_id in dict.fromkeys(depends_on):
                if dependency_job_id == actual_job_id:
                    raise ValueError("a job cannot depend on itself")
                dependency = connection.execute(
                    "SELECT id FROM jobs WHERE id=?", (dependency_job_id,)
                ).fetchone()
                if dependency is None:
                    raise KeyError(
                        f"dependency job not found: {dependency_job_id}"
                    )
                cycle = connection.execute(
                    """WITH RECURSIVE ancestors(id) AS (
                      SELECT dependency_job_id FROM job_dependencies
                      WHERE job_id=?
                      UNION
                      SELECT link.dependency_job_id
                      FROM job_dependencies AS link
                      JOIN ancestors ON link.job_id=ancestors.id
                    )
                    SELECT 1 FROM ancestors WHERE id=? LIMIT 1""",
                    (dependency_job_id, actual_job_id),
                ).fetchone()
                if cycle is not None:
                    raise ValueError("job dependency cycle detected")
                connection.execute(
                    """INSERT OR IGNORE INTO job_dependencies(
                    job_id,dependency_job_id,created_at
                    ) VALUES(?,?,?)""",
                    (actual_job_id, dependency_job_id, now),
                )
            if row["id"] == job_id:
                self._add_job_event(
                    connection,
                    job_id,
                    "queued",
                    {"kind": kind, "depends_on": list(depends_on)},
                )
        return self._job_row(row)

    def get_job(self, job_id: str) -> dict[str, Any]:
            with self.connect() as connection:
                row = connection.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if not row:
                raise KeyError(f"job not found: {job_id}")
            return self._job_row(row)

    def list_jobs(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
            query, params = "SELECT * FROM jobs", []
            if status:
                query += " WHERE status=?"
                params.append(status)
            query += " ORDER BY created_at DESC LIMIT ?"
            params.append(max(1, min(limit, 500)))
            with self.connect() as connection:
                return [self._job_row(row) for row in connection.execute(query, params)]

    def production_control(self) -> dict[str, Any]:
            with self.connect() as connection:
                row = connection.execute(
                    "SELECT value,updated_at FROM runtime_controls WHERE key='production_paused'"
                ).fetchone()
            return {
                "paused": bool(row and row["value"] == "1"),
                "updated_at": row["updated_at"] if row else "",
            }

    def set_production_paused(self, paused: bool) -> dict[str, Any]:
            now = utc_now()
            with self.connect() as connection:
                connection.execute(
                    """INSERT INTO runtime_controls(key,value,updated_at) VALUES('production_paused',?,?)
                    ON CONFLICT(key) DO UPDATE SET value=excluded.value,updated_at=excluded.updated_at""",
                    ("1" if paused else "0", now),
                )
            return {"paused": bool(paused), "updated_at": now}

    def localization_engine_control(self, fallback: str) -> dict[str, Any]:
            with self.connect() as connection:
                row = connection.execute(
                    "SELECT value,updated_at FROM runtime_controls "
                    "WHERE key='localization_default_engine'"
                ).fetchone()
            persisted = str(row["value"] if row else "").strip().lower()
            configured = (
                fallback.strip().lower()
                if fallback.strip().lower() in {"youtome", "youdub"}
                else "youtome"
            )
            persisted_supported = persisted in {"youtome", "youdub"}
            engine_id = persisted if persisted_supported else configured
            return {
                "engine_id": engine_id,
                "source": "runtime" if persisted_supported else "configuration",
                "updated_at": row["updated_at"] if row else "",
            }

    def set_localization_default_engine(self, engine_id: str) -> dict[str, Any]:
            selected = engine_id.strip().lower()
            if selected not in {"youtome", "youdub"}:
                raise ValueError(
                    "default localization engine must be 'youtome' or 'youdub'"
                )
            now = utc_now()
            with self.connect() as connection:
                connection.execute(
                    """INSERT INTO runtime_controls(key,value,updated_at)
                    VALUES('localization_default_engine',?,?)
                    ON CONFLICT(key) DO UPDATE SET
                      value=excluded.value,updated_at=excluded.updated_at""",
                    (selected, now),
                )
            return {
                "engine_id": selected,
                "source": "runtime",
                "updated_at": now,
            }

    def clear_production_pipeline(self) -> dict[str, Any]:
            """Pause dispatch and cancel every active production orchestration job."""
            now = utc_now()
            with self.connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    """INSERT INTO runtime_controls(key,value,updated_at) VALUES('production_paused','1',?)
                    ON CONFLICT(key) DO UPDATE SET value='1',updated_at=excluded.updated_at""",
                    (now,),
                )
                rows = connection.execute(
                    """SELECT id,status FROM jobs
                    WHERE status IN ('queued','running','blocked')
                    AND (kind='production.campaign' OR kind LIKE 'production.campaign.%'
                         OR kind='candidate.production'
                         OR kind LIKE 'candidate.production.%')"""
                ).fetchall()
                for row in rows:
                    connection.execute(
                        """UPDATE jobs SET status='cancelled',lease_owner='',lease_until='',updated_at=?
                        WHERE id=?""",
                        (now, row["id"]),
                    )
                    self._add_job_event(
                        connection,
                        row["id"],
                        "pipeline_cleared",
                        {"previous_status": row["status"]},
                    )
            return {
                "paused": True,
                "updated_at": now,
                "cancelled_count": len(rows),
                "cancelled_job_ids": [row["id"] for row in rows],
            }
