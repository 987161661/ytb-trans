from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..feedback import METRIC_JOB_KIND, METRIC_WINDOWS
from ..models import Candidate, CandidateState, Creator, Prediction, utc_now


class LocalizationStoreMixin:
    def save_artifact(
        self, candidate_id: str, kind: str, path: Path, metadata: dict[str, Any] | None = None
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO artifacts(candidate_id,kind,path,metadata,created_at)
                VALUES(?,?,?,?,?)
                ON CONFLICT(candidate_id,kind) DO UPDATE SET
                  path=excluded.path, metadata=excluded.metadata, created_at=excluded.created_at""",
                (
                    candidate_id,
                    kind,
                    str(path),
                    json.dumps(metadata or {}, ensure_ascii=False),
                    utc_now(),
                ),
            )

    def artifacts(self, candidate_id: str) -> dict[str, str]:
            with self.connect() as connection:
                rows = connection.execute(
                    "SELECT kind,path FROM artifacts WHERE candidate_id=?", (candidate_id,)
                ).fetchall()
            return {row["kind"]: row["path"] for row in rows}

    def create_localization_run(
            self,
            *,
            run_id: str,
            candidate_id: str,
            job_id: str,
            engine_id: str,
            engine_version: str,
            profile: str,
            idempotency_key: str,
            input_hash: str,
            configuration_fingerprint: str,
            quality_gate_version: str,
            request: dict[str, Any],
        ) -> dict[str, Any]:
            now = utc_now()
            with self.connect() as connection:
                connection.execute(
                    """INSERT OR IGNORE INTO localization_runs(
                      id,candidate_id,job_id,engine_id,engine_version,profile,status,
                      idempotency_key,input_hash,configuration_fingerprint,
                      quality_gate_version,request,created_at,updated_at
                    ) VALUES(?,?,?,?,?,?,'pending',?,?,?,?,?,?,?)""",
                    (
                        run_id,
                        candidate_id,
                        job_id,
                        engine_id,
                        engine_version,
                        profile,
                        idempotency_key,
                        input_hash,
                        configuration_fingerprint,
                        quality_gate_version,
                        json.dumps(request, ensure_ascii=False, sort_keys=True),
                        now,
                        now,
                    ),
                )
                row = connection.execute(
                    "SELECT * FROM localization_runs WHERE idempotency_key=?",
                    (idempotency_key,),
                ).fetchone()
            if row is None:
                raise RuntimeError("localization run was not persisted")
            return self._localization_run_row(row)

    def get_localization_run(self, run_id: str) -> dict[str, Any]:
            with self.connect() as connection:
                row = connection.execute(
                    "SELECT * FROM localization_runs WHERE id=?", (run_id,)
                ).fetchone()
            if row is None:
                raise KeyError(f"localization run not found: {run_id}")
            return self._localization_run_row(row)

    def update_localization_run(
            self,
            run_id: str,
            *,
            status: str | None = None,
            external_run_id: str | None = None,
            checkpoint: dict[str, Any] | None = None,
            result: dict[str, Any] | None = None,
            last_error: str | None = None,
        ) -> dict[str, Any]:
            changes: dict[str, Any] = {"updated_at": utc_now()}
            if status is not None:
                changes["status"] = status
            if external_run_id is not None:
                changes["external_run_id"] = external_run_id
            if checkpoint is not None:
                changes["checkpoint"] = json.dumps(
                    checkpoint, ensure_ascii=False, sort_keys=True
                )
            if result is not None:
                changes["result"] = json.dumps(result, ensure_ascii=False, sort_keys=True)
            if last_error is not None:
                changes["last_error"] = last_error[-4000:]
            assignments = ", ".join(f"{key}=?" for key in changes)
            with self.connect() as connection:
                cursor = connection.execute(
                    f"UPDATE localization_runs SET {assignments} WHERE id=?",
                    (*changes.values(), run_id),
                )
                if not cursor.rowcount:
                    raise KeyError(f"localization run not found: {run_id}")
                row = connection.execute(
                    "SELECT * FROM localization_runs WHERE id=?", (run_id,)
                ).fetchone()
            return self._localization_run_row(row)

    def save_artifact_version(
            self,
            *,
            artifact_id: str,
            candidate_id: str,
            run_id: str,
            kind: str,
            path: Path,
            sha256: str,
            schema_version: str,
            metadata: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            with self.connect() as connection:
                connection.execute(
                    """INSERT INTO artifact_versions(
                      id,candidate_id,run_id,kind,path,sha256,schema_version,
                      metadata,created_at
                    ) VALUES(?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(run_id,kind) DO UPDATE SET
                      path=excluded.path,sha256=excluded.sha256,
                      schema_version=excluded.schema_version,
                      metadata=excluded.metadata,created_at=excluded.created_at""",
                    (
                        artifact_id,
                        candidate_id,
                        run_id,
                        kind,
                        str(path),
                        sha256,
                        schema_version,
                        json.dumps(metadata or {}, ensure_ascii=False, sort_keys=True),
                        utc_now(),
                    ),
                )
                row = connection.execute(
                    "SELECT * FROM artifact_versions WHERE run_id=? AND kind=?",
                    (run_id, kind),
                ).fetchone()
            return self._artifact_version_row(row)

    def list_artifact_versions(self, run_id: str) -> list[dict[str, Any]]:
            with self.connect() as connection:
                rows = connection.execute(
                    """SELECT * FROM artifact_versions WHERE run_id=?
                    ORDER BY created_at,id""",
                    (run_id,),
                ).fetchall()
            return [self._artifact_version_row(row) for row in rows]

    def promote_artifact_version(self, artifact_id: str) -> dict[str, Any]:
            promoted_at = utc_now()
            with self.connect() as connection:
                row = connection.execute(
                    "SELECT * FROM artifact_versions WHERE id=?", (artifact_id,)
                ).fetchone()
                if row is None:
                    raise KeyError(f"artifact version not found: {artifact_id}")
                connection.execute(
                    """INSERT INTO artifacts(candidate_id,kind,path,metadata,created_at)
                    VALUES(?,?,?,?,?)
                    ON CONFLICT(candidate_id,kind) DO UPDATE SET
                      path=excluded.path,metadata=excluded.metadata,
                      created_at=excluded.created_at""",
                    (
                        row["candidate_id"],
                        row["kind"],
                        row["path"],
                        row["metadata"],
                        promoted_at,
                    ),
                )
                connection.execute(
                    "UPDATE artifact_versions SET promoted_at=? WHERE id=?",
                    (promoted_at, artifact_id),
                )
                promoted = connection.execute(
                    "SELECT * FROM artifact_versions WHERE id=?", (artifact_id,)
                ).fetchone()
            return self._artifact_version_row(promoted)

    def add_receipt(
            self,
            candidate_id: str,
            stage: str,
            status: str,
            input_hash: str,
            payload: dict[str, Any],
            started_at: str,
        ) -> None:
            with self.connect() as connection:
                connection.execute(
                    """INSERT INTO stage_receipts(
                      candidate_id,stage,status,input_hash,payload,started_at,finished_at
                    ) VALUES(?,?,?,?,?,?,?)""",
                    (
                        candidate_id,
                        stage,
                        status,
                        input_hash,
                        json.dumps(payload, ensure_ascii=False),
                        started_at,
                        utc_now(),
                    ),
                )

    def list_stage_receipts(self, limit: int = 200) -> list[dict[str, Any]]:
            with self.connect() as connection:
                rows = connection.execute(
                    """SELECT id,candidate_id,stage,status,input_hash,payload,
                    started_at,finished_at FROM stage_receipts
                    ORDER BY id DESC LIMIT ?""",
                    (max(1, min(limit, 1000)),),
                ).fetchall()
            return [
                {
                    "id": row["id"],
                    "candidate_id": row["candidate_id"],
                    "stage": row["stage"],
                    "status": row["status"],
                    "input_hash": row["input_hash"],
                    "payload": json.loads(row["payload"]),
                    "started_at": row["started_at"],
                    "finished_at": row["finished_at"],
                }
                for row in rows
            ]

    def latest_stage_receipt(
            self,
            candidate_id: str,
            stage: str,
            *,
            status: str | None = None,
        ) -> dict[str, Any] | None:
            query = (
                "SELECT id,candidate_id,stage,status,input_hash,payload,"
                "started_at,finished_at FROM stage_receipts "
                "WHERE candidate_id=? AND stage=?"
            )
            params: list[Any] = [candidate_id, stage]
            if status is not None:
                query += " AND status=?"
                params.append(status)
            query += " ORDER BY id DESC LIMIT 1"
            with self.connect() as connection:
                row = connection.execute(query, tuple(params)).fetchone()
            if not row:
                return None
            return {
                "id": row["id"],
                "candidate_id": row["candidate_id"],
                "stage": row["stage"],
                "status": row["status"],
                "input_hash": row["input_hash"],
                "payload": json.loads(row["payload"]),
                "started_at": row["started_at"],
                "finished_at": row["finished_at"],
            }

    def add_dedupe_check(self, result: dict[str, Any]) -> None:
            with self.connect() as connection:
                connection.execute(
                    """INSERT INTO dedupe_checks(
                      entity_type,entity_id,status,payload,checked_at
                    ) VALUES(?,?,?,?,?)""",
                    (
                        result["entity_type"],
                        result["entity_id"],
                        result["status"],
                        json.dumps(result, ensure_ascii=False),
                        result["checked_at"],
                    ),
                )

    def list_dedupe_checks(
            self, entity_type: str | None = None, entity_id: str | None = None
        ) -> list[dict[str, Any]]:
            query = "SELECT payload FROM dedupe_checks"
            clauses: list[str] = []
            params: list[str] = []
            if entity_type:
                clauses.append("entity_type=?")
                params.append(entity_type)
            if entity_id:
                clauses.append("entity_id=?")
                params.append(entity_id)
            if clauses:
                query += " WHERE " + " AND ".join(clauses)
            query += " ORDER BY id DESC"
            with self.connect() as connection:
                return [
                    json.loads(row["payload"])
                    for row in connection.execute(query, tuple(params))
                ]

    @staticmethod
    def _localization_run_row(row: sqlite3.Row) -> dict[str, Any]:
            data = dict(row)
            for field in ("request", "checkpoint", "result"):
                data[field] = json.loads(data[field] or "{}")
            return data

    @staticmethod
    def _artifact_version_row(row: sqlite3.Row) -> dict[str, Any]:
            data = dict(row)
            data["metadata"] = json.loads(data["metadata"] or "{}")
            return data
