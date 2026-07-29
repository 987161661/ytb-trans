from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

from .models import Candidate, CandidateState, Creator, LicenseStatus, Prediction, utc_now


SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS creators (
  id TEXT PRIMARY KEY,
  payload TEXT NOT NULL,
  enabled INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS candidates (
  id TEXT PRIMARY KEY,
  source_id TEXT NOT NULL UNIQUE,
  creator_id TEXT NOT NULL,
  state TEXT NOT NULL,
  payload TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_candidates_state ON candidates(state);
CREATE TABLE IF NOT EXISTS predictions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  candidate_id TEXT NOT NULL,
  model_version TEXT NOT NULL,
  payload TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS outcomes (
  candidate_id TEXT PRIMARY KEY,
  views_12h INTEGER NOT NULL,
  likes_12h INTEGER NOT NULL,
  comments_12h INTEGER NOT NULL,
  captured_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS artifacts (
  candidate_id TEXT NOT NULL,
  kind TEXT NOT NULL,
  path TEXT NOT NULL,
  metadata TEXT NOT NULL,
  created_at TEXT NOT NULL,
  PRIMARY KEY(candidate_id, kind)
);
CREATE TABLE IF NOT EXISTS stage_receipts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  candidate_id TEXT NOT NULL,
  stage TEXT NOT NULL,
  status TEXT NOT NULL,
  input_hash TEXT NOT NULL,
  payload TEXT NOT NULL,
  started_at TEXT NOT NULL,
  finished_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS dedupe_checks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  entity_type TEXT NOT NULL,
  entity_id TEXT NOT NULL,
  status TEXT NOT NULL,
  payload TEXT NOT NULL,
  checked_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_dedupe_entity
  ON dedupe_checks(entity_type, entity_id, id);
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY,
  kind TEXT NOT NULL,
  status TEXT NOT NULL,
  payload TEXT NOT NULL,
  result TEXT NOT NULL DEFAULT '{}',
  priority INTEGER NOT NULL DEFAULT 0,
  attempts INTEGER NOT NULL DEFAULT 0,
  max_attempts INTEGER NOT NULL DEFAULT 3,
  available_at TEXT NOT NULL,
  lease_owner TEXT NOT NULL DEFAULT '',
  lease_until TEXT NOT NULL DEFAULT '',
  last_error TEXT NOT NULL DEFAULT '',
  idempotency_key TEXT NOT NULL UNIQUE,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_claim
  ON jobs(status, available_at, priority DESC, created_at);
CREATE TABLE IF NOT EXISTS job_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id TEXT NOT NULL,
  event TEXT NOT NULL,
  payload TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_job_events_job ON job_events(job_id, id);
CREATE TABLE IF NOT EXISTS radar_runs (
  id TEXT PRIMARY KEY,
  provider TEXT NOT NULL,
  status TEXT NOT NULL,
  payload TEXT NOT NULL,
  created_at TEXT NOT NULL,
  finished_at TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS radar_items (
  id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  source TEXT NOT NULL,
  title TEXT NOT NULL,
  url TEXT NOT NULL,
  rank INTEGER NOT NULL,
  hot_score REAL NOT NULL,
  topics TEXT NOT NULL,
  payload TEXT NOT NULL,
  discovered_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_radar_score
  ON radar_items(hot_score DESC, discovered_at DESC);
CREATE TABLE IF NOT EXISTS selection_batches (
  id TEXT PRIMARY KEY,
  seed TEXT NOT NULL,
  scoring_version TEXT NOT NULL,
  status TEXT NOT NULL,
  selected_candidate_id TEXT NOT NULL DEFAULT '',
  payload TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_selection_batches_created
  ON selection_batches(created_at DESC);
CREATE TABLE IF NOT EXISTS candidate_selection_scores (
  candidate_id TEXT NOT NULL,
  scoring_version TEXT NOT NULL,
  batch_id TEXT NOT NULL,
  total_score REAL NOT NULL,
  pool_status TEXT NOT NULL,
  payload TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  PRIMARY KEY(candidate_id, scoring_version)
);
CREATE INDEX IF NOT EXISTS idx_candidate_selection_pool
  ON candidate_selection_scores(scoring_version, pool_status, total_score DESC);
CREATE TABLE IF NOT EXISTS schema_migrations (
  version TEXT PRIMARY KEY,
  applied_at TEXT NOT NULL
);
INSERT OR IGNORE INTO schema_migrations(version, applied_at)
VALUES('localization-runs-v1', CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS localization_runs (
  id TEXT PRIMARY KEY,
  candidate_id TEXT NOT NULL,
  job_id TEXT NOT NULL DEFAULT '',
  engine_id TEXT NOT NULL,
  engine_version TEXT NOT NULL,
  profile TEXT NOT NULL,
  status TEXT NOT NULL,
  external_run_id TEXT NOT NULL DEFAULT '',
  idempotency_key TEXT NOT NULL UNIQUE,
  input_hash TEXT NOT NULL,
  configuration_fingerprint TEXT NOT NULL,
  quality_gate_version TEXT NOT NULL,
  request TEXT NOT NULL,
  checkpoint TEXT NOT NULL DEFAULT '{}',
  result TEXT NOT NULL DEFAULT '{}',
  last_error TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_localization_runs_candidate
  ON localization_runs(candidate_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_localization_runs_status
  ON localization_runs(status, updated_at);
CREATE TABLE IF NOT EXISTS artifact_versions (
  id TEXT PRIMARY KEY,
  candidate_id TEXT NOT NULL,
  run_id TEXT NOT NULL,
  kind TEXT NOT NULL,
  path TEXT NOT NULL,
  sha256 TEXT NOT NULL,
  schema_version TEXT NOT NULL,
  metadata TEXT NOT NULL,
  created_at TEXT NOT NULL,
  promoted_at TEXT NOT NULL DEFAULT '',
  UNIQUE(run_id, kind)
);
CREATE INDEX IF NOT EXISTS idx_artifact_versions_candidate
  ON artifact_versions(candidate_id, created_at DESC);
"""


class ClosingConnection(sqlite3.Connection):
    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()


class Store:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.path,
            timeout=30,
            factory=ClosingConnection,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout=30000")
        return connection

    def initialize(self) -> None:
        with self.connect() as connection:
            connection.executescript(SCHEMA)

    def upsert_creator(self, creator: Creator) -> None:
        payload = creator.to_dict()
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO creators(id,payload,enabled,created_at) VALUES(?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET payload=excluded.payload, enabled=excluded.enabled""",
                (creator.id, json.dumps(payload, ensure_ascii=False), creator.enabled, creator.created_at),
            )

    def list_creators(self, enabled_only: bool = True) -> list[dict[str, Any]]:
        query = "SELECT payload FROM creators"
        if enabled_only:
            query += " WHERE enabled=1"
        with self.connect() as connection:
            return [json.loads(row["payload"]) for row in connection.execute(query)]

    def get_creator(self, creator_id: str) -> dict[str, Any]:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT payload FROM creators WHERE id=?", (creator_id,)
            ).fetchone()
        if not row:
            raise KeyError(f"creator not found: {creator_id}")
        return json.loads(row["payload"])

    def update_creator(self, creator_id: str, **changes: Any) -> dict[str, Any]:
        payload = self.get_creator(creator_id)
        payload.update(changes)
        with self.connect() as connection:
            connection.execute(
                "UPDATE creators SET enabled=?, payload=? WHERE id=?",
                (
                    bool(payload.get("enabled", True)),
                    json.dumps(payload, ensure_ascii=False),
                    creator_id,
                ),
            )
        return payload

    def upsert_candidate(self, candidate: Candidate) -> None:
        payload = candidate.to_dict()
        with self.connect() as connection:
            existing = connection.execute(
                "SELECT id,state,payload FROM candidates WHERE source_id=?",
                (candidate.source_id,),
            ).fetchone()
            if existing:
                previous = json.loads(existing["payload"])
                payload["id"] = previous["id"]
                payload["metadata"] = {
                    **(payload.get("metadata") or {}),
                    **(previous.get("metadata") or {}),
                }
                if previous.get("state") in {
                    CandidateState.PREPARED.value,
                    CandidateState.APPROVED.value,
                    CandidateState.PUBLISHED.value,
                    CandidateState.REJECTED.value,
                    CandidateState.FAILED.value,
                }:
                    payload["state"] = previous["state"]
            connection.execute(
                """INSERT INTO candidates(id,source_id,creator_id,state,payload,created_at)
                VALUES(?,?,?,?,?,?)
                ON CONFLICT(source_id) DO UPDATE SET
                  creator_id=excluded.creator_id,
                  state=excluded.state,
                  payload=excluded.payload""",
                (
                    payload["id"],
                    candidate.source_id,
                    candidate.creator_id,
                    payload["state"],
                    json.dumps(payload, ensure_ascii=False),
                    candidate.created_at,
                ),
            )

    def get_candidate(self, candidate_id: str) -> dict[str, Any]:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT payload FROM candidates WHERE id=?", (candidate_id,)
            ).fetchone()
        if not row:
            raise KeyError(f"candidate not found: {candidate_id}")
        return json.loads(row["payload"])

    def list_candidates(self, state: str | None = None) -> list[dict[str, Any]]:
        query, params = "SELECT payload FROM candidates", ()
        if state:
            query, params = query + " WHERE state=?", (state,)
        query += " ORDER BY created_at DESC"
        with self.connect() as connection:
            return [json.loads(row["payload"]) for row in connection.execute(query, params)]

    def update_candidate(self, candidate_id: str, **changes: Any) -> dict[str, Any]:
        payload = self.get_candidate(candidate_id)
        payload.update(changes)
        with self.connect() as connection:
            connection.execute(
                "UPDATE candidates SET state=?, payload=? WHERE id=?",
                (payload["state"], json.dumps(payload, ensure_ascii=False), candidate_id),
            )
        return payload

    def add_prediction(self, prediction: Prediction) -> None:
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO predictions(candidate_id,model_version,payload,created_at)
                VALUES(?,?,?,?)""",
                (
                    prediction.candidate_id,
                    prediction.model_version,
                    json.dumps(prediction.to_dict(), ensure_ascii=False),
                    prediction.created_at,
                ),
            )

    def latest_prediction(self, candidate_id: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute(
                """SELECT payload FROM predictions WHERE candidate_id=?
                ORDER BY id DESC LIMIT 1""",
                (candidate_id,),
            ).fetchone()
        return json.loads(row["payload"]) if row else None

    def record_outcome(
        self, candidate_id: str, views: int, likes: int, comments: int
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO outcomes(candidate_id,views_12h,likes_12h,comments_12h,captured_at)
                VALUES(?,?,?,?,?)
                ON CONFLICT(candidate_id) DO UPDATE SET
                  views_12h=excluded.views_12h,
                  likes_12h=excluded.likes_12h,
                  comments_12h=excluded.comments_12h,
                  captured_at=excluded.captured_at""",
                (candidate_id, views, likes, comments, utc_now()),
            )

    def has_outcome(self, candidate_id: str) -> bool:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM outcomes WHERE candidate_id=?", (candidate_id,)
            ).fetchone()
        return row is not None

    def training_rows(self) -> list[tuple[dict[str, Any], tuple[int, int, int]]]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT c.payload, o.views_12h, o.likes_12h, o.comments_12h
                FROM candidates c JOIN outcomes o ON o.candidate_id=c.id"""
            ).fetchall()
        return [
            (json.loads(row["payload"]), (row["views_12h"], row["likes_12h"], row["comments_12h"]))
            for row in rows
        ]

    def create_selection_batch(
        self,
        *,
        batch_id: str,
        seed: str,
        scoring_version: str,
        status: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        now = utc_now()
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO selection_batches(
                  id,seed,scoring_version,status,selected_candidate_id,
                  payload,created_at,updated_at
                ) VALUES(?,?,?,?,'',?,?,?)""",
                (
                    batch_id,
                    seed,
                    scoring_version,
                    status,
                    json.dumps(payload, ensure_ascii=False),
                    now,
                    now,
                ),
            )
        return self.get_selection_batch(batch_id)

    def update_selection_batch(
        self,
        batch_id: str,
        *,
        status: str,
        selected_candidate_id: str = "",
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        with self.connect() as connection:
            cursor = connection.execute(
                """UPDATE selection_batches SET
                  status=?,selected_candidate_id=?,payload=?,updated_at=?
                WHERE id=?""",
                (
                    status,
                    selected_candidate_id,
                    json.dumps(payload, ensure_ascii=False),
                    utc_now(),
                    batch_id,
                ),
            )
        if cursor.rowcount != 1:
            raise KeyError(f"selection batch not found: {batch_id}")
        return self.get_selection_batch(batch_id)

    def get_selection_batch(self, batch_id: str) -> dict[str, Any]:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM selection_batches WHERE id=?", (batch_id,)
            ).fetchone()
        if not row:
            raise KeyError(f"selection batch not found: {batch_id}")
        return {
            "id": row["id"],
            "seed": row["seed"],
            "scoring_version": row["scoring_version"],
            "status": row["status"],
            "selected_candidate_id": row["selected_candidate_id"],
            "payload": json.loads(row["payload"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_selection_batches(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT * FROM selection_batches
                ORDER BY created_at DESC LIMIT ?""",
                (max(1, min(limit, 500)),),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "seed": row["seed"],
                "scoring_version": row["scoring_version"],
                "status": row["status"],
                "selected_candidate_id": row["selected_candidate_id"],
                "payload": json.loads(row["payload"]),
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }
            for row in rows
        ]

    def save_selection_score(
        self,
        *,
        candidate_id: str,
        scoring_version: str,
        batch_id: str,
        total_score: float,
        pool_status: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        now = utc_now()
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO candidate_selection_scores(
                  candidate_id,scoring_version,batch_id,total_score,pool_status,
                  payload,created_at,updated_at
                ) VALUES(?,?,?,?,?,?,?,?)
                ON CONFLICT(candidate_id,scoring_version) DO UPDATE SET
                  batch_id=excluded.batch_id,
                  total_score=excluded.total_score,
                  pool_status=excluded.pool_status,
                  payload=excluded.payload,
                  updated_at=excluded.updated_at""",
                (
                    candidate_id,
                    scoring_version,
                    batch_id,
                    float(total_score),
                    pool_status,
                    json.dumps(payload, ensure_ascii=False),
                    now,
                    now,
                ),
            )
        score = self.get_selection_score(candidate_id, scoring_version)
        assert score is not None
        return score

    def get_selection_score(
        self, candidate_id: str, scoring_version: str
    ) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute(
                """SELECT * FROM candidate_selection_scores
                WHERE candidate_id=? AND scoring_version=?""",
                (candidate_id, scoring_version),
            ).fetchone()
        if not row:
            return None
        return {
            "candidate_id": row["candidate_id"],
            "scoring_version": row["scoring_version"],
            "batch_id": row["batch_id"],
            "total_score": row["total_score"],
            "pool_status": row["pool_status"],
            "payload": json.loads(row["payload"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_selection_scores(
        self,
        *,
        scoring_version: str | None = None,
        pool_status: str | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM candidate_selection_scores"
        clauses: list[str] = []
        params: list[str] = []
        if scoring_version is not None:
            clauses.append("scoring_version=?")
            params.append(scoring_version)
        if pool_status is not None:
            clauses.append("pool_status=?")
            params.append(pool_status)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY total_score DESC, updated_at DESC"
        with self.connect() as connection:
            rows = connection.execute(query, tuple(params)).fetchall()
        return [
            {
                "candidate_id": row["candidate_id"],
                "scoring_version": row["scoring_version"],
                "batch_id": row["batch_id"],
                "total_score": row["total_score"],
                "pool_status": row["pool_status"],
                "payload": json.loads(row["payload"]),
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }
            for row in rows
        ]

    def mark_selection_pool_status(
        self, candidate_id: str, scoring_version: str, pool_status: str
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """UPDATE candidate_selection_scores
                SET pool_status=?,updated_at=?
                WHERE candidate_id=? AND scoring_version=?""",
                (pool_status, utc_now(), candidate_id, scoring_version),
            )

    def selection_feedback_rows(
        self, scoring_version: str | None = None
    ) -> list[dict[str, Any]]:
        query = """SELECT s.payload, o.views_12h, o.likes_12h,
          o.comments_12h, o.captured_at
          FROM candidate_selection_scores s
          JOIN outcomes o ON o.candidate_id=s.candidate_id"""
        params: tuple[str, ...] = ()
        if scoring_version is not None:
            query += " WHERE s.scoring_version=?"
            params = (scoring_version,)
        with self.connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [
            {
                "score": json.loads(row["payload"]),
                "outcome": {
                    "views_12h": row["views_12h"],
                    "likes_12h": row["likes_12h"],
                    "comments_12h": row["comments_12h"],
                    "captured_at": row["captured_at"],
                },
            }
            for row in rows
        ]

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
            if row["id"] == job_id:
                self._add_job_event(connection, job_id, "queued", {"kind": kind})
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

    def claim_job(
        self, worker_id: str, now: str, lease_until: str
    ) -> dict[str, Any] | None:
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            stale = connection.execute(
                """SELECT id,attempts,max_attempts FROM jobs
                WHERE status='running' AND lease_until<>'' AND lease_until<?""",
                (now,),
            ).fetchall()
            for row in stale:
                exhausted = row["attempts"] >= row["max_attempts"]
                connection.execute(
                    """UPDATE jobs SET status=?,lease_owner='',lease_until='',
                    available_at=?,updated_at=?,last_error='worker lease expired'
                    WHERE id=?""",
                    ("dead" if exhausted else "queued", now, now, row["id"]),
                )
                self._add_job_event(
                    connection,
                    row["id"],
                    "lease_expired_dead" if exhausted else "lease_expired",
                    {
                        "requeued_at": None if exhausted else now,
                        "attempt": row["attempts"],
                        "max_attempts": row["max_attempts"],
                    },
                )
            row = connection.execute(
                """SELECT * FROM jobs WHERE status='queued' AND available_at<=?
                ORDER BY priority DESC,created_at ASC LIMIT 1""",
                (now,),
            ).fetchone()
            if not row:
                return None
            connection.execute(
                """UPDATE jobs SET status='running',attempts=attempts+1,
                lease_owner=?,lease_until=?,updated_at=? WHERE id=?""",
                (worker_id, lease_until, now, row["id"]),
            )
            self._add_job_event(
                connection,
                row["id"],
                "started",
                {
                    "worker_id": worker_id,
                    "attempt": row["attempts"] + 1,
                    "lease_until": lease_until,
                },
            )
            claimed = connection.execute(
                "SELECT * FROM jobs WHERE id=?", (row["id"],)
            ).fetchone()
        return self._job_row(claimed)

    def renew_job_lease(
        self, job_id: str, worker_id: str, now: str, lease_until: str
    ) -> bool:
        """Extend a running job lease only while the caller still owns it."""
        with self.connect() as connection:
            cursor = connection.execute(
                """UPDATE jobs SET lease_until=?,updated_at=?
                WHERE id=? AND status='running' AND lease_owner=?""",
                (lease_until, now, job_id, worker_id),
            )
            renewed = cursor.rowcount == 1
            if renewed:
                self._add_job_event(
                    connection,
                    job_id,
                    "heartbeat",
                    {"worker_id": worker_id, "lease_until": lease_until},
                )
        return renewed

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
            if row["status"] not in {"dead", "cancelled"}:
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
        return self.get_job(job_id)

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
            if not row:
                raise KeyError(f"job not found: {job_id}")
            if row["status"] not in {"queued", "running", "dead"}:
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

    def add_job_stage_event(
        self,
        job_id: str,
        stage: str,
        status: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        normalized = "running" if status == "started" else status
        if normalized not in {"running", "succeeded", "failed"}:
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
            "summary": {
                "attempts_started": len(started),
                "retries_scheduled": len(retries),
                "heartbeats": sum(
                    event["event"] == "heartbeat" for event in events
                ),
                "elapsed_seconds": elapsed_seconds,
                "terminal": job["status"] in {"succeeded", "dead", "cancelled"},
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
                SUM(CASE WHEN available_at<=? THEN 1 ELSE 0 END) AS ready,
                SUM(CASE WHEN available_at>? THEN 1 ELSE 0 END) AS delayed
                FROM jobs WHERE status='queued'""",
                (now_value, now_value),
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
            "running_expired": expired["count"],
            "retries_scheduled": retries["count"],
            "completed_last_24h": {
                "succeeded": recent_by_status.get("succeeded", 0),
                "dead": recent_by_status.get("dead", 0),
            },
        }

    def create_radar_run(
        self, run_id: str, provider: str, payload: dict[str, Any]
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO radar_runs(id,provider,status,payload,created_at)
                VALUES(?,?,'running',?,?)""",
                (run_id, provider, json.dumps(payload, ensure_ascii=False), utc_now()),
            )

    def finish_radar_run(
        self, run_id: str, status: str, payload: dict[str, Any]
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                "UPDATE radar_runs SET status=?,payload=?,finished_at=? WHERE id=?",
                (status, json.dumps(payload, ensure_ascii=False), utc_now(), run_id),
            )

    def upsert_radar_item(self, item: dict[str, Any]) -> None:
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO radar_items(
                  id,run_id,source,title,url,rank,hot_score,topics,payload,discovered_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET run_id=excluded.run_id,
                  rank=excluded.rank,hot_score=excluded.hot_score,
                  topics=excluded.topics,payload=excluded.payload,
                  discovered_at=excluded.discovered_at""",
                (
                    item["id"],
                    item["run_id"],
                    item["source"],
                    item["title"],
                    item["url"],
                    item["rank"],
                    item["hot_score"],
                    json.dumps(item.get("topics", []), ensure_ascii=False),
                    json.dumps(item.get("payload", {}), ensure_ascii=False),
                    item["discovered_at"],
                ),
            )

    def list_radar_items(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT * FROM radar_items ORDER BY hot_score DESC,discovered_at DESC
                LIMIT ?""",
                (max(1, min(limit, 500)),),
            ).fetchall()
        return [
            {
                **dict(row),
                "topics": json.loads(row["topics"]),
                "payload": json.loads(row["payload"]),
            }
            for row in rows
        ]

    @staticmethod
    def _job_row(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        data["payload"] = json.loads(data["payload"])
        data["result"] = json.loads(data["result"])
        return data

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

    def prediction_accuracy(self, threshold: float) -> dict[str, Any]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT p.payload, o.views_12h, o.likes_12h, o.comments_12h
                FROM predictions p
                JOIN outcomes o ON o.candidate_id=p.candidate_id
                WHERE p.id=(SELECT MAX(p2.id) FROM predictions p2
                            WHERE p2.candidate_id=p.candidate_id)"""
            ).fetchall()
        errors: list[float] = []
        for row in rows:
            pred = json.loads(row["payload"])
            pairs = (
                (pred["predicted_views_12h"], row["views_12h"]),
                (pred["predicted_likes_12h"], row["likes_12h"]),
                (pred["predicted_comments_12h"], row["comments_12h"]),
            )
            errors.append(
                sum(abs(p - a) / max((abs(p) + abs(a)) / 2, 1) for p, a in pairs) / 3
            )
        successes = sum(error <= threshold for error in errors)
        return {
            "evaluated": len(errors),
            "successes": successes,
            "success_rate": successes / len(errors) if errors else None,
            "mean_smape": sum(errors) / len(errors) if errors else None,
            "threshold": threshold,
        }
