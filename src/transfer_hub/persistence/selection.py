from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..feedback import METRIC_JOB_KIND, METRIC_WINDOWS
from ..models import Candidate, CandidateState, Creator, Prediction, utc_now


class SelectionStoreMixin:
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
