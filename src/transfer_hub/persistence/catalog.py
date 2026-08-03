from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..feedback import METRIC_JOB_KIND, METRIC_WINDOWS
from ..models import Candidate, CandidateState, Creator, Prediction, utc_now


class CatalogStoreMixin:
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
