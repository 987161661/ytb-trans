from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..feedback import METRIC_JOB_KIND, METRIC_WINDOWS
from ..models import Candidate, CandidateState, Creator, Prediction, utc_now


class RadarStoreMixin:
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
