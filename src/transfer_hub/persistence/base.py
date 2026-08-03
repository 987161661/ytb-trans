from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..feedback import METRIC_JOB_KIND, METRIC_WINDOWS
from ..models import Candidate, CandidateState, Creator, Prediction, utc_now

from .schema import SCHEMA


class ClosingConnection(sqlite3.Connection):
    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()


class SQLiteStoreBase:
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
            self._backfill_creator_metric_snapshots()

    def _backfill_creator_metric_snapshots(self) -> None:
            """Promote previously captured JSON analytics into typed tables."""

            with self.connect() as connection:
                rows = connection.execute(
                    """SELECT candidate_id,bvid,window,raw_payload
                    FROM metric_snapshots
                    WHERE json_type(raw_payload,'$.creator_analytics')='object'
                    AND NOT EXISTS (
                      SELECT 1 FROM creator_metric_snapshots AS creator
                      WHERE creator.candidate_id=metric_snapshots.candidate_id
                      AND creator.bvid=metric_snapshots.bvid
                      AND creator.window=metric_snapshots.window
                    )"""
                ).fetchall()
            for row in rows:
                try:
                    payload = json.loads(row["raw_payload"] or "{}")
                    analytics = payload.get("creator_analytics")
                    if not isinstance(analytics, dict):
                        continue
                    self.record_creator_metric_snapshot(
                        candidate_id=str(row["candidate_id"]),
                        bvid=str(row["bvid"]),
                        window=str(row["window"]),
                        analytics=analytics,
                        public_metrics=payload,
                    )
                except (KeyError, TypeError, ValueError, sqlite3.DatabaseError):
                    continue
