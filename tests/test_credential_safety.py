from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from transfer_hub.credential_safety import (
    _load_youdub_settings,
    _save_youdub_settings,
)


def test_youdub_settings_snapshot_restores_only_settings_table(
    tmp_path: Path,
) -> None:
    database = tmp_path / "youdub.sqlite"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """CREATE TABLE settings (
              key TEXT PRIMARY KEY,
              value TEXT NOT NULL,
              updated_at TEXT NOT NULL
            )"""
        )
        connection.execute(
            "CREATE TABLE tasks (id TEXT PRIMARY KEY, status TEXT NOT NULL)"
        )
        connection.execute(
            "INSERT INTO settings VALUES ('api_key','protected','before')"
        )
        connection.execute("INSERT INTO tasks VALUES ('task-1','running')")

    snapshot = _load_youdub_settings(database)
    assert snapshot is not None
    with sqlite3.connect(database) as connection:
        connection.execute(
            "UPDATE settings SET value='changed' WHERE key='api_key'"
        )
        connection.execute(
            "UPDATE tasks SET status='succeeded' WHERE id='task-1'"
        )

    _save_youdub_settings(database, snapshot)

    with sqlite3.connect(database) as connection:
        setting = connection.execute(
            "SELECT value FROM settings WHERE key='api_key'"
        ).fetchone()[0]
        task = connection.execute(
            "SELECT status FROM tasks WHERE id='task-1'"
        ).fetchone()[0]
    assert setting == "protected"
    assert task == "succeeded"
    assert "protected" in json.loads(snapshot)[0]["value"]
