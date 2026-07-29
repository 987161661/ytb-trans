from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .config import Settings
from .credentials import (
    get_minimax_key,
    get_seedream_key,
    get_youtube_key,
    save_minimax_key,
    save_seedream_key,
    save_youtube_key,
)
from .runtime.credential_guard import (
    CredentialGuard,
    CredentialSource,
    SnapshotReceipt,
    SnapshotVerification,
)


def default_backup_directory() -> Path:
    local_app_data = os.getenv("LOCALAPPDATA", "").strip()
    if not local_app_data:
        raise RuntimeError("LOCALAPPDATA is required for credential backups")
    return Path(local_app_data) / "TransferHub" / "credential-backups"


def build_credential_guard(settings: Settings) -> CredentialGuard:
    youdub_database = settings.youdub_repo / "data" / "youdub.sqlite"
    return CredentialGuard(
        repository_root=settings.root,
        sources=(
            CredentialSource(
                name="transfer-config",
                path=settings.root / "config.toml",
                required=True,
            ),
            CredentialSource(
                name="transfer-dpapi-fallback",
                path=settings.root / "data" / "credentials.dpapi.json",
                required=False,
            ),
            CredentialSource(
                name="youdub-env",
                path=settings.youdub_repo / ".env",
                required=True,
            ),
            CredentialSource(
                name="youdub-cookies",
                path=settings.youdub_repo / "data" / "cookies",
                required=False,
            ),
            CredentialSource(
                name="bilibili-cookie",
                path=(
                    settings.social_repo
                    / "cookies"
                    / f"bilibili_{settings.bilibili_account}.json"
                ),
                required=True,
            ),
            CredentialSource(
                name="youdub-settings",
                secret_loader=lambda: _load_youdub_settings(
                    youdub_database
                ),
                secret_saver=lambda value: _save_youdub_settings(
                    youdub_database, value
                ),
                required=True,
            ),
            CredentialSource(
                name="youtube-api-key",
                secret_loader=get_youtube_key,
                secret_saver=lambda value: save_youtube_key(
                    value.decode("utf-8")
                ),
                required=True,
            ),
            CredentialSource(
                name="minimax-api-key",
                secret_loader=lambda: get_minimax_key(
                    settings.minimax_region,
                    settings.minimax_credential_product,
                ),
                secret_saver=lambda value: save_minimax_key(
                    settings.minimax_region,
                    settings.minimax_credential_product,
                    value.decode("utf-8"),
                ),
                required=True,
            ),
            CredentialSource(
                name="seedream-api-key",
                secret_loader=get_seedream_key,
                secret_saver=lambda value: save_seedream_key(
                    value.decode("utf-8")
                ),
                required=True,
            ),
        ),
    )


def create_verified_snapshot(
    settings: Settings,
    destination: Path | None = None,
) -> tuple[SnapshotReceipt, SnapshotVerification]:
    guard = build_credential_guard(settings)
    receipt = guard.create_snapshot(
        destination or default_backup_directory()
    )
    verification = guard.verify_snapshot(receipt.path)
    if not verification.valid or not verification.matches_current:
        raise RuntimeError("credential snapshot verification failed")
    return receipt, verification


def latest_snapshot(
    destination: Path | None = None,
) -> Path:
    root = destination or default_backup_directory()
    snapshots = sorted(
        root.glob("*/credentials.dpapi"),
        key=lambda path: path.stat().st_mtime_ns,
        reverse=True,
    )
    if not snapshots:
        raise FileNotFoundError("no Transfer Hub credential snapshot exists")
    return snapshots[0]


def _load_youdub_settings(database: Path) -> bytes | None:
    if not database.is_file():
        return None
    uri = f"{database.resolve().as_uri()}?mode=ro"
    try:
        with sqlite3.connect(uri, uri=True, timeout=5) as connection:
            rows = connection.execute(
                "SELECT key, value, updated_at FROM settings ORDER BY key"
            ).fetchall()
    except sqlite3.Error:
        return None
    return json.dumps(
        [
            {
                "key": str(key),
                "value": str(value),
                "updated_at": str(updated_at),
            }
            for key, value, updated_at in rows
        ],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _save_youdub_settings(database: Path, value: bytes) -> None:
    payload = json.loads(value.decode("utf-8"))
    if not isinstance(payload, list):
        raise ValueError("YouDub settings snapshot must be a list")
    normalized: list[tuple[str, str, str]] = []
    for item in payload:
        if not isinstance(item, dict):
            raise ValueError("YouDub settings snapshot row is invalid")
        key = str(item.get("key") or "").strip()
        if not key:
            raise ValueError("YouDub settings snapshot key is empty")
        normalized.append(
            (
                key,
                str(item.get("value") or ""),
                str(item.get("updated_at") or "")
                or datetime.now(timezone.utc).isoformat(),
            )
        )
    database.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database, timeout=30) as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS settings (
              key TEXT PRIMARY KEY,
              value TEXT NOT NULL,
              updated_at TEXT NOT NULL
            )"""
        )
        connection.executemany(
            """INSERT INTO settings(key,value,updated_at) VALUES(?,?,?)
            ON CONFLICT(key) DO UPDATE SET
              value=excluded.value,
              updated_at=excluded.updated_at""",
            normalized,
        )
