from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Mapping


METRIC_COLLECTION_PROTOCOL = "bilibili-playback-feedback-v2"
METRIC_JOB_KIND = "metrics.capture"
METRIC_WINDOWS: tuple[tuple[str, int], ...] = (
    ("15m", 15),
    ("1h", 60),
    ("3h", 3 * 60),
    ("5h", 5 * 60),
    ("6h", 6 * 60),
    ("7h", 7 * 60),
    ("12h", 12 * 60),
    ("24h", 24 * 60),
    ("3d", 3 * 24 * 60),
    ("7d", 7 * 24 * 60),
    ("14d", 14 * 24 * 60),
    ("30d", 30 * 24 * 60),
)
METRIC_WINDOW_MINUTES = dict(METRIC_WINDOWS)


def publication_identity(candidate: Mapping[str, Any]) -> tuple[str, datetime]:
    metadata = candidate.get("metadata") or {}
    bvid = str(metadata.get("bilibili_bvid") or "").strip()
    published_at = str(metadata.get("bilibili_published_at") or "").strip()
    if not bvid or not published_at:
        raise ValueError("published candidate is missing Bilibili identity")
    published = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
    if published.tzinfo is None:
        published = published.replace(tzinfo=timezone.utc)
    return bvid, published.astimezone(timezone.utc)


def enqueue_next_metric_collection(
    queue: Any,
    candidate: Mapping[str, Any],
    *,
    after_window: str | None = None,
    backfill: bool = False,
    now: datetime | None = None,
) -> dict[str, Any] | None:
    """Enqueue one durable metric checkpoint instead of flooding the queue.

    Fresh publications advance through every checkpoint. Historical backfills
    capture the latest checkpoint that is already due, then wait for the first
    future checkpoint; elapsed history is never fabricated.
    """

    candidate_id = str(candidate.get("id") or "").strip()
    if not candidate_id:
        raise ValueError("metric collection requires a candidate id")
    bvid, published = publication_identity(candidate)
    observed_windows = {
        str(item.get("window") or "")
        for item in queue.store.list_metric_snapshots(candidate_id)
    }
    current = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    start_index = 0
    if after_window:
        try:
            start_index = [key for key, _ in METRIC_WINDOWS].index(after_window) + 1
        except ValueError as exc:
            raise ValueError(f"unknown metric window: {after_window}") from exc
    elif observed_windows:
        observed_indexes = [
            index
            for index, (key, _) in enumerate(METRIC_WINDOWS)
            if key in observed_windows
        ]
        if observed_indexes:
            start_index = max(observed_indexes) + 1

    remaining = [
        (key, minutes)
        for key, minutes in METRIC_WINDOWS[start_index:]
        if key not in observed_windows
    ]
    if not remaining:
        return None

    if backfill:
        due = [
            item
            for item in remaining
            if published + timedelta(minutes=item[1]) <= current
        ]
        if after_window:
            future = [
                item
                for item in remaining
                if published + timedelta(minutes=item[1]) > current
            ]
            selected = future[0] if future else None
        else:
            selected = due[-1] if due else remaining[0]
    else:
        selected = remaining[0]
    if selected is None:
        return None

    window, minutes = selected
    available_at = published + timedelta(minutes=minutes)
    return queue.enqueue(
        METRIC_JOB_KIND,
        {
            "candidate_id": candidate_id,
            "bvid": bvid,
            "window": window,
            "published_at": published.isoformat(),
            "protocol": METRIC_COLLECTION_PROTOCOL,
            "backfill": bool(backfill),
        },
        idempotency_key=(
            f"{METRIC_COLLECTION_PROTOCOL}:{candidate_id}:{bvid}:{window}"
        ),
        priority=6,
        max_attempts=5,
        available_at=available_at.isoformat(),
    )
