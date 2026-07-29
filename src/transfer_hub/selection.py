from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any


OBJECTIVE_ALGORITHM_VERSION = "selection-objective-v1"
SUBJECTIVE_AGENT_VERSION = "pi-minimax-topic-editor-v1"
SCORING_VERSION = f"{OBJECTIVE_ALGORITHM_VERSION}+{SUBJECTIVE_AGENT_VERSION}"

WEIGHTS = {
    "duration": 0.10,
    "youtube_performance": 0.10,
    "bilibili_originality": 0.10,
    "audience_breadth": 0.20,
    "timeliness": 0.20,
    "topic": 0.30,
}

SUBJECTIVE_COMPONENTS = ("audience_breadth", "timeliness", "topic")


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def duration_score(duration_seconds: int) -> float:
    """Trapezoid preference: full credit at 5-15 minutes, smooth decay outside."""
    seconds = max(int(duration_seconds or 0), 0)
    if 300 <= seconds <= 900:
        return 100.0
    if seconds < 300:
        return round(100.0 * seconds / 300.0, 3)
    return round(clamp(100.0 * (1800.0 - seconds) / 900.0, 0.0, 100.0), 3)


def _published_age_days(value: str) -> float:
    try:
        published = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if not published.tzinfo:
            published = published.replace(tzinfo=timezone.utc)
        return max(
            (datetime.now(timezone.utc) - published).total_seconds() / 86400.0,
            1.0 / 24.0,
        )
    except (TypeError, ValueError):
        return 30.0


def youtube_performance_score(
    candidate: dict[str, Any], creator: dict[str, Any] | None = None
) -> tuple[float, dict[str, Any]]:
    """Blend reach, velocity, creator scale, and engagement without one raw-count monopoly."""
    metadata = candidate.get("metadata") or {}
    creator_metadata = (creator or {}).get("metadata") or {}
    views = max(int(candidate.get("views") or 0), 0)
    likes = max(int(candidate.get("likes") or 0), 0)
    comments = max(int(candidate.get("comments") or 0), 0)
    subscribers = max(
        int(
            metadata.get("creator_subscriber_count")
            or creator_metadata.get("subscriber_count")
            or 0
        ),
        0,
    )
    age_days = _published_age_days(str(candidate.get("published_at") or ""))
    views_per_day = views / age_days
    engagement_rate = (likes + 2 * comments) / max(views, 1)
    views_per_subscriber = views / max(subscribers, 1)

    reach = clamp(math.log10(views + 1) / 7.0 * 100.0, 0.0, 100.0)
    velocity = clamp(math.log10(views_per_day + 1) / 5.0 * 100.0, 0.0, 100.0)
    creator_scale = clamp(
        math.log10(subscribers + 1) / 7.0 * 100.0, 0.0, 100.0
    )
    engagement = clamp(engagement_rate / 0.06 * 100.0, 0.0, 100.0)
    relative_reach = clamp(views_per_subscriber / 1.0 * 100.0, 0.0, 100.0)
    score = (
        reach * 0.25
        + velocity * 0.25
        + creator_scale * 0.15
        + engagement * 0.20
        + relative_reach * 0.15
    )
    return round(score, 3), {
        "views": views,
        "likes": likes,
        "comments": comments,
        "creator_subscriber_count": subscribers,
        "age_days": round(age_days, 3),
        "views_per_day": round(views_per_day, 3),
        "engagement_rate": round(engagement_rate, 6),
        "views_per_subscriber": round(views_per_subscriber, 6),
        "subscores": {
            "reach": round(reach, 3),
            "velocity": round(velocity, 3),
            "creator_scale": round(creator_scale, 3),
            "engagement": round(engagement, 3),
            "relative_reach": round(relative_reach, 3),
        },
    }


def bilibili_originality_score(
    dedupe: dict[str, Any] | None,
) -> tuple[float, dict[str, Any]]:
    status = str((dedupe or {}).get("status") or "error")
    scores = {
        "clear": 100.0,
        "localization_opportunity": 75.0,
        "review": 25.0,
        "duplicate": 0.0,
        "error": 0.0,
    }
    return scores.get(status, 0.0), {
        "status": status,
        "matched_bvid": (dedupe or {}).get("matched_bvid", ""),
        "evidence": (dedupe or {}).get("evidence", []),
    }


def objective_score(
    candidate: dict[str, Any],
    creator: dict[str, Any] | None,
    dedupe: dict[str, Any] | None,
    *,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    active_weights = weights or WEIGHTS
    youtube, youtube_features = youtube_performance_score(candidate, creator)
    bilibili, bilibili_features = bilibili_originality_score(dedupe)
    components = {
        "duration": duration_score(int(candidate.get("duration_seconds") or 0)),
        "youtube_performance": youtube,
        "bilibili_originality": bilibili,
    }
    weighted = sum(
        components[name] * active_weights[name] for name in components
    )
    return {
        "algorithm_version": OBJECTIVE_ALGORITHM_VERSION,
        "components": components,
        "weighted_score": round(weighted, 3),
        "features": {
            "duration_seconds": int(candidate.get("duration_seconds") or 0),
            "youtube_performance": youtube_features,
            "bilibili_originality": bilibili_features,
        },
        "hard_block": bilibili_features["status"] in {"duplicate", "error"},
    }


def combine_score(
    objective: dict[str, Any],
    subjective: dict[str, Any],
    *,
    weights: dict[str, float] | None = None,
    scoring_version: str = SCORING_VERSION,
) -> dict[str, Any]:
    active_weights = weights or WEIGHTS
    normalized_subjective = {
        name: round(clamp(float(subjective.get(name, 0.0)), -100.0, 100.0), 3)
        for name in SUBJECTIVE_COMPONENTS
    }
    components = {
        **objective["components"],
        **normalized_subjective,
    }
    total = sum(
        components[name] * active_weights[name] for name in active_weights
    )
    political = bool(subjective.get("political_or_current_affairs"))
    hard_block = bool(objective.get("hard_block")) or political
    if political:
        components["topic"] = -100.0
        total = sum(
            components[name] * active_weights[name] for name in active_weights
        )
    return {
        "scoring_version": scoring_version,
        "weights": active_weights,
        "components": components,
        "total_score": round(total, 3),
        "hard_block": hard_block,
        "block_reasons": [
            reason
            for reason, active in (
                ("bilibili_duplicate_or_unavailable", objective.get("hard_block")),
                ("politics_or_current_affairs", political),
            )
            if active
        ],
        "objective": objective,
        "subjective": {
            **subjective,
            **normalized_subjective,
            "topic": components["topic"],
        },
    }
