from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any


OBJECTIVE_ALGORITHM_VERSION = "selection-objective-v2"
SUBJECTIVE_AGENT_VERSION = "pi-minimax-topic-editor-v4-bilibili-fit"
SCORING_VERSION = f"{OBJECTIVE_ALGORITHM_VERSION}+{SUBJECTIVE_AGENT_VERSION}"
TIMELINESS_POLICY_VERSION = "content-lifecycle-v1"

WEIGHTS = {
    "duration": 0.10,
    "youtube_performance": 0.10,
    "bilibili_originality": 0.10,
    "audience_breadth": 0.20,
    "timeliness": 0.20,
    "topic": 0.30,
}

SUBJECTIVE_COMPONENTS = ("audience_breadth", "timeliness", "topic")
CONTENT_LIFECYCLES = {
    "fast_iteration",
    "event",
    "research",
    "evergreen",
}
TIME_SENSITIVE_LIFECYCLES = {"fast_iteration", "event"}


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


def _published_age_days(value: str) -> float | None:
    try:
        published = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if not published.tzinfo:
            published = published.replace(tzinfo=timezone.utc)
        return max(
            (datetime.now(timezone.utc) - published).total_seconds() / 86400.0,
            1.0 / 24.0,
        )
    except (TypeError, ValueError):
        return None


def _interpolate_age_cap(
    age_days: float,
    points: tuple[tuple[float, float], ...],
) -> float:
    age = max(float(age_days), 0.0)
    if age <= points[0][0]:
        return points[0][1]
    for (left_age, left_score), (right_age, right_score) in zip(
        points, points[1:]
    ):
        if age <= right_age:
            ratio = (age - left_age) / (right_age - left_age)
            return left_score + ratio * (right_score - left_score)
    return points[-1][1]


def _timeliness_cap(content_lifecycle: str, age_days: float) -> float:
    if content_lifecycle == "fast_iteration":
        points = (
            (0.0, 100.0),
            (14.0, 90.0),
            (30.0, 60.0),
            (45.0, 30.0),
            (60.0, 0.0),
            (90.0, -50.0),
            (180.0, -80.0),
            (365.0, -100.0),
        )
    elif content_lifecycle == "event":
        points = (
            (0.0, 100.0),
            (14.0, 90.0),
            (30.0, 60.0),
            (60.0, 20.0),
            (90.0, 0.0),
            (180.0, -40.0),
            (365.0, -80.0),
        )
    elif content_lifecycle == "research":
        points = (
            (0.0, 100.0),
            (90.0, 90.0),
            (180.0, 70.0),
            (365.0, 40.0),
            (730.0, 10.0),
            (1460.0, 0.0),
        )
    else:
        return 100.0
    return round(_interpolate_age_cap(age_days, points), 3)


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
    published_at_known = age_days is not None
    views_per_day = views / age_days if age_days is not None else None
    engagement_rate = (likes + 2 * comments) / max(views, 1)
    views_per_subscriber = views / max(subscribers, 1)

    reach = clamp(math.log10(views + 1) / 7.0 * 100.0, 0.0, 100.0)
    velocity = (
        clamp(
            math.log10(views_per_day + 1) / 5.0 * 100.0,
            0.0,
            100.0,
        )
        if views_per_day is not None
        else 0.0
    )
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
        "published_at_known": published_at_known,
        "age_days": round(age_days, 3) if age_days is not None else None,
        "views_per_day": (
            round(views_per_day, 3)
            if views_per_day is not None
            else None
        ),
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
    creator_multiplier: float = 1.0,
    topic_multiplier: float = 1.0,
) -> dict[str, Any]:
    active_weights = weights or WEIGHTS
    normalized_subjective = {
        name: round(clamp(float(subjective.get(name, 0.0)), -100.0, 100.0), 3)
        for name in SUBJECTIVE_COMPONENTS
    }
    content_lifecycle = str(
        subjective.get("content_lifecycle") or "evergreen"
    )
    if content_lifecycle not in CONTENT_LIFECYCLES:
        raise ValueError(
            f"unsupported content lifecycle: {content_lifecycle}"
        )
    youtube_features = (
        (objective.get("features") or {}).get("youtube_performance") or {}
    )
    age_days = youtube_features.get("age_days")
    published_at_known = bool(
        youtube_features.get("published_at_known")
    )
    source_timeliness = normalized_subjective["timeliness"]
    policy_cap = (
        _timeliness_cap(content_lifecycle, float(age_days))
        if age_days is not None
        else None
    )
    effective_timeliness = (
        round(min(source_timeliness, policy_cap), 3)
        if policy_cap is not None
        else source_timeliness
    )
    components = {
        **objective["components"],
        **normalized_subjective,
        "timeliness": effective_timeliness,
    }
    base_total = sum(
        components[name] * active_weights[name] for name in active_weights
    )
    political = bool(subjective.get("political_or_current_affairs"))
    missing_time_sensitive_date = (
        content_lifecycle in TIME_SENSITIVE_LIFECYCLES
        and not published_at_known
    )
    hard_block = (
        bool(objective.get("hard_block"))
        or political
        or missing_time_sensitive_date
    )
    if political:
        components["topic"] = -100.0
        base_total = sum(
            components[name] * active_weights[name] for name in active_weights
        )
    bounded_creator_multiplier = clamp(float(creator_multiplier), 0.85, 1.15)
    bounded_topic_multiplier = clamp(float(topic_multiplier), 0.85, 1.15)
    total = base_total * bounded_creator_multiplier * bounded_topic_multiplier
    return {
        "scoring_version": scoring_version,
        "weights": active_weights,
        "components": components,
        "total_score": round(total, 3),
        "base_total_score": round(base_total, 3),
        "strategy_multipliers": {
            "creator": round(bounded_creator_multiplier, 6),
            "topic": round(bounded_topic_multiplier, 6),
        },
        "hard_block": hard_block,
        "block_reasons": [
            reason
            for reason, active in (
                ("bilibili_duplicate_or_unavailable", objective.get("hard_block")),
                ("politics_or_current_affairs", political),
                (
                    "time_sensitive_content_missing_publish_date",
                    missing_time_sensitive_date,
                ),
            )
            if active
        ],
        "objective": objective,
        "subjective": {
            **subjective,
            **normalized_subjective,
            "content_lifecycle": content_lifecycle,
            "topic": components["topic"],
        },
        "timeliness_policy": {
            "version": TIMELINESS_POLICY_VERSION,
            "content_lifecycle": content_lifecycle,
            "published_at_known": published_at_known,
            "age_days": age_days,
            "source_score": source_timeliness,
            "policy_cap": policy_cap,
            "effective_score": effective_timeliness,
        },
    }
