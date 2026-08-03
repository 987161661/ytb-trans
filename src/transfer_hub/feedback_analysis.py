from __future__ import annotations

import hashlib
import json
import statistics
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .core.feedback import (
    FeedbackAnalysisRepository,
    FeedbackAnalyst,
    FeedbackAnalystTransientError,
    FeedbackDataProvider,
    StrategyAssignment,
)
from .core.plugins import Capability, PluginDescriptor, PluginHealth
from .models import utc_now


FEEDBACK_ANALYSIS_PROTOCOL = "playback-distribution-analysis-v3"
FEEDBACK_AGENT_PROTOCOL = "pi-minimax-feedback-analyst-v3"
ANALYSIS_BRIEF_PROTOCOL = "bilibili-distribution-screen-v2"
ALLOWED_FINDING_AREAS = {
    "cold_start",
    "continuation",
    "breakout",
    "exposure",
    "negative",
    "creator",
    "title",
    "cover",
    "selection",
    "data_quality",
}
ALLOWED_RECOMMENDATION_LEVERS = {
    "selection_weight",
    "creator_weight",
    "topic_weight",
    "title_guidance",
    "cover_guidance",
}
LEGACY_LEVER_ALIASES = {
    "selection": "selection_weight",
    "title": "title_guidance",
    "cover": "cover_guidance",
}
FORBIDDEN_ACTION_TERMS = (
    "发布时间",
    "发布时段",
    "发布密度",
    "发布频率",
    "投稿间隔",
    "延迟发布",
    "重写内容",
    "修改正文",
    "字幕策略",
    "配音策略",
    "publish time",
    "publishing frequency",
)


def _bounded_text(value: Any, limit: int) -> str:
    return " ".join(str(value or "").split())[:limit]


def _parse_datetime(value: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _read_cover_receipt(path: str) -> dict[str, Any]:
    if not path:
        return {}
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    plan = payload.get("plan") if isinstance(payload, dict) else None
    if not isinstance(plan, dict):
        return {}
    variants = plan.get("variants") or []
    selected = next(
        (
            item
            for item in variants
            if isinstance(item, dict)
            and item.get("id") == plan.get("selected_id")
        ),
        {},
    )
    return {
        "protocol": str(plan.get("protocol") or ""),
        "selected_variant": _bounded_text(selected.get("name"), 120),
        "cover_text": _bounded_text(selected.get("title"), 120),
        "selection_reason": _bounded_text(plan.get("selection_reason"), 500),
    }


def _interaction_total(snapshot: dict[str, Any]) -> int:
    return sum(
        max(int(snapshot.get(key) or 0), 0)
        for key in (
            "likes",
            "comments",
            "coins",
            "favorites",
            "danmaku",
            "shares",
        )
    )


def _percentile(value: float, values: list[float]) -> float:
    if len(values) <= 1:
        return 0.5
    below = sum(1 for item in values if item < value)
    equal = sum(1 for item in values if item == value)
    return round((below + max(equal - 1, 0) / 2) / (len(values) - 1), 4)


def _mean(values: list[float | int | None]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    return round(statistics.fmean(clean), 6) if clean else None


def _window_snapshot(
    snapshots: list[dict[str, Any]], window: str
) -> dict[str, Any] | None:
    return next(
        (
            item
            for item in reversed(snapshots)
            if item.get("window") == window
            and item.get("visibility") == "visible"
            and item.get("views") is not None
        ),
        None,
    )


def _distribution_stages(
    snapshots: list[dict[str, Any]],
    structured: list[dict[str, Any]],
    hourly: list[dict[str, Any]],
    published_at: datetime | None,
) -> dict[str, Any]:
    three = _window_snapshot(snapshots, "3h")
    seven = _window_snapshot(snapshots, "7h")
    latest = next(
        (
            item
            for item in reversed(snapshots)
            if item.get("visibility") == "visible"
            and item.get("views") is not None
        ),
        {},
    )
    views_3h = int(three["views"]) if three else None
    views_7h = int(seven["views"]) if seven else None
    latest_views = int(latest["views"]) if latest else None
    continuation_growth = (
        max(views_7h - views_3h, 0)
        if views_3h is not None and views_7h is not None
        else None
    )
    continuation_ratio = (
        round(continuation_growth / max(views_3h, 1), 6)
        if continuation_growth is not None
        else None
    )
    post7_growth = (
        max(latest_views - views_7h, 0)
        if views_7h is not None and latest_views is not None
        else None
    )
    post7_ratio = (
        round(post7_growth / max(views_7h, 1), 6)
        if post7_growth is not None
        else None
    )

    first_stage_hourly: list[int] = []
    post7_hourly: list[int] = []
    if published_at:
        published_timestamp = published_at.timestamp()
        for point in hourly:
            elapsed = (int(point["hour_timestamp"]) - published_timestamp) / 3600
            increment = max(int(point.get("play_increment") or 0), 0)
            if 0 <= elapsed <= 7:
                first_stage_hourly.append(increment)
            elif elapsed > 7:
                post7_hourly.append(increment)
    pre7_peak = max(first_stage_hourly, default=None)
    post7_peak = max(post7_hourly, default=None)
    second_burst_ratio = (
        round(post7_peak / max(pre7_peak, 1), 6)
        if post7_peak is not None and pre7_peak is not None
        else None
    )

    mature = next(
        (item for item in reversed(structured) if item.get("daily_ready")),
        structured[-1] if structured else {},
    )
    followers = mature.get("account_followers")
    views_per_1k_followers = (
        round(views_3h / max(int(followers), 1) * 1000, 6)
        if views_3h is not None and followers is not None
        else None
    )
    return {
        "cold_start": {
            "window": "0-3h",
            "views": views_3h,
            "account_followers": followers,
            "views_per_1k_followers": views_per_1k_followers,
            "primary_levers": ["selection", "title", "cover"],
        },
        "continuation": {
            "window": "3-7h",
            "views_3h": views_3h,
            "views_7h": views_7h,
            "additional_views": continuation_growth,
            "growth_ratio": continuation_ratio,
            "primary_levers": ["selection", "topic", "creator"],
        },
        "breakout": {
            "window": "7h+",
            "views_7h": views_7h,
            "latest_views": latest_views,
            "additional_views": post7_growth,
            "growth_ratio": post7_ratio,
            "pre7_peak_hourly_increment": pre7_peak,
            "post7_peak_hourly_increment": post7_peak,
            "second_burst_ratio": second_burst_ratio,
            "primary_levers": ["selection", "topic", "creator"],
        },
        "exposure": {
            "formula": (
                "(like*0.2+coin*0.2+favorite*0.2+share*0.3+"
                "danmaku*0.1+comment*0.2)*average_progress_ratio"
            ),
            "positive_interaction_score": mature.get(
                "positive_interaction_score"
            ),
            "average_progress_ratio": mature.get("average_progress_ratio"),
            "base_index": mature.get("exposure_base_index"),
            "special_cover_click_rate": mature.get("cover_click_rate"),
            "special_followers_gained": mature.get("followers_gained"),
            "interaction_rate": mature.get("interaction_rate"),
        },
        "negative": {
            "bounce_3s_rate": mature.get("bounce_3s_rate"),
            "fan_bounce_3s_rate": mature.get("bounce_3s_fan_rate"),
            "visitor_bounce_3s_rate": mature.get("bounce_3s_visitor_rate"),
            "dislikes": None,
            "complete": bool(mature.get("negative_index_complete")),
            "missing_reason": "Bilibili dislike count is unavailable",
        },
        "audience": {
            "fan_play_rate": mature.get("audience_fan_rate"),
            "visitor_play_rate": mature.get("audience_visitor_rate"),
            "fan_interaction_rate": mature.get("interaction_fan_rate"),
            "visitor_interaction_rate": mature.get("interaction_visitor_rate"),
            "play_to_follower_rate": mature.get("play_to_follower_rate"),
        },
    }


def _segment_summary(
    dimension: str, members_by_value: dict[str, list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    rows = []
    for value, members in members_by_value.items():
        if not value or len(members) < 2:
            continue
        rows.append(
            {
                "evidence_ref": f"segment:{dimension}:{value}",
                "dimension": dimension,
                "value": value,
                "samples": len(members),
                "average_cold_start_views": _mean(
                    [
                        item["distribution"]["cold_start"]["views"]
                        for item in members
                    ]
                ),
                "average_continuation_growth_ratio": _mean(
                    [
                        item["distribution"]["continuation"]["growth_ratio"]
                        for item in members
                    ]
                ),
                "average_exposure_base_index": _mean(
                    [
                        item["distribution"]["exposure"]["base_index"]
                        for item in members
                    ]
                ),
                "average_fan_bounce_rate": _mean(
                    [
                        item["distribution"]["negative"][
                            "fan_bounce_3s_rate"
                        ]
                        for item in members
                    ]
                ),
                "case_refs": [item["evidence_ref"] for item in members[:20]],
            }
        )
    return sorted(rows, key=lambda item: item["samples"], reverse=True)[:40]


def build_compact_analysis_brief(
    cases: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    dataset: dict[str, Any],
) -> dict[str, Any]:
    mature_cold = [
        item
        for item in cases
        if item["distribution"]["cold_start"]["views"] is not None
    ]
    mature_continuation = [
        item
        for item in cases
        if item["distribution"]["continuation"]["growth_ratio"] is not None
    ]
    mature_breakout = [
        item
        for item in cases
        if item["distribution"]["breakout"]["second_burst_ratio"] is not None
    ]
    mature_exposure = [
        item
        for item in cases
        if item["distribution"]["exposure"]["base_index"] is not None
    ]
    ordered = sorted(
        cases,
        key=lambda item: float(item["outcome"].get("view_percentile") or 0),
    )
    shortlist = []
    for role, members in (("low", ordered[:4]), ("high", ordered[-4:])):
        for item in members:
            shortlist.append(
                {
                    "evidence_ref": item["evidence_ref"],
                    "role": role,
                    "creator_name": item["creator_name"],
                    "topic": item["content_identity"]["topic"],
                    "source_title": item["content_identity"]["source_title"],
                    "chinese_title": item["content_identity"]["chinese_title"],
                    "cold_start_views": item["distribution"]["cold_start"][
                        "views"
                    ],
                    "continuation_growth_ratio": item["distribution"][
                        "continuation"
                    ]["growth_ratio"],
                    "exposure_base_index": item["distribution"]["exposure"][
                        "base_index"
                    ],
                    "fan_bounce_rate": item["distribution"]["negative"][
                        "fan_bounce_3s_rate"
                    ],
                }
            )
    return {
        "protocol": ANALYSIS_BRIEF_PROTOCOL,
        "data_quality": {
            "case_count": len(cases),
            "cold_start_cases": len(mature_cold),
            "continuation_cases": len(mature_continuation),
            "breakout_cases": len(mature_breakout),
            "exposure_cases": len(mature_exposure),
            "negative_index_complete_cases": sum(
                1 for item in cases if item["distribution"]["negative"]["complete"]
            ),
            "dislike_metric_available": False,
        },
        "stage_summary": {
            "cold_start_average_views": _mean(
                [item["distribution"]["cold_start"]["views"] for item in cases]
            ),
            "continuation_average_growth_ratio": _mean(
                [
                    item["distribution"]["continuation"]["growth_ratio"]
                    for item in cases
                ]
            ),
            "breakout_average_second_burst_ratio": _mean(
                [
                    item["distribution"]["breakout"]["second_burst_ratio"]
                    for item in cases
                ]
            ),
            "exposure_average_base_index": _mean(
                [item["distribution"]["exposure"]["base_index"] for item in cases]
            ),
        },
        "segment_candidates": segments[:20],
        "case_shortlist": shortlist[:8],
        "constraints": dataset["constraints"],
        "instructions": {
            "title_proxy_features_forbidden": True,
            "content_is_immutable": True,
            "publishing_policy_is_frozen": True,
            "recommendations_are_challenger_proposals_only": True,
            "maximum_extra_inspections": 4,
        },
    }


def _build_feedback_evidence_from_store(
    store: Any, *, max_cases: int = 60
) -> dict[str, Any]:
    dashboard = store.playback_dashboard()
    published = {
        str(item["id"]): item for item in store.list_candidates("published")
    }
    structured_all = store.list_creator_metric_snapshots()
    hourly_all = store.list_hourly_play_growth()
    structured_by_candidate: dict[str, list[dict[str, Any]]] = defaultdict(list)
    hourly_by_candidate: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in structured_all:
        structured_by_candidate[str(item["candidate_id"])].append(item)
    for item in hourly_all:
        hourly_by_candidate[str(item["candidate_id"])].append(item)

    cases: list[dict[str, Any]] = []
    for video in dashboard.get("videos") or []:
        candidate_id = str(video.get("candidate_id") or "")
        candidate = published.get(candidate_id)
        if not candidate:
            continue
        snapshots = store.list_metric_snapshots(candidate_id)
        visible = [
            item
            for item in snapshots
            if item.get("visibility") == "visible"
            and item.get("views") is not None
        ]
        if not visible:
            continue
        latest = visible[-1]
        metadata = candidate.get("metadata") or {}
        intelligence = metadata.get("intelligence") or {}
        selection = metadata.get("topic_selection") or {}
        scoring_version = str(selection.get("scoring_version") or "")
        score = (
            store.get_selection_score(candidate_id, scoring_version)
            if scoring_version
            else None
        )
        score_payload = (score or {}).get("payload") or {}
        cover = _read_cover_receipt(
            store.artifacts(candidate_id).get("cover_typography_plan", "")
        )
        published_at = _parse_datetime(video.get("published_at"))
        distribution = _distribution_stages(
            visible,
            structured_by_candidate.get(candidate_id, []),
            hourly_by_candidate.get(candidate_id, []),
            published_at,
        )
        views = max(int(latest.get("views") or 0), 0)
        interactions = _interaction_total(latest)
        cases.append(
            {
                "evidence_ref": f"case:{candidate_id}",
                "candidate_id": candidate_id,
                "bvid": str(video.get("bvid") or ""),
                "creator_id": str(candidate.get("creator_id") or ""),
                "creator_name": _bounded_text(candidate.get("creator_name"), 160),
                "content_identity": {
                    "source_title": _bounded_text(candidate.get("title"), 300),
                    "chinese_title": _bounded_text(
                        intelligence.get("chinese_title"), 160
                    ),
                    "topic": _bounded_text(candidate.get("topic"), 120),
                    "tags": [
                        _bounded_text(tag, 80)
                        for tag in (intelligence.get("tags") or [])[:8]
                    ],
                },
                "selection": {
                    "scoring_version": scoring_version,
                    "total_score": selection.get("total_score"),
                    "origin": str(selection.get("selection_origin") or ""),
                    "components": score_payload.get("components") or {},
                    "content_lifecycle": str(
                        (score_payload.get("subjective") or {}).get(
                            "content_lifecycle"
                        )
                        or ""
                    ),
                    "strategy_assignment": StrategyAssignment.from_candidate(
                        candidate
                    ).to_dict(),
                },
                "cover": cover,
                "publication_context": {
                    "published_at": str(video.get("published_at") or ""),
                    "policy": "publish_immediately_when_ready",
                    "role": "confounder_only",
                },
                "distribution": distribution,
                "outcome": {
                    "window": str(latest.get("window") or ""),
                    "observed_at": str(latest.get("observed_at") or ""),
                    "views": views,
                    "interactions": interactions,
                    "engagement_rate": round(interactions / max(views, 1), 6),
                },
            }
        )

    cases.sort(
        key=lambda item: str(item["outcome"].get("observed_at") or ""),
        reverse=True,
    )
    cases = cases[: max(1, min(int(max_cases), 100))]
    by_window: dict[str, list[float]] = defaultdict(list)
    for item in cases:
        by_window[item["outcome"]["window"]].append(item["outcome"]["views"])
    for item in cases:
        values = by_window[item["outcome"]["window"]]
        item["outcome"]["window_sample_size"] = len(values)
        item["outcome"]["view_percentile"] = _percentile(
            item["outcome"]["views"], values
        )

    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {
        name: defaultdict(list)
        for name in ("creator", "topic", "selection_origin", "lifecycle")
    }
    for item in cases:
        grouped["creator"][item["creator_name"]].append(item)
        grouped["topic"][item["content_identity"]["topic"]].append(item)
        grouped["selection_origin"][item["selection"]["origin"]].append(item)
        grouped["lifecycle"][item["selection"]["content_lifecycle"]].append(item)
    segments = [
        row
        for dimension, values in grouped.items()
        for row in _segment_summary(dimension, values)
    ]
    dataset = {
        "evidence_ref": "dataset:summary",
        "generated_at": utc_now(),
        "case_count": len(cases),
        "window_counts": {
            window: len(values) for window, values in sorted(by_window.items())
        },
        "playback_summary": dashboard.get("summary") or {},
        "constraints": {
            "allowed_levers": sorted(ALLOWED_RECOMMENDATION_LEVERS),
            "immutable_content": True,
            "publish_immediately_when_ready": True,
            "title_proxy_features_forbidden": True,
            "automatic_strategy_application": False,
            "challenger_fraction_limit": 0.20,
        },
    }
    evidence_refs = ["dataset:summary"] + [
        item["evidence_ref"] for item in cases
    ] + [item["evidence_ref"] for item in segments]
    return {
        "protocol": FEEDBACK_AGENT_PROTOCOL,
        "analysis_mode": "proposal_only",
        "dataset": dataset,
        "analysis_brief": build_compact_analysis_brief(cases, segments, dataset),
        "cases": cases,
        "segments": segments,
        "evidence_refs": evidence_refs,
    }


class StoreFeedbackDataProvider:
    """Build frozen analyst evidence while hiding Store query details."""

    def __init__(self, store: Any) -> None:
        self._store = store
        self._descriptor = PluginDescriptor(
            plugin_id="transfer-hub.feedback-data-provider",
            plugin_version="builtin-v1",
            capabilities=(Capability.FEEDBACK_DATA_PROVIDER,),
            profiles=("bilibili-distribution-v3",),
            configuration_schema_version="1",
            artifact_schema_versions={
                "evidence": FEEDBACK_AGENT_PROTOCOL,
                "brief": ANALYSIS_BRIEF_PROTOCOL,
            },
        )

    @property
    def descriptor(self) -> PluginDescriptor:
        return self._descriptor

    def health(self) -> PluginHealth:
        return PluginHealth(available=True, status="ready")

    def preflight(self, configuration: dict[str, Any]) -> dict[str, Any]:
        profile = str(configuration.get("profile") or "")
        if profile not in self.descriptor.profiles:
            raise ValueError(
                "feedback data provider does not support profile: " + profile
            )
        return {
            "ready": True,
            "plugin_id": self.descriptor.plugin_id,
            "plugin_version": self.descriptor.plugin_version,
            "profile": profile,
        }

    def build(self, *, max_cases: int) -> dict[str, Any]:
        return _build_feedback_evidence_from_store(
            self._store, max_cases=max_cases
        )


def build_feedback_evidence(store: Any, *, max_cases: int = 60) -> dict[str, Any]:
    """Compatibility entry point for callers not yet using the provider seam."""

    return StoreFeedbackDataProvider(store).build(max_cases=max_cases)


def validate_feedback_analysis(
    response: dict[str, Any], evidence_refs: set[str]
) -> dict[str, Any]:
    if response.get("protocol") != FEEDBACK_AGENT_PROTOCOL:
        raise ValueError("feedback analyst protocol mismatch")
    if response.get("advisory_only") is not True:
        raise ValueError("feedback analysis must remain advisory-only")
    if response.get("automatic_apply") is True:
        raise ValueError("feedback analysis cannot apply strategy automatically")
    summary = _bounded_text(response.get("summary"), 3000)
    if len(summary) < 20:
        raise ValueError("feedback analysis summary is too short")
    confidence = float(response.get("confidence", 0))
    if not 0 <= confidence <= 1:
        raise ValueError("feedback analysis confidence must be between 0 and 1")

    def checked_refs(values: Any) -> list[str]:
        refs = [str(value) for value in (values or [])[:20]]
        if not refs:
            raise ValueError("feedback item omitted evidence_refs")
        unknown = sorted(set(refs) - evidence_refs)
        if unknown:
            raise ValueError(
                "feedback analysis referenced unknown evidence: "
                + ", ".join(unknown[:5])
            )
        return refs

    findings = []
    for item in (response.get("findings") or [])[:16]:
        if not isinstance(item, dict):
            raise ValueError("feedback findings must be objects")
        area = str(item.get("area") or "")
        if area not in ALLOWED_FINDING_AREAS:
            raise ValueError(f"unsupported feedback finding area: {area}")
        item_confidence = float(item.get("confidence") or 0)
        if not 0 <= item_confidence <= 1:
            raise ValueError("finding confidence must be between 0 and 1")
        findings.append(
            {
                "area": area,
                "signal": _bounded_text(item.get("signal"), 1200),
                "direction": str(item.get("direction") or "insufficient"),
                "confidence": round(item_confidence, 4),
                "evidence_refs": checked_refs(item.get("evidence_refs")),
            }
        )
    if not findings:
        raise ValueError("feedback analysis must contain at least one finding")

    recommendations = []
    for item in (response.get("recommendations") or [])[:10]:
        if not isinstance(item, dict):
            raise ValueError("feedback recommendations must be objects")
        lever = LEGACY_LEVER_ALIASES.get(
            str(item.get("lever") or ""), str(item.get("lever") or "")
        )
        if lever not in ALLOWED_RECOMMENDATION_LEVERS:
            raise ValueError(f"unsupported recommendation lever: {lever}")
        action = _bounded_text(item.get("action"), 1200)
        if any(term.casefold() in action.casefold() for term in FORBIDDEN_ACTION_TERMS):
            raise ValueError("recommendation attempted to change a frozen policy")
        if item.get("requires_experiment") is not True:
            raise ValueError("every recommendation must require an experiment")
        item_confidence = float(item.get("confidence") or 0)
        if not 0 <= item_confidence <= 1:
            raise ValueError("recommendation confidence must be between 0 and 1")
        recommendations.append(
            {
                "lever": lever,
                "target": _bounded_text(item.get("target"), 200),
                "delta": round(float(item.get("delta") or 0), 6),
                "guidance": _bounded_text(
                    item.get("guidance") or action, 400
                ),
                "action": action,
                "reason": _bounded_text(item.get("reason"), 1600),
                "expected_effect": _bounded_text(
                    item.get("expected_effect"), 800
                ),
                "confidence": round(item_confidence, 4),
                "evidence_refs": checked_refs(item.get("evidence_refs")),
                "requires_experiment": True,
            }
        )
    requested = bool(response.get("strategy_change_requested"))
    if recommendations and not requested:
        requested = True
    return {
        "protocol": FEEDBACK_AGENT_PROTOCOL,
        "advisory_only": True,
        "automatic_apply": False,
        "strategy_change_requested": requested,
        "summary": summary,
        "confidence": round(confidence, 4),
        "sample_assessment": {
            "maturity": _bounded_text(
                (response.get("sample_assessment") or {}).get("maturity"), 80
            ),
            "limitations": [
                _bounded_text(value, 500)
                for value in (
                    (response.get("sample_assessment") or {}).get("limitations")
                    or []
                )[:10]
            ],
        },
        "findings": findings,
        "recommendations": recommendations,
        "abstentions": [
            _bounded_text(value, 500)
            for value in (response.get("abstentions") or [])[:10]
        ],
        "model": str(response.get("model") or ""),
        "usage": response.get("usage") or {},
        "audit_events": list(response.get("audit_events") or [])[:300],
    }


class FeedbackAnalysisCoordinator:
    def __init__(
        self,
        repository: FeedbackAnalysisRepository,
        analyst: FeedbackAnalyst,
        *,
        data_provider: FeedbackDataProvider | None = None,
        strategy_manager: Any | None = None,
        max_cases: int = 60,
    ) -> None:
        self.repository = repository
        self.analyst = analyst
        self.data_provider = data_provider or StoreFeedbackDataProvider(repository)
        self.strategy_manager = strategy_manager
        self.max_cases = max_cases

    def run(self, *, force: bool = False) -> dict[str, Any]:
        provider_preflight = getattr(self.data_provider, "preflight", None)
        if callable(provider_preflight):
            provider_preflight({"profile": "bilibili-distribution-v3"})
        evidence = self.data_provider.build(max_cases=self.max_cases)
        if not evidence["cases"]:
            raise RuntimeError("no visible playback samples are available for analysis")
        analyst_identity = self._analyst_identity()
        provider_identity = self._provider_identity()
        frozen = json.dumps(
            {
                "analysis_protocol": FEEDBACK_ANALYSIS_PROTOCOL,
                "analyst": analyst_identity,
                "data_provider": provider_identity,
                "evidence": evidence,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        input_hash = hashlib.sha256(frozen.encode("utf-8")).hexdigest()
        latest = self.repository.latest_feedback_analysis()
        if (
            not force
            and latest
            and latest.get("status") == "succeeded"
            and latest.get("input_hash") == input_hash
        ):
            return {**latest, "cache_hit": True}

        run_id = str(uuid.uuid4())
        self.repository.create_feedback_analysis(
            run_id=run_id,
            protocol=FEEDBACK_ANALYSIS_PROTOCOL,
            input_hash=input_hash,
            model=analyst_identity["model"],
            input_payload=evidence,
        )
        attempts = 0
        try:
            preflight = getattr(self.analyst, "preflight", None)
            if callable(preflight):
                preflight({"profile": "bilibili-distribution-v3"})
            while True:
                attempts += 1
                try:
                    untrusted = self.analyst.analyze(evidence)
                    break
                except FeedbackAnalystTransientError:
                    if attempts >= 2:
                        raise
            validated = validate_feedback_analysis(
                untrusted, set(evidence["evidence_refs"])
            )
            proposal = None
            if self.strategy_manager and validated["recommendations"]:
                proposal = self.strategy_manager.create_proposal(
                    analysis_run_id=run_id,
                    recommendations=validated["recommendations"],
                    case_count=evidence["dataset"]["case_count"],
                    input_hash=input_hash,
                )
            result = {
                **validated,
                "analysis_protocol": FEEDBACK_ANALYSIS_PROTOCOL,
                "input_hash": input_hash,
                "case_count": evidence["dataset"]["case_count"],
                "window_counts": evidence["dataset"]["window_counts"],
                "attempts": attempts,
                "analyst_receipt": analyst_identity,
                "data_receipt": provider_identity,
                "strategy_state": (
                    "proposal_awaiting_review" if proposal else "unchanged"
                ),
                "review_status": "awaiting_operator_review",
                "proposal_id": proposal.get("id") if proposal else None,
            }
            return self.repository.complete_feedback_analysis(
                run_id, result=result, model=validated["model"]
            )
        except Exception as exc:
            self.repository.fail_feedback_analysis(run_id, error=str(exc))
            raise

    def _analyst_identity(self) -> dict[str, str]:
        descriptor = getattr(self.analyst, "descriptor", None)
        return {
            "plugin_id": str(
                getattr(descriptor, "plugin_id", "injected.feedback-analyst")
            ),
            "plugin_version": str(
                getattr(descriptor, "plugin_version", "unversioned")
            ),
            "model": str(getattr(self.analyst, "model", "unknown")),
            "analysis_contract": FEEDBACK_AGENT_PROTOCOL,
            "validation_protocol": FEEDBACK_ANALYSIS_PROTOCOL,
        }

    def _provider_identity(self) -> dict[str, str]:
        descriptor = getattr(self.data_provider, "descriptor", None)
        return {
            "plugin_id": str(
                getattr(
                    descriptor,
                    "plugin_id",
                    "injected.feedback-data-provider",
                )
            ),
            "plugin_version": str(
                getattr(descriptor, "plugin_version", "unversioned")
            ),
            "evidence_contract": FEEDBACK_AGENT_PROTOCOL,
            "brief_contract": ANALYSIS_BRIEF_PROTOCOL,
        }
