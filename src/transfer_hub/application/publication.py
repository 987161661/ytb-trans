from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..adapters.social_upload import (
    BilibiliRateLimitError,
    format_bilibili_title,
)
from ..config import Settings
from ..feedback import METRIC_WINDOW_MINUTES
from ..models import CandidateState, utc_now
from ..monitor import BilibiliMetricsUnavailable
from ..repositories import (
    ArtifactReceiptRepository,
    CandidateCreatorRepository,
    PublicationAnalyticsRepository,
)


class PublicationApplication:
    """Own the recoverable Bilibili publication and observation lifecycle."""

    def __init__(
        self,
        *,
        settings: Settings,
        candidates: CandidateCreatorRepository,
        artifacts: ArtifactReceiptRepository,
        analytics: PublicationAnalyticsRepository,
        publisher: Any | Callable[[], Any],
        metrics_collector: Any | Callable[[], Any],
        performance_model: Any | Callable[[], Any],
        active_strategy_profile: Callable[[], dict[str, Any]],
    ) -> None:
        self._settings = settings
        self._candidates = candidates
        self._artifacts = artifacts
        self._analytics = analytics
        self._publisher = publisher if callable(publisher) else lambda: publisher
        self._metrics = (
            metrics_collector
            if callable(metrics_collector)
            else lambda: metrics_collector
        )
        self._performance_model = (
            performance_model
            if callable(performance_model)
            else lambda: performance_model
        )
        self._active_strategy_profile = active_strategy_profile

    def publish(
        self,
        candidate_id: str,
        *,
        execute: bool = False,
        schedule: str | None = None,
        publisher: Any | None = None,
    ) -> dict[str, Any]:
        candidate = self._candidates.candidate(candidate_id)
        self._require_approved(candidate)
        artifacts = self._artifacts.artifact_paths(candidate_id)
        required = ("final_video", "cover", "description")
        missing = [kind for kind in required if kind not in artifacts]
        if missing:
            raise FileNotFoundError(
                f"missing publish artifacts: {', '.join(missing)}"
            )
        if execute and not self._settings.publish_enabled:
            raise PermissionError(
                "set app.publish_enabled=true before external publishing"
            )
        description = Path(artifacts["description"]).read_text(encoding="utf-8")
        publish_title = self._localized_publish_title(candidate)
        started = utc_now()
        bvid = ""
        publish_adapter = publisher or self._publisher()
        try:
            publish_input = {
                "video": Path(artifacts["final_video"]),
                "title": publish_title,
                "description": description,
                "cover": Path(artifacts["cover"]),
                "source_url": candidate["source_url"],
                "schedule": schedule,
            }
            result = dict(
                publish_adapter.publish(**publish_input, execute=execute)
                if publisher is not None
                else publish_adapter.publish(
                    **publish_input,
                    dry_run=not execute,
                )
            )
            if execute:
                bvid_match = re.search(
                    r"\b(BV[0-9A-Za-z]{10})\b", result.get("stdout", "")
                )
                bvid = str(
                    result.get("bvid")
                    or (bvid_match.group(1) if bvid_match else "")
                )
                if not re.fullmatch(r"BV[0-9A-Za-z]{10}", bvid):
                    self._artifacts.record_receipt(
                        candidate_id,
                        "publish",
                        "result_unknown",
                        self._hash(
                            {
                                "candidate": candidate_id,
                                "schedule": schedule,
                            }
                        ),
                        {
                            "error": (
                                "Bilibili upload returned no valid BV id; "
                                "remote reconciliation is required"
                            ),
                            "execute": True,
                            "publication_state": "result_unknown",
                        },
                        started,
                    )
                    raise RuntimeError(
                        "Bilibili upload returned no valid BV id; "
                        "refusing to mark the candidate as published"
                    )
                result["bvid"] = bvid
                result.setdefault("publication_state", "submitted")
            else:
                result.setdefault("publication_state", "prepared")
            self._artifacts.record_receipt(
                candidate_id,
                "publish",
                "succeeded" if execute else "planned",
                self._hash(result.get("command", {"candidate": candidate_id})),
                result,
                started,
            )
        except Exception as exc:
            latest = self._artifacts.latest_stage_result(
                candidate_id, "publish"
            )
            already_unknown = bool(
                latest
                and latest.get("status") == "result_unknown"
                and latest.get("started_at") == started
            )
            if not already_unknown:
                status = (
                    "deferred"
                    if isinstance(exc, BilibiliRateLimitError)
                    else "failed"
                )
                self._artifacts.record_receipt(
                    candidate_id,
                    "publish",
                    status,
                    self._hash(
                        {"candidate": candidate_id, "schedule": schedule}
                    ),
                    {
                        "error": f"{type(exc).__name__}: {exc}",
                        "execute": execute,
                        "publication_state": status,
                    },
                    started,
                )
            raise
        if execute:
            self._candidates.transition_candidate(
                candidate_id,
                CandidateState.PUBLISHED,
                metadata={
                    "bilibili_bvid": bvid,
                    "bilibili_published_at": utc_now(),
                },
            )
        return result

    def bind(
        self, candidate_id: str, bvid: str, published_at: str | None = None
    ) -> dict[str, Any]:
        if not re.fullmatch(r"BV[0-9A-Za-z]{10}", bvid):
            raise ValueError("invalid Bilibili BV id")
        return self._candidates.transition_candidate(
            candidate_id,
            CandidateState.PUBLISHED,
            metadata={
                "bilibili_bvid": bvid,
                "bilibili_published_at": published_at or utc_now(),
            },
        )

    def capture_metrics(
        self,
        candidate_id: str,
        window: str,
        *,
        metrics_collector: Any | None = None,
    ) -> dict[str, Any]:
        if window not in METRIC_WINDOW_MINUTES:
            raise ValueError(f"unknown metric window: {window}")
        candidate = self._candidates.candidate(candidate_id)
        metadata = candidate.get("metadata") or {}
        bvid = str(metadata.get("bilibili_bvid") or "").strip()
        if not bvid:
            raise ValueError("published candidate has no Bilibili BV id")
        collector = metrics_collector or self._metrics()
        collect = getattr(collector, "collect", None)
        try:
            metrics = dict(
                collect(bvid) if callable(collect) else collector.fetch(bvid)
            )
        except BilibiliMetricsUnavailable as exc:
            return self._analytics.record_metric_snapshot(
                candidate_id=candidate_id,
                bvid=bvid,
                window=window,
                visibility=exc.visibility,
                metrics=None,
                source="bilibili-public-view-v2",
                error=str(exc),
                raw_payload={"platform_code": exc.code},
            )
        creator_status = (metrics.get("creator_analytics") or {}).get("status")
        snapshot_source = (
            "bilibili-public+creator-analytics-v3"
            if creator_status in {"available", "partial", "unavailable"}
            else "bilibili-public-view-v2"
        )
        snapshot = self._analytics.record_metric_snapshot(
            candidate_id=candidate_id,
            bvid=bvid,
            window=window,
            visibility="visible",
            metrics=metrics,
            source=snapshot_source,
            raw_payload=metrics,
        )
        creator_analytics = metrics.get("creator_analytics")
        if isinstance(creator_analytics, dict):
            structured = self._analytics.record_creator_metric_snapshot(
                candidate_id=candidate_id,
                bvid=bvid,
                window=window,
                analytics=creator_analytics,
                public_metrics=metrics,
            )
            snapshot["creator_analytics"] = {
                "status": structured["analytics_status"],
                "hourly_ready": bool(structured["hourly_ready"]),
                "daily_ready": bool(structured["daily_ready"]),
                "exposure_base_index": structured["exposure_base_index"],
            }
        if window == "12h":
            self._analytics.record_outcome(
                candidate_id,
                int(metrics["views"]),
                int(metrics["likes"]),
                int(metrics["comments"]),
            )
        return snapshot

    def monitor(
        self,
        *,
        metrics_collector: Any | None = None,
        performance_model: Any | None = None,
    ) -> dict[str, Any]:
        captured, pending, errors = 0, 0, []
        collector = metrics_collector or self._metrics()
        now = datetime.now(timezone.utc)
        for candidate in self._candidates.candidates(
            state=CandidateState.PUBLISHED
        ):
            if self._analytics.has_outcome(candidate["id"]):
                continue
            metadata = candidate.get("metadata", {})
            bvid = metadata.get("bilibili_bvid")
            published_at = metadata.get("bilibili_published_at")
            if not bvid or not published_at:
                pending += 1
                continue
            try:
                published = datetime.fromisoformat(
                    published_at.replace("Z", "+00:00")
                )
                if (now - published).total_seconds() < 12 * 3600:
                    pending += 1
                    continue
                collect = getattr(collector, "collect", None)
                outcome = (
                    collect(bvid)
                    if callable(collect)
                    else collector.fetch(bvid)
                )
                self._analytics.record_outcome(
                    candidate["id"],
                    outcome["views"],
                    outcome["likes"],
                    outcome["comments"],
                )
                captured += 1
            except Exception as exc:
                errors.append(
                    {"candidate_id": candidate["id"], "error": str(exc)}
                )
        training = (
            self.train(performance_model=performance_model)
            if captured
            else {"trained": False, "reason": "no_new_outcomes"}
        )
        return {
            "captured": captured,
            "pending": pending,
            "errors": errors,
            "accuracy": self._analytics.prediction_accuracy(
                self._settings.prediction_success_smape
            ),
            "training": training,
        }

    def record_outcome(
        self, candidate_id: str, views: int, likes: int, comments: int
    ) -> dict[str, Any]:
        self._analytics.record_outcome(candidate_id, views, likes, comments)
        return {
            **self._analytics.prediction_accuracy(
                self._settings.prediction_success_smape
            ),
            "selection_feedback": {
                "trained": False,
                "reason": "automatic_calibration_disabled",
                "active_profile": self._active_strategy_profile(),
            },
        }

    def train(self, *, performance_model: Any | None = None) -> dict[str, Any]:
        model = performance_model or self._performance_model()
        prediction = model.train(self._analytics.training_rows())
        return {
            **prediction,
            "selection_feedback": {
                "trained": False,
                "reason": "operator_review_required",
                "active_profile": self._active_strategy_profile(),
            },
        }

    @staticmethod
    def _require_approved(candidate: dict[str, Any]) -> None:
        if candidate["state"] != CandidateState.APPROVED.value:
            raise PermissionError(
                "candidate must pass authorization and the configured approval gate"
            )

    @staticmethod
    def _localized_publish_title(candidate: dict[str, Any]) -> str:
        intelligence = (candidate.get("metadata") or {}).get("intelligence") or {}
        raw_title = str(intelligence.get("chinese_title") or "").strip()
        if not raw_title:
            raise PermissionError(
                "publishing requires a generated Chinese title; "
                "refusing to use the source title"
            )
        title = format_bilibili_title(raw_title)
        if not re.search(r"[\u4e00-\u9fff]", title):
            raise PermissionError(
                "publishing requires a generated Chinese title; "
                "refusing to use the source title"
            )
        return title

    @staticmethod
    def _hash(payload: Any) -> str:
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
        return hashlib.sha256(encoded).hexdigest()
