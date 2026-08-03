from __future__ import annotations

from typing import Any

from ..core.plugins import Capability
from ..feedback import METRIC_JOB_KIND, enqueue_next_metric_collection
from ..tasks import TaskQueue
from .task_catalog_context import Job, JobHandler, TaskCatalogContext


class FeedbackTaskRegistrar:
    """Operational monitoring and post-publication metric collection jobs."""

    def __init__(self, context: TaskCatalogContext) -> None:
        self._context = context

    def handlers(self) -> dict[str, JobHandler]:
        return {
            "monitor.once": self._monitor_once,
            METRIC_JOB_KIND: self._metrics_capture,
        }

    def _monitor_once(self, _job: Job) -> dict[str, Any]:
        return self._context.service.monitor_once(
            metrics_collector=self._context.plugin(
                Capability.METRICS_COLLECTOR
            ),
            performance_model=self._context.plugin(
                Capability.PERFORMANCE_MODEL
            ),
        )

    def _metrics_capture(self, job: Job) -> dict[str, Any]:
        payload = job["payload"]
        candidate_id = str(payload["candidate_id"])
        window = str(payload["window"])
        candidate = self._context.service.store.get_candidate(candidate_id)
        current_bvid = str(
            (candidate.get("metadata") or {}).get("bilibili_bvid") or ""
        )
        if current_bvid != str(payload.get("bvid") or ""):
            raise ValueError("metric job publication identity is stale")
        snapshot = self._context.service.capture_publication_metrics(
            candidate_id,
            window,
            metrics_collector=self._context.plugin(
                Capability.METRICS_COLLECTOR,
                profile="playback-feedback-v2",
            ),
        )
        next_job = enqueue_next_metric_collection(
            TaskQueue(self._context.service.store),
            candidate,
            after_window=window,
            backfill=bool(payload.get("backfill", False)),
        )
        return {
            "candidate_id": candidate_id,
            "bvid": current_bvid,
            "window": window,
            "snapshot": snapshot,
            "next_job": (
                {
                    "id": next_job["id"],
                    "window": next_job["payload"]["window"],
                    "available_at": next_job["available_at"],
                }
                if next_job
                else None
            ),
        }
