from __future__ import annotations

from typing import Any

from ..core.plugins import Capability
from .task_catalog_context import Job, JobHandler, TaskCatalogContext


class DiscoveryTaskRegistrar:
    """Discovery, deduplication, selection, and candidate preparation jobs."""

    def __init__(self, context: TaskCatalogContext) -> None:
        self._context = context

    def handlers(self) -> dict[str, JobHandler]:
        return {
            "radar.scan": self._radar_scan,
            "discovery.followed": self._discover_followed,
            "discovery.topic": self._discover_topic,
            "youtube.radar": self._youtube_radar,
            "dedupe.all": self._dedupe_all,
            "selection.batch": self._selection_batch,
            "candidate.preprocess": self._candidate_preprocess,
        }

    def _radar_scan(self, job: Job) -> dict[str, Any]:
        payload = job["payload"]
        plugin = self._context.plugin(
            Capability.CONTENT_SOURCE,
            plugin_id="trendradar.content-source",
        )
        return dict(
            plugin.scan(
                list(payload.get("topics") or []),
                int(payload.get("limit") or 100),
            )
        )

    def _discover_followed(self, _job: Job) -> dict[str, Any]:
        plugin = self._context.plugin(Capability.CONTENT_SOURCE)
        performance = self._context.plugin(Capability.PERFORMANCE_MODEL)
        return dict(plugin.discover_followed(performance_model=performance))

    def _discover_topic(self, job: Job) -> dict[str, Any]:
        plugin = self._context.plugin(Capability.CONTENT_SOURCE)
        performance = self._context.plugin(Capability.PERFORMANCE_MODEL)
        return dict(
            plugin.discover_topic(
                str(job["payload"]["topic"]),
                performance_model=performance,
            )
        )

    def _youtube_radar(self, job: Job) -> dict[str, Any]:
        payload = job["payload"]
        source = self._context.plugin(Capability.CONTENT_SOURCE)
        duplicate_detector = self._context.plugin(
            Capability.DUPLICATE_DETECTOR
        )
        performance = self._context.plugin(Capability.PERFORMANCE_MODEL)
        intelligence = self._context.plugin(Capability.CONTENT_INTELLIGENCE)
        return self._context.service.discovery_application.youtube_video_radar(
            list(payload.get("categories") or []),
            include_followed=bool(payload.get("include_followed", True)),
            dedupe=bool(payload.get("dedupe", True)),
            content_source=source,
            duplicate_detector=duplicate_detector,
            performance_model=performance,
            title_translator=intelligence.translate_titles,
        )

    def _dedupe_all(self, _job: Job) -> dict[str, Any]:
        return dict(
            self._context.plugin(Capability.DUPLICATE_DETECTOR).dedupe_all()
        )

    def _selection_batch(self, job: Job) -> dict[str, Any]:
        payload = job["payload"]
        return self._context.service.create_topic_selection_batch(
            seed=str(payload.get("seed") or "") or None,
            content_source=self._context.plugin(Capability.CONTENT_SOURCE),
            performance_model=self._context.plugin(
                Capability.PERFORMANCE_MODEL
            ),
        )

    def _candidate_preprocess(self, job: Job) -> dict[str, Any]:
        payload = job["payload"]
        duplicate_detector = self._context.plugin(
            Capability.DUPLICATE_DETECTOR
        )
        intelligence = self._context.plugin(Capability.CONTENT_INTELLIGENCE)
        cover = self._context.plugin(Capability.COVER_PRODUCER)
        return self._context.service.agent_preprocess(
            str(payload["candidate_id"]),
            require_dedupe=bool(payload.get("require_dedupe", True)),
            duplicate_detector=duplicate_detector.check_candidate_duplicate,
            intelligence_provider=intelligence.enrich_candidate,
            cover_producer=cover.generate_cover,
        )
