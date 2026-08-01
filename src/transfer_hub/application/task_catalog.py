from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from ..core.plugins import Capability
from ..runtime.registry import PluginRegistry
from ..tasks import TaskQueue


Job = dict[str, Any]
JobHandler = Callable[[Job], dict[str, Any]]


class TransferTaskCatalog:
    """Compose durable job kinds from plugins and application use cases.

    Queue dispatch knows only the returned handler mapping.  Replaceable leaf
    behavior is resolved through ``PluginRegistry``; multi-stage orchestration
    remains an application concern owned by ``TransferService``.
    """

    DEFAULT_PLUGIN_IDS: Mapping[Capability, str] = {
        Capability.CONTENT_SOURCE: "youtube.content-source",
        Capability.DUPLICATE_DETECTOR: "bilibili.duplicate-detector",
        Capability.CONTENT_INTELLIGENCE: "minimax.content-intelligence",
        Capability.COVER_PRODUCER: "transfer-hub.cover-producer",
        Capability.SUBTITLE_TRANSLATOR: "minimax.subtitle-translator",
        Capability.AUDIO_SEPARATOR: "bs-roformer.audio-separator",
        Capability.PUBLISHER: "bilibili-publisher",
        Capability.METRICS_COLLECTOR: "bilibili-metrics",
        Capability.PERFORMANCE_MODEL: "engagement-performance-model",
    }

    def __init__(
        self,
        service: Any,
        registry: PluginRegistry,
        *,
        plugin_ids: Mapping[Capability | str, str] | None = None,
    ) -> None:
        self._service = service
        self._registry = registry
        self._plugin_ids = dict(self.DEFAULT_PLUGIN_IDS)
        for capability, plugin_id in (plugin_ids or {}).items():
            self._plugin_ids[Capability(capability)] = plugin_id

    def handlers(self) -> dict[str, JobHandler]:
        return {
            "radar.scan": self._radar_scan,
            "discovery.followed": self._discover_followed,
            "discovery.topic": self._discover_topic,
            "youtube.radar": self._youtube_radar,
            "dedupe.all": self._dedupe_all,
            "selection.batch": self._selection_batch,
            "candidate.preprocess": self._candidate_preprocess,
            "candidate.localize": self._candidate_localize,
            "production.campaign": self._production_campaign,
            "candidate.production": self._candidate_production,
            "candidate.subtitle_compare": self._subtitle_compare,
            "candidate.audio_separate": self._audio_separate,
            "monitor.once": self._monitor_once,
        }

    def _plugin(
        self,
        capability: Capability,
        *,
        plugin_id: str | None = None,
        profile: str = "default",
    ) -> Any:
        selected_id = plugin_id or self._plugin_ids.get(capability)
        plugin = self._registry.resolve(capability, plugin_id=selected_id)
        plugin.preflight({"profile": profile})
        return plugin

    def _radar_scan(self, job: Job) -> dict[str, Any]:
        payload = job["payload"]
        plugin = self._plugin(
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
        plugin = self._plugin(Capability.CONTENT_SOURCE)
        performance = self._plugin(Capability.PERFORMANCE_MODEL)
        return dict(
            plugin.discover_followed(performance_model=performance)
        )

    def _discover_topic(self, job: Job) -> dict[str, Any]:
        plugin = self._plugin(Capability.CONTENT_SOURCE)
        performance = self._plugin(Capability.PERFORMANCE_MODEL)
        return dict(
            plugin.discover_topic(
                str(job["payload"]["topic"]),
                performance_model=performance,
            )
        )

    def _youtube_radar(self, job: Job) -> dict[str, Any]:
        payload = job["payload"]
        source = self._plugin(Capability.CONTENT_SOURCE)
        duplicate_detector = self._plugin(
            Capability.DUPLICATE_DETECTOR
        )
        performance = self._plugin(Capability.PERFORMANCE_MODEL)
        intelligence = self._plugin(Capability.CONTENT_INTELLIGENCE)
        return self._service.youtube_video_radar(
            list(payload.get("categories") or []),
            include_followed=bool(payload.get("include_followed", True)),
            dedupe=bool(payload.get("dedupe", True)),
            content_source=source,
            duplicate_detector=duplicate_detector,
            performance_model=performance,
            title_translator=intelligence.translate_titles,
        )

    def _dedupe_all(self, _job: Job) -> dict[str, Any]:
        plugin = self._plugin(Capability.DUPLICATE_DETECTOR)
        return dict(plugin.dedupe_all())

    def _selection_batch(self, job: Job) -> dict[str, Any]:
        payload = job["payload"]
        source = self._plugin(Capability.CONTENT_SOURCE)
        performance = self._plugin(Capability.PERFORMANCE_MODEL)
        return self._service.create_topic_selection_batch(
            seed=str(payload.get("seed") or "") or None,
            content_source=source,
            performance_model=performance,
        )

    def _candidate_preprocess(self, job: Job) -> dict[str, Any]:
        payload = job["payload"]
        duplicate_detector = self._plugin(
            Capability.DUPLICATE_DETECTOR
        )
        intelligence = self._plugin(Capability.CONTENT_INTELLIGENCE)
        cover = self._plugin(Capability.COVER_PRODUCER)
        return self._service.agent_preprocess(
            str(payload["candidate_id"]),
            require_dedupe=bool(payload.get("require_dedupe", True)),
            duplicate_detector=duplicate_detector.check_candidate_duplicate,
            intelligence_provider=intelligence.enrich_candidate,
            cover_producer=cover.generate_cover,
        )

    def _candidate_localize(self, job: Job) -> dict[str, Any]:
        payload = job["payload"]
        engine_id = str(payload.get("engine_id") or "").strip()
        if bool(payload.get("execute", True)):
            selected_engine = (
                engine_id
                or self._service.settings.localization_default_engine
            ).strip().lower()
            translator = None
            separator = None
            if selected_engine == "native":
                translator = self._registry.resolve(
                    Capability.SUBTITLE_TRANSLATOR,
                    plugin_id=self._plugin_ids[
                        Capability.SUBTITLE_TRANSLATOR
                    ],
                )
                if self._service.settings.audio_separator_enabled:
                    separator = self._registry.resolve(
                        Capability.AUDIO_SEPARATOR,
                        plugin_id=self._plugin_ids[
                            Capability.AUDIO_SEPARATOR
                        ],
                    )
            return self._service.localize_with_engine(
                str(payload["candidate_id"]),
                engine_id=engine_id or None,
                profile=str(payload.get("profile") or "").strip() or None,
                job_id=str(job["id"]),
                subtitle_translator=translator,
                audio_separator=separator,
            )
        return self._service.localize(
            str(payload["candidate_id"]),
            dry_run=not bool(payload.get("execute", True)),
        )

    def _production_campaign(self, job: Job) -> dict[str, Any]:
        payload = job["payload"]
        campaign_id = str(payload["campaign_id"])
        publisher = self._publisher(execute=True)
        plugins = self._production_plugins()

        def record_campaign_stage(
            stage: str, status: str, stage_payload: dict[str, Any]
        ) -> None:
            safe_payload: dict[str, Any] = {"campaign_id": campaign_id}
            for key in ("round", "candidate_id", "source_id"):
                if key in stage_payload:
                    safe_payload[key] = stage_payload[key]
            error = stage_payload.get("error")
            if error:
                safe_payload["error"] = str(error)[-3000:]
            self._service.store.add_job_stage_event(
                job["id"], stage, status, safe_payload
            )

        return self._service.run_production_campaign(
            campaign_id,
            target_count=int(payload.get("target_count") or 10),
            stage_callback=record_campaign_stage,
            publisher=publisher,
            **plugins,
        )

    def _candidate_production(self, job: Job) -> dict[str, Any]:
        payload = job["payload"]
        candidate_id = str(payload["candidate_id"])
        requested_publish = payload.get("execute_publish")
        execute_publish = (
            bool(
                self._service.settings.unattended_mode
                and self._service.settings.publish_enabled
            )
            if requested_publish is None
            else bool(requested_publish)
        )
        publisher = self._publisher(execute=execute_publish)
        plugins = self._production_plugins()

        def record_stage(
            stage: str, status: str, stage_payload: dict[str, Any]
        ) -> None:
            safe_payload: dict[str, Any] = {"candidate_id": candidate_id}
            error = stage_payload.get("error")
            if error:
                safe_payload["error"] = str(error)[-3000:]
            self._service.store.add_job_stage_event(
                job["id"], stage, status, safe_payload
            )

        result = self._service.run_production(
            candidate_id,
            execute_publish=payload.get("execute_publish"),
            stage_callback=record_stage,
            publisher=publisher,
            **plugins,
        )
        if result.get("published"):
            TaskQueue(self._service.store).enqueue(
                "discovery.followed",
                {"after_candidate_id": candidate_id},
                idempotency_key=f"post-publish-discovery:v1:{candidate_id}",
                priority=15,
                max_attempts=3,
            )
        return result

    def _subtitle_compare(self, job: Job) -> dict[str, Any]:
        plugin = self._plugin(
            Capability.SUBTITLE_TRANSLATOR,
            profile="production",
        )
        return dict(plugin.translate(str(job["payload"]["candidate_id"])))

    def _audio_separate(self, job: Job) -> dict[str, Any]:
        plugin = self._plugin(
            Capability.AUDIO_SEPARATOR,
            profile="production",
        )
        return dict(plugin.separate(str(job["payload"]["candidate_id"])))

    def _monitor_once(self, _job: Job) -> dict[str, Any]:
        metrics = self._plugin(Capability.METRICS_COLLECTOR)
        performance = self._plugin(Capability.PERFORMANCE_MODEL)
        return self._service.monitor_once(
            metrics_collector=metrics,
            performance_model=performance,
        )

    def _publisher(self, *, execute: bool) -> Any:
        plugin_id = self._plugin_ids[Capability.PUBLISHER]
        plugin = self._registry.resolve(
            Capability.PUBLISHER,
            plugin_id=plugin_id,
        )
        plugin.preflight(
            {
                "profile": "default",
                "execute": execute,
                "publish_enabled": bool(
                    self._service.settings.publish_enabled
                ),
            }
        )
        return plugin

    def _production_plugins(self) -> dict[str, Any]:
        separator = None
        if self._service.settings.audio_separator_enabled:
            separator = self._registry.resolve(
                Capability.AUDIO_SEPARATOR,
                plugin_id=self._plugin_ids[Capability.AUDIO_SEPARATOR],
            )
        return {
            "subtitle_translator": self._registry.resolve(
                Capability.SUBTITLE_TRANSLATOR,
                plugin_id=self._plugin_ids[
                    Capability.SUBTITLE_TRANSLATOR
                ],
            ),
            "audio_separator": separator,
            "intelligence_provider": self._registry.resolve(
                Capability.CONTENT_INTELLIGENCE,
                plugin_id=self._plugin_ids[
                    Capability.CONTENT_INTELLIGENCE
                ],
            ),
            "cover_producer": self._registry.resolve(
                Capability.COVER_PRODUCER,
                plugin_id=self._plugin_ids[Capability.COVER_PRODUCER],
            ),
        }
