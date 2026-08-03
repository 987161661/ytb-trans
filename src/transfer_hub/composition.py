from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from .application.task_catalog import TransferTaskCatalog
from .config import Settings
from .core.plugins import Plugin
from .plugins.audio import AudioSeparatorPlugin
from .plugins.cover import ExistingCoverProducer
from .plugins.dedupe import (
    BilibiliDuplicateDetector,
    LocalDuplicateDetector,
)
from .plugins.discovery import (
    TrendRadarContentSource,
    YouTubeContentSource,
)
from .plugins.intelligence import MiniMaxContentIntelligence
from .plugins.metrics import BilibiliMetricsCollectorPlugin
from .plugins.performance import EngagementPerformanceModelPlugin
from .plugins.publishing import BilibiliPublisherPlugin
from .plugins.translation import SubtitleTranslatorPlugin
from .radar import HotTopicRadar, TrendRadarAdapter
from .runtime.dependencies import build_transfer_hub_dependencies
from .runtime.registry import PluginRegistry
from .service import TransferService
from .tasks import TaskExecutor, TaskQueue, Worker


ServiceFactory = Callable[[Settings], Any]
RadarFactory = Callable[[Any, Settings], Any]


class TransferHubCompositionRoot:
    """The sole object graph owner for Transfer Hub runtime dependencies."""

    PLUGIN_IDS = frozenset(
        {
            "youtube.content-source",
            "trendradar.content-source",
            "bilibili.duplicate-detector",
            "local.duplicate-detector",
            "minimax.content-intelligence",
            "transfer-hub.cover-producer",
            "minimax.subtitle-translator",
            "bs-roformer.audio-separator",
            "bilibili-publisher",
            "bilibili-metrics",
            "engagement-performance-model",
            "minimax.feedback-analyst",
            "transfer-hub.feedback-data-provider",
        }
    )

    def __init__(
        self,
        settings: Settings,
        *,
        service_factory: ServiceFactory | None = None,
        radar_factory: RadarFactory | None = None,
        plugin_overrides: Mapping[str, Plugin] | None = None,
    ) -> None:
        self._settings = settings
        self._service_factory = service_factory
        self._radar_factory = radar_factory or self._default_radar_factory
        self._plugin_overrides = dict(plugin_overrides or {})
        self._service: Any | None = None
        self._radar: Any | None = None
        self._queue: TaskQueue | None = None
        self._executor: TaskExecutor | None = None
        self._registry: PluginRegistry | None = None

    @property
    def service(self) -> TransferService:
        if self._service is None:
            service = (
                self._service_factory(self._settings)
                if self._service_factory is not None
                else TransferService(
                    self._settings,
                    dependencies=build_transfer_hub_dependencies(
                        self._settings
                    ),
                )
            )
            service.initialize()
            analyst_override = self._plugin_overrides.get(
                "minimax.feedback-analyst"
            )
            if analyst_override is not None:
                configure = getattr(service, "configure_feedback_analyst", None)
                if not callable(configure):
                    raise TypeError(
                        "service does not support feedback analyst replacement"
                    )
                configure(analyst_override)
            provider_override = self._plugin_overrides.get(
                "transfer-hub.feedback-data-provider"
            )
            if provider_override is not None:
                configure = getattr(
                    service, "configure_feedback_data_provider", None
                )
                if not callable(configure):
                    raise TypeError(
                        "service does not support feedback data replacement"
                    )
                configure(provider_override)
            self._service = service
        return self._service

    @property
    def radar(self) -> HotTopicRadar:
        if self._radar is None:
            self._radar = self._radar_factory(self.service, self._settings)
        return self._radar

    @property
    def queue(self) -> TaskQueue:
        if self._queue is None:
            self._queue = TaskQueue(self.service.store)
        return self._queue

    @property
    def registry(self) -> PluginRegistry:
        if self._registry is None:
            registry = PluginRegistry(allowed_plugin_ids=self.PLUGIN_IDS)
            builtins = {
                plugin.descriptor.plugin_id: plugin
                for plugin in self._builtin_plugins()
            }
            unknown = set(self._plugin_overrides) - set(builtins)
            if unknown:
                raise ValueError(
                    "plugin overrides must replace built-in ids: "
                    + ", ".join(sorted(unknown))
                )
            for plugin_id, default_plugin in builtins.items():
                plugin = self._plugin_overrides.get(
                    plugin_id, default_plugin
                )
                if plugin.descriptor.plugin_id != plugin_id:
                    raise ValueError(
                        "plugin override id does not match its replacement slot: "
                        f"{plugin_id}"
                    )
                registry.register(plugin)
            self._registry = registry
        return self._registry

    def worker(self, *, worker_id: str | None = None) -> Worker:
        return Worker(
            self.service.store,
            self._task_executor,
            worker_id=worker_id,
            lease_seconds=self._settings.worker_lease_seconds,
        )

    @property
    def _task_executor(self) -> TaskExecutor:
        if self._executor is None:
            catalog = TransferTaskCatalog(self.service, self.registry)
            self._executor = TaskExecutor(catalog.handlers())
        return self._executor

    def _builtin_plugins(self) -> tuple[Any, ...]:
        service = self.service
        discovery = getattr(service, "discovery_application", service)
        duplicate_screening = getattr(service, "duplicate_screening", service)
        subtitle_translation = getattr(service, "subtitle_translation", service)
        audio_separation = getattr(service, "audio_separation", service)
        intelligence = getattr(service, "content_intelligence", None)
        plugins: list[Any] = [
            YouTubeContentSource(
                discovery.discover_followed,
                discovery.discover_topic,
                discovery.discover_related_topics,
                health_check=self._youtube_health,
                plugin_version="builtin-v2",
            ),
            TrendRadarContentSource(
                self.radar.scan,
                health_check=self._trendradar_health,
                plugin_version="builtin-v1",
            ),
            BilibiliDuplicateDetector(
                duplicate_screening.check_candidate_duplicate,
                duplicate_screening.check_creator_duplicate,
                duplicate_screening.dedupe_all,
                health_check=self._always_ready,
                plugin_version="builtin-v1",
            ),
            LocalDuplicateDetector(
                duplicate_screening.check_candidate_duplicate,
                health_check=self._always_ready,
                plugin_version="builtin-v1",
            ),
            (
                MiniMaxContentIntelligence(
                    intelligence,
                    health_check=self._minimax_health,
                    plugin_version="builtin-v1",
                )
                if intelligence is not None
                else MiniMaxContentIntelligence(
                    service.enrich_candidate,
                    translate_titles=service.generate_radar_title_translations,
                    health_check=self._minimax_health,
                    plugin_version="builtin-v1",
                )
            ),
            ExistingCoverProducer(
                getattr(service, "cover_production", service),
                health_check=self._cover_health,
                plugin_version="builtin-v1",
            ),
            SubtitleTranslatorPlugin(
                subtitle_translation.translate_subtitles_once,
                health_check=self._minimax_health,
                plugin_version="builtin-v1",
            ),
            AudioSeparatorPlugin(
                audio_separation.separate_audio,
                health_check=self._audio_separator_health,
                plugin_version="builtin-v1",
            ),
            BilibiliPublisherPlugin(
                service.publisher.publish,
                readiness=service.publisher.status,
                execution_enabled=lambda: bool(
                    self._settings.publish_enabled
                ),
            ),
            BilibiliMetricsCollectorPlugin(
                service.metrics.fetch,
                readiness=self._always_ready,
            ),
            EngagementPerformanceModelPlugin(
                service.predictor.predict,
                service.predictor.train,
                readiness=self._performance_health,
            ),
        ]
        for attribute in ("feedback_analyst", "feedback_data_provider"):
            plugin = getattr(service, attribute, None)
            if plugin is not None:
                plugins.append(plugin)
        return tuple(plugins)

    @staticmethod
    def _default_radar_factory(
        service: TransferService,
        settings: Settings,
    ) -> HotTopicRadar:
        provider = TrendRadarAdapter(
            settings.root,
            settings.trendradar_database_glob,
        )
        return HotTopicRadar(service.store, provider)

    def _youtube_health(self) -> Mapping[str, Any]:
        status = self.service.youtube_status()
        return {
            "available": True,
            "status": "ready",
            "api_configured": bool(status.get("configured", False)),
            "fallback": "yt-dlp",
        }

    def _trendradar_health(self) -> Mapping[str, Any]:
        provider = getattr(self.radar, "provider", None)
        status_method = getattr(provider, "status", None)
        if not callable(status_method):
            return self._always_ready()
        status = status_method()
        return {
            "available": bool(status.get("connected", False)),
            "status": str(status.get("state") or "unavailable"),
            "input_format": str(status.get("input_format") or ""),
            "files_seen": int(status.get("files_seen") or 0),
        }

    def _minimax_health(self) -> Mapping[str, Any]:
        status = self.service.minimax_status()
        available = bool(
            status.get("enabled", False)
            and status.get("configured", False)
        )
        return {
            "available": available,
            "status": "ready" if available else "not_ready",
            "model": str(status.get("model") or ""),
            "region": str(status.get("region") or ""),
        }

    def _cover_health(self) -> Mapping[str, Any]:
        if not self._settings.cover_ai_enabled:
            return {
                "available": True,
                "status": "ready",
                "mode": "template",
            }
        minimax = self.service.minimax_status()
        comfyui = self.service.comfyui_cover.status()
        available = bool(
            minimax.get("enabled", False)
            and minimax.get("configured", False)
            and comfyui.get("ready", False)
        )
        return {
            "available": available,
            "status": "ready" if available else "not_ready",
            "mode": "minimax+comfyui+local-font",
            "model": self._settings.cover_comfyui_unet,
        }

    def _performance_health(self) -> Mapping[str, Any]:
        return {
            "available": True,
            "status": "ready",
            "model_loaded": self.service.predictor.model is not None,
        }

    def _audio_separator_health(self) -> Mapping[str, Any]:
        status = self.service.krillin.audio_separator.status()
        available = bool(
            status.get("enabled", False)
            and status.get("runtime_ready", False)
            and status.get("script_ready", False)
            and status.get("models_ready", False)
        )
        return {
            **status,
            "available": available,
            "status": "ready" if available else "not_ready",
        }

    @staticmethod
    def _always_ready() -> Mapping[str, Any]:
        return {"available": True, "status": "ready"}
