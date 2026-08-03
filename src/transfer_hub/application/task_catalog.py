from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..core.plugins import Capability
from ..runtime.registry import PluginRegistry
from .task_catalog_context import JobHandler, TaskCatalogContext
from .task_discovery import DiscoveryTaskRegistrar
from .task_feedback import FeedbackTaskRegistrar
from .task_localization import LocalizationTaskRegistrar
from .task_module_testing import ModuleTestingTaskRegistrar
from .task_production import ProductionTaskRegistrar


class TransferTaskCatalog:
    """Compose durable task handlers from cohesive application registrars.

    ``handlers()`` remains the queue-facing API. Each registrar owns a related
    slice of the workflow while this catalog owns only plugin selection and
    assembly.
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
        selected_plugin_ids = dict(self.DEFAULT_PLUGIN_IDS)
        for capability, plugin_id in (plugin_ids or {}).items():
            selected_plugin_ids[Capability(capability)] = plugin_id
        context = TaskCatalogContext(service, registry, selected_plugin_ids)
        self._registrars = (
            DiscoveryTaskRegistrar(context),
            LocalizationTaskRegistrar(context),
            ProductionTaskRegistrar(context),
            FeedbackTaskRegistrar(context),
            ModuleTestingTaskRegistrar(context),
        )

    def handlers(self) -> dict[str, JobHandler]:
        handlers: dict[str, JobHandler] = {}
        for registrar in self._registrars:
            registered = registrar.handlers()
            duplicates = set(handlers).intersection(registered)
            if duplicates:
                raise ValueError(
                    "durable task kind registered more than once: "
                    + ", ".join(sorted(duplicates))
                )
            handlers.update(registered)
        return handlers
