from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from ..core.plugins import Capability
from ..runtime.resources import (
    PRIMARY_GPU_RESOURCE,
    LeasedCapability,
    ResourceLeaseManager,
)
from ..runtime.registry import PluginRegistry


Job = dict[str, Any]
JobHandler = Callable[[Job], dict[str, Any]]


class TaskCatalogContext:
    """Shared infrastructure for task registrars, not workflow orchestration."""

    def __init__(
        self,
        service: Any,
        registry: PluginRegistry,
        plugin_ids: Mapping[Capability, str],
    ) -> None:
        self.service = service
        self.registry = registry
        self.plugin_ids = dict(plugin_ids)

    def plugin(
        self,
        capability: Capability,
        *,
        plugin_id: str | None = None,
        profile: str = "default",
    ) -> Any:
        selected_id = plugin_id or self.plugin_ids.get(capability)
        plugin = self.registry.resolve(capability, plugin_id=selected_id)
        plugin.preflight({"profile": profile})
        return plugin

    def resource_manager(self) -> ResourceLeaseManager:
        return ResourceLeaseManager(
            self.service.store,
            lease_seconds=getattr(
                self.service.settings, "worker_lease_seconds", 900
            ),
        )

    def publisher(self, *, execute: bool, owner: str = "") -> Any:
        plugin = self.registry.resolve(
            Capability.PUBLISHER,
            plugin_id=self.plugin_ids[Capability.PUBLISHER],
        )
        plugin.preflight(
            {
                "profile": "default",
                "execute": execute,
                "publish_enabled": bool(self.service.settings.publish_enabled),
            }
        )
        if not execute or not owner:
            return plugin
        return LeasedCapability(
            plugin,
            self.resource_manager(),
            method="publish",
            resource="bilibili.publish",
            owner=owner,
        )

    def production_plugins(self, *, owner: str = "") -> dict[str, Any]:
        separator = None
        if self.service.settings.audio_separator_enabled:
            separator = self.registry.resolve(
                Capability.AUDIO_SEPARATOR,
                plugin_id=self.plugin_ids[Capability.AUDIO_SEPARATOR],
            )
            if owner:
                separator = LeasedCapability(
                    separator,
                    self.resource_manager(),
                    method="separate",
                    resource=PRIMARY_GPU_RESOURCE,
                    owner=f"{owner}:audio-separation",
                    capacity=getattr(
                        self.service.settings, "gpu_memory_budget_gib", 20
                    ),
                    units=getattr(
                        self.service.settings, "gpu_audio_separation_gib", 8
                    ),
                )
        cover = self.registry.resolve(
            Capability.COVER_PRODUCER,
            plugin_id=self.plugin_ids[Capability.COVER_PRODUCER],
        )
        if owner:
            cover = LeasedCapability(
                cover,
                self.resource_manager(),
                method="generate_cover",
                resource=PRIMARY_GPU_RESOURCE,
                owner=f"{owner}:cover-generation",
                capacity=getattr(
                    self.service.settings, "gpu_memory_budget_gib", 20
                ),
                units=getattr(
                    self.service.settings, "gpu_cover_generation_gib", 8
                ),
            )
        return {
            "subtitle_translator": self.registry.resolve(
                Capability.SUBTITLE_TRANSLATOR,
                plugin_id=self.plugin_ids[Capability.SUBTITLE_TRANSLATOR],
            ),
            "audio_separator": separator,
            "intelligence_provider": self.registry.resolve(
                Capability.CONTENT_INTELLIGENCE,
                plugin_id=self.plugin_ids[Capability.CONTENT_INTELLIGENCE],
            ),
            "cover_producer": cover,
        }
