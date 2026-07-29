from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from transfer_hub.core.plugins import Capability, PluginDescriptor

from ._adapter import DelegatingPlugin, HealthCheck


DedupeCall = Callable[[str], Mapping[str, Any]]
BatchDedupeCall = Callable[[], Mapping[str, Any]]


class BilibiliDuplicateDetector(DelegatingPlugin):
    def __init__(
        self,
        check_candidate_duplicate: DedupeCall,
        check_creator_duplicate: DedupeCall,
        dedupe_all: BatchDedupeCall,
        *,
        health_check: HealthCheck | None = None,
        plugin_version: str = "1.0.0",
        profiles: tuple[str, ...] = ("default",),
    ) -> None:
        self.require_callable(
            check_candidate_duplicate,
            "check_candidate_duplicate",
        )
        self.require_callable(
            check_creator_duplicate,
            "check_creator_duplicate",
        )
        self.require_callable(dedupe_all, "dedupe_all")
        super().__init__(
            PluginDescriptor(
                plugin_id="bilibili.duplicate-detector",
                plugin_version=plugin_version,
                capabilities=(Capability.DUPLICATE_DETECTOR,),
                profiles=profiles,
                configuration_schema_version="1",
                artifact_schema_versions={},
            ),
            health_check=health_check,
        )
        self._check_candidate_duplicate = check_candidate_duplicate
        self._check_creator_duplicate = check_creator_duplicate
        self._dedupe_all = dedupe_all

    def check_candidate_duplicate(
        self,
        candidate_id: str,
    ) -> Mapping[str, Any]:
        return self._check_candidate_duplicate(candidate_id)
    def check_creator_duplicate(
        self,
        creator_id: str,
    ) -> Mapping[str, Any]:
        return self._check_creator_duplicate(creator_id)

    def dedupe_all(self) -> Mapping[str, Any]:
        return self._dedupe_all()


class LocalDuplicateDetector(DelegatingPlugin):
    def __init__(
        self,
        check_candidate_duplicate: DedupeCall,
        *,
        health_check: HealthCheck | None = None,
        plugin_version: str = "1.0.0",
        profiles: tuple[str, ...] = ("default",),
    ) -> None:
        self.require_callable(
            check_candidate_duplicate,
            "check_candidate_duplicate",
        )
        super().__init__(
            PluginDescriptor(
                plugin_id="local.duplicate-detector",
                plugin_version=plugin_version,
                capabilities=(Capability.DUPLICATE_DETECTOR,),
                profiles=profiles,
                configuration_schema_version="1",
                artifact_schema_versions={},
            ),
            health_check=health_check,
        )
        self._check_candidate_duplicate = check_candidate_duplicate

    def check_candidate_duplicate(
        self,
        candidate_id: str,
    ) -> Mapping[str, Any]:
        return self._check_candidate_duplicate(candidate_id)
