from __future__ import annotations

from collections.abc import Callable, Mapping, Set
from typing import Any

from transfer_hub.core.plugins import Capability, PluginDescriptor

from ._adapter import DelegatingPlugin, HealthCheck


FollowedDiscovery = Callable[..., Mapping[str, Any]]
TopicDiscovery = Callable[..., Mapping[str, Any]]
RadarScan = Callable[[list[str], int], Mapping[str, Any]]


class YouTubeContentSource(DelegatingPlugin):
    def __init__(
        self,
        discover_followed: FollowedDiscovery,
        discover_topic: TopicDiscovery,
        *,
        health_check: HealthCheck | None = None,
        plugin_version: str = "1.0.0",
        profiles: tuple[str, ...] = ("default",),
    ) -> None:
        self.require_callable(discover_followed, "discover_followed")
        self.require_callable(discover_topic, "discover_topic")
        super().__init__(
            PluginDescriptor(
                plugin_id="youtube.content-source",
                plugin_version=plugin_version,
                capabilities=(Capability.CONTENT_SOURCE,),
                profiles=profiles,
                configuration_schema_version="1",
                artifact_schema_versions={},
            ),
            health_check=health_check,
        )
        self._discover_followed = discover_followed
        self._discover_topic = discover_topic

    def discover_followed(
        self,
        limit_per_creator: int | None = None,
        *,
        creator_ids: Set[str] | None = None,
    ) -> Mapping[str, Any]:
        return self._discover_followed(
            limit_per_creator,
            creator_ids=creator_ids,
        )

    def discover_topic(
        self,
        topic: str,
        limit: int | None = None,
    ) -> Mapping[str, Any]:
        return self._discover_topic(topic, limit)


class TrendRadarContentSource(DelegatingPlugin):
    def __init__(
        self,
        scan: RadarScan,
        *,
        health_check: HealthCheck | None = None,
        plugin_version: str = "1.0.0",
        profiles: tuple[str, ...] = ("default",),
    ) -> None:
        self.require_callable(scan, "scan")
        super().__init__(
            PluginDescriptor(
                plugin_id="trendradar.content-source",
                plugin_version=plugin_version,
                capabilities=(Capability.CONTENT_SOURCE,),
                profiles=profiles,
                configuration_schema_version="1",
                artifact_schema_versions={},
            ),
            health_check=health_check,
        )
        self._scan = scan

    def scan(
        self,
        topics: list[str],
        limit: int = 100,
    ) -> Mapping[str, Any]:
        return self._scan(list(topics), limit)
