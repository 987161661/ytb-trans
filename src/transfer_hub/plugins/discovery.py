from __future__ import annotations

from collections.abc import Callable, Mapping, Set
from typing import Any

from transfer_hub.core.plugins import Capability, PluginDescriptor

from ._adapter import DelegatingPlugin, HealthCheck


FollowedDiscovery = Callable[..., Mapping[str, Any]]
TopicDiscovery = Callable[..., Mapping[str, Any]]
RelatedTopicDiscovery = Callable[..., Mapping[str, Any]]
RadarScan = Callable[[list[str], int], Mapping[str, Any]]


class YouTubeContentSource(DelegatingPlugin):
    def __init__(
        self,
        discover_followed: FollowedDiscovery,
        discover_topic: TopicDiscovery,
        discover_related_topics: RelatedTopicDiscovery | None = None,
        *,
        health_check: HealthCheck | None = None,
        plugin_version: str = "1.0.0",
        profiles: tuple[str, ...] = ("default",),
    ) -> None:
        self.require_callable(discover_followed, "discover_followed")
        self.require_callable(discover_topic, "discover_topic")
        if discover_related_topics is not None:
            self.require_callable(
                discover_related_topics, "discover_related_topics"
            )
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
        self._discover_related_topics = discover_related_topics

    def discover_followed(
        self,
        limit_per_creator: int | None = None,
        *,
        creator_ids: Set[str] | None = None,
        performance_model: Any | None = None,
    ) -> Mapping[str, Any]:
        kwargs: dict[str, Any] = {"creator_ids": creator_ids}
        if performance_model is not None:
            kwargs["performance_model"] = performance_model
        return self._discover_followed(limit_per_creator, **kwargs)

    def discover_topic(
        self,
        topic: str,
        limit: int | None = None,
        *,
        performance_model: Any | None = None,
    ) -> Mapping[str, Any]:
        if performance_model is None:
            return self._discover_topic(topic, limit)
        return self._discover_topic(
            topic,
            limit,
            performance_model=performance_model,
        )

    def discover_related_topics(
        self,
        topics: list[str],
        limit: int,
        *,
        seed: str,
        max_topic_queries: int = 4,
        excluded_source_ids: Set[str] | None = None,
        excluded_channel_ids: Set[str] | None = None,
        performance_model: Any | None = None,
    ) -> Mapping[str, Any]:
        if self._discover_related_topics is None:
            raise RuntimeError(
                "content source does not support related-topic discovery"
            )
        kwargs: dict[str, Any] = {
            "seed": seed,
            "max_topic_queries": max_topic_queries,
            "excluded_source_ids": excluded_source_ids,
            "excluded_channel_ids": excluded_channel_ids,
        }
        if performance_model is not None:
            kwargs["performance_model"] = performance_model
        return self._discover_related_topics(topics, limit, **kwargs)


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
