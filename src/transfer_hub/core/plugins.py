from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Mapping, Protocol, runtime_checkable


class Capability(StrEnum):
    CONTENT_SOURCE = "content_source"
    DUPLICATE_DETECTOR = "duplicate_detector"
    CONTENT_INTELLIGENCE = "content_intelligence"
    COVER_PRODUCER = "cover_producer"
    SUBTITLE_TRANSLATOR = "subtitle_translator"
    AUDIO_SEPARATOR = "audio_separator"
    VIDEO_LOCALIZATION = "video_localization"
    PUBLISHER = "publisher"
    METRICS_COLLECTOR = "metrics_collector"
    PERFORMANCE_MODEL = "performance_model"
    FEEDBACK_DATA_PROVIDER = "feedback_data_provider"
    FEEDBACK_ANALYST = "feedback_analyst"


@dataclass(frozen=True, slots=True)
class PluginDescriptor:
    plugin_id: str
    plugin_version: str
    capabilities: tuple[Capability, ...]
    profiles: tuple[str, ...] = ("default",)
    configuration_schema_version: str = "1"
    artifact_schema_versions: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.plugin_id.strip():
            raise ValueError("plugin id must not be empty")
        if not self.plugin_version.strip():
            raise ValueError("plugin version must not be empty")
        if not self.capabilities:
            raise ValueError("plugin must declare at least one capability")
        if len(set(self.capabilities)) != len(self.capabilities):
            raise ValueError("plugin capabilities must be unique")
        if not self.profiles or any(not value.strip() for value in self.profiles):
            raise ValueError("plugin profiles must not be empty")
        if len(set(self.profiles)) != len(self.profiles):
            raise ValueError("plugin profiles must be unique")


@dataclass(frozen=True, slots=True)
class PluginHealth:
    available: bool
    status: str = ""
    details: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class Plugin(Protocol):
    @property
    def descriptor(self) -> PluginDescriptor:
        ...

    def health(self) -> PluginHealth:
        ...

    def preflight(
        self, configuration: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        ...
