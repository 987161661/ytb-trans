"""Stable domain contracts owned by the Transfer Hub framework."""

from .localization import (
    ArtifactManifest,
    EngineDescriptor,
    InvalidLocalizationRequest,
    LocalizationArtifactManifest,
    LocalizationCancelled,
    LocalizationError,
    LocalizationPreflightError,
    LocalizationQualityRejected,
    LocalizationRequest,
    LocalizationResult,
    LocalizationRunLost,
    LocalizationRuntime,
    LocalizationTransientError,
    UnsupportedLocalizationCapability,
    VideoLocalizationEngine,
)
from .plugins import Capability, Plugin, PluginDescriptor, PluginHealth

__all__ = [
    "ArtifactManifest",
    "Capability",
    "EngineDescriptor",
    "InvalidLocalizationRequest",
    "LocalizationArtifactManifest",
    "LocalizationCancelled",
    "LocalizationError",
    "LocalizationPreflightError",
    "LocalizationQualityRejected",
    "LocalizationRequest",
    "LocalizationResult",
    "LocalizationRunLost",
    "LocalizationRuntime",
    "LocalizationTransientError",
    "Plugin",
    "PluginDescriptor",
    "PluginHealth",
    "UnsupportedLocalizationCapability",
    "VideoLocalizationEngine",
]
