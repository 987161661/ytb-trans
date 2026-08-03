"""Narrow plugin adapter for Bilibili publication."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

from ..core.plugins import (
    Capability,
    PluginDescriptor,
    PluginHealth,
)


class PublishCallable(Protocol):
    def __call__(
        self,
        *,
        video: Path,
        title: str,
        description: str,
        cover: Path,
        source_url: str,
        schedule: str | None = None,
        dry_run: bool = True,
    ) -> Mapping[str, Any]:
        ...


class BilibiliPublisherPlugin:
    """Maps the framework's explicit ``execute`` flag to biliup dry-run."""

    def __init__(
        self,
        publish: PublishCallable,
        *,
        readiness: Callable[[], Mapping[str, Any]] | None = None,
        execution_enabled: Callable[[], bool] | None = None,
        plugin_version: str = "builtin-v1",
    ) -> None:
        self._publish = publish
        self._readiness = readiness
        self._execution_enabled = execution_enabled
        self._descriptor = PluginDescriptor(
            plugin_id="bilibili-publisher",
            plugin_version=plugin_version,
            capabilities=(Capability.PUBLISHER,),
            profiles=("biliup",),
            configuration_schema_version="1",
            artifact_schema_versions={"publication_receipt": "1"},
        )

    @property
    def descriptor(self) -> PluginDescriptor:
        return self._descriptor

    def health(self) -> PluginHealth:
        if self._readiness is None:
            return PluginHealth(available=True, status="ready")
        try:
            status = self._readiness()
        except Exception as exc:
            return PluginHealth(
                available=False,
                status=f"probe_failed:{type(exc).__name__}",
            )
        available = bool(status.get("available", False))
        return PluginHealth(
            available=available,
            status="ready" if available else "not_ready",
            details={
                "runtime_ready": bool(status.get("runtime_ready", available)),
                "session_ready": bool(status.get("session_ready", available)),
            },
        )

    def preflight(
        self, configuration: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        health = self.health()
        if health.status.startswith("probe_failed:"):
            raise RuntimeError(
                "Bilibili publisher preflight failed: " + health.status
            )
        execute = bool(configuration.get("execute", False))
        publish_enabled = bool(configuration.get("publish_enabled", False))
        if execute and not publish_enabled:
            raise PermissionError(
                "publish_enabled must be true before external publication"
            )
        if execute and not health.available:
            raise RuntimeError("Bilibili publisher is not ready")
        return {
            "ready": health.available or not execute,
            "plugin_id": self.descriptor.plugin_id,
            "plugin_version": self.descriptor.plugin_version,
            "execute": execute,
            "dry_run": not execute,
            "runtime_ready": health.details.get("runtime_ready", health.available),
            "session_ready": health.details.get("session_ready", health.available),
        }

    def publish(
        self,
        *,
        video: Path,
        title: str,
        description: str,
        cover: Path,
        source_url: str,
        schedule: str | None = None,
        execute: bool = False,
    ) -> Mapping[str, Any]:
        if execute and (
            self._execution_enabled is None or not self._execution_enabled()
        ):
            raise PermissionError(
                "external publication is disabled by the trusted execution gate"
            )
        return self._publish(
            video=video,
            title=title,
            description=description,
            cover=cover,
            source_url=source_url,
            schedule=schedule,
            dry_run=not execute,
        )
