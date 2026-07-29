"""Narrow plugin adapter for Bilibili engagement collection."""

from __future__ import annotations

import re
from typing import Any, Callable, Mapping

from ..core.plugins import (
    Capability,
    PluginDescriptor,
    PluginHealth,
)


BVID_RE = re.compile(r"^BV[0-9A-Za-z]{10}$")


class BilibiliMetricsCollectorPlugin:
    def __init__(
        self,
        fetch: Callable[[str], Mapping[str, Any]],
        *,
        readiness: Callable[[], Mapping[str, Any]] | None = None,
        plugin_version: str = "builtin-v1",
    ) -> None:
        self._fetch = fetch
        self._readiness = readiness
        self._descriptor = PluginDescriptor(
            plugin_id="bilibili-metrics",
            plugin_version=plugin_version,
            capabilities=(Capability.METRICS_COLLECTOR,),
            profiles=("bilibili-12h",),
            configuration_schema_version="1",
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
        )

    def preflight(
        self, _configuration: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        health = self.health()
        if health.status.startswith("probe_failed:"):
            raise RuntimeError(
                "Bilibili metrics preflight failed: " + health.status
            )
        if not health.available:
            raise RuntimeError("Bilibili metrics collector is not ready")
        return {
            "ready": True,
            "plugin_id": self.descriptor.plugin_id,
            "plugin_version": self.descriptor.plugin_version,
        }

    def collect(self, bvid: str) -> dict[str, int]:
        if not BVID_RE.fullmatch(bvid.strip()):
            raise ValueError("Bilibili metrics require a valid BV id")
        payload = self._fetch(bvid.strip())
        try:
            normalized = {
                "views": int(payload["views"]),
                "likes": int(payload["likes"]),
                "comments": int(payload["comments"]),
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "Bilibili metrics response is missing numeric counters"
            ) from exc
        if any(value < 0 for value in normalized.values()):
            raise ValueError("Bilibili metrics counters must be non-negative")
        return normalized
