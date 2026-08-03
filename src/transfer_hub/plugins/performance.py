"""Narrow plugin adapter for engagement prediction and model training."""

from __future__ import annotations

from typing import Any, Callable, Mapping

from ..core.plugins import (
    Capability,
    PluginDescriptor,
    PluginHealth,
)


class EngagementPerformanceModelPlugin:
    def __init__(
        self,
        predict: Callable[[dict[str, Any]], Any],
        train: Callable[
            [list[tuple[dict[str, Any], tuple[int, int, int]]]],
            Mapping[str, Any],
        ],
        *,
        readiness: Callable[[], Mapping[str, Any]] | None = None,
        plugin_version: str = "builtin-v1",
    ) -> None:
        self._predict = predict
        self._train = train
        self._readiness = readiness
        self._descriptor = PluginDescriptor(
            plugin_id="engagement-performance-model",
            plugin_version=plugin_version,
            capabilities=(Capability.PERFORMANCE_MODEL,),
            profiles=("baseline-mlp",),
            configuration_schema_version="1",
            artifact_schema_versions={"model": "1"},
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
                "model_loaded": bool(status.get("model_loaded", False)),
            },
        )

    def preflight(
        self, _configuration: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        health = self.health()
        if health.status.startswith("probe_failed:"):
            raise RuntimeError(
                "Performance model preflight failed: " + health.status
            )
        if not health.available:
            raise RuntimeError("Performance model is not ready")
        return {
            "ready": True,
            "plugin_id": self.descriptor.plugin_id,
            "plugin_version": self.descriptor.plugin_version,
            "model_loaded": bool(health.details.get("model_loaded", False)),
        }

    def predict(self, candidate: Mapping[str, Any]) -> Any:
        return self._predict(dict(candidate))

    def train(
        self,
        rows: list[tuple[dict[str, Any], tuple[int, int, int]]],
    ) -> Mapping[str, Any]:
        result = self._train(rows)
        if not isinstance(result, Mapping):
            raise TypeError("Performance model training must return a mapping")
        return result
