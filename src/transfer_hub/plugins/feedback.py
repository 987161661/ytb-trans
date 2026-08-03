"""Plugin adapter for the isolated MiniMax playback feedback analyst."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Callable

from ..core.plugins import Capability, PluginDescriptor
from ._adapter import DelegatingPlugin


class MiniMaxFeedbackAnalystPlugin(DelegatingPlugin):
    """Validate the narrow JSON-in/JSON-out analyst capability."""

    def __init__(
        self,
        client: Any,
        *,
        health_check: Callable[[], Mapping[str, Any]] | None = None,
        plugin_version: str = "builtin-v1",
    ) -> None:
        self.require_callable(getattr(client, "analyze", None), "client.analyze")
        model = str(getattr(client, "model", "")).strip()
        if not model:
            raise ValueError("feedback analyst client must declare its model")
        super().__init__(
            PluginDescriptor(
                plugin_id="minimax.feedback-analyst",
                plugin_version=plugin_version,
                capabilities=(Capability.FEEDBACK_ANALYST,),
                profiles=("bilibili-distribution-v3",),
                configuration_schema_version="1",
                artifact_schema_versions={
                    "analysis": "playback-distribution-analysis-v3"
                },
            ),
            health_check=health_check,
        )
        self._client = client
        self._model = model

    @property
    def model(self) -> str:
        return self._model

    def analyze(self, evidence: dict[str, Any]) -> dict[str, Any]:
        response = self._client.analyze(dict(evidence))
        if not isinstance(response, Mapping):
            raise TypeError("feedback analyst response must be a mapping")
        return dict(response)
