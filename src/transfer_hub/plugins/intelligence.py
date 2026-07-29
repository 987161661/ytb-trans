from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from transfer_hub.core.plugins import Capability, PluginDescriptor

from ._adapter import DelegatingPlugin, HealthCheck


EnrichCandidate = Callable[[str], Mapping[str, Any]]


class MiniMaxContentIntelligence(DelegatingPlugin):
    def __init__(
        self,
        enrich_candidate: EnrichCandidate,
        *,
        health_check: HealthCheck | None = None,
        plugin_version: str = "1.0.0",
        profiles: tuple[str, ...] = ("default",),
    ) -> None:
        self.require_callable(enrich_candidate, "enrich_candidate")
        super().__init__(
            PluginDescriptor(
                plugin_id="minimax.content-intelligence",
                plugin_version=plugin_version,
                capabilities=(Capability.CONTENT_INTELLIGENCE,),
                profiles=profiles,
                configuration_schema_version="1",
                artifact_schema_versions={"intelligence": "1"},
            ),
            health_check=health_check,
        )
        self._enrich_candidate = enrich_candidate

    def enrich_candidate(self, candidate_id: str) -> Mapping[str, Any]:
        return self._enrich_candidate(candidate_id)
