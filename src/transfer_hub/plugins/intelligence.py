from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from transfer_hub.core.plugins import Capability, PluginDescriptor

from ._adapter import DelegatingPlugin, HealthCheck


EnrichCandidate = Callable[[str], Mapping[str, Any]]
TranslateTitles = Callable[[Sequence[Mapping[str, str]]], Mapping[str, str]]


class MiniMaxContentIntelligence(DelegatingPlugin):
    def __init__(
        self,
        enrich_candidate: EnrichCandidate,
        *,
        translate_titles: TranslateTitles | None = None,
        health_check: HealthCheck | None = None,
        plugin_version: str = "1.0.0",
        profiles: tuple[str, ...] = ("default",),
    ) -> None:
        self.require_callable(enrich_candidate, "enrich_candidate")
        if translate_titles is not None:
            self.require_callable(translate_titles, "translate_titles")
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
        self._translate_titles = translate_titles

    def enrich_candidate(self, candidate_id: str) -> Mapping[str, Any]:
        return self._enrich_candidate(candidate_id)

    def translate_titles(
        self,
        items: Sequence[Mapping[str, str]],
    ) -> Mapping[str, str]:
        if self._translate_titles is None:
            raise RuntimeError(
                "content intelligence plugin does not provide title translation"
            )
        return self._translate_titles(items)
