from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from transfer_hub.core.plugins import Capability, PluginDescriptor

from ._adapter import DelegatingPlugin, HealthCheck


TranslateCandidate = Callable[..., Mapping[str, Any]]


class SubtitleTranslatorPlugin(DelegatingPlugin):
    """Candidate-level subtitle translation seam.

    The adapter owns no queue or persistence policy.  Its implementation must
    return the durable translation receipt produced for one candidate.
    """

    def __init__(
        self,
        translate_candidate: TranslateCandidate,
        *,
        health_check: HealthCheck | None = None,
        plugin_id: str = "minimax.subtitle-translator",
        plugin_version: str = "1.0.0",
        profiles: tuple[str, ...] = ("production",),
    ) -> None:
        self.require_callable(translate_candidate, "translate_candidate")
        super().__init__(
            PluginDescriptor(
                plugin_id=plugin_id,
                plugin_version=plugin_version,
                capabilities=(Capability.SUBTITLE_TRANSLATOR,),
                profiles=profiles,
                configuration_schema_version="1",
                artifact_schema_versions={
                    "target_subtitle": "1",
                    "translation_receipt": "1",
                },
            ),
            health_check=health_check,
        )
        self._translate_candidate = translate_candidate

    def translate(
        self,
        candidate_id: str,
        *,
        reference_language: str | None = None,
    ) -> Mapping[str, Any]:
        if not candidate_id.strip():
            raise ValueError("candidate id must not be empty")
        if reference_language is None:
            return self._translate_candidate(candidate_id)
        return self._translate_candidate(
            candidate_id, reference_language=reference_language
        )
