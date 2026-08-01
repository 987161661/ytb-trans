from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from transfer_hub.core.plugins import Capability, PluginDescriptor

from ._adapter import DelegatingPlugin, HealthCheck


SeparateCandidateAudio = Callable[[str], Mapping[str, Any]]


class AudioSeparatorPlugin(DelegatingPlugin):
    """Candidate-level source audio separation seam."""

    def __init__(
        self,
        separate_candidate_audio: SeparateCandidateAudio,
        *,
        health_check: HealthCheck | None = None,
        plugin_id: str = "bs-roformer.audio-separator",
        plugin_version: str = "1.0.0",
        profiles: tuple[str, ...] = ("production",),
    ) -> None:
        self.require_callable(
            separate_candidate_audio, "separate_candidate_audio"
        )
        super().__init__(
            PluginDescriptor(
                plugin_id=plugin_id,
                plugin_version=plugin_version,
                capabilities=(Capability.AUDIO_SEPARATOR,),
                profiles=profiles,
                configuration_schema_version="1",
                artifact_schema_versions={
                    "background_audio": "1",
                    "source_vocals": "1",
                    "audio_separation_receipt": "1",
                },
            ),
            health_check=health_check,
        )
        self._separate_candidate_audio = separate_candidate_audio

    def separate(self, candidate_id: str) -> Mapping[str, Any]:
        if not candidate_id.strip():
            raise ValueError("candidate id must not be empty")
        return self._separate_candidate_audio(candidate_id)
