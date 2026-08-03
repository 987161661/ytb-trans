from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from transfer_hub.core.plugins import Capability, PluginDescriptor

from ._adapter import DelegatingPlugin, HealthCheck


GenerateCover = Callable[..., Mapping[str, Any]]


class ExistingCoverProducer(DelegatingPlugin):
    def __init__(
        self,
        generate_cover: GenerateCover | Any,
        *,
        health_check: HealthCheck | None = None,
        plugin_version: str = "1.0.0",
        profiles: tuple[str, ...] = ("default",),
    ) -> None:
        application_generate = getattr(generate_cover, "generate_cover", None)
        if callable(generate_cover):
            resolved_generate = generate_cover
        elif callable(application_generate):
            resolved_generate = application_generate
        else:
            raise TypeError(
                "generate_cover must be callable or provide generate_cover()"
            )
        super().__init__(
            PluginDescriptor(
                plugin_id="transfer-hub.cover-producer",
                plugin_version=plugin_version,
                capabilities=(Capability.COVER_PRODUCER,),
                profiles=profiles,
                configuration_schema_version="1",
                artifact_schema_versions={"cover": "1"},
            ),
            health_check=health_check,
        )
        self._generate_cover = resolved_generate

    def generate_cover(
        self,
        candidate_id: str,
        *,
        prompt: str | None = None,
        reference_image: str | None = None,
    ) -> Mapping[str, Any]:
        return self._generate_cover(
            candidate_id,
            prompt=prompt,
            reference_image=reference_image,
        )
