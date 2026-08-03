from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pytest

from transfer_hub.core.localization import (
    ArtifactManifest,
    EngineDescriptor,
    InvalidLocalizationRequest,
    LocalizationRequest,
    LocalizationResult,
    LocalizationRuntime,
    VideoLocalizationEngine,
)
from transfer_hub.core.plugins import (
    Capability,
    PluginDescriptor,
    PluginHealth,
)
from transfer_hub.runtime.registry import (
    AmbiguousPluginError,
    PluginNotAllowedError,
    PluginRegistry,
    PluginVersionMismatchError,
    UnsupportedPluginProfileError,
)


class FakePlugin:
    def __init__(
        self,
        plugin_id: str,
        *,
        version: str = "1.0.0",
        profiles: tuple[str, ...] = ("default",),
    ) -> None:
        self.descriptor = PluginDescriptor(
            plugin_id=plugin_id,
            plugin_version=version,
            capabilities=(Capability.VIDEO_LOCALIZATION,),
            profiles=profiles,
            configuration_schema_version="1",
            artifact_schema_versions={"final_video": "1"},
        )

    def health(self) -> PluginHealth:
        return PluginHealth(available=True)

    def preflight(self, _configuration: Mapping[str, object]):
        return {"available": True}


def _request(tmp_path: Path) -> LocalizationRequest:
    return LocalizationRequest(
        run_id="run-1",
        job_id="job-1",
        candidate_id="candidate-1",
        source_url="https://example.test/video",
        source_video=None,
        source_language="en",
        target_language="zh",
        workspace=tmp_path,
        prepared_subtitle=None,
        profile="default",
        idempotency_key="candidate-1:default",
    )


def test_localization_request_requires_a_source(tmp_path: Path) -> None:
    with pytest.raises(InvalidLocalizationRequest, match="source"):
        LocalizationRequest(
            run_id="run-1",
            job_id="job-1",
            candidate_id="candidate-1",
            source_url=None,
            source_video=None,
            source_language="en",
            target_language="zh",
            workspace=tmp_path,
            prepared_subtitle=None,
            profile="default",
            idempotency_key="candidate-1:default",
        )


def test_localization_protocol_is_observable_through_the_public_seam(
    tmp_path: Path,
) -> None:
    class Runtime:
        def report_stage(self, stage, status, payload):
            pass

        def save_checkpoint(self, state):
            pass

        def load_checkpoint(self):
            return None

        def is_cancelled(self):
            return False

    class Engine:
        descriptor = EngineDescriptor(
            engine_id="fake",
            engine_version="1.0.0",
            capabilities=("video_localization",),
            profiles=("default",),
            configuration_schema_version="1",
            artifact_schema_versions={"final_video": "1"},
        )

        def preflight(self, request):
            return {"available": bool(request.source_url)}

        def execute(self, request, runtime):
            runtime.report_stage("render", "succeeded", {})
            output = request.workspace / "final.mp4"
            return LocalizationResult(
                engine_id="fake",
                engine_version="1.0.0",
                profile=request.profile,
                route="generated",
                artifacts=(
                    ArtifactManifest(
                        kind="final_video",
                        path=output,
                        sha256="a" * 64,
                    ),
                ),
                receipt={"status": "succeeded"},
                quality_evidence={},
                input_hash="b" * 64,
                configuration_fingerprint="c" * 64,
            )

    assert isinstance(Runtime(), LocalizationRuntime)
    assert isinstance(Engine(), VideoLocalizationEngine)
    result = Engine().execute(_request(tmp_path), Runtime())
    assert result.artifact("final_video").path == tmp_path / "final.mp4"


def test_registry_rejects_plugins_outside_the_explicit_allowlist() -> None:
    registry = PluginRegistry(allowed_plugin_ids={"native"})

    with pytest.raises(PluginNotAllowedError):
        registry.register(FakePlugin("youdub"))


def test_registry_requires_explicit_selection_when_capability_is_ambiguous() -> None:
    registry = PluginRegistry(allowed_plugin_ids={"native", "youdub"})
    registry.register(FakePlugin("native"))
    registry.register(FakePlugin("youdub"))

    with pytest.raises(AmbiguousPluginError):
        registry.resolve(Capability.VIDEO_LOCALIZATION)

    assert (
        registry.resolve(
            Capability.VIDEO_LOCALIZATION, plugin_id="youdub"
        ).descriptor.plugin_id
        == "youdub"
    )


def test_freeze_records_version_profile_and_stable_secret_safe_fingerprint() -> None:
    registry = PluginRegistry(allowed_plugin_ids={"native"})
    registry.register(
        FakePlugin("native", version="2.1.0", profiles=("quality",))
    )

    first = registry.freeze(
        Capability.VIDEO_LOCALIZATION,
        plugin_id="native",
        profile="quality",
        configuration={"timeout": 30, "nested": {"token": "secret"}},
    )
    second = registry.freeze(
        Capability.VIDEO_LOCALIZATION,
        plugin_id="native",
        profile="quality",
        configuration={"nested": {"token": "secret"}, "timeout": 30},
    )

    assert first == second
    assert first.plugin_version == "2.1.0"
    assert first.profile == "quality"
    assert len(first.configuration_fingerprint) == 64
    assert "secret" not in repr(first)


def test_freeze_refuses_version_drift_and_unknown_profiles() -> None:
    registry = PluginRegistry(allowed_plugin_ids={"native"})
    registry.register(FakePlugin("native", profiles=("quality",)))

    with pytest.raises(PluginVersionMismatchError):
        registry.freeze(
            Capability.VIDEO_LOCALIZATION,
            plugin_id="native",
            profile="quality",
            configuration={},
            expected_version="0.9.0",
        )

    with pytest.raises(UnsupportedPluginProfileError):
        registry.freeze(
            Capability.VIDEO_LOCALIZATION,
            plugin_id="native",
            profile="fast",
            configuration={},
        )
