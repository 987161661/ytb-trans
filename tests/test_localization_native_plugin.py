from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from transfer_hub.core.localization import (
    LocalizationCancelled,
    LocalizationRequest,
    UnsupportedLocalizationCapability,
)
from transfer_hub.plugins.localization.native import NativeLocalizationEngine


class RecordingRuntime:
    def __init__(self, checkpoint: dict[str, object] | None = None) -> None:
        self.events: list[tuple[str, str, dict[str, object]]] = []
        self.saved: list[dict[str, object]] = []
        self.checkpoint = checkpoint
        self.cancelled = False

    def report_stage(
        self, stage: str, status: str, payload: dict[str, object]
    ) -> None:
        self.events.append((stage, status, payload))

    def save_checkpoint(self, state: dict[str, object]) -> None:
        self.saved.append(state)
        self.checkpoint = state

    def load_checkpoint(self) -> dict[str, object] | None:
        return self.checkpoint

    def is_cancelled(self) -> bool:
        return self.cancelled


def localization_request(workspace: Path) -> LocalizationRequest:
    return LocalizationRequest(
        run_id="run-1",
        job_id="job-1",
        candidate_id="candidate-1",
        source_url="https://www.youtube.com/watch?v=authorized",
        source_video=None,
        source_language="en",
        target_language="zh-CN",
        workspace=workspace,
        prepared_subtitle=None,
        profile="native-production",
        idempotency_key="localization:candidate-1:native",
    )


def test_native_engine_forwards_checkpoint_stages_and_normalizes_artifacts(
    tmp_path: Path,
) -> None:
    final_video = tmp_path / "horizontal_dubbed.mp4"
    final_video.write_bytes(b"video")
    subtitle = tmp_path / "dubbing_subtitle.srt"
    subtitle.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n本地化字幕\n",
        encoding="utf-8",
    )
    received: dict[str, object] = {}

    def runner(request, *, stage_callback, checkpoint):
        received.update(
            {
                "request": request,
                "checkpoint": checkpoint,
            }
        )
        stage_callback(
            "dubbing",
            "started",
            {"segment": 4, "api_key": "must-not-reach-runtime-or-receipt"},
        )
        stage_callback(
            "dubbing",
            "succeeded",
            {"checkpoint": {"completed_stage": "dubbing"}},
        )
        return {
            "ok": True,
            "route": "generated_localization",
            "artifacts": {
                "dubbed_video": str(final_video),
                "dubbing_subtitle": str(subtitle),
            },
            "checkpoint": {"completed_stage": "render"},
            "quality_evidence": {"provider": "minimax-speech-2.8"},
        }

    engine = NativeLocalizationEngine(
        runner,
        engine_version="1.2.3",
        configuration_fingerprint="config-sha256",
    )
    runtime = RecordingRuntime({"completed_stage": "translate"})

    result = engine.execute(localization_request(tmp_path), runtime)

    assert received["checkpoint"] == {"completed_stage": "translate"}
    assert [event[:2] for event in runtime.events] == [
        ("dubbing", "started"),
        ("dubbing", "succeeded"),
    ]
    assert runtime.events[0][2]["api_key"] == "[REDACTED]"
    assert runtime.saved[-1] == {"completed_stage": "render"}
    assert result.engine_id == "native"
    assert result.engine_version == "1.2.3"
    assert result.route == "generated_localization"
    assert result.configuration_fingerprint == "config-sha256"
    assert result.quality_evidence == {"provider": "minimax-speech-2.8"}

    artifacts = {artifact.kind: artifact for artifact in result.artifacts}
    assert set(("final_video", "target_subtitle", "engine_receipt")) <= set(
        artifacts
    )
    assert artifacts["final_video"].path == final_video.resolve()
    assert artifacts["target_subtitle"].path == subtitle.resolve()
    assert artifacts["final_video"].sha256 == hashlib.sha256(b"video").hexdigest()

    receipt = json.loads(
        artifacts["engine_receipt"].path.read_text(encoding="utf-8")
    )
    assert receipt["engine_id"] == "native"
    assert receipt["engine_version"] == "1.2.3"
    assert receipt["route"] == "generated_localization"
    assert receipt["run_id"] == "run-1"
    assert receipt["idempotency_key"] == "localization:candidate-1:native"
    assert [event["stage"] for event in receipt["stages"]] == [
        "dubbing",
        "dubbing",
    ]
    assert receipt["stages"][0]["payload"]["api_key"] == "[REDACTED]"


def test_native_engine_preflight_is_read_only_and_reports_capabilities(
    tmp_path: Path,
) -> None:
    calls: list[LocalizationRequest] = []

    class Runner:
        def preflight(self, request):
            calls.append(request)
            return {"ready": True, "backend": "krillin"}

        def __call__(self, request, *, stage_callback, checkpoint):
            raise AssertionError("execute must not run during preflight")

    engine = NativeLocalizationEngine(Runner(), engine_version="1.0.0")
    request = localization_request(tmp_path / "not-created")

    status = engine.preflight(request)

    assert status == {
        "ready": True,
        "engine_id": "native",
        "engine_version": "1.0.0",
        "profile": "native-production",
        "backend": "krillin",
    }
    assert calls == [request]
    assert not request.workspace.exists()
    assert engine.descriptor.engine_id == "native"
    assert "prepared_subtitle" in engine.capabilities()
    assert "checkpoint_resume" in engine.capabilities()


def test_native_engine_honors_cancellation_before_calling_runner(
    tmp_path: Path,
) -> None:
    called = False

    def runner(request, *, stage_callback, checkpoint):
        nonlocal called
        called = True
        return {}

    engine = NativeLocalizationEngine(runner)
    runtime = RecordingRuntime()
    runtime.cancelled = True

    with pytest.raises(LocalizationCancelled):
        engine.execute(localization_request(tmp_path), runtime)

    assert not called


def test_native_engine_rejects_an_unadvertised_profile(tmp_path: Path) -> None:
    engine = NativeLocalizationEngine(
        lambda *_args, **_kwargs: {"ok": True},
        profiles=("native-production",),
    )
    request = localization_request(tmp_path)
    unsupported = LocalizationRequest(
        run_id=request.run_id,
        job_id=request.job_id,
        candidate_id=request.candidate_id,
        source_url=request.source_url,
        source_video=request.source_video,
        source_language=request.source_language,
        target_language=request.target_language,
        workspace=request.workspace,
        prepared_subtitle=request.prepared_subtitle,
        profile="unknown",
        idempotency_key=request.idempotency_key,
    )

    with pytest.raises(UnsupportedLocalizationCapability):
        engine.preflight(unsupported)
