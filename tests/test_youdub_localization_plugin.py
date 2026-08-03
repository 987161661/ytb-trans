from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from transfer_hub.core.localization import (
    LocalizationCancelled,
    LocalizationQualityRejected,
    LocalizationRequest,
    UnsupportedLocalizationCapability,
)
from transfer_hub.plugins.localization.youdub import YouDubLocalizationEngine


class RecordingRuntime:
    def __init__(
        self,
        checkpoint: dict[str, object] | None = None,
        *,
        cancelled: bool = False,
    ) -> None:
        self.events: list[tuple[str, str, dict[str, object]]] = []
        self.saved: list[dict[str, object]] = []
        self.checkpoint = checkpoint
        self.cancelled = cancelled

    def report_stage(
        self, stage: str, status: str, payload: dict[str, object]
    ) -> None:
        self.events.append((stage, status, payload))

    def save_checkpoint(self, state: dict[str, object]) -> None:
        snapshot = dict(state)
        self.saved.append(snapshot)
        self.checkpoint = snapshot

    def load_checkpoint(self) -> dict[str, object] | None:
        return self.checkpoint

    def is_cancelled(self) -> bool:
        return self.cancelled


class FakeMachineClient:
    def __init__(
        self,
        statuses: list[dict[str, object]],
        manifest: dict[str, object],
    ) -> None:
        self.statuses = list(statuses)
        self.last_status = statuses[-1] if statuses else {"status": "not_found"}
        self.manifest_payload = manifest
        self.started: list[tuple[str, LocalizationRequest]] = []
        self.cancelled: list[str] = []

    def capabilities(self) -> dict[str, object]:
        return {
            "ok": True,
            "ready": True,
            "engine_id": "youdub",
            "engine_version": "yd-revision-1",
            "interface_version": "1",
            "language_pairs": ["en->zh", "zh->en"],
            "cancellation": {"mode": "cooperative"},
        }

    def status(self, task_id: str) -> dict[str, object]:
        if self.statuses:
            self.last_status = self.statuses.pop(0)
        return dict(self.last_status)

    def ensure_run(
        self, task_id: str, request: LocalizationRequest
    ) -> None:
        self.started.append((task_id, request))

    def manifest(self, task_id: str) -> dict[str, object]:
        return dict(self.manifest_payload)

    def cancel(self, task_id: str) -> dict[str, object]:
        self.cancelled.append(task_id)
        return {"ok": True, "status": "cancelled"}


def _request(workspace: Path, **overrides: object) -> LocalizationRequest:
    values: dict[str, object] = {
        "run_id": "run-youdub-1",
        "job_id": "job-youdub-1",
        "candidate_id": "candidate-youdub-1",
        "source_url": "https://www.youtube.com/watch?v=abcdefghijk",
        "source_video": None,
        "source_language": "en",
        "target_language": "zh-CN",
        "workspace": workspace,
        "prepared_subtitle": None,
        "profile": "youdub-production",
        "idempotency_key": "localization:candidate-youdub-1:youdub",
    }
    values.update(overrides)
    return LocalizationRequest(**values)  # type: ignore[arg-type]


def _artifact_payload(kind: str, path: Path) -> dict[str, object]:
    return {
        "kind": kind,
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "schema_version": "1",
        "media_type": (
            "video/mp4" if kind == "final_video" else "application/x-subrip"
        ),
    }


def test_youdub_engine_checkpoints_polls_and_normalizes_artifacts(
    tmp_path: Path,
) -> None:
    external = tmp_path / "external"
    external.mkdir()
    final_video = external / "video_final.mp4"
    final_video.write_bytes(b"localized-video")
    subtitle = external / "subtitles.zh.srt"
    subtitle.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n本地化\n", encoding="utf-8"
    )
    client = FakeMachineClient(
        [
            {"ok": True, "status": "not_found", "runner_alive": False},
            {
                "ok": True,
                "status": "running",
                "current_stage": "translate",
                "normalized_stage": "subtitle",
                "runner_alive": True,
                "stages": [],
            },
            {
                "ok": True,
                "status": "succeeded",
                "current_stage": "done",
                "normalized_stage": "done",
                "runner_alive": False,
                "stages": [],
            },
        ],
        {
            "ok": True,
            "engine_version": "yd-revision-1",
            "interface_version": "1",
            "artifacts": [
                _artifact_payload("final_video", final_video),
                _artifact_payload("target_subtitle", subtitle),
            ],
        },
    )
    runtime = RecordingRuntime()
    workspace = tmp_path / "workspace"
    request = _request(workspace)
    engine = YouDubLocalizationEngine(
        client,
        configuration_fingerprint="config-sha256",
        poll_interval_seconds=0,
    )

    result = engine.execute(request, runtime)

    expected_task_id = "th-" + hashlib.sha256(
        request.idempotency_key.encode("utf-8")
    ).hexdigest()[:32]
    assert client.started == [(expected_task_id, request)]
    assert runtime.saved[0] == {
        "external_task_id": expected_task_id,
        "external_created": False,
    }
    assert runtime.saved[-1]["external_status"] == "succeeded"
    assert ("subtitle", "running") in [
        (stage, status) for stage, status, _ in runtime.events
    ]
    assert result.engine_id == "youdub"
    assert result.engine_version == "yd-revision-1"
    assert result.configuration_fingerprint == "config-sha256"
    assert result.route == "generated_localization"

    artifacts = {artifact.kind: artifact for artifact in result.artifacts}
    assert {"final_video", "target_subtitle", "engine_receipt"} <= artifacts.keys()
    assert artifacts["final_video"].path == (
        workspace / "youdub_final.mp4"
    ).resolve()
    assert artifacts["final_video"].sha256 == hashlib.sha256(
        b"localized-video"
    ).hexdigest()
    receipt = json.loads(
        artifacts["engine_receipt"].path.read_text(encoding="utf-8")
    )
    assert receipt["external_task_id"] == expected_task_id
    assert receipt["engine_id"] == "youdub"
    assert receipt["cancellation_mode"] == "cooperative"


def test_youdub_engine_recovers_succeeded_checkpoint_without_duplicate_run(
    tmp_path: Path,
) -> None:
    final_video = tmp_path / "video.mp4"
    final_video.write_bytes(b"video")
    subtitle = tmp_path / "subtitle.srt"
    subtitle.write_text("subtitle", encoding="utf-8")
    task_id = "th-existing"
    client = FakeMachineClient(
        [
            {
                "ok": True,
                "status": "succeeded",
                "current_stage": "done",
                "normalized_stage": "done",
                "runner_alive": False,
            }
        ],
        {
            "ok": True,
            "engine_version": "yd-revision-1",
            "interface_version": "1",
            "artifacts": [
                _artifact_payload("final_video", final_video),
                _artifact_payload("target_subtitle", subtitle),
            ],
        },
    )
    runtime = RecordingRuntime(
        {
            "external_task_id": task_id,
            "external_created": True,
            "external_status": "running",
        }
    )
    engine = YouDubLocalizationEngine(client, poll_interval_seconds=0)

    result = engine.execute(_request(tmp_path / "workspace"), runtime)

    assert result.engine_id == "youdub"
    assert client.started == []


def test_youdub_engine_propagates_cancellation_to_checkpointed_run(
    tmp_path: Path,
) -> None:
    client = FakeMachineClient([], {})
    runtime = RecordingRuntime(
        {"external_task_id": "th-running", "external_created": True},
        cancelled=True,
    )
    engine = YouDubLocalizationEngine(client, poll_interval_seconds=0)

    with pytest.raises(LocalizationCancelled):
        engine.execute(_request(tmp_path / "workspace"), runtime)

    assert client.cancelled == ["th-running"]
    assert client.started == []


def test_youdub_engine_never_promotes_a_late_result_after_cancel(
    tmp_path: Path,
) -> None:
    client = FakeMachineClient(
        [
            {
                "ok": True,
                "status": "succeeded",
                "normalized_stage": "done",
                "cancel_requested": True,
            }
        ],
        {},
    )
    runtime = RecordingRuntime(
        {"external_task_id": "th-cancelled-late", "external_created": True}
    )
    engine = YouDubLocalizationEngine(client, poll_interval_seconds=0)

    with pytest.raises(LocalizationCancelled, match="cancel"):
        engine.execute(_request(tmp_path / "workspace"), runtime)


def test_youdub_engine_rejects_manifest_hash_mismatch(
    tmp_path: Path,
) -> None:
    final_video = tmp_path / "video.mp4"
    final_video.write_bytes(b"video")
    subtitle = tmp_path / "subtitle.srt"
    subtitle.write_text("subtitle", encoding="utf-8")
    client = FakeMachineClient(
        [{"ok": True, "status": "succeeded", "normalized_stage": "done"}],
        {
            "ok": True,
            "engine_version": "yd-revision-1",
            "artifacts": [
                {
                    **_artifact_payload("final_video", final_video),
                    "sha256": "0" * 64,
                },
                _artifact_payload("target_subtitle", subtitle),
            ],
        },
    )
    engine = YouDubLocalizationEngine(client, poll_interval_seconds=0)

    with pytest.raises(LocalizationQualityRejected, match="sha256"):
        engine.execute(_request(tmp_path / "workspace"), RecordingRuntime())


def test_youdub_preflight_rejects_remote_prepared_subtitle(
    tmp_path: Path,
) -> None:
    subtitle = tmp_path / "subtitle.srt"
    subtitle.write_text("subtitle", encoding="utf-8")
    client = FakeMachineClient([], {})
    engine = YouDubLocalizationEngine(client)

    with pytest.raises(
        UnsupportedLocalizationCapability, match="source_video"
    ):
        engine.preflight(
            _request(tmp_path / "workspace", prepared_subtitle=subtitle)
        )
