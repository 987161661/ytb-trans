from __future__ import annotations

from pathlib import Path

from transfer_hub.storage import Store


def test_localization_run_freezes_engine_and_recovers_checkpoint(tmp_path: Path) -> None:
    store = Store(tmp_path / "hub.sqlite")
    store.initialize()

    created = store.create_localization_run(
        run_id="run-1",
        candidate_id="candidate-1",
        job_id="job-1",
        engine_id="native",
        engine_version="native-v1",
        profile="production",
        idempotency_key="candidate-1:native:production",
        input_hash="input-hash",
        configuration_fingerprint="config-hash",
        quality_gate_version="localization-quality-v1",
        request={"source_url": "https://example.test/video"},
    )

    assert created["engine_id"] == "native"
    assert created["engine_version"] == "native-v1"
    assert created["status"] == "pending"

    updated = store.update_localization_run(
        "run-1",
        status="running",
        external_run_id="external-42",
        checkpoint={"external_run_id": "external-42", "stage": "synthesize"},
    )
    recovered = store.get_localization_run("run-1")

    assert updated["external_run_id"] == "external-42"
    assert recovered["checkpoint"]["stage"] == "synthesize"
    assert recovered["configuration_fingerprint"] == "config-hash"


def test_artifact_versions_are_promoted_without_losing_history(tmp_path: Path) -> None:
    store = Store(tmp_path / "hub.sqlite")
    store.initialize()
    store.create_localization_run(
        run_id="run-1",
        candidate_id="candidate-1",
        job_id="job-1",
        engine_id="native",
        engine_version="native-v1",
        profile="production",
        idempotency_key="candidate-1:native:production",
        input_hash="input-hash",
        configuration_fingerprint="config-hash",
        quality_gate_version="localization-quality-v1",
        request={},
    )
    final_video = tmp_path / "final.mp4"
    final_video.write_bytes(b"video")

    saved = store.save_artifact_version(
        artifact_id="artifact-1",
        candidate_id="candidate-1",
        run_id="run-1",
        kind="final_video",
        path=final_video,
        sha256="sha256-video",
        schema_version="localization-artifact-v1",
        metadata={"engine_id": "native"},
    )
    promoted = store.promote_artifact_version("artifact-1")

    assert saved["run_id"] == "run-1"
    assert promoted["kind"] == "final_video"
    assert store.artifacts("candidate-1")["final_video"] == str(final_video)
    assert store.list_artifact_versions("run-1")[0]["sha256"] == "sha256-video"


def test_localization_run_idempotency_returns_the_frozen_attempt(tmp_path: Path) -> None:
    store = Store(tmp_path / "hub.sqlite")
    store.initialize()
    first = store.create_localization_run(
        run_id="run-1",
        candidate_id="candidate-1",
        job_id="job-1",
        engine_id="native",
        engine_version="native-v1",
        profile="production",
        idempotency_key="same-attempt",
        input_hash="input-hash",
        configuration_fingerprint="config-hash",
        quality_gate_version="localization-quality-v1",
        request={},
    )
    second = store.create_localization_run(
        run_id="run-2",
        candidate_id="candidate-1",
        job_id="job-2",
        engine_id="youdub",
        engine_version="youdub-v1",
        profile="other",
        idempotency_key="same-attempt",
        input_hash="different",
        configuration_fingerprint="different",
        quality_gate_version="localization-quality-v2",
        request={},
    )

    assert second["id"] == first["id"] == "run-1"
    assert second["engine_id"] == "native"
