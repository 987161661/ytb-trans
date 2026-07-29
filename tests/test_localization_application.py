from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from transfer_hub.application.localization import (
    LocalizationApplication,
    StoreLocalizationRuntime,
)
from transfer_hub.core.localization import (
    ArtifactManifest,
    EngineDescriptor,
    LocalizationCancelled,
    LocalizationQualityRejected,
    LocalizationRequest,
    LocalizationResult,
    LocalizationTransientError,
)
from transfer_hub.plugins.localization.quality import LocalizationQualityReport
from transfer_hub.storage import Store


def request(root: Path) -> LocalizationRequest:
    return LocalizationRequest(
        run_id="run-1",
        job_id="job-1",
        candidate_id="candidate-1",
        source_url="https://example.test/authorized-video",
        source_video=None,
        source_language="en",
        target_language="zh-CN",
        workspace=root,
        prepared_subtitle=None,
        profile="production",
        idempotency_key="candidate-1:native:production",
    )


class FakeEngine:
    def __init__(
        self,
        root: Path,
        *,
        failure: Exception | None = None,
    ) -> None:
        self.root = root
        self.failure = failure
        self.calls = 0
        self.restored_checkpoint: dict[str, object] | None = None

    @property
    def descriptor(self) -> EngineDescriptor:
        return EngineDescriptor(
            engine_id="native",
            engine_version="native-v1",
            capabilities=("source_url", "checkpoint_resume"),
            profiles=("production",),
            configuration_schema_version="1",
            artifact_schema_versions={"localization": "1"},
        )

    def preflight(self, localization_request):
        return {"ready": True}

    def execute(self, localization_request, runtime):
        self.calls += 1
        self.restored_checkpoint = runtime.load_checkpoint()
        if self.failure is not None:
            raise self.failure
        runtime.report_stage("render", "started", {"progress": 0.5})
        runtime.save_checkpoint({"completed_stage": "render"})
        video = self.root / "final.mp4"
        video.write_bytes(b"video")
        subtitle = self.root / "target.srt"
        subtitle.write_text(
            "1\n00:00:00,000 --> 00:00:01,000\n字幕\n",
            encoding="utf-8",
        )
        receipt = self.root / "receipt.json"
        receipt.write_text(
            json.dumps(
                {
                    "engine_id": "native",
                    "engine_version": "native-v1",
                    "status": "succeeded",
                }
            ),
            encoding="utf-8",
        )
        artifacts = tuple(
            ArtifactManifest(
                kind=kind,
                path=path.resolve(),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                schema_version="1",
                metadata={"source": "fake"},
            )
            for kind, path in (
                ("final_video", video),
                ("target_subtitle", subtitle),
                ("engine_receipt", receipt),
            )
        )
        return LocalizationResult(
            engine_id="native",
            engine_version="native-v1",
            profile="production",
            route="generated_localization",
            artifacts=artifacts,
            receipt={"status": "succeeded"},
            quality_evidence={},
            input_hash="engine-input-hash",
            configuration_fingerprint="config-hash",
        )


class RecordingQualityGate:
    def __init__(
        self,
        store: Store,
        *,
        failure: Exception | None = None,
    ) -> None:
        self.store = store
        self.failure = failure
        self.calls = 0

    def validate(self, result: LocalizationResult) -> LocalizationQualityReport:
        self.calls += 1
        assert self.store.artifacts("candidate-1") == {}
        if self.failure is not None:
            raise self.failure
        return LocalizationQualityReport(
            passed=True,
            engine_id=result.engine_id,
            engine_version=result.engine_version,
            checks={"media_streams": True},
            evidence={"duration_seconds": 1.0},
        )


def application(
    store: Store,
    engine: FakeEngine,
    gate: RecordingQualityGate,
) -> LocalizationApplication:
    return LocalizationApplication(
        store,
        engine,
        gate,
        configuration_fingerprint="config-hash",
        quality_gate_version="quality-v1",
    )


def test_application_promotes_only_after_quality_and_reuses_success(
    tmp_path: Path,
) -> None:
    store = Store(tmp_path / "hub.sqlite")
    store.initialize()
    engine = FakeEngine(tmp_path)
    gate = RecordingQualityGate(store)
    use_case = application(store, engine, gate)

    first = use_case.execute(request(tmp_path))
    second = use_case.execute(request(tmp_path))

    assert first == second
    assert engine.calls == 1
    assert gate.calls == 1
    run = store.get_localization_run("run-1")
    assert run["status"] == "succeeded"
    assert run["checkpoint"]["completed_stage"] == "render"
    assert run["result"]["quality"]["passed"] is True
    versions = store.list_artifact_versions("run-1")
    assert {item["kind"] for item in versions} == {
        "final_video",
        "target_subtitle",
        "engine_receipt",
    }
    assert all(item["promoted_at"] for item in versions)
    assert set(store.artifacts("candidate-1")) == {
        "final_video",
        "target_subtitle",
        "engine_receipt",
    }


def test_application_keeps_rejected_artifacts_unpromoted(
    tmp_path: Path,
) -> None:
    store = Store(tmp_path / "hub.sqlite")
    store.initialize()
    engine = FakeEngine(tmp_path)
    gate = RecordingQualityGate(
        store,
        failure=LocalizationQualityRejected("subtitle timing rejected"),
    )

    with pytest.raises(
        LocalizationQualityRejected, match="subtitle timing rejected"
    ):
        application(store, engine, gate).execute(request(tmp_path))

    run = store.get_localization_run("run-1")
    assert run["status"] == "quality_rejected"
    assert "subtitle timing rejected" in run["last_error"]
    assert len(store.list_artifact_versions("run-1")) == 3
    assert not any(
        item["promoted_at"]
        for item in store.list_artifact_versions("run-1")
    )
    assert store.artifacts("candidate-1") == {}


def test_application_records_engine_failure_and_cancellation(
    tmp_path: Path,
) -> None:
    failure_store = Store(tmp_path / "failure.sqlite")
    failure_store.initialize()
    failure_engine = FakeEngine(
        tmp_path / "failure",
        failure=LocalizationTransientError(
            "GPU temporarily unavailable; api-key=must-not-persist"
        ),
    )
    (tmp_path / "failure").mkdir()

    with pytest.raises(LocalizationTransientError):
        application(
            failure_store,
            failure_engine,
            RecordingQualityGate(failure_store),
        ).execute(request(tmp_path / "failure"))

    failed = failure_store.get_localization_run("run-1")
    assert failed["status"] == "failed"
    assert "GPU temporarily unavailable" in failed["last_error"]
    assert "must-not-persist" not in failed["last_error"]
    assert "[REDACTED]" in failed["last_error"]

    cancel_store = Store(tmp_path / "cancel.sqlite")
    cancel_store.initialize()
    cancel_engine = FakeEngine(
        tmp_path / "cancel",
        failure=LocalizationCancelled("cancel requested"),
    )
    (tmp_path / "cancel").mkdir()

    with pytest.raises(LocalizationCancelled):
        application(
            cancel_store,
            cancel_engine,
            RecordingQualityGate(cancel_store),
        ).execute(request(tmp_path / "cancel"))

    cancelled = cancel_store.get_localization_run("run-1")
    assert cancelled["status"] == "cancelled"
    assert "cancel requested" in cancelled["last_error"]


def test_successful_retry_clears_the_previous_run_error(
    tmp_path: Path,
) -> None:
    store = Store(tmp_path / "hub.sqlite")
    store.initialize()
    engine = FakeEngine(
        tmp_path,
        failure=LocalizationTransientError("temporary validator outage"),
    )
    use_case = application(store, engine, RecordingQualityGate(store))

    with pytest.raises(LocalizationTransientError):
        use_case.execute(request(tmp_path))
    assert "temporary validator outage" in store.get_localization_run(
        "run-1"
    )["last_error"]

    engine.failure = None
    use_case.execute(request(tmp_path))

    run = store.get_localization_run("run-1")
    assert run["status"] == "succeeded"
    assert run["last_error"] == ""


def test_runtime_recovers_checkpoint_and_maps_run_cancellation(
    tmp_path: Path,
) -> None:
    store = Store(tmp_path / "hub.sqlite")
    store.initialize()
    store.create_localization_run(
        run_id="run-resume",
        candidate_id="candidate-1",
        job_id="",
        engine_id="native",
        engine_version="native-v1",
        profile="production",
        idempotency_key="resume",
        input_hash="input",
        configuration_fingerprint="config-hash",
        quality_gate_version="quality-v1",
        request={},
    )
    store.update_localization_run(
        "run-resume",
        status="running",
        checkpoint={"completed_stage": "translate"},
    )
    runtime = StoreLocalizationRuntime(store, "run-resume", job_id="")

    assert runtime.load_checkpoint() == {"completed_stage": "translate"}
    assert runtime.is_cancelled() is False

    store.update_localization_run("run-resume", status="cancelled")

    assert runtime.is_cancelled() is True


def test_application_resumes_the_same_attempt_from_persisted_checkpoint(
    tmp_path: Path,
) -> None:
    store = Store(tmp_path / "hub.sqlite")
    store.initialize()

    class CheckpointThenFail(FakeEngine):
        def execute(self, localization_request, runtime):
            self.calls += 1
            runtime.save_checkpoint({"completed_stage": "translate"})
            raise LocalizationTransientError("worker interrupted")

    first_engine = CheckpointThenFail(tmp_path)
    with pytest.raises(LocalizationTransientError, match="worker interrupted"):
        application(
            store,
            first_engine,
            RecordingQualityGate(store),
        ).execute(request(tmp_path))

    resumed_engine = FakeEngine(tmp_path)
    result = application(
        store,
        resumed_engine,
        RecordingQualityGate(store),
    ).execute(request(tmp_path))

    assert result.engine_id == "native"
    assert resumed_engine.restored_checkpoint == {
        "completed_stage": "translate"
    }
    assert store.get_localization_run("run-1")["status"] == "succeeded"
