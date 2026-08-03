from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from transfer_hub.config import Settings
from transfer_hub.models import (
    Candidate,
    CandidateState,
    LicenseStatus,
)
from transfer_hub.plugins.localization.quality import (
    LocalizationQualityReport,
)
from transfer_hub.service import TransferService


def _settings(root: Path) -> Settings:
    return Settings(
        root=root,
        database=root / "data.sqlite",
        work_dir=root / "work",
        model_path=root / "model.json",
        krillin_repo=root / "components/KrillinAI",
        krillin_executable=root / "components/KrillinAI/krillin.exe",
        social_repo=root / "components/social-auto-upload",
        social_python=root / ".venv/Scripts/python.exe",
    )


def _candidate() -> Candidate:
    return Candidate(
        id="candidate-1",
        source_id="source-1",
        source_url="https://example.test/authorized-video",
        creator_id="creator-1",
        creator_name="creator",
        title="A test",
        topic="science",
        published_at=datetime.now(timezone.utc).isoformat(),
        duration_seconds=10,
        license_status=LicenseStatus.AUTHORIZED,
        authorization_ref="contract://one",
        state=CandidateState.APPROVED,
    )


def test_service_retires_native_for_new_runs_but_keeps_legacy_recovery(
    tmp_path: Path,
    monkeypatch,
) -> None:
    service = TransferService(_settings(tmp_path))
    service.initialize()
    service.store.upsert_candidate(_candidate())
    module_report = service.internal_modules()
    youtome_module = next(
        item
        for item in module_report["modules"]
        if item["provider_id"] == "youtome"
    )
    assert youtome_module["runtime"]["selected"] is True
    assert module_report["localization_engines"]["retired_engine_ids"] == [
        "native"
    ]
    calls = 0

    def fake_native_localize(
        candidate_id: str,
        dry_run: bool = True,
        *,
        stage_callback=None,
        _persist_projection: bool = True,
    ) -> dict:
        nonlocal calls
        calls += 1
        assert candidate_id == "candidate-1"
        assert dry_run is False
        assert _persist_projection is False
        workspace = tmp_path / "work/candidate-1/localization"
        workspace.mkdir(parents=True, exist_ok=True)
        video = workspace / "final.mp4"
        video.write_bytes(b"fake-video")
        subtitle = workspace / "target.srt"
        subtitle.write_text(
            "1\n00:00:00,000 --> 00:00:01,000\n测试\n",
            encoding="utf-8",
        )
        if stage_callback:
            stage_callback("render", "succeeded", {"cached": False})
        return {
            "ok": True,
            "mode": "generated_localization",
            "input_hash": hashlib.sha256(b"input").hexdigest(),
            "artifacts": {
                "dubbed_video": str(video),
                "dubbing_subtitle": str(subtitle),
            },
        }

    class PassingGate:
        def __init__(self, **_kwargs) -> None:
            pass

        @staticmethod
        def validate(result) -> LocalizationQualityReport:
            return LocalizationQualityReport(
                passed=True,
                engine_id=result.engine_id,
                engine_version=result.engine_version,
                checks={"test": True},
                evidence={"duration_seconds": 1.0},
            )

    monkeypatch.setattr(service, "localize", fake_native_localize)
    monkeypatch.setattr(
        "transfer_hub.service.LocalizationQualityGate", PassingGate
    )

    with pytest.raises(ValueError, match="native.*retired"):
        service.localize_with_engine("candidate-1", engine_id="native")

    first = service.localize_with_engine(
        "candidate-1", engine_id="native", allow_legacy_engine=True
    )
    second = service.localize_with_engine(
        "candidate-1", engine_id="native", allow_legacy_engine=True
    )

    assert first == second
    assert calls == 1
    assert first["published"] is False
    assert first["engine_id"] == "native"
    assert first["quality"]["passed"] is True
    run = service.store.get_localization_run(first["run_id"])
    assert run["status"] == "succeeded"
    assert set(service.store.artifacts("candidate-1")) >= {
        "final_video",
        "target_subtitle",
        "engine_receipt",
    }


def test_service_dispatches_youtome_with_an_isolated_frozen_module_lock(
    tmp_path: Path,
    monkeypatch,
) -> None:
    service = TransferService(_settings(tmp_path))
    service.initialize()
    service.store.upsert_candidate(_candidate())
    calls = 0

    def fake_youtome_localize(
        candidate_id: str,
        dry_run: bool = True,
        *,
        stage_callback=None,
        _persist_projection: bool = True,
        _workspace: Path | None = None,
    ) -> dict:
        nonlocal calls
        calls += 1
        assert candidate_id == "candidate-1"
        assert dry_run is False
        assert _persist_projection is False
        assert _workspace == (
            tmp_path / "work/candidate-1/localization/youtome"
        ).resolve()
        _workspace.mkdir(parents=True, exist_ok=True)
        video = _workspace / "final.mp4"
        video.write_bytes(b"fake-video")
        subtitle = _workspace / "target.srt"
        subtitle.write_text(
            "1\n00:00:00,000 --> 00:00:01,000\n测试\n",
            encoding="utf-8",
        )
        if stage_callback:
            stage_callback("render", "succeeded", {"cached": False})
        return {
            "ok": True,
            "mode": "generated_localization",
            "input_hash": hashlib.sha256(b"input").hexdigest(),
            "artifacts": {
                "final_video": str(video),
                "target_subtitle": str(subtitle),
            },
        }

    class PassingGate:
        def __init__(self, **_kwargs) -> None:
            pass

        @staticmethod
        def validate(result) -> LocalizationQualityReport:
            return LocalizationQualityReport(
                passed=True,
                engine_id=result.engine_id,
                engine_version=result.engine_version,
                checks={"test": True},
                evidence={"duration_seconds": 1.0},
            )

    monkeypatch.setattr(service, "localize", fake_youtome_localize)
    monkeypatch.setattr(
        "transfer_hub.service.LocalizationQualityGate", PassingGate
    )

    first = service.localize_with_engine("candidate-1", engine_id="youtome")
    second = service.localize_with_engine("candidate-1", engine_id="youtome")

    assert first == second
    assert calls == 1
    assert first["engine_id"] == "youtome"
    receipt = json.loads(
        Path(first["artifacts"]["engine_receipt"]).read_text(encoding="utf-8")
    )
    assert receipt["engine_metadata"]["module_lock_fingerprint"]
    assert len(receipt["engine_metadata"]["module_lock"]["bindings"]) == 6
