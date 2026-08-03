from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from transfer_hub.application.module_regression import (
    MODULE_REGRESSION_PROTOCOL,
    ModuleRegressionApplication,
    infer_fault_module,
)
from transfer_hub.storage import Store


class _Catalog:
    def __init__(self) -> None:
        self.contracts = {
            "localization.semantic-segmentation": SimpleNamespace(
                version="1.0.0",
                display_name="Semantic segmentation",
            ),
            "localization.subtitle-translation": SimpleNamespace(
                version="1.0.0",
                display_name="Subtitle translation",
            ),
        }

    def contract(self, module_id: str):
        return self.contracts[module_id]

    def report(self):
        return {
            "runnable": True,
            "modules": [
                {
                    "module_id": module_id,
                    "display_name": contract.display_name,
                    "version": contract.version,
                    "runnable": True,
                }
                for module_id, contract in self.contracts.items()
            ],
        }


def _application(tmp_path: Path) -> tuple[ModuleRegressionApplication, Store]:
    store = Store(tmp_path / "transfer.db")
    store.initialize()
    service = SimpleNamespace(
        store=store,
        settings=SimpleNamespace(
            work_dir=tmp_path / "work",
            target_language="zh_cn",
        ),
        module_catalog=_Catalog(),
    )
    return ModuleRegressionApplication(service), store


def _insert_fault(
    store: Store,
    *,
    tmp_path: Path,
    fault_id: str = "fault-1",
    stage: str = "localization",
    error: str = "semantic speech window split a sentence",
) -> None:
    source = tmp_path / "source.srt"
    target = tmp_path / "target.srt"
    source.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nA complete sentence.\n",
        encoding="utf-8",
    )
    target.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n这是完整的一句话。\n",
        encoding="utf-8",
    )
    candidate = {
        "id": "candidate-1",
        "source_id": "source-1",
        "creator_id": "creator-1",
        "state": "faulted",
        "title": "Regression fixture",
    }
    snapshot = {
        "candidate": candidate,
        "artifacts": [
            {"kind": "english_official_subtitle", "path": str(source)},
            {"kind": "minimax_contextual_subtitle", "path": str(target)},
        ],
    }
    with store.connect() as connection:
        connection.execute(
            """INSERT INTO candidates(
            id,source_id,creator_id,state,payload,created_at
            ) VALUES(?,?,?,?,?,?)""",
            (
                candidate["id"],
                candidate["source_id"],
                candidate["creator_id"],
                candidate["state"],
                json.dumps(candidate, ensure_ascii=False),
                "2026-08-03T00:00:00+00:00",
            ),
        )
        connection.execute(
            """INSERT INTO production_faults(
            id,candidate_id,failed_job_id,failed_stage,error,status,snapshot,
            created_at,updated_at
            ) VALUES(?,?,?,?,?,'open',?,?,?)""",
            (
                fault_id,
                candidate["id"],
                f"job-{fault_id}",
                stage,
                error,
                json.dumps(snapshot, ensure_ascii=False),
                "2026-08-03T00:00:00+00:00",
                "2026-08-03T00:00:00+00:00",
            ),
        )


def test_fault_attribution_routes_regression_to_the_narrowest_module() -> None:
    assert infer_fault_module("quality", "anything") == "quality.localization"
    assert (
        infer_fault_module("localization", "semantic speech window invalid")
        == "localization.semantic-segmentation"
    )
    assert (
        infer_fault_module("localization", "VoxCPM CER exceeded")
        == "localization.dubbing"
    )


def test_fault_suite_freezes_hashed_inputs_and_replays_without_mutation(
    tmp_path: Path,
) -> None:
    application, store = _application(tmp_path)
    _insert_fault(store, tmp_path=tmp_path)

    suite = application.create_suite(
        name="semantic boundary regression",
        module_id="localization.semantic-segmentation",
        fault_ids=["fault-1"],
    )

    case = suite["cases"][0]
    snapshot = case["input_snapshot"]
    assert snapshot["protocol"] == MODULE_REGRESSION_PROTOCOL
    assert Path(snapshot["manifest"]).is_file()
    assert len(snapshot["artifact_inventory"]) == 2
    assert all(len(item["sha256"]) == 64 for item in snapshot["artifact_inventory"])
    assert len(case["expected"]["failure_fingerprint"]) == 20

    candidate_before = store.get_candidate("candidate-1")
    run = application.create_run(suite["id"])
    receipt = application.run(run["id"])

    assert receipt["status"] == "passed"
    assert receipt["summary"] == {
        "total": 1,
        "passed": 1,
        "failed": 0,
        "pass_rate": 1.0,
    }
    result = receipt["results"][0]
    assert result["status"] == "passed"
    assert result["evidence"]["production_state_mutated"] is False
    assert result["evidence"]["production_candidate_sha256_before"]
    assert store.get_candidate("candidate-1") == candidate_before


def test_failed_run_resumes_only_failed_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    application, store = _application(tmp_path)
    _insert_fault(store, tmp_path=tmp_path)
    suite = application.create_suite(
        name="resumable semantic regression",
        module_id="localization.semantic-segmentation",
        fault_ids=["fault-1"],
    )
    run = application.create_run(suite["id"])
    calls = 0

    def adapter(_case: dict, _run_id: str) -> dict:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("temporary structured output failure")
        return {"recovered": True}

    monkeypatch.setattr(application, "_adapter", lambda _module_id: adapter)

    first = application.run(run["id"])
    resumed = application.run(run["id"])

    assert first["status"] == "failed"
    assert resumed["status"] == "passed"
    assert resumed["summary"] == {
        "total": 1,
        "passed": 1,
        "failed": 0,
        "pass_rate": 1.0,
    }
    assert calls == 2
    assert len(resumed["results"]) == 1
    assert resumed["results"][0]["evidence"]["recovered"] is True


def test_suite_rejects_faults_attributed_to_another_module(tmp_path: Path) -> None:
    application, store = _application(tmp_path)
    _insert_fault(store, tmp_path=tmp_path)

    with pytest.raises(ValueError, match="different module"):
        application.create_suite(
            name="wrong adapter",
            module_id="localization.subtitle-translation",
            fault_ids=["fault-1"],
        )


def test_dashboard_and_frozen_manifest_redact_fault_secrets(tmp_path: Path) -> None:
    application, store = _application(tmp_path)
    _insert_fault(
        store,
        tmp_path=tmp_path,
        error="semantic speech window access_key=secret-value&ts=1",
    )

    dashboard = application.dashboard()
    assert "secret-value" not in dashboard["faults"][0]["error"]
    assert dashboard["faults"][0]["fixture_ready"] is True
    assert dashboard["faults"][0]["artifact_count"] == 2
    assert application.dashboard(module_id="quality.localization")["faults"] == []
    suite = application.create_suite(
        name="redacted fixture",
        module_id="localization.semantic-segmentation",
        fault_ids=["fault-1"],
    )
    case = suite["cases"][0]
    manifest = Path(case["input_snapshot"]["manifest"]).read_text(
        encoding="utf-8"
    )
    assert "secret-value" not in manifest
    assert "<redacted>" in manifest
