from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).parents[1]


def test_compatibility_service_contains_no_migrated_business_rules() -> None:
    source = (ROOT / "src/transfer_hub/service.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    service = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "TransferService"
    )
    migrated = {
        "add_creator",
        "set_creator_authorization",
        "discover_followed",
        "discover_topic",
        "youtube_video_radar",
        "check_creator_duplicate",
        "check_candidate_duplicate",
        "prepare",
        "approve",
        "localize",
        "localize_with_engine",
        "translate_subtitles_once",
        "separate_audio",
        "run_production_campaign",
        "run_production",
        "publish",
    }
    methods = {
        node.name: node
        for node in service.body
        if isinstance(node, ast.FunctionDef)
    }

    assert migrated <= methods.keys()
    assert all(
        method.end_lineno - method.lineno + 1 <= 40
        for name, method in methods.items()
        if name in migrated
    )
    assert all(
        "self.store" not in ast.get_source_segment(source, methods[name])
        for name in migrated
    )


def test_runtime_entry_points_call_modules_not_compatibility_methods() -> None:
    api = (ROOT / "src/transfer_hub/api.py").read_text(encoding="utf-8")
    composition = (ROOT / "src/transfer_hub/composition.py").read_text(
        encoding="utf-8"
    )
    production = (
        ROOT / "src/transfer_hub/application/task_production.py"
    ).read_text(encoding="utf-8")

    assert "service().creator_watchlist.add" in api
    assert "service().duplicate_screening.dedupe_all" in api
    assert "service().localization_workflow.localize" in api
    assert "subtitle_translation.translate_subtitles_once" in composition
    assert "audio_separation.separate_audio" in composition
    assert "service.localization_workflow.localize_or_bypass" in production
    assert "service.production_campaign.complete_production" in production


def test_historical_storage_and_voxcpm_files_are_compatibility_facades() -> None:
    storage_source = (ROOT / "src/transfer_hub/storage.py").read_text(
        encoding="utf-8"
    )
    voxcpm_source = (
        ROOT / "src/transfer_hub/dubbing/voxcpm.py"
    ).read_text(encoding="utf-8")

    for source in (storage_source, voxcpm_source):
        tree = ast.parse(source)
        assert not any(
            isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            for node in tree.body
        )

    persistence = ROOT / "src/transfer_hub/persistence"
    expected_adapters = {
        "catalog.py",
        "feedback.py",
        "selection.py",
        "localization.py",
        "production_faults.py",
        "module_testing.py",
        "job_control.py",
        "job_leases.py",
        "job_lifecycle.py",
        "radar.py",
    }
    assert expected_adapters <= {path.name for path in persistence.glob("*.py")}

    dubbing = ROOT / "src/transfer_hub/dubbing"
    expected_voxcpm_modules = {
        "voxcpm_contracts.py",
        "voxcpm_planning.py",
        "voxcpm_client.py",
        "voxcpm_validation.py",
        "voxcpm_pipeline_parts.py",
        "voxcpm_pipeline.py",
    }
    assert expected_voxcpm_modules <= {path.name for path in dubbing.glob("*.py")}
