from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from transfer_hub.core.localization import (
    ArtifactManifest,
    LocalizationQualityRejected,
    LocalizationResult,
)
from transfer_hub.plugins.localization.quality import LocalizationQualityGate


def artifact(kind: str, path: Path) -> ArtifactManifest:
    return ArtifactManifest(
        kind=kind,
        path=path.resolve(),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        schema_version="1",
    )


def localization_result(root: Path) -> LocalizationResult:
    video = root / "final.mp4"
    video.write_bytes(b"video-with-audio")
    subtitle = root / "target.srt"
    subtitle.write_text(
        (
            "1\n00:00:00,000 --> 00:00:01,000\n第一句\n\n"
            "2\n00:00:01,100 --> 00:00:02,500\n第二句\n"
        ),
        encoding="utf-8",
    )
    receipt = root / "receipt.json"
    receipt.write_text(
        json.dumps(
            {
                "engine_id": "native",
                "engine_version": "1.0.0",
                "status": "succeeded",
            }
        ),
        encoding="utf-8",
    )
    return LocalizationResult(
        engine_id="native",
        engine_version="1.0.0",
        profile="production",
        route="generated_localization",
        artifacts=(
            artifact("final_video", video),
            artifact("target_subtitle", subtitle),
            artifact("engine_receipt", receipt),
        ),
        receipt={"status": "succeeded"},
        quality_evidence={},
        input_hash="input-sha256",
        configuration_fingerprint="config-sha256",
    )


def test_quality_gate_accepts_complete_immutable_result(tmp_path: Path) -> None:
    result = localization_result(tmp_path)
    before = {
        item.path: (item.path.read_bytes(), item.path.stat().st_mtime_ns)
        for item in result.artifacts
    }
    probed: list[Path] = []

    def media_probe(path: Path) -> dict[str, object]:
        probed.append(path)
        return {
            "video_stream": True,
            "audio_stream": True,
            "duration_seconds": 2.5,
        }

    report = LocalizationQualityGate(
        media_probe=media_probe,
        allowed_root=tmp_path,
    ).validate(result)

    assert report.passed
    assert report.engine_id == "native"
    assert report.checks["required_artifacts"] is True
    assert report.checks["subtitle_structure"] is True
    assert report.checks["media_streams"] is True
    assert probed == [(tmp_path / "final.mp4").resolve()]
    assert before == {
        item.path: (item.path.read_bytes(), item.path.stat().st_mtime_ns)
        for item in result.artifacts
    }


def test_native_content_plan_gate_rejects_unassigned_or_unmixed_vocals(
    tmp_path: Path,
) -> None:
    result = localization_result(tmp_path)
    receipt_path = tmp_path / "receipt.json"
    receipt_path.write_text(
        json.dumps(
            {
                "engine_id": "native",
                "engine_version": (
                    "speaker-aware-elastic-dubbing-v2+krillin+"
                    "source-content-plan-v1"
                ),
                "status": "succeeded",
            }
        ),
        encoding="utf-8",
    )
    analysis_path = tmp_path / "source_audio_analysis.json"
    analysis_path.write_text(
        json.dumps(
            {
                "protocol": "speaker-aware-elastic-dubbing-v2",
                "audio_sha256": "source-audio",
                "turns": [
                    {"speaker_id": "p", "start_ms": 0, "end_ms": 1000}
                ],
            }
        ),
        encoding="utf-8",
    )
    plan_path = tmp_path / "source_content_plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "protocol": "speaker-aware-elastic-dubbing-v2",
                "version": "source-content-plan-v1",
                "source_audio_sha256": "source-audio",
                "input_hash": "plan-input",
                "dispositions": [
                    {
                        "action": "preserve",
                        "start_ms": 0,
                        "end_ms": 1000,
                        "evidence": "analyzed_vocal_without_localized_text",
                        "confidence": 1.0,
                    }
                ],
                "preserved_duration_ms": 1000,
                "translated_duration_ms": 0,
                "unassigned_vocal_duration_ms": 0,
            }
        ),
        encoding="utf-8",
    )
    dubbing_receipt_path = tmp_path / "dubbing_run_receipt.json"
    dubbing_receipt_path.write_text(
        json.dumps(
            {
                "source_content_plan": {
                    "version": "source-content-plan-v1",
                    "input_hash": "plan-input",
                    "preserved_duration_ms": 1000,
                    "translated_duration_ms": 0,
                    "unassigned_vocal_duration_ms": 0,
                },
                "assembly": {
                    "preserved_source_spans": 1,
                    "preserved_source_duration_ms": 1000,
                },
            }
        ),
        encoding="utf-8",
    )
    artifacts = tuple(
        artifact("engine_receipt", receipt_path)
        if item.kind == "engine_receipt"
        else item
        for item in result.artifacts
    ) + (
        artifact("source_audio_analysis", analysis_path),
        artifact("source_content_plan", plan_path),
        artifact("dubbing_run_receipt", dubbing_receipt_path),
    )
    result = replace(
        result,
        engine_version=(
            "speaker-aware-elastic-dubbing-v2+krillin+"
            "source-content-plan-v1"
        ),
        artifacts=artifacts,
    )
    gate = LocalizationQualityGate(
        media_probe=lambda _: {
            "video_stream": True,
            "audio_stream": True,
            "duration_seconds": 2.5,
        }
    )

    report = gate.validate(result)
    assert report.evidence["engine_specific"]["preserved_vocal_spans"] == 1

    broken_plan = json.loads(plan_path.read_text(encoding="utf-8"))
    broken_plan["unassigned_vocal_duration_ms"] = 500
    plan_path.write_text(json.dumps(broken_plan), encoding="utf-8")
    broken_artifacts = tuple(
        artifact("source_content_plan", plan_path)
        if item.kind == "source_content_plan"
        else item
        for item in result.artifacts
    )
    with pytest.raises(
        LocalizationQualityRejected, match="unassigned vocal"
    ):
        gate.validate(replace(result, artifacts=broken_artifacts))


@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        ("missing_receipt", "missing required artifact"),
        ("hash_mismatch", "sha256 mismatch"),
        ("malformed_srt", "invalid SRT"),
        ("relative_path", "absolute"),
        ("outside_root", "outside allowed root"),
    ],
)
def test_quality_gate_rejects_structural_failures_without_repairing(
    tmp_path: Path,
    mutation: str,
    reason: str,
) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    result = localization_result(allowed)
    artifacts = list(result.artifacts)

    if mutation == "missing_receipt":
        artifacts = [item for item in artifacts if item.kind != "engine_receipt"]
    elif mutation == "hash_mismatch":
        target = next(item for item in artifacts if item.kind == "final_video")
        artifacts[artifacts.index(target)] = replace(target, sha256="0" * 64)
    elif mutation == "malformed_srt":
        target = next(item for item in artifacts if item.kind == "target_subtitle")
        target.path.write_text("not an srt", encoding="utf-8")
        artifacts[artifacts.index(target)] = artifact(
            "target_subtitle", target.path
        )
    elif mutation == "relative_path":
        target = next(item for item in artifacts if item.kind == "final_video")
        artifacts[artifacts.index(target)] = replace(
            target, path=Path("final.mp4")
        )
    elif mutation == "outside_root":
        target = next(item for item in artifacts if item.kind == "final_video")
        outside = tmp_path / "outside.mp4"
        outside.write_bytes(target.path.read_bytes())
        artifacts[artifacts.index(target)] = artifact("final_video", outside)

    failed = replace(result, artifacts=tuple(artifacts))
    snapshots = {
        item.path: item.path.read_bytes()
        for item in failed.artifacts
        if item.path.is_absolute() and item.path.is_file()
    }

    with pytest.raises(LocalizationQualityRejected, match=reason):
        LocalizationQualityGate(
            media_probe=lambda _: {
                "video_stream": True,
                "audio_stream": True,
                "duration_seconds": 2.5,
            },
            allowed_root=allowed,
        ).validate(failed)

    assert snapshots == {
        path: path.read_bytes() for path in snapshots
    }


@pytest.mark.parametrize(
    "probe",
    [
        {"video_stream": False, "audio_stream": True, "duration_seconds": 2.5},
        {"video_stream": True, "audio_stream": False, "duration_seconds": 2.5},
        {"video_stream": True, "audio_stream": True, "duration_seconds": 0},
    ],
)
def test_quality_gate_rejects_unusable_media(
    tmp_path: Path,
    probe: dict[str, object],
) -> None:
    result = localization_result(tmp_path)

    with pytest.raises(LocalizationQualityRejected, match="media probe"):
        LocalizationQualityGate(media_probe=lambda _: probe).validate(result)


def test_youdub_quality_checker_requires_verified_manifest_and_task(
    tmp_path: Path,
) -> None:
    native = localization_result(tmp_path)
    receipt_path = tmp_path / "receipt.json"
    receipt_path.write_text(
        json.dumps(
            {
                "engine_id": "youdub",
                "engine_version": "2.0.0",
                "status": "succeeded",
                "external_task_id": "task-1",
                "cancellation_mode": "cooperative",
            }
        ),
        encoding="utf-8",
    )
    artifacts = tuple(
        artifact("engine_receipt", receipt_path)
        if item.kind == "engine_receipt"
        else item
        for item in native.artifacts
    )
    result = replace(
        native,
        engine_id="youdub",
        engine_version="2.0.0",
        artifacts=artifacts,
        receipt={
            "external_task_id": "task-1",
            "cancellation_mode": "cooperative",
        },
        quality_evidence={"manifest_verified": True},
    )

    report = LocalizationQualityGate(
        media_probe=lambda _: {
            "video_stream": True,
            "audio_stream": True,
            "duration_seconds": 2.5,
        }
    ).validate(result)

    assert report.checks["engine_specific"] is True
    assert report.evidence["engine_specific"]["manifest_verified"] is True

    with pytest.raises(
        LocalizationQualityRejected, match="manifest was not verified"
    ):
        LocalizationQualityGate(
            media_probe=lambda _: {
                "video_stream": True,
                "audio_stream": True,
                "duration_seconds": 2.5,
            }
        ).validate(replace(result, quality_evidence={}))
