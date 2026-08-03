from __future__ import annotations

import json
from pathlib import Path

import pytest

from transfer_hub.config import Settings
from transfer_hub.models import Candidate, LicenseStatus
from transfer_hub.pipeline_evidence import (
    pipeline_media_path,
    pipeline_segment_path,
    pipeline_stage_detail,
)
from transfer_hub.storage import Store


def _runtime(tmp_path: Path) -> tuple[Store, Settings, str, Path]:
    settings = Settings(
        root=tmp_path,
        database=tmp_path / "transfer.db",
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
    )
    store = Store(settings.database)
    store.initialize()
    candidate_id = "candidate-preview"
    store.upsert_candidate(
        Candidate(
            id=candidate_id,
            source_id="source-preview",
            source_url="https://youtube.test/watch?v=preview",
            creator_id="creator-preview",
            creator_name="Preview Creator",
            title="Preview source title",
            topic="science",
            published_at="2026-01-01T00:00:00+00:00",
            duration_seconds=90,
            views=98765,
            thumbnail_url="https://img.test/preview.jpg",
            license_status=LicenseStatus.AUTHORIZED,
            authorization_ref="contract-preview",
            metadata={
                "intelligence": {
                    "chinese_title": "预览中文标题",
                    "cover_text": "预览封面",
                }
            },
        )
    )
    root = settings.work_dir / candidate_id
    root.mkdir(parents=True)
    return store, settings, candidate_id, root


def test_stage_detail_exposes_full_subtitles_and_dubbing_segments(
    tmp_path: Path,
) -> None:
    store, settings, candidate_id, root = _runtime(tmp_path)
    localization = root / "localization"
    localization.mkdir()
    subtitle = localization / "target_language_srt.srt"
    subtitle.write_text(
        "1\n00:00:00,000 --> 00:00:02,000\n第一句中文字幕\n\n"
        "2\n00:00:02,000 --> 00:00:04,000\n第二句中文字幕\n",
        encoding="utf-8",
    )
    store.save_artifact(candidate_id, "target_subtitle", subtitle)
    (localization / "semantic_speech_plan.json").write_text("{}", encoding="utf-8")
    (localization / "spoken_text_plan.json").write_text("{}", encoding="utf-8")
    (localization / "voxcpm_sentence_plan.json").write_text(
        json.dumps(
            {
                "sentences": [
                    {
                        "id": "sentence-0001",
                        "start_ms": 0,
                        "end_ms": 4000,
                        "display_text": "第一句中文字幕 第二句中文字幕",
                        "spoken_text": "第一句中文字幕 第二句中文字幕",
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    segments = localization / "voxcpm_segments"
    segments.mkdir()
    segment = segments / "sentence-0001.wav"
    segment.write_bytes(b"RIFF-preview")
    full_audio = localization / "tts_final_audio.wav"
    full_audio.write_bytes(b"RIFF-full")
    store.save_artifact(candidate_id, "tts_audio", full_audio)

    subtitles = pipeline_stage_detail(
        store, settings, candidate_id, "subtitle"
    )
    dubbing = pipeline_stage_detail(store, settings, candidate_id, "dubbing")

    assert subtitles["completed"] is True
    assert [cue["text"] for cue in subtitles["cues"]] == [
        "第一句中文字幕",
        "第二句中文字幕",
    ]
    assert dubbing["completed"] is True
    assert dubbing["progress"]["completed"] == 1
    assert dubbing["progress"]["total"] == 1
    assert dubbing["segments"][0]["text"].startswith("第一句")
    assert dubbing["segments"][0]["audio_url"].endswith("/segments/1")
    assert pipeline_segment_path(store, settings, candidate_id, 1) == segment.resolve()
    assert pipeline_media_path(
        store, settings, candidate_id, "tts_audio"
    ) == full_audio.resolve()


def test_stage_detail_exposes_voxcpm_sentence_audio_and_validation(
    tmp_path: Path,
) -> None:
    store, settings, candidate_id, root = _runtime(tmp_path)
    localization = root / "localization"
    segments = localization / "voxcpm_segments"
    validations = localization / "voxcpm_validation_segments"
    segments.mkdir(parents=True)
    validations.mkdir()
    (localization / "semantic_speech_plan.json").write_text("{}", encoding="utf-8")
    (localization / "spoken_text_plan.json").write_text("{}", encoding="utf-8")
    (localization / "voxcpm_sentence_plan.json").write_text(
        json.dumps(
            {
                "sentences": [
                    {
                        "id": "sentence-0001",
                        "start_ms": 1000,
                        "end_ms": 3500,
                        "display_text": "第一段中文配音。",
                        "spoken_text": "第一段中文配音。",
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    segment = segments / "sentence-0001.wav"
    segment.write_bytes(b"RIFF-voxcpm")
    (validations / "sentence-0001.json").write_text(
        json.dumps({"ok": True, "validation": {"passed": True}}),
        encoding="utf-8",
    )

    detail = pipeline_stage_detail(store, settings, candidate_id, "dubbing")

    assert detail["phase"] == "assembling"
    assert detail["progress"]["completed"] == 1
    assert detail["progress"]["validated"] == 1
    assert detail["segments"][0]["status"] == "validated"
    assert detail["segments"][0]["text"] == "第一段中文配音。"
    assert pipeline_segment_path(store, settings, candidate_id, 1) == segment.resolve()


def test_media_preview_rejects_artifact_outside_candidate_workdir(
    tmp_path: Path,
) -> None:
    store, settings, candidate_id, _root = _runtime(tmp_path)
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"not candidate media")
    store.save_artifact(candidate_id, "cover", outside)

    with pytest.raises(KeyError, match="pipeline media not found"):
        pipeline_media_path(store, settings, candidate_id, "cover")
