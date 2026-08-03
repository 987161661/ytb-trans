from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest

from transfer_hub.adapters.krillinai import SourceCaptionUnavailableError
from transfer_hub.config import Settings
from transfer_hub.models import Candidate, LicenseStatus
from transfer_hub.service import SourceNotLocalizableError, TransferService
from transfer_hub.dubbing.contracts import SubtitleCue
from transfer_hub.dubbing.subtitles import format_srt, parse_srt
from transfer_hub.subtitle_translation import (
    adjacent_translation_overlap_violations,
    build_deterministic_semantic_plan,
    validate_global_plan,
)


def test_adjacent_translation_overlap_rejects_target_only_duplication() -> None:
    assert adjacent_translation_overlap_violations(
        [
            {"id": 40, "text": "digested because it is made out of"},
            {"id": 41, "text": "sausage casing."},
        ],
        [
            {"id": 40, "text": "因为它是用肠衣做的。"},
            {"id": 41, "text": "肠衣做的。"},
        ],
    ) == [{"left_id": 40, "right_id": 41, "overlap_chars": 4}]


def test_adjacent_translation_overlap_allows_source_repetition() -> None:
    assert (
        adjacent_translation_overlap_violations(
            [
                {"id": 1, "text": "What happened?"},
                {"id": 2, "text": "What happened?"},
            ],
            [
                {"id": 1, "text": "发生了什么？"},
                {"id": 2, "text": "发生了什么？"},
            ],
        )
        == []
    )


def test_adjacent_overlap_allows_repetition_split_by_a_connector() -> None:
    assert (
        adjacent_translation_overlap_violations(
            [
                {"id": 269, "text": "all the way into the millions and"},
                {"id": 270, "text": "millions of dollars, which is why"},
            ],
            [
                {"id": 269, "text": "一直到现在都有数百万美元。"},
                {"id": 270, "text": "数百万美元，这就是为什么。"},
            ],
        )
        == []
    )


def _approved_service(root: Path) -> TransferService:
    service = TransferService(
        Settings(
            root=root,
            database=root / "data.db",
            work_dir=root / "work",
            model_path=root / "model.json",
            minimax_api_key="synthetic-test-key",
        )
    )
    service.initialize()
    service.ingest(
        Candidate(
            id="candidate-batched",
            source_id="source-batched",
            source_url="https://youtube.test/batched",
            creator_id="creator",
            creator_name="Creator",
            title="Long subtitle fixture",
            topic="science",
            published_at=datetime.now(timezone.utc).isoformat(),
            duration_seconds=238,
            license_status=LicenseStatus.AUTHORIZED,
            authorization_ref="contract://test",
        )
    )
    service.store.update_candidate("candidate-batched", state="approved")
    service.krillin.prepare_in_media_source_subtitle = (
        lambda _source_url, _comparison_dir, source_path: source_path
    )
    return service


def _write_cues(path: Path, count: int) -> Path:
    blocks = []
    for cue_id in range(1, count + 1):
        start = cue_id - 1
        end = cue_id
        blocks.append(
            f"{cue_id}\n"
            f"00:{start // 60:02d}:{start % 60:02d},000 --> "
            f"00:{end // 60:02d}:{end % 60:02d},000\n"
            f"Sentence {cue_id}."
        )
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    return path


def test_deterministic_semantic_plan_uses_known_and_adjudicated_boundaries() -> None:
    cues = [
        {"id": 1, "text": "This starts"},
        {"id": 2, "text": "and finishes."},
        {"id": 3, "text": "A new thought without punctuation"},
        {"id": 4, "text": "Another sentence starts here"},
        {"id": 5, "text": "and ends here."},
    ]

    plan = build_deterministic_semantic_plan(
        cues,
        summary="A short example.",
        terminology=[],
        speaker_tone="Conversational.",
        style_rules=["Natural Chinese."],
        adjudicated_sentence_starts={4},
    )

    assert plan["semantic_sentences"] == [
        {"start_id": 1, "end_id": 2},
        {"start_id": 3, "end_id": 3},
        {"start_id": 4, "end_id": 5},
    ]
    assert plan["semantic_sections"] == [
        {"start_id": 1, "end_id": 5, "summary": "A short example."}
    ]
    assert validate_global_plan(
        plan,
        [1, 2, 3, 4, 5],
        require_semantic_sentences=True,
    ) == plan


def test_deterministic_semantic_plan_caps_unpunctuated_sentences_and_sections() -> None:
    cues = [
        {"id": cue_id, "text": f"fragment {cue_id}"}
        for cue_id in range(1, 101)
    ]

    plan = build_deterministic_semantic_plan(
        cues,
        summary="Long transcript.",
        terminology=[],
        speaker_tone="Explanatory.",
        style_rules=["Be concise."],
    )

    assert max(
        item["end_id"] - item["start_id"] + 1
        for item in plan["semantic_sentences"]
    ) <= 12
    assert max(
        item["end_id"] - item["start_id"] + 1
        for item in plan["semantic_sections"]
    ) <= 48
    assert plan["semantic_sections"][0]["start_id"] == 1
    assert plan["semantic_sections"][-1]["end_id"] == 100

    compact_plan = build_deterministic_semantic_plan(
        cues,
        summary="Long transcript.",
        terminology=[],
        speaker_tone="Explanatory.",
        style_rules=["Be concise."],
        max_section_cues=32,
    )
    assert max(
        item["end_id"] - item["start_id"] + 1
        for item in compact_plan["semantic_sections"]
    ) <= 32


def test_global_plan_normalizes_numeric_string_section_boundaries() -> None:
    plan = {
        "summary": "Whole video.",
        "terminology": [],
        "speaker_tone": "Conversational.",
        "style_rules": ["Natural Chinese."],
        "semantic_sections": [
            {"start_id": "1", "end_id": "2", "summary": "Opening."},
            {"start_id": "3", "end_id": "4", "summary": "Conclusion."},
        ],
    }

    normalized = validate_global_plan(plan, [1, 2, 3, 4])

    assert normalized["semantic_sections"][0]["start_id"] == 1
    assert normalized["semantic_sections"][1]["end_id"] == 4


def test_global_plan_requires_fine_grained_semantic_sentence_map() -> None:
    plan = {
        "summary": "Complete explanation.",
        "terminology": [],
        "speaker_tone": "Natural.",
        "style_rules": ["Natural Chinese."],
        "semantic_sections": [
            {"start_id": 1, "end_id": 13, "summary": "One section."}
        ],
        "semantic_sentences": [{"start_id": 1, "end_id": 13}],
    }

    with pytest.raises(ValueError, match="implausibly coarse"):
        validate_global_plan(
            plan,
            list(range(1, 14)),
            require_semantic_sentences=True,
        )


def test_missing_youtube_captions_fall_back_to_source_audio_asr(
    tmp_path: Path,
) -> None:
    service = _approved_service(tmp_path)
    source_asr = _write_cues(tmp_path / "source-asr.srt", 2)
    service.krillin.download_english_subtitle = (
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            FileNotFoundError("no captions")
        )
    )
    fallback_calls = []

    def transcribe(source_url, subtitle_dir):
        fallback_calls.append((source_url, subtitle_dir))
        return source_asr, "local_qwen3_asr_en"

    service._transcribe_source_english_audio = transcribe
    service.krillin.download_official_subtitle = (
        lambda *_args, **_kwargs: (_ for _ in ()).throw(FileNotFoundError())
    )
    service.minimax.plan_subtitle_translation_fast = lambda *_args, **_kwargs: {
        "summary": "Two source sentences.",
        "terminology": [],
        "speaker_tone": "Natural.",
        "style_rules": ["Concise Chinese."],
            "semantic_sections": [
                {"start_id": 1, "end_id": 2, "summary": "Complete section."}
            ],
            "semantic_sentences": [
                {"start_id": 1, "end_id": 1},
                {"start_id": 2, "end_id": 2},
            ],
    }
    service.minimax.translate_subtitle_batch = (
        lambda core_cues, **_kwargs: [
            {"id": cue["id"], "text": f"译文{cue['id']}。"}
            for cue in core_cues
        ]
    )

    result = service.translate_subtitles_once("candidate-batched")

    assert len(fallback_calls) == 1
    assert result["english_caption_source"] == "local_qwen3_asr_en"
    assert result["cue_count"] == 2


def test_empty_source_asr_is_classified_as_not_localizable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _approved_service(tmp_path)
    subtitle_dir = tmp_path / "work" / "candidate-batched" / "subtitle-comparison"
    localization_dir = subtitle_dir.parent / "localization"
    localization_dir.mkdir(parents=True)
    origin_video = localization_dir / "origin_video.mp4"
    origin_video.write_bytes(b"video")
    (localization_dir / "source_audio_for_asr.wav").write_bytes(b"wav")
    service.krillin.ensure_origin_video = (
        lambda *_args, **_kwargs: origin_video
    )

    class EmptyTranscriptClient:
        def __init__(self, *_args, **_kwargs):
            pass

        def transcribe(self, *_args, **_kwargs):
            request = httpx.Request(
                "POST",
                "http://127.0.0.1:8081/v1/transcribe",
            )
            response = httpx.Response(
                400,
                request=request,
                json={"detail": "ASR returned an empty transcript"},
            )
            raise httpx.HTTPStatusError(
                "empty transcript",
                request=request,
                response=response,
            )

    monkeypatch.setattr(
        "transfer_hub.service.LocalAudioAnalysisClient",
        EmptyTranscriptClient,
    )

    with pytest.raises(SourceNotLocalizableError, match="no dialogue"):
        service._transcribe_source_english_audio(
            "https://youtube.test/no-dialogue",
            subtitle_dir,
        )


def test_missing_source_captions_bypass_localization_with_original_video(
    tmp_path: Path,
) -> None:
    service = _approved_service(tmp_path)
    origin_video = (
        tmp_path
        / "work"
        / "candidate-batched"
        / "localization"
        / "origin_video.mp4"
    )
    origin_video.parent.mkdir(parents=True, exist_ok=True)
    origin_video.write_bytes(b"source-video")

    def no_source_captions(*_args, **_kwargs):
        raise SourceCaptionUnavailableError(
            "YouTube exposes no identifiable native-language subtitle track"
        )

    service.krillin.download_english_subtitle = no_source_captions
    service.krillin.ensure_origin_video = lambda *_args, **_kwargs: origin_video

    result = service.localize_or_bypass_missing_captions(
        "candidate-batched"
    )
    artifacts = service.store.artifacts("candidate-batched")

    assert result["protocol"] == "source-video-no-caption-passthrough-v1"
    assert result["translation_bypassed"] is True
    assert result["dubbing_bypassed"] is True
    assert result["render_bypassed"] is True
    assert artifacts["final_video"] == str(origin_video)
    assert artifacts["source_passthrough_video"] == str(origin_video)
    assert Path(artifacts["localization_bypass_receipt"]).is_file()
    cover = tmp_path / "cover.png"
    description = tmp_path / "description.txt"
    cover.write_bytes(b"cover")
    description.write_text("description", encoding="utf-8")
    service.store.save_artifact("candidate-batched", "cover", cover)
    service.store.save_artifact(
        "candidate-batched", "description", description
    )

    quality = service.quality_gate("candidate-batched")

    assert quality["ok"] is True
    assert quality["dubbing_evidence"]["mode"] == "source_video_passthrough"


def test_source_asr_accepts_non_latin_language_and_records_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _approved_service(tmp_path)
    subtitle_dir = tmp_path / "candidate" / "subtitle-comparison"
    localization_dir = subtitle_dir.parent / "localization"
    localization_dir.mkdir(parents=True)
    origin_video = localization_dir / "origin_video.mp4"
    origin_video.write_bytes(b"video")
    (localization_dir / "source_audio_for_asr.wav").write_bytes(b"wav")
    service.krillin.ensure_origin_video = (
        lambda *_args, **_kwargs: origin_video
    )
    observed = {}

    class RussianTranscriptClient:
        def __init__(self, *_args, **_kwargs):
            pass

        def transcribe(self, _audio, *, language):
            observed["language"] = language
            return {
                "transcript": "Привет мир",
                "language": "Russian",
                "words": [
                    {"text": "Привет", "start_ms": 0, "end_ms": 500},
                    {"text": "мир", "start_ms": 500, "end_ms": 900},
                ],
                "model_versions": {"asr": "fixture"},
            }

    monkeypatch.setattr(
        "transfer_hub.service.LocalAudioAnalysisClient",
        RussianTranscriptClient,
    )

    subtitle, source = service._transcribe_source_english_audio(
        "https://youtube.test/russian",
        subtitle_dir,
        source_language="ru",
    )

    assert observed["language"] == "Russian"
    assert source == "local_qwen3_asr_ru"
    assert "Привет" in subtitle.read_text(encoding="utf-8")
    receipt = json.loads(
        (subtitle_dir / "source_audio_asr_receipt.json").read_text(
            encoding="utf-8"
        )
    )
    assert receipt["source_language_requested"] == "ru"
    assert receipt["source_language_detected"] == "Russian"


def test_non_speech_source_cue_is_excluded_before_minimax_contract(
    tmp_path: Path,
) -> None:
    service = _approved_service(tmp_path)
    english = tmp_path / "english.srt"
    english.write_text(
        format_srt(
            [
                SubtitleCue(89, 0, 1_000, "Saturn appears."),
                SubtitleCue(90, 1_000, 2_000, ">> [music]"),
                SubtitleCue(91, 2_000, 3_000, "It is smaller than Jupiter."),
            ],
            preserve_indices=True,
        ),
        encoding="utf-8",
    )
    service.krillin.download_english_subtitle = (
        lambda *_args, **_kwargs: (english, "youtube_official_en")
    )
    service.krillin.prepare_in_media_source_subtitle = (
        lambda _url, _workdir, source: source
    )
    service.krillin.download_official_subtitle = (
        lambda *_args, **_kwargs: (_ for _ in ()).throw(FileNotFoundError())
    )
    planned_ids: list[int] = []
    translated_ids: list[int] = []

    def plan(cues, *, target_locale):
        planned_ids.extend(cue["id"] for cue in cues)
        return {
            "summary": "Saturn size comparison.",
            "terminology": [],
            "speaker_tone": "Natural.",
            "style_rules": ["Preserve meaning."],
            "semantic_sections": [
                {"start_id": 89, "end_id": 91, "summary": "Saturn."}
            ],
            "semantic_sentences": [
                {"start_id": 89, "end_id": 91}
            ],
        }

    def translate(core_cues, **_kwargs):
        translated_ids.extend(cue["id"] for cue in core_cues)
        return [
            {"id": cue["id"], "text": f"译文{cue['id']}。"}
            for cue in core_cues
        ]

    service.minimax.plan_subtitle_translation_fast = plan
    service.minimax.translate_subtitle_batch = translate

    result = service.translate_subtitles_once("candidate-batched")
    translated = parse_srt(Path(result["translated_subtitle"]).read_text(
        encoding="utf-8"
    ))

    assert planned_ids == [89, 91]
    assert translated_ids == [89, 91]
    assert [cue.index for cue in translated] == [89, 91]
    assert result["excluded_source_cue_count"] == 1
    assert result["excluded_source_cues"] == [
        {"id": 90, "text": ">> [music]", "reason": "non_speech_event"}
    ]


def test_modified_closing_music_cue_is_excluded_before_translation(
    tmp_path: Path,
) -> None:
    service = _approved_service(tmp_path)
    english = tmp_path / "english.srt"
    english.write_text(
        format_srt(
            [
                SubtitleCue(335, 0, 1_000, "Thank you."),
                SubtitleCue(336, 1_000, 2_000, "[Closing music]"),
            ],
            preserve_indices=True,
        ),
        encoding="utf-8",
    )
    service.krillin.download_english_subtitle = (
        lambda *_args, **_kwargs: (english, "youtube_official_en")
    )
    service.krillin.prepare_in_media_source_subtitle = (
        lambda _url, _workdir, source: source
    )
    service.krillin.download_official_subtitle = (
        lambda *_args, **_kwargs: (_ for _ in ()).throw(FileNotFoundError())
    )
    planned_ids: list[int] = []

    def plan(cues, *, target_locale):
        planned_ids.extend(cue["id"] for cue in cues)
        return {
            "summary": "Closing thanks.",
            "terminology": [],
            "speaker_tone": "Natural.",
            "style_rules": ["Preserve meaning."],
            "semantic_sections": [
                {"start_id": 335, "end_id": 335, "summary": "Thanks."}
            ],
            "semantic_sentences": [
                {"start_id": 335, "end_id": 335}
            ],
        }

    service.minimax.plan_subtitle_translation_fast = plan
    service.minimax.translate_subtitle_batch = (
        lambda core_cues, **_kwargs: [
            {"id": cue["id"], "text": "谢谢。"} for cue in core_cues
        ]
    )

    result = service.translate_subtitles_once("candidate-batched")

    assert planned_ids == [335]
    assert result["excluded_source_cues"] == [
        {
            "id": 336,
            "text": "[Closing music]",
            "reason": "non_speech_event",
        }
    ]
