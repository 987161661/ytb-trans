from __future__ import annotations

import json
import hashlib
import wave
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import httpx
import pytest

from transfer_hub.adapters.minimax_tts import MiniMaxTTSAdapter
from transfer_hub.config import Settings, load_settings
from transfer_hub.dubbing import (
    PROTOCOL,
    DubbingScheduler,
    DubbingScript,
    DubbingScriptBuilder,
    DubbingTimingError,
    SourceAudioAnalysis,
    SourceTurn,
    SpeechValidator,
    SubtitleCue,
    SynthesisRequest,
    VoiceCaster,
    normalize_spoken_text,
)
from transfer_hub.dubbing.analysis import LocalAudioAnalysisClient
from transfer_hub.dubbing.fallback.indextts2 import IndexTTS2Provider
from transfer_hub.dubbing.subtitles import (
    _rolling_text_chunks,
    is_non_speech_caption,
)
from transfer_hub.dubbing.contracts import DubbingUtterance
from transfer_hub.dubbing.contracts import SpeechValidation
from transfer_hub.dubbing.voxcpm import (
    ReferenceSentence,
    continuation_gap_limits_from_validations,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("[music]", True),
        (">> [music]", True),
        ("＞＞【音乐】", True),
        ("[applause]", True),
        (">> Hello there.", False),
        ("[This sentence is spoken aloud.]", False),
        ("Music changes how we feel.", False),
    ],
)
def test_non_speech_caption_classification_is_structural(
    text: str,
    expected: bool,
) -> None:
    assert is_non_speech_caption(text) is expected


def _turn(
    speaker_id: str,
    start_ms: int,
    end_ms: int,
    *,
    pitch: float = 0.0,
    energy: float = 0.5,
) -> SourceTurn:
    return SourceTurn(
        speaker_id=speaker_id,
        start_ms=start_ms,
        end_ms=end_ms,
        relative_pitch=pitch,
        energy=energy,
    )


def _wav_bytes(seconds: float = 0.1) -> bytes:
    target = BytesIO()
    with wave.open(target, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(24000)
        output.writeframes(b"\x00\x00" * round(24000 * seconds))
    return target.getvalue()


def test_continuation_gap_budget_accounts_for_slowest_scheduler_tempo() -> None:
    sentences = [
        ReferenceSentence("s1", "m1", False, (1,), 0, 1000, "a", "a", "a"),
        ReferenceSentence("s2", "m1", True, (2,), 2000, 3000, "b", "b", "b"),
    ]
    validations = [
        SpeechValidation(True, "a", "a", 0.0, (), (), True, 200, (), ()),
        SpeechValidation(
            True,
            "b",
            "b",
            0.0,
            (),
            (),
            True,
            80,
            (),
            ({"start_ms": 100},),
        ),
    ]

    limits = continuation_gap_limits_from_validations(
        sentences,
        validations,
        minimum_tempo=0.97,
    )

    assert limits == [0, 1191]


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        root=tmp_path,
        database=tmp_path / "db.sqlite",
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
        minimax_api_key="secret",
        minimax_enabled=True,
    )


def test_config_cannot_weaken_v2_safety_bounds(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        """
[dubbing_v2]
quality_gate_version = "speech-integrity-gate-v1"
max_drift_seconds = 99.0
post_tempo_min = 0.5
post_tempo_max = 2.0
asr_max_cer = 0.5
tail_margin_ms = 0
tts_concurrency = 8
tts_rpm = 100
utterance_min_seconds = 1.0
utterance_max_seconds = 60.0
utterance_max_chars = 999
""",
        encoding="utf-8",
    )

    settings = load_settings(config_path)

    assert settings.dubbing_max_drift_seconds == 3.0
    assert settings.dubbing_quality_gate_version == (
        "speech-integrity-gate-v3.0"
    )
    assert settings.dubbing_post_tempo_min == 0.97
    assert settings.dubbing_post_tempo_max == 1.5
    assert settings.dubbing_asr_max_cer == 0.02
    assert settings.dubbing_tail_margin_ms == 80
    assert settings.dubbing_tts_concurrency == 4
    assert settings.dubbing_tts_rpm == 30
    assert settings.dubbing_utterance_min_seconds == 4.0
    assert settings.dubbing_utterance_max_seconds == 12.0
    assert settings.dubbing_utterance_max_chars == 80


def test_script_preserves_every_character_when_a_cue_changes_speaker() -> None:
    cues = [SubtitleCue(1, 0, 4000, "你好，欢迎回来。")]
    analysis = SourceAudioAnalysis(
        model_versions={"diarization": "sortformer-4spk-v1"},
        turns=(
            _turn("speaker_a", 0, 1900),
            _turn("speaker_b", 1900, 4000),
        ),
    )
    cast = {
        "speaker_a": {
            "role": "host",
            "cloud_voice_id": "male-qn-qingse",
            "local_voice_ref": "host.wav",
        },
        "speaker_b": {
            "role": "guest_1",
            "cloud_voice_id": "female-shaonv",
            "local_voice_ref": "guest_1.wav",
        },
    }

    script = DubbingScriptBuilder().build(cues, analysis, cast)

    assert script.protocol == PROTOCOL
    assert [item.spoken_text for item in script.utterances] == [
        "你好，",
        "欢迎回来。",
    ]
    assert normalize_spoken_text(
        "".join(item.spoken_text for item in script.utterances)
    ) == normalize_spoken_text("你好，欢迎回来。")
    assert [item.role for item in script.utterances] == ["host", "guest_1"]


def test_script_blocks_a_speaker_change_that_cannot_preserve_punctuation() -> None:
    cues = [SubtitleCue(1, 0, 2000, "你好世界")]
    analysis = SourceAudioAnalysis(
        model_versions={},
        turns=(
            _turn("speaker_a", 0, 1000),
            _turn("speaker_b", 1000, 2000),
        ),
    )

    with pytest.raises(ValueError, match="punctuation"):
        DubbingScriptBuilder().build(
            cues,
            analysis,
            {
                "speaker_a": {
                    "role": "host",
                    "cloud_voice_id": "voice-a",
                    "local_voice_ref": "a.wav",
                },
                "speaker_b": {
                    "role": "guest_1",
                    "cloud_voice_id": "voice-b",
                    "local_voice_ref": "b.wav",
                },
            },
        )


def test_script_reconciles_rolling_cue_overlap_before_speaker_assignment() -> None:
    script = DubbingScriptBuilder().build(
        [
            SubtitleCue(1, 0, 4_000, "前一句没有标点"),
            SubtitleCue(2, 2_000, 6_000, "后一句也没有标点"),
        ],
        SourceAudioAnalysis(
            model_versions={},
            turns=(
                _turn("speaker_a", 0, 2_000),
                _turn("speaker_b", 2_000, 6_000),
            ),
        ),
        {
            "speaker_a": {
                "role": "host",
                "cloud_voice_id": "voice-a",
                "local_voice_ref": "a.wav",
            },
            "speaker_b": {
                "role": "guest_1",
                "cloud_voice_id": "voice-b",
                "local_voice_ref": "b.wav",
            },
        },
    )

    assert [item.speaker_id for item in script.utterances] == [
        "speaker_a",
        "speaker_b",
    ]
    assert "".join(item.spoken_text for item in script.utterances) == (
        "前一句没有标点后一句也没有标点"
    )
    assert script.cue_reconciliations[0].display_end_ms == 4_000
    assert script.cue_reconciliations[0].ownership_end_ms == 2_000
    assert script.cue_reconciliations[0].mode == "rolling_overlap_trim"
    assert script.to_dict()["semantic_segmentation_version"] == (
        "semantic-segmentation-v9-model-boundaries"
    )
    restored = DubbingScript.from_dict(script.to_dict())
    assert restored.cue_reconciliations == script.cue_reconciliations
    assert restored.semantic_segmentation_version == (
        "semantic-segmentation-v9-model-boundaries"
    )


def test_rolling_subtitle_chunks_preserve_text_without_long_blocks() -> None:
    text = (
        "想象一个数列，它让数学家和科学家着迷了数百年。"
        "这个数列出现在自然、艺术和建筑中。"
    )

    chunks = _rolling_text_chunks(text)

    assert "".join(chunks) == text
    assert all(len(chunk) <= 28 for chunk in chunks)
    assert not any(chunk.endswith("自然、") for chunk in chunks)
    assert not any(chunk.startswith("艺术和建筑中") for chunk in chunks)


def test_script_reconciles_a_tiny_next_speaker_intrusion() -> None:
    script = DubbingScriptBuilder(
        max_boundary_intrusion_ms=200,
    ).build(
        [SubtitleCue(1, 0, 2_000, "整句仍由主持人说")],
        SourceAudioAnalysis(
            model_versions={},
            turns=(
                _turn("speaker_a", 0, 1_920),
                _turn("speaker_b", 1_920, 2_000),
            ),
        ),
        {
            "speaker_a": {
                "role": "host",
                "cloud_voice_id": "voice-a",
                "local_voice_ref": "a.wav",
            },
            "speaker_b": {
                "role": "guest_1",
                "cloud_voice_id": "voice-b",
                "local_voice_ref": "b.wav",
            },
        },
    )

    assert len(script.utterances) == 1
    assert script.utterances[0].speaker_id == "speaker_a"
    assert script.cue_reconciliations[0].mode == "boundary_intrusion"
    assert script.cue_reconciliations[0].selected_speaker_id == "speaker_a"


def test_boundary_intrusion_wins_over_an_incidental_punctuation_split() -> None:
    script = DubbingScriptBuilder().build(
        [SubtitleCue(1, 0, 2_000, "这是前半句，这是后半句。")],
        SourceAudioAnalysis(
            model_versions={},
            turns=(
                _turn("speaker_a", 0, 1_920),
                _turn("speaker_b", 1_920, 2_000),
            ),
        ),
        {
            "speaker_a": {
                "role": "host",
                "cloud_voice_id": "voice-a",
                "local_voice_ref": "a.wav",
            },
            "speaker_b": {
                "role": "guest_1",
                "cloud_voice_id": "voice-b",
                "local_voice_ref": "b.wav",
            },
        },
    )

    assert len(script.utterances) == 1
    assert script.utterances[0].speaker_id == "speaker_a"
    assert script.cue_reconciliations[0].mode == "boundary_intrusion"


def test_script_aligns_a_short_crossing_turn_to_the_next_subtitle_cue() -> None:
    script = DubbingScriptBuilder().build(
        [
            SubtitleCue(
                48,
                212_120,
                218_400,
                "这意味着它会把你细胞里的水吸走，让你脱水。"
                "对，就是这样，祝你今天愉快。",
            ),
            SubtitleCue(
                49,
                218_400,
                222_640,
                "平衡梯度的过程叫扩散，会自动发生，但是——",
            ),
        ],
        SourceAudioAnalysis(
            model_versions={},
            turns=(
                _turn("speaker_2", 202_960, 217_840),
                _turn("speaker_1", 217_920, 449_120),
            ),
        ),
        {
            "speaker_1": {
                "role": "host",
                "cloud_voice_id": "voice-a",
                "local_voice_ref": "a.wav",
            },
            "speaker_2": {
                "role": "guest_1",
                "cloud_voice_id": "voice-b",
                "local_voice_ref": "b.wav",
            },
        },
    )

    assert script.cue_reconciliations[0].mode == (
        "subtitle_boundary_alignment"
    )
    assert script.cue_reconciliations[0].selected_speaker_id == "speaker_2"
    assert script.utterances[0].speaker_id == "speaker_2"
    assert script.utterances[0].spoken_text.endswith("祝你今天愉快。")


def test_punctuation_partition_never_leaves_a_speaker_without_text() -> None:
    builder = DubbingScriptBuilder(max_subtitle_boundary_drift_ms=0)
    text = "第一段，第二段。第三段，第四段，第五段。"
    script = builder.build(
        [SubtitleCue(1, 0, 6_200, text)],
        SourceAudioAnalysis(
            model_versions={},
            turns=(
                _turn("speaker_a", 0, 5_720),
                _turn("speaker_b", 5_720, 6_200),
            ),
        ),
        {
            "speaker_a": {
                "role": "host",
                "cloud_voice_id": "voice-a",
                "local_voice_ref": "a.wav",
            },
            "speaker_b": {
                "role": "guest_1",
                "cloud_voice_id": "voice-b",
                "local_voice_ref": "b.wav",
            },
        },
    )

    assert script.utterances[0].speaker_id == "speaker_a"
    assert script.utterances[-1].speaker_id == "speaker_b"
    assert {
        item.speaker_id for item in script.utterances
    } == {"speaker_a", "speaker_b"}
    assert all(item.spoken_text for item in script.utterances)
    assert "".join(item.spoken_text for item in script.utterances) == text


def test_script_reconciles_a_near_even_transition_from_local_context() -> None:
    script = DubbingScriptBuilder().build(
        [
            SubtitleCue(1, 0, 1_000, "甲"),
            SubtitleCue(2, 1_000, 3_000, "仍属于前一位说话人"),
            SubtitleCue(3, 3_000, 4_000, "乙"),
        ],
        SourceAudioAnalysis(
            model_versions={},
            turns=(
                _turn("speaker_a", 0, 1_800),
                _turn("speaker_b", 2_200, 4_000),
            ),
        ),
        {
            "speaker_a": {
                "role": "host",
                "cloud_voice_id": "voice-a",
                "local_voice_ref": "a.wav",
            },
            "speaker_b": {
                "role": "guest_1",
                "cloud_voice_id": "voice-b",
                "local_voice_ref": "b.wav",
            },
        },
    )

    assert [item.speaker_id for item in script.utterances] == [
        "speaker_a",
        "speaker_b",
    ]
    assert script.utterances[0].spoken_text == "甲仍属于前一位说话人"
    assert script.cue_reconciliations[1].mode == "boundary_continuity"
    assert script.cue_reconciliations[1].selected_speaker_id == "speaker_a"
    assert script.cue_reconciliations[1].confidence == pytest.approx(0.5)


def test_reconciliation_does_not_hide_a_repeated_speaker_interjection() -> None:
    with pytest.raises(ValueError, match="repeated speaker"):
        DubbingScriptBuilder().build(
            [SubtitleCue(1, 0, 4_000, "没有可用分界的多人插话")],
            SourceAudioAnalysis(
                model_versions={},
                turns=(
                    _turn("speaker_a", 0, 1_800),
                    _turn("speaker_b", 1_800, 2_600),
                    _turn("speaker_a", 2_600, 4_000),
                ),
            ),
            {
                "speaker_a": {
                    "role": "host",
                    "cloud_voice_id": "voice-a",
                    "local_voice_ref": "a.wav",
                },
                "speaker_b": {
                    "role": "guest_1",
                    "cloud_voice_id": "voice-b",
                    "local_voice_ref": "b.wav",
                },
            },
        )


def test_reconciliation_absorbs_repeated_micro_turn_label_jitter() -> None:
    cast = {
        "speaker_a": {
            "role": "host",
            "cloud_voice_id": "voice-a",
            "local_voice_ref": "a.wav",
        },
        "speaker_b": {
            "role": "guest_1",
            "cloud_voice_id": "voice-b",
            "local_voice_ref": "b.wav",
        },
    }
    script = DubbingScriptBuilder().build(
        [SubtitleCue(1, 0, 2_121, "仍是同一位主说话人")],
        SourceAudioAnalysis(
            model_versions={},
            turns=(
                _turn("speaker_b", 0, 1),
                _turn("speaker_a", 1, 161),
                _turn("speaker_b", 161, 1_921),
                _turn("speaker_a", 1_921, 2_121),
            ),
        ),
        cast,
    )

    assert len(script.utterances) == 1
    assert script.utterances[0].speaker_id == "speaker_b"
    assert script.cue_reconciliations[0].mode == "dominant_overlap"


def test_reconciliation_does_not_count_silence_between_same_speaker_turns() -> None:
    cast = {
        "speaker_a": {
            "role": "host",
            "cloud_voice_id": "voice-a",
            "local_voice_ref": "a.wav",
        },
        "speaker_b": {
            "role": "guest_1",
            "cloud_voice_id": "voice-b",
            "local_voice_ref": "b.wav",
        },
    }
    script = DubbingScriptBuilder().build(
        [SubtitleCue(1, 0, 2_640, "Still the same narrator.")],
        SourceAudioAnalysis(
            model_versions={},
            turns=(
                _turn("speaker_a", 140, 540),
                _turn("speaker_b", 620, 700),
                _turn("speaker_b", 940, 1_020),
                _turn("speaker_a", 1_020, 1_420),
                _turn("speaker_a", 1_500, 1_580),
                _turn("speaker_b", 1_660, 1_820),
            ),
        ),
        cast,
    )

    assert len(script.utterances) == 1
    assert script.utterances[0].speaker_id == "speaker_a"
    assert script.cue_reconciliations[0].mode == "dominant_overlap"


def test_same_speaker_silence_is_not_a_voice_change() -> None:
    script = DubbingScriptBuilder().build(
        [SubtitleCue(1, 0, 3_000, "One continuous sentence.")],
        SourceAudioAnalysis(
            model_versions={},
            turns=(
                _turn("speaker_a", 0, 1_000),
                _turn("speaker_a", 1_200, 3_000),
            ),
        ),
        {
            "speaker_a": {
                "role": "host",
                "cloud_voice_id": "voice-a",
                "local_voice_ref": "a.wav",
            },
        },
    )

    assert len(script.utterances) == 1
    assert script.utterances[0].spoken_text == "One continuous sentence."
    assert script.utterances[0].speaker_id == "speaker_a"


def test_script_preserves_repeated_speaker_order_within_one_cue() -> None:
    text = "甲说完。乙回答。甲补充。"
    analysis = SourceAudioAnalysis(
        model_versions={},
        turns=(
            _turn("speaker_a", 0, 1800),
            _turn("speaker_b", 1800, 3800),
            _turn("speaker_a", 3800, 6000),
        ),
    )
    cast = {
        "speaker_a": {
            "role": "host",
            "cloud_voice_id": "voice-a",
            "local_voice_ref": "a.wav",
        },
        "speaker_b": {
            "role": "guest_1",
            "cloud_voice_id": "voice-b",
            "local_voice_ref": "b.wav",
        },
    }

    script = DubbingScriptBuilder().build(
        [SubtitleCue(1, 0, 6000, text)],
        analysis,
        cast,
    )

    assert [item.speaker_id for item in script.utterances] == [
        "speaker_a",
        "speaker_b",
        "speaker_a",
    ]
    assert "".join(item.spoken_text for item in script.utterances) == text


def test_script_assigns_a_short_vad_gap_to_the_nearest_speaker() -> None:
    analysis = SourceAudioAnalysis(
        model_versions={},
        turns=(
            _turn("speaker_a", 0, 8_000),
            _turn("speaker_b", 10_500, 14_000),
        ),
    )
    cast = {
        "speaker_a": {
            "role": "host",
            "cloud_voice_id": "voice-a",
            "local_voice_ref": "a.wav",
        },
        "speaker_b": {
            "role": "guest_1",
            "cloud_voice_id": "voice-b",
            "local_voice_ref": "b.wav",
        },
    }

    script = DubbingScriptBuilder(
        max_speaker_gap_ms=3_000,
    ).build(
        [SubtitleCue(1, 8_500, 9_000, "[音乐]")],
        analysis,
        cast,
    )

    assert script.utterances[0].speaker_id == "speaker_a"
    assert script.utterances[0].spoken_text == "[音乐]"
    assert script.utterances[0].original_start_ms == 8_500
    assert script.utterances[0].original_end_ms == 9_000


def test_non_speech_annotation_is_not_a_cross_cue_continuation() -> None:
    script = DubbingScriptBuilder(max_join_gap_ms=800).build(
        [
            SubtitleCue(1, 0, 500, "[音乐]"),
            SubtitleCue(2, 3_300, 5_000, "看，这就是我的AI编程。"),
        ],
        SourceAudioAnalysis(
            model_versions={},
            turns=(_turn("speaker_a", 0, 5_000),),
        ),
        {
            "speaker_a": {
                "role": "host",
                "cloud_voice_id": "voice-a",
                "local_voice_ref": "a.wav",
            }
        },
    )

    assert [item.spoken_text for item in script.utterances] == [
        "[音乐]",
        "看，这就是我的AI编程。",
    ]


def test_inline_non_speech_annotation_exposes_a_timing_boundary() -> None:
    script = DubbingScriptBuilder(max_utterance_ms=12_000).build(
        [
            SubtitleCue(1, 0, 10_500, "把学习计划做成一个[音乐]HTML"),
            SubtitleCue(2, 10_500, 13_000, "文件。"),
        ],
        SourceAudioAnalysis(
            model_versions={},
            turns=(_turn("speaker_a", 0, 13_000),),
        ),
        {
            "speaker_a": {
                "role": "host",
                "cloud_voice_id": "voice-a",
                "local_voice_ref": "a.wav",
            }
        },
    )

    assert "[音乐]" in [item.spoken_text for item in script.utterances]
    assert "".join(item.spoken_text for item in script.utterances) == (
        "把学习计划做成一个[音乐]HTML文件。"
    )


def test_script_blocks_a_cue_too_far_from_any_speaker_turn() -> None:
    analysis = SourceAudioAnalysis(
        model_versions={},
        turns=(_turn("speaker_a", 0, 1_000),),
    )

    with pytest.raises(ValueError, match="no local speaker turn"):
        DubbingScriptBuilder(max_speaker_gap_ms=3_000).build(
            [SubtitleCue(1, 10_000, 11_000, "不能猜测角色。")],
            analysis,
            {
                "speaker_a": {
                    "role": "host",
                    "cloud_voice_id": "voice-a",
                    "local_voice_ref": "a.wav",
                },
            },
        )


def test_sortformer_saturation_is_an_explicit_blocker() -> None:
    analysis = SourceAudioAnalysis(
        model_versions={"diarization": "sortformer-4spk-v1"},
        turns=tuple(_turn(f"speaker_{index}", index * 100, index * 100 + 90) for index in range(4)),
        speaker_limit_saturated=True,
    )

    with pytest.raises(ValueError, match="speaker limit"):
        DubbingScriptBuilder().build(
            [SubtitleCue(1, 0, 1000, "测试。")],
            analysis,
            {},
        )


@pytest.mark.parametrize("speaker_count", [1, 2, 3, 4])
def test_script_supports_one_to_four_speakers(
    speaker_count: int,
) -> None:
    fragments = [f"第{index}位说完。" for index in range(1, speaker_count + 1)]
    turns = tuple(
        _turn(
            f"speaker_{index}",
            (index - 1) * 1000,
            index * 1000,
        )
        for index in range(1, speaker_count + 1)
    )
    cast = {
        turn.speaker_id: {
            "role": "host" if index == 0 else f"guest_{index}",
            "cloud_voice_id": f"voice-{index}",
            "local_voice_ref": f"voice-{index}.wav",
        }
        for index, turn in enumerate(turns)
    }

    script = DubbingScriptBuilder().build(
        [SubtitleCue(1, 0, speaker_count * 1000, "".join(fragments))],
        SourceAudioAnalysis(model_versions={}, turns=turns),
        cast,
    )

    assert len(script.utterances) == speaker_count
    assert "".join(item.spoken_text for item in script.utterances) == "".join(
        fragments
    )


def test_script_splits_an_over_limit_utterance_only_at_punctuation() -> None:
    first = "\u7532" * 40 + "\u3002"
    second = "\u4e59" * 40 + "\u3002"
    text = first + second
    script = DubbingScriptBuilder(
        max_chars=80,
        max_utterance_ms=12_000,
    ).build(
        [SubtitleCue(1, 0, 20_000, text)],
        SourceAudioAnalysis(
            model_versions={},
            turns=(_turn("speaker_a", 0, 20_000),),
        ),
        {
            "speaker_a": {
                "role": "host",
                "cloud_voice_id": "voice-a",
                "local_voice_ref": "a.wav",
            }
        },
    )

    assert [item.spoken_text for item in script.utterances] == [
        first,
        second,
    ]
    assert all(
        len(item.spoken_text) <= 80
        and item.original_end_ms - item.original_start_ms <= 12_000
        for item in script.utterances
    )
    assert "".join(item.spoken_text for item in script.utterances) == text


def test_script_splits_an_over_limit_unpunctuated_utterance() -> None:
    text = "\u7532" * 81

    script = DubbingScriptBuilder(max_chars=80).build(
        [SubtitleCue(1, 0, 5000, text)],
        SourceAudioAnalysis(
            model_versions={},
            turns=(_turn("speaker_a", 0, 5000),),
        ),
        {
            "speaker_a": {
                "role": "host",
                "cloud_voice_id": "voice-a",
                "local_voice_ref": "a.wav",
            }
        },
    )

    assert len(script.utterances) == 2
    assert all(len(item.spoken_text) <= 80 for item in script.utterances)
    assert "".join(item.spoken_text for item in script.utterances) == text


def test_script_splits_an_over_duration_unpunctuated_utterance() -> None:
    text = "\u7532" * 28

    script = DubbingScriptBuilder(max_utterance_ms=12_000).build(
        [SubtitleCue(1, 0, 20_000, text)],
        SourceAudioAnalysis(
            model_versions={},
            turns=(_turn("speaker_a", 0, 20_000),),
        ),
        {
            "speaker_a": {
                "role": "host",
                "cloud_voice_id": "voice-a",
                "local_voice_ref": "a.wav",
            }
        },
    )

    assert len(script.utterances) == 2
    assert all(
        item.original_end_ms - item.original_start_ms <= 12_000
        for item in script.utterances
    )
    assert "".join(item.spoken_text for item in script.utterances) == text


def test_script_joins_short_same_speaker_cues_to_the_four_second_target() -> None:
    script = DubbingScriptBuilder(
        min_utterance_ms=4000,
        max_utterance_ms=12_000,
    ).build(
        [
            SubtitleCue(1, 0, 1500, "\u7b2c\u4e00\u53e5\u3002"),
            SubtitleCue(2, 1700, 3200, "\u7b2c\u4e8c\u53e5\u3002"),
            SubtitleCue(3, 3400, 5000, "\u7b2c\u4e09\u53e5\u3002"),
            SubtitleCue(4, 5200, 6700, "\u7b2c\u56db\u53e5\u3002"),
        ],
        SourceAudioAnalysis(
            model_versions={},
            turns=(_turn("speaker_a", 0, 6700),),
        ),
        {
            "speaker_a": {
                "role": "host",
                "cloud_voice_id": "voice-a",
                "local_voice_ref": "a.wav",
            }
        },
    )

    assert [item.cue_ids for item in script.utterances] == [
        (1, 2, 3),
        (4,),
    ]


def test_same_speaker_cues_split_inside_a_word_are_one_tts_utterance() -> None:
    script = DubbingScriptBuilder().build(
        [
            SubtitleCue(1, 0, 5_000, "我们必须认真制定策"),
            SubtitleCue(2, 5_100, 10_000, "略来解决这个问题。"),
        ],
        SourceAudioAnalysis(
            model_versions={},
            turns=(_turn("speaker_a", 0, 10_000),),
        ),
        {
            "speaker_a": {
                "role": "host",
                "cloud_voice_id": "voice-a",
                "local_voice_ref": "a.wav",
            }
        },
    )

    assert len(script.utterances) == 1
    assert script.utterances[0].cue_ids == (1, 2)
    assert script.utterances[0].spoken_text == (
        "我们必须认真制定策略来解决这个问题。"
    )
    assert script.utterances[0].subtitle_text == (
        "我们必须认真制定策略来解决这个问题。"
    )


def test_long_half_captions_are_grouped_into_complete_tts_sentences() -> None:
    texts = (
        "如果每条字幕都被当成",
        "一句话，语气就会中断。",
        "所以跨字幕的半句必须",
        "合并后再交给语音合成。",
    )
    cues = [
        SubtitleCue(
            index + 1,
            index * 4_600,
            index * 4_600 + 4_500,
            text,
        )
        for index, text in enumerate(texts)
    ]
    script = DubbingScriptBuilder().build(
        cues,
        SourceAudioAnalysis(
            model_versions={},
            turns=(_turn("speaker_a", 0, 18_300),),
        ),
        {
            "speaker_a": {
                "role": "host",
                "cloud_voice_id": "voice-a",
                "local_voice_ref": "a.wav",
            }
        },
    )

    assert [item.cue_ids for item in script.utterances] == [
        (1, 2),
        (3, 4),
    ]
    assert [item.spoken_text for item in script.utterances] == [
        texts[0] + texts[1],
        texts[2] + texts[3],
    ]
    assert "".join(item.subtitle_text for item in script.utterances) == "".join(
        texts
    )


def test_sentence_boundary_inside_a_cue_prevents_greedy_continuation_failure() -> None:
    texts = (
        "第一句话已经完整。第二句话需要我们去",
        "应对，具体取决于",
        "所面临的灾难。第三句话开始",
    )
    script = DubbingScriptBuilder(
        min_utterance_ms=4_000,
        max_utterance_ms=12_000,
        max_chars=80,
    ).build(
        [
            SubtitleCue(1, 0, 7_000, texts[0]),
            SubtitleCue(2, 7_000, 10_000, texts[1]),
            SubtitleCue(3, 10_000, 14_000, texts[2]),
        ],
        SourceAudioAnalysis(
            model_versions={},
            turns=(_turn("speaker_a", 0, 14_000),),
        ),
        {
            "speaker_a": {
                "role": "host",
                "cloud_voice_id": "voice-a",
                "local_voice_ref": "a.wav",
            }
        },
    )

    assert [item.spoken_text for item in script.utterances] == [
        "第一句话已经完整。",
        "第二句话需要我们去应对，",
        "具体取决于所面临的灾难。",
        "第三句话开始",
    ]
    assert "".join(item.spoken_text for item in script.utterances) == "".join(
        texts
    )


def test_aligned_cue_boundary_breaks_unpunctuated_continuation_at_time_limit() -> None:
    texts = (
        "艺术和建筑中",
        "它被用来分析金融",
        "市场和设计算法这就是",
        "斐波那契数列",
    )
    script = DubbingScriptBuilder(
        min_utterance_ms=4_000,
        max_utterance_ms=12_000,
        max_chars=80,
    ).build(
        [
            SubtitleCue(1, 0, 3_000, texts[0]),
            SubtitleCue(2, 3_000, 6_000, texts[1]),
            SubtitleCue(3, 6_000, 9_000, texts[2]),
            SubtitleCue(4, 9_000, 13_800, texts[3]),
        ],
        SourceAudioAnalysis(
            model_versions={},
            turns=(_turn("speaker_a", 0, 13_800),),
        ),
        {
            "speaker_a": {
                "role": "host",
                "cloud_voice_id": "voice-a",
                "local_voice_ref": "a.wav",
            }
        },
    )

    assert [item.cue_ids for item in script.utterances] == [
        (1, 2, 3),
        (4,),
    ]
    assert "".join(item.spoken_text for item in script.utterances) == "".join(
        texts
    )


def test_short_same_speaker_orphan_is_joined_before_a_hard_speaker_boundary() -> None:
    script = DubbingScriptBuilder(
        min_utterance_ms=4_000,
        max_utterance_ms=12_000,
        max_chars=80,
    ).build(
        [
            SubtitleCue(
                1,
                9_309,
                17_129,
                "佩图尼亚的哼歌声……越来越戏剧化。",
            ),
            SubtitleCue(2, 17_129, 17_360, "平奇："),
            SubtitleCue(
                3,
                17_360,
                21_680,
                "年轻的绝地武士们，今天你们要面对挑战。",
            ),
        ],
        SourceAudioAnalysis(
            model_versions={},
            turns=(
                _turn("speaker_a", 9_309, 17_360),
                _turn("speaker_b", 17_360, 21_680),
            ),
        ),
        {
            "speaker_a": {
                "role": "host",
                "cloud_voice_id": "voice-a",
                "local_voice_ref": "a.wav",
            },
            "speaker_b": {
                "role": "guest_1",
                "cloud_voice_id": "voice-b",
                "local_voice_ref": "b.wav",
            },
        },
    )

    assert [item.cue_ids for item in script.utterances] == [
        (1, 2),
        (3,),
    ]
    assert script.utterances[0].spoken_text.endswith("平奇：")


def test_short_orphan_is_rejoined_after_non_speech_becomes_spoken_text() -> None:
    builder = DubbingScriptBuilder(
        min_utterance_ms=4_000,
        max_utterance_ms=12_000,
        max_chars=80,
    )
    script = builder.build(
        [
            SubtitleCue(1, 9_309, 17_129, "[佩图尼亚在哼歌]"),
            SubtitleCue(2, 17_129, 17_360, "平奇："),
        ],
        SourceAudioAnalysis(
            model_versions={},
            turns=(_turn("speaker_a", 9_309, 17_360),),
        ),
        {
            "speaker_a": {
                "role": "host",
                "cloud_voice_id": "voice-a",
                "local_voice_ref": "a.wav",
            },
        },
    )
    assert len(script.utterances) == 2
    planned = replace(
        script,
        utterances=(
            replace(script.utterances[0], spoken_text="佩图尼亚在哼歌"),
            replace(script.utterances[1], spoken_text="平奇"),
        ),
    )

    coalesced = builder.coalesce_short_orphans(planned)

    assert len(coalesced.utterances) == 1
    assert coalesced.utterances[0].spoken_text == "佩图尼亚在哼歌平奇"
    assert coalesced.utterances[0].subtitle_text == "[佩图尼亚在哼歌]平奇："


def test_over_limit_clause_may_pause_at_a_chinese_comma() -> None:
    script = DubbingScriptBuilder(max_chars=12).build(
        [
            SubtitleCue(1, 0, 4_000, "如果需要重新设计，"),
            SubtitleCue(2, 4_100, 8_000, "就必须保留完整语义。"),
        ],
        SourceAudioAnalysis(
            model_versions={},
            turns=(_turn("speaker_a", 0, 8_000),),
        ),
        {
            "speaker_a": {
                "role": "host",
                "cloud_voice_id": "voice-a",
                "local_voice_ref": "a.wav",
            }
        },
    )

    assert [item.spoken_text for item in script.utterances] == [
        "如果需要重新设计，",
        "就必须保留完整语义。",
    ]


def test_unpunctuated_hard_limit_refuses_to_split_inside_a_chinese_word() -> None:
    with pytest.raises(ValueError, match="safe semantic boundary"):
        DubbingScriptBuilder(max_chars=9).build(
            [
                SubtitleCue(
                    1,
                    0,
                    6_000,
                    "我们必须认真制定策略然后执行",
                )
            ],
            SourceAudioAnalysis(
                model_versions={},
                turns=(_turn("speaker_a", 0, 6_000),),
            ),
            {
                "speaker_a": {
                    "role": "host",
                    "cloud_voice_id": "voice-a",
                    "local_voice_ref": "a.wav",
                }
            },
        )


def test_host_voice_is_stable_per_creator_without_persisting_voiceprints(
    tmp_path: Path,
) -> None:
    registry = tmp_path / "host_voice_registry.json"
    caster = VoiceCaster(
        cloud_voice_pool=(
            "male-qn-qingse",
            "female-shaonv",
            "male-qn-jingying",
            "female-yujie",
        ),
        local_voice_refs=(
            "host.wav",
            "guest_1.wav",
            "guest_2.wav",
            "guest_3.wav",
        ),
        registry_path=registry,
    )
    turns = (
        _turn("dominant", 0, 9000, pitch=-0.4),
        _turn("guest", 9000, 12000, pitch=0.5),
    )

    first = caster.cast(turns, creator_id="creator-42")
    second = caster.cast(tuple(reversed(turns)), creator_id="creator-42")

    assert first["dominant"]["role"] == "host"
    assert first["dominant"]["cloud_voice_id"] == second["dominant"]["cloud_voice_id"]
    paired_refs = {
        "male-qn-qingse": "host.wav",
        "female-shaonv": "guest_1.wav",
        "male-qn-jingying": "guest_2.wav",
        "female-yujie": "guest_3.wav",
    }
    assert first["dominant"]["local_voice_ref"] == paired_refs[
        first["dominant"]["cloud_voice_id"]
    ]
    stored = json.loads(registry.read_text(encoding="utf-8"))
    assert stored == {
        "protocol": PROTOCOL,
        "creators": {
            "creator-42": first["dominant"]["cloud_voice_id"],
        },
    }
    assert "embedding" not in registry.read_text(encoding="utf-8").casefold()


def test_voice_cast_uses_acoustic_range_for_host_and_guests(
    tmp_path: Path,
) -> None:
    caster = VoiceCaster(
        cloud_voice_pool=(
            "male-calm",
            "female-bright",
            "male-bright",
            "female-mature",
        ),
        local_voice_refs=(
            "host.wav",
            "guest_1.wav",
            "guest_2.wav",
            "guest_3.wav",
        ),
        registry_path=tmp_path / "registry.json",
    )

    cast = caster.cast(
        (
            _turn("low_host", 0, 9000, pitch=-0.5, energy=0.35),
            _turn("high_guest", 9000, 12_000, pitch=0.6, energy=0.8),
        ),
        creator_id="acoustic-cast",
    )

    assert cast["low_host"]["cloud_voice_id"].startswith("male-")
    assert cast["high_guest"]["cloud_voice_id"].startswith("female-")
    assert cast["low_host"]["local_voice_ref"] in {"host.wav", "guest_2.wav"}
    assert cast["high_guest"]["local_voice_ref"] in {
        "guest_1.wav",
        "guest_3.wav",
    }


def test_scheduler_allows_same_speaker_to_cross_a_cut_within_three_seconds() -> None:
    script = DubbingScriptBuilder(max_utterance_ms=2000).build(
        [
            SubtitleCue(1, 0, 2000, "第一句。"),
            SubtitleCue(2, 2000, 4000, "第二句。"),
        ],
        SourceAudioAnalysis(
            model_versions={},
            turns=(_turn("speaker_a", 0, 4000),),
        ),
        {
            "speaker_a": {
                "role": "host",
                "cloud_voice_id": "voice-a",
                "local_voice_ref": "a.wav",
            }
        },
    )
    scheduled = DubbingScheduler(max_drift_ms=3000).schedule(
        script.utterances,
        [2600, 2100],
        video_duration_ms=7000,
    )

    assert scheduled[0].end_ms == 2600
    assert scheduled[1].start_ms == 2600
    assert scheduled[1].end_ms == 4700
    assert scheduled[1].drift_ms == 700


def test_scheduler_caps_same_sentence_continuation_pauses() -> None:
    def utterance(
        item_id: str,
        text: str,
        start_ms: int,
        end_ms: int,
        *,
        continues_previous: bool = False,
    ) -> DubbingUtterance:
        return DubbingUtterance(
            utterance_id=item_id,
            cue_ids=(int(item_id[-1]),),
            speaker_id="voxcpm-reference-channel",
            role="",
            spoken_text=text,
            subtitle_text=text,
            original_start_ms=start_ms,
            original_end_ms=end_ms,
            elastic_start_ms=start_ms,
            elastic_end_ms=end_ms,
            emotion="",
            speech_rate=1.0,
            energy=0.0,
            relative_pitch=0.0,
            pause_ms=0,
            cloud_voice_id="",
            local_voice_ref="",
            continues_previous=continues_previous,
        )

    scheduled = DubbingScheduler(max_drift_ms=3_000).schedule(
        [
            utterance("sentence-1", "你吞下去，等它", 0, 4_000),
            utterance(
                "sentence-2",
                "到了胃里。",
                5_000,
                8_000,
                continues_previous=True,
            ),
        ],
        [3_000, 2_000],
        video_duration_ms=10_000,
    )

    assert scheduled[0].end_ms == 3_000
    assert scheduled[1].start_ms == 3_350
    assert scheduled[1].start_ms - scheduled[0].end_ms <= 350


def test_scheduler_reclaims_prior_same_speaker_drift_for_a_later_line() -> None:
    script = DubbingScriptBuilder(max_utterance_ms=6000).build(
        [
            SubtitleCue(1, 120, 5120, "第一段较长的配音。"),
            SubtitleCue(2, 5120, 11040, "第二段也较长的配音。"),
        ],
        SourceAudioAnalysis(
            model_versions={},
            turns=(_turn("speaker_a", 120, 11040),),
        ),
        {
            "speaker_a": {
                "role": "host",
                "cloud_voice_id": "voice-a",
                "local_voice_ref": "a.wav",
            }
        },
    )

    scheduled = DubbingScheduler(
        max_drift_ms=3000,
        tempo_max=1.2,
    ).schedule(
        script.utterances,
        [7245, 9044],
        video_duration_ms=20000,
    )

    assert scheduled[0].tempo > 1.0
    assert scheduled[1].tempo > 1.0
    assert scheduled[1].end_ms <= 14040
    assert scheduled[1].drift_ms <= 3000


def test_scheduler_blocks_crossing_a_different_speaker() -> None:
    script = DubbingScriptBuilder(max_utterance_ms=2000).build(
        [
            SubtitleCue(1, 0, 2000, "第一句。"),
            SubtitleCue(2, 2000, 4000, "第二句。"),
        ],
        SourceAudioAnalysis(
            model_versions={},
            turns=(
                _turn("speaker_a", 0, 2000),
                _turn("speaker_b", 2000, 4000),
            ),
        ),
        {
            "speaker_a": {
                "role": "host",
                "cloud_voice_id": "voice-a",
                "local_voice_ref": "a.wav",
            },
            "speaker_b": {
                "role": "guest_1",
                "cloud_voice_id": "voice-b",
                "local_voice_ref": "b.wav",
            },
        },
    )

    with pytest.raises(DubbingTimingError, match="speaker boundary"):
        DubbingScheduler(max_drift_ms=3000).schedule(
            script.utterances,
            [2600, 1800],
            video_duration_ms=5000,
        )


def test_scheduler_uses_only_small_allowed_tempo_before_speaker_boundary() -> None:
    script = DubbingScriptBuilder(max_utterance_ms=2000).build(
        [
            SubtitleCue(1, 0, 2000, "第一句。"),
            SubtitleCue(2, 2000, 4000, "第二句。"),
        ],
        SourceAudioAnalysis(
            model_versions={},
            turns=(
                _turn("speaker_a", 0, 2000),
                _turn("speaker_b", 2000, 4000),
            ),
        ),
        {
            "speaker_a": {
                "role": "host",
                "cloud_voice_id": "voice-a",
                "local_voice_ref": "a.wav",
            },
            "speaker_b": {
                "role": "guest_1",
                "cloud_voice_id": "voice-b",
                "local_voice_ref": "b.wav",
            },
        },
    )

    scheduled = DubbingScheduler(
        max_drift_ms=3000,
        tempo_min=0.97,
        tempo_max=1.03,
    ).schedule(
        script.utterances,
        [2040, 1000],
        video_duration_ms=5000,
    )

    assert 1.0 < scheduled[0].tempo <= 1.03
    assert scheduled[0].end_ms <= 2000
    assert scheduled[1].tempo == 1.0


def test_scheduler_slowdown_never_rounds_below_minimum_tempo() -> None:
    first = DubbingUtterance(
        utterance_id="sentence-1",
        cue_ids=(1,),
        speaker_id="speaker-a",
        role="host",
        spoken_text="first",
        subtitle_text="first",
        original_start_ms=0,
        original_end_ms=500,
        elastic_start_ms=0,
        elastic_end_ms=3500,
        emotion="neutral",
        speech_rate=1.0,
        energy=0.5,
        relative_pitch=0.0,
        pause_ms=0,
        cloud_voice_id="voice-a",
        local_voice_ref="a.wav",
    )
    second = replace(
        first,
        utterance_id="sentence-2",
        cue_ids=(2,),
        original_start_ms=1000,
        original_end_ms=2500,
        elastic_start_ms=1000,
        elastic_end_ms=5500,
        continues_previous=True,
    )

    scheduled = DubbingScheduler(
        tempo_min=0.97,
        tempo_max=1.5,
        max_continuation_gap_ms=350,
    ).schedule(
        [first, second],
        [500, 1000],
        video_duration_ms=6000,
    )

    assert scheduled[1].tempo >= 0.97


def test_scheduler_does_not_extend_overlap_beyond_source_overlap() -> None:
    builder = DubbingScriptBuilder(max_utterance_ms=3000)
    first = builder.build(
        [SubtitleCue(1, 0, 2000, "甲方说完。")],
        SourceAudioAnalysis(
            model_versions={},
            turns=(SourceTurn("speaker_a", 0, 2000, overlap=True),),
        ),
        {
            "speaker_a": {
                "role": "host",
                "cloud_voice_id": "voice-a",
                "local_voice_ref": "a.wav",
            },
        },
    )
    second = builder.build(
        [SubtitleCue(2, 1500, 2500, "乙方回答。")],
        SourceAudioAnalysis(
            model_versions={},
            turns=(SourceTurn("speaker_b", 1500, 2500, overlap=True),),
        ),
        {
            "speaker_b": {
                "role": "guest_1",
                "cloud_voice_id": "voice-b",
                "local_voice_ref": "b.wav",
            },
        },
    )

    with pytest.raises(DubbingTimingError, match="overlap"):
        DubbingScheduler(max_drift_ms=3000).schedule(
            first.utterances + second.utterances,
            [2300, 700],
            video_duration_ms=3000,
        )


def test_validator_rejects_missing_tail_even_when_the_file_has_audio() -> None:
    result = SpeechValidator(max_cer=0.02, tail_margin_ms=80).validate(
        "章鱼有三个心脏",
        {
            "transcript": "章鱼有三个心",
            "words": [
                {"text": "章鱼", "start_ms": 0, "end_ms": 220},
                {"text": "有三个心", "start_ms": 230, "end_ms": 760},
            ],
            "audio_duration_ms": 900,
            "clipped": False,
            "long_silence_ms": 0,
        },
    )

    assert result.passed is False
    assert "cer" in result.failures
    assert "last_character" in result.failures


def test_validator_ignores_trailing_punctuation_only_alignment_tokens() -> None:
    result = SpeechValidator(max_cer=0.02, tail_margin_ms=80).validate(
        "佩图尼亚在哼歌——或者说在'唱歌'。",
        {
            "transcript": "佩图尼亚在哼歌，或者说在唱歌。",
            "words": [
                {"text": "唱", "start_ms": 4880, "end_ms": 4960},
                {"text": "歌", "start_ms": 4960, "end_ms": 5680},
                {"text": "'", "start_ms": 5680, "end_ms": 5760},
            ],
            "audio_duration_ms": 5852,
            "clipped": False,
            "long_silence_ms": 0,
        },
    )

    assert result.passed is True
    assert result.last_character_aligned is True
    assert result.tail_margin_ms == 172


def test_validator_requires_protected_terms_and_eighty_ms_tail() -> None:
    validator = SpeechValidator(max_cer=0.02, tail_margin_ms=80)
    missing_term = validator.validate(
        "NASA在2026年发布结果",
        {
            "transcript": "在二零二六年发布结果",
            "words": [{"text": "结果", "start_ms": 500, "end_ms": 900}],
            "audio_duration_ms": 1000,
            "clipped": False,
            "long_silence_ms": 0,
        },
    )
    short_tail = validator.validate(
        "章鱼",
        {
            "transcript": "章鱼",
            "words": [{"text": "章鱼", "start_ms": 0, "end_ms": 950}],
            "audio_duration_ms": 1000,
            "clipped": False,
            "long_silence_ms": 0,
        },
    )

    assert "protected_terms" in missing_term.failures
    assert "tail_margin" in short_tail.failures


def test_validator_protects_quoted_chinese_proper_nouns_beyond_cer() -> None:
    validator = SpeechValidator(max_cer=0.02, tail_margin_ms=80)
    expected = "本段需要完整保留专有名词“海德格尔”，" + "这是补足长度的正文。" * 8
    transcript = expected.replace("海德格尔", "海德格你", 1)

    result = validator.validate(
        expected,
        {
            "transcript": transcript,
            "words": [
                {
                    "text": transcript[-1],
                    "start_ms": 0,
                    "end_ms": 900,
                }
            ],
            "audio_duration_ms": 1000,
            "clipped": False,
            "long_silence_ms": 0,
        },
    )

    assert result.cer <= 0.02
    assert "海德格尔" in result.missing_protected_terms
    assert "protected_terms" in result.failures


def test_validator_does_not_treat_single_quoted_han_as_a_proper_noun() -> None:
    validator = SpeechValidator(max_cer=0.02, tail_margin_ms=80)

    result = validator.validate(
        "小数点可以到处「漂」。",
        {
            "transcript": "小数点可以到处飘。",
            "words": [{"text": "飘", "start_ms": 0, "end_ms": 900}],
            "audio_duration_ms": 1000,
            "clipped": False,
            "long_silence_ms": 0,
        },
    )

    assert "漂" not in result.protected_terms
    assert "漂" not in result.missing_protected_terms


def test_validator_protects_ascii_inside_composite_quote_not_its_punctuation() -> None:
    validator = SpeechValidator(max_cer=0.02, tail_margin_ms=80)

    result = validator.validate(
        "末尾用一个「空字符（NUL）」标记结束。",
        {
            "transcript": "末尾用一个空字符 NUL 标记结束。",
            "words": [{"text": "结束", "start_ms": 0, "end_ms": 900}],
            "audio_duration_ms": 1000,
            "clipped": False,
            "long_silence_ms": 0,
        },
    )

    assert result.protected_terms == ("NUL",)
    assert result.missing_protected_terms == ()


def test_minimax_is_a_provider_not_an_index_adapter(tmp_path: Path) -> None:
    del tmp_path
    assert MiniMaxTTSAdapter.__bases__ == (object,)
    assert all(
        "audio_cpp" not in base.__module__
        for base in MiniMaxTTSAdapter.__mro__
    )


def test_minimax_preflight_queries_system_voices_and_sends_no_source_audio(
    tmp_path: Path,
) -> None:
    observed: list[dict] = []

    def transport(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        observed.append({"url": str(request.url), "payload": payload})
        if str(request.url).endswith("/v1/get_voice"):
            return httpx.Response(
                200,
                json={
                    "system_voice": [
                        {"voice_id": "voice-a"},
                        {"voice_id": "voice-b"},
                    ],
                    "base_resp": {"status_code": 0, "status_msg": "success"},
                },
            )
        return httpx.Response(
            200,
            json={
                "data": {"audio": _wav_bytes().hex()},
                "extra_info": {"audio_length": 100},
                "base_resp": {"status_code": 0, "status_msg": "success"},
            },
        )

    adapter = MiniMaxTTSAdapter(
        _settings(tmp_path),
        client=httpx.Client(transport=httpx.MockTransport(transport)),
    )
    preflight = adapter.preflight(("voice-a", "voice-b"))
    output = tmp_path / "speech.wav"
    result = adapter.synthesize_request(
        SynthesisRequest(
            utterance_id="utt-00001",
            spoken_text="你好。",
            voice_id="voice-b",
            speed=1.02,
            pitch=1,
            volume=1.0,
            emotion="happy",
            sound_tags=("laugh",),
        ),
        output,
    )

    assert preflight["available"] is True
    assert observed[0]["payload"] == {"voice_type": "system"}
    synthesis_payload = observed[1]["payload"]
    assert synthesis_payload["voice_setting"]["voice_id"] == "voice-b"
    assert synthesis_payload["voice_setting"]["speed"] == 1.02
    assert "emotion" not in synthesis_payload["voice_setting"]
    assert synthesis_payload["text"].endswith("(laughs)")
    assert "audio" not in synthesis_payload
    assert result.output == output


def test_minimax_tts_preserves_provider_supported_fast_speech_speed(
    tmp_path: Path,
) -> None:
    observed: dict = {}

    def transport(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if str(request.url).endswith("/v1/get_voice"):
            return httpx.Response(
                200,
                json={
                    "system_voice": [{"voice_id": "voice-a"}],
                    "base_resp": {"status_code": 0, "status_msg": "success"},
                },
            )
        observed.update(payload)
        return httpx.Response(
            200,
            json={
                "data": {"audio": _wav_bytes().hex()},
                "extra_info": {"audio_length": 100},
                "base_resp": {"status_code": 0, "status_msg": "success"},
            },
        )

    adapter = MiniMaxTTSAdapter(
        _settings(tmp_path),
        client=httpx.Client(transport=httpx.MockTransport(transport)),
    )
    adapter.synthesize_request(
        SynthesisRequest(
            utterance_id="utt-fast",
            spoken_text="快讲视频需要自然快语速。",
            voice_id="voice-a",
            speed=1.5,
            pitch=0,
            volume=1.0,
            emotion="neutral",
        ),
        tmp_path / "fast.wav",
    )

    assert observed["voice_setting"]["speed"] == 1.5


def test_analysis_client_is_loopback_only_and_passes_paths_not_audio(
    tmp_path: Path,
) -> None:
    audio = tmp_path / "source.wav"
    audio.write_bytes(_wav_bytes())
    observed: dict = {}

    def transport(request: httpx.Request) -> httpx.Response:
        observed.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "speaker_limit": 4,
                "speaker_limit_saturated": False,
                "model_versions": {"diarization": "sortformer-4spk-v1"},
                "turns": [
                    {
                        "speaker_id": "speaker_0",
                        "start_ms": 0,
                        "end_ms": 100,
                    }
                ],
            },
        )

    with pytest.raises(ValueError, match="loopback"):
        LocalAudioAnalysisClient("http://audio.example:8081")
    client = LocalAudioAnalysisClient(
        "http://127.0.0.1:8081",
        client=httpx.Client(
            base_url="http://127.0.0.1:8081",
            transport=httpx.MockTransport(transport),
        ),
    )

    result = client.diarize(audio)

    assert result.turns[0].speaker_id == "speaker_0"
    assert observed == {"audio_path": str(audio.resolve())}


def test_index_fallback_uses_only_the_synthetic_role_reference(
    tmp_path: Path,
) -> None:
    reference = tmp_path / "host.wav"
    reference.write_bytes(_wav_bytes())
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "source_audio_used": False,
                "contains_real_person_embedding": False,
                "voices": {
                    "host": {
                        "path": str(reference.resolve()),
                        "sha256": hashlib.sha256(
                            reference.read_bytes()
                        ).hexdigest(),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    observed: dict = {}

    def transport(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.method == "GET" and request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={"data": [{"id": "index-tts2"}]},
            )
        observed.update(json.loads(request.content))
        return httpx.Response(200, content=_wav_bytes())

    provider = IndexTTS2Provider(
        _settings(tmp_path),
        client=httpx.Client(
            base_url="http://127.0.0.1:8080",
            transport=httpx.MockTransport(transport),
        ),
    )
    result = provider.synthesize_request(
        SynthesisRequest(
            utterance_id="utt-00001",
            spoken_text="完整说完。",
            voice_id="unused-cloud-voice",
            speed=1.0,
            pitch=0,
            volume=1.0,
            emotion="sad",
            local_voice_ref=str(reference),
        ),
        tmp_path / "fallback.wav",
    )

    assert observed["voice_ref"] == str(reference.resolve())
    assert observed["emotion"] == "sad"
    assert "source_audio" not in observed
    assert result.provider == "indextts2"


def test_index_fallback_applies_requested_speed_with_post_tempo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference = tmp_path / "host.wav"
    reference.write_bytes(_wav_bytes())
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "source_audio_used": False,
                "contains_real_person_embedding": False,
                "voices": {
                    "host": {
                        "path": str(reference.resolve()),
                        "sha256": hashlib.sha256(
                            reference.read_bytes()
                        ).hexdigest(),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    synthesis_calls = 0

    def transport(_request: httpx.Request) -> httpx.Response:
        nonlocal synthesis_calls
        synthesis_calls += 1
        return httpx.Response(200, content=_wav_bytes(0.1))

    provider = IndexTTS2Provider(
        _settings(tmp_path),
        client=httpx.Client(
            base_url="http://127.0.0.1:8080",
            transport=httpx.MockTransport(transport),
        ),
    )
    observed: dict = {}

    def apply_post_tempo(path: Path, speed: float) -> None:
        observed.update(path=path, speed=speed)
        path.write_bytes(_wav_bytes(0.05))

    monkeypatch.setattr(
        provider,
        "_apply_post_tempo",
        apply_post_tempo,
        raising=False,
    )
    output = tmp_path / "fallback-fast.wav"

    result = provider.synthesize_request(
        SynthesisRequest(
            utterance_id="utt-fast",
            spoken_text="统一加速后仍需重新校验。",
            voice_id="unused-cloud-voice",
            speed=1.2,
            pitch=0,
            volume=1.0,
            emotion="neutral",
            local_voice_ref=str(reference),
        ),
        output,
    )

    assert observed == {"path": output, "speed": 1.2}
    assert result.duration_ms == 120
    assert result.receipt["requested_speed"] == 1.2
    assert result.receipt["applied_speed"] == 1.2
    assert result.receipt["synthesis_revision"] == (
        "indextts2-post-tempo-v1"
    )
    second = provider.synthesize_request(
        SynthesisRequest(
            utterance_id="utt-fast-retry",
            spoken_text="统一加速后仍需重新校验。",
            voice_id="unused-cloud-voice",
            speed=1.1,
            pitch=0,
            volume=1.0,
            emotion="neutral",
            local_voice_ref=str(reference),
        ),
        tmp_path / "fallback-fast-retry.wav",
    )

    assert synthesis_calls == 1
    assert result.receipt["raw_cache_hit"] is False
    assert second.receipt["raw_cache_hit"] is True


def test_index_fallback_recovers_only_validated_legacy_natural_audio(
    tmp_path: Path,
) -> None:
    provider = IndexTTS2Provider(
        _settings(tmp_path),
        client=httpx.Client(
            base_url="http://127.0.0.1:8080",
            transport=httpx.MockTransport(
                lambda _request: pytest.fail(
                    "validated legacy audio must avoid a model request"
                )
            ),
        ),
    )
    provider_dir = tmp_path / "dubbing_segments" / "indextts2"
    provider_dir.mkdir(parents=True)
    reference = tmp_path / "host.wav"
    reference.write_bytes(_wav_bytes())
    legacy_audio = provider_dir / "utt-00001-legacy.wav"
    legacy_audio.write_bytes(_wav_bytes())
    (provider_dir / "utt-00001-legacy.json").write_text(
        json.dumps(
            {
                "ok": True,
                "provider": "indextts2",
                "model": provider.model_name,
                "utterance": {
                    "utterance_id": "utt-00001",
                    "spoken_text": "已验证的自然速度语音。",
                    "local_voice_ref": str(reference),
                    "emotion": "neutral",
                },
                "synthesis": {
                    "output": str(legacy_audio),
                    "applied_speed": 1.0,
                    "source_audio_uploaded": False,
                    "synthetic_reference_verified": True,
                },
                "validation": {"passed": True},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    request = SynthesisRequest(
        utterance_id="utt-00001",
        spoken_text="已验证的自然速度语音。",
        voice_id="unused",
        speed=1.1,
        pitch=0,
        volume=1.0,
        emotion="neutral",
        local_voice_ref=str(reference),
    )

    recovered = provider._recover_legacy_natural_audio(
        provider_dir,
        request,
        reference.resolve(),
    )

    assert recovered == legacy_audio
