from __future__ import annotations

import importlib.util
import json
import shutil
import threading
import time
import wave
from dataclasses import replace
from pathlib import Path

import pytest
import transfer_hub.dubbing.voxcpm as voxcpm_module
from transfer_hub.config import load_settings
from transfer_hub.dubbing.contracts import (
    DubbingUtterance,
    ScheduledUtterance,
    SourceAudioAnalysis,
    SubtitleCue,
)
from transfer_hub.dubbing.master_script import write_chinese_master_script
from transfer_hub.dubbing.subtitles import format_srt, parse_srt
from transfer_hub.dubbing.voxcpm import (
    VOXCPM_REFERENCE_PROTOCOL,
    VoxCPMReferencePipeline,
    VoxCPMServiceClient,
    _phonetic_cer,
    build_reference_sentences,
    choose_reference_indices,
    exclude_cues_outside_media,
    replace_low_quality_references_same_speaker,
    validate_semantic_continuity,
    validate_timeline_alignment,
)
from transfer_hub.dubbing.semantic_speech import (
    SEMANTIC_SPEECH_PLAN_PROTOCOL,
    build_semantic_speech_tokens,
    build_reference_sentences_from_model_boundaries,
)


def test_voxcpm_sentences_align_source_and_master_without_speaker_metadata() -> None:
    source = [
        SubtitleCue(1, 0, 1_000, "Sixty-six million years ago,"),
        SubtitleCue(2, 1_000, 2_500, "the darkest day arrived."),
        SubtitleCue(3, 5_000, 6_000, "(Subtitles by Anonymous)"),
    ]
    master = [
        SubtitleCue(1, 0, 1_000, "6600万年前，"),
        SubtitleCue(2, 1_000, 2_500, "最黑暗的一天到来了。"),
        SubtitleCue(3, 5_000, 6_000, "（字幕由 Anonymous 制作）"),
    ]

    sentences, excluded = build_reference_sentences(source, master)

    assert len(sentences) == 1
    assert sentences[0].cue_ids == (1, 2)
    assert sentences[0].source_text == (
        "Sixty-six million years ago, the darkest day arrived."
    )
    assert sentences[0].display_text == "6600万年前，最黑暗的一天到来了。"
    assert sentences[0].spoken_text == sentences[0].display_text
    assert excluded == {3: "non_dialogue_credit"}
    assert not {
        "speaker",
        "speaker_id",
        "role",
        "emotion",
        "voice_id",
    } & set(sentences[0].to_dict())


def test_model_semantic_units_can_cross_cues_and_split_inside_one_cue() -> None:
    source = [
        SubtitleCue(43, 100_880, 106_479, "Thus, due to space-time's curvature,"),
        SubtitleCue(44, 104_000, 108_640, "the images of nearby stars"),
        SubtitleCue(45, 106_479, 111_520, "compared to their actual"),
        SubtitleCue(46, 108_640, 114_799, "position. Here is a simulation"),
        SubtitleCue(47, 111_520, 118_719, "of this effect."),
    ]
    master = [
        SubtitleCue(43, 100_880, 106_479, "因此，由于时空的曲率，"),
        SubtitleCue(44, 104_000, 108_640, "太阳附近恒星的图像"),
        SubtitleCue(45, 106_479, 111_520, "相对于其真实"),
        SubtitleCue(46, 108_640, 114_799, "位置。下面是这一效应的模拟"),
        SubtitleCue(47, 111_520, 118_719, "画面。"),
    ]
    tokens = build_semantic_speech_tokens(master)
    first_text = "因此，由于时空的曲率，太阳附近恒星的图像相对于其真实位置。"
    first_end = len(first_text)

    sentences = build_reference_sentences_from_model_boundaries(
        source,
        master,
        [tokens[first_end - 1].token_id, tokens[-1].token_id],
    )

    assert [item.display_text for item in sentences] == [
        first_text,
        "下面是这一效应的模拟画面。",
    ]
    assert sentences[0].cue_ids == (43, 44, 45, 46)
    assert sentences[1].cue_ids == (46, 47)
    assert sentences[0].end_ms == sentences[1].start_ms
    assert all(item.continues_previous is False for item in sentences)


def test_model_semantic_unit_is_not_resplit_by_twelve_second_cue_limit() -> None:
    source = [
        SubtitleCue(38, 87_040, 91_040, "Newton's theory also"),
        SubtitleCue(39, 89_280, 93_840, "predicted light would be"),
        SubtitleCue(40, 91_040, 95_840, "deflected, but relativity predicted a"),
        SubtitleCue(41, 93_840, 100_680, "deflection twice as strong,"),
        SubtitleCue(42, 95_840, 100_680, "which Eddington measured."),
    ]
    master = [
        SubtitleCue(38, 87_040, 91_040, "牛顿的引力理论也曾"),
        SubtitleCue(39, 89_280, 93_840, "预言光线会"),
        SubtitleCue(40, 91_040, 95_840, "发生偏折，但相对论预言的"),
        SubtitleCue(41, 93_840, 100_680, "偏折量是牛顿的两倍，"),
        SubtitleCue(42, 95_840, 100_680, "爱丁顿测量并证实了这一结果。"),
    ]
    tokens = build_semantic_speech_tokens(master)

    sentences = build_reference_sentences_from_model_boundaries(
        source,
        master,
        [tokens[-1].token_id],
    )

    assert len(sentences) == 1
    assert sentences[0].display_text == "".join(cue.text for cue in master)
    assert sentences[0].start_ms == 87_040
    assert sentences[0].end_ms == 100_680


def test_voxcpm_sentence_builder_does_not_apply_language_rules() -> None:
    source = [
        SubtitleCue(
            1,
            0,
            3_000,
            "Put metal in a box and boom [monke]. What happened?",
        )
    ]
    master = [
        SubtitleCue(
            1,
            0,
            3_000,
            "把金属塞进盒子，boom——[monke]。发生了什么？",
        )
    ]

    sentences, excluded = build_reference_sentences(source, master)

    assert excluded == {}
    assert sentences[0].display_text == master[0].text
    assert sentences[0].source_text == source[0].text
    assert sentences[0].spoken_text == master[0].text


def test_voxcpm_uses_source_turn_marker_as_reference_boundary() -> None:
    source = [
        SubtitleCue(1, 0, 2_000, "So this is a"),
        SubtitleCue(2, 1_500, 3_000, ">> Wait. You cannot stop there."),
    ]
    master = [
        SubtitleCue(1, 0, 2_000, "这是一台"),
        SubtitleCue(2, 1_500, 3_000, "等等。你不能停在这里。"),
    ]

    sentences, excluded = build_reference_sentences(source, master)

    assert excluded == {}
    assert [item.cue_ids for item in sentences] == [(1,), (2,)]
    assert [item.display_text for item in sentences] == [
        "这是一台",
        "等等。你不能停在这里。",
    ]


def test_voxcpm_continuity_gate_rejects_gap_inside_one_sentence() -> None:
    source = [
        SubtitleCue(1, 0, 4_000, "Wait until it"),
        SubtitleCue(2, 5_000, 8_000, "reaches your stomach."),
    ]
    master = [
        SubtitleCue(1, 0, 4_000, "等它"),
        SubtitleCue(2, 5_000, 8_000, "到了胃里。"),
    ]
    sentences, _excluded = build_reference_sentences(
        source,
        master,
        semantic_sentences=[{"start_id": 1, "end_id": 2}],
        max_sentence_ms=3_000,
    )
    utterances = [
        DubbingUtterance(
            utterance_id=sentence.sentence_id,
            cue_ids=sentence.cue_ids,
            speaker_id="voxcpm-reference-channel",
            role="",
            spoken_text=sentence.display_text,
            subtitle_text=sentence.display_text,
            original_start_ms=sentence.start_ms,
            original_end_ms=sentence.end_ms,
            elastic_start_ms=sentence.start_ms,
            elastic_end_ms=sentence.end_ms,
            emotion="",
            speech_rate=1.0,
            energy=0.0,
            relative_pitch=0.0,
            pause_ms=0,
            cloud_voice_id="",
            local_voice_ref="",
            continues_previous=sentence.continues_previous,
        )
        for sentence in sentences
    ]
    scheduled = [
        ScheduledUtterance(utterances[0], 0, 3_000, 0),
        ScheduledUtterance(utterances[1], 5_000, 8_000, 0),
    ]

    assert validate_semantic_continuity(sentences, scheduled) == [
        {
            "left": "sentence-0001",
            "right": "sentence-0002",
            "gap_ms": 2_000,
        }
    ]


def test_semantic_sentence_heads_reset_timeline_instead_of_accumulating_advance() -> None:
    source = [
        SubtitleCue(index, start, start + 4_000, f"source {index}")
        for index, start in enumerate(
            (0, 3_000, 8_000, 11_000, 16_000, 19_000),
            start=1,
        )
    ]
    master = [
        SubtitleCue(index, cue.start_ms, cue.end_ms, f"译文{index}")
        for index, cue in enumerate(source, start=1)
    ]
    sentences, _excluded = build_reference_sentences(
        source,
        master,
        semantic_sentences=[
            {"start_id": 1, "end_id": 2},
            {"start_id": 3, "end_id": 4},
            {"start_id": 5, "end_id": 6},
        ],
        max_sentence_ms=1_000,
    )
    utterances = [
        DubbingUtterance(
            utterance_id=sentence.sentence_id,
            cue_ids=sentence.cue_ids,
            speaker_id="voxcpm-reference-channel",
            role="",
            spoken_text=sentence.display_text,
            subtitle_text=sentence.display_text,
            original_start_ms=sentence.start_ms,
            original_end_ms=sentence.end_ms,
            elastic_start_ms=sentence.start_ms,
            elastic_end_ms=sentence.end_ms,
            emotion="",
            speech_rate=1.0,
            energy=0.0,
            relative_pitch=0.0,
            pause_ms=0,
            cloud_voice_id="",
            local_voice_ref="",
            continues_previous=sentence.continues_previous,
        )
        for sentence in sentences
    ]

    scheduled = voxcpm_module.DubbingScheduler().schedule(
        utterances,
        [2_000] * len(utterances),
        video_duration_ms=30_000,
    )

    assert [item.start_ms for item in scheduled] == [
        0,
        2_350,
        8_000,
        10_350,
        16_000,
        18_350,
    ]
    assert validate_timeline_alignment(sentences, scheduled) == []

    overlinked_sentences = [
        replace(sentence, continues_previous=index > 0)
        for index, sentence in enumerate(sentences)
    ]
    overlinked_utterances = [
        replace(
            utterance,
            continues_previous=index > 0,
        )
        for index, utterance in enumerate(utterances)
    ]
    overlinked = voxcpm_module.DubbingScheduler().schedule(
        overlinked_utterances,
        [2_000] * len(overlinked_utterances),
        video_duration_ms=30_000,
    )
    assert [item.start_ms for item in overlinked] == [
        0,
        2_350,
        4_761,
        7_172,
        11_000,
        14_000,
    ]
    assert (
        validate_timeline_alignment(
            overlinked_sentences,
            overlinked,
        )
        == []
    )


def test_voxcpm_excludes_modified_music_annotation_from_speech() -> None:
    source = [
        SubtitleCue(335, 0, 1_000, "Thank you."),
        SubtitleCue(336, 1_000, 2_000, "[Closing music]"),
    ]
    master = [
        SubtitleCue(335, 0, 1_000, "谢谢。"),
        SubtitleCue(336, 1_000, 2_000, "[片尾音乐]"),
    ]

    sentences, excluded = build_reference_sentences(source, master)

    assert [sentence.cue_ids for sentence in sentences] == [(335,)]
    assert excluded == {336: "non_speech_event"}


def test_voxcpm_short_references_fall_back_to_nearest_eligible_sentence() -> None:
    assert choose_reference_indices(
        durations_ms=[500, 1_800, 400, 2_000],
        rms_levels=[500, 500, 500, 500],
        min_reference_ms=1_200,
        min_rms=100,
    ) == [1, 1, 1, 3]


def test_voxcpm_excludes_cues_that_end_after_the_real_media() -> None:
    source = [
        SubtitleCue(1, 0, 900, "In media."),
        SubtitleCue(2, 900, 2_000, "Stale caption tail."),
    ]
    master = [
        SubtitleCue(1, 0, 900, "媒体内。"),
        SubtitleCue(2, 900, 2_000, "失效的字幕尾部。"),
    ]

    kept_source, kept_master, excluded = exclude_cues_outside_media(
        source,
        master,
        media_duration_ms=1_000,
    )

    assert [cue.index for cue in kept_source] == [1]
    assert [cue.index for cue in kept_master] == [1]
    assert excluded == {2: "outside_media_duration"}


def test_voxcpm_phonetic_cer_accepts_homophones_not_different_words() -> None:
    assert _phonetic_cer("它们活了下来", "他们活了下来") == 0
    assert _phonetic_cer("形似鼩鼱", "形似贫穷") > 0.02


class _FakeVoxClient:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def synthesize(self, **request):
        self.calls.append(request)
        _write_wav(request["output_path"], duration_ms=500)
        return {
            "ok": True,
            "protocol": VOXCPM_REFERENCE_PROTOCOL,
            "cache_hit": False,
            "prompt_cache_hit": len(self.calls) > 1,
        }


class _TimingRetryVoxClient:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.long_result_returned = False

    def synthesize(self, **request):
        self.calls.append(request)
        is_second_sentence = request["target_text"] == "第二句。"
        duration_ms = 500
        if is_second_sentence and not self.long_result_returned:
            self.long_result_returned = True
            duration_ms = 7000
        _write_wav(request["output_path"], duration_ms=duration_ms)
        return {
            "ok": True,
            "protocol": VOXCPM_REFERENCE_PROTOCOL,
            "cache_hit": False,
            "prompt_cache_hit": False,
        }


class _FakeAnalyzer:
    def validate_speech(self, audio_path, expected_text):
        return {
            "transcript": expected_text,
            "audio_duration_ms": 500,
            "words": [
                {
                    "text": expected_text.rstrip("。"),
                    "start_ms": 0,
                    "end_ms": 350,
                }
            ],
            "clipped": False,
            "long_silence_ms": 0,
        }


class _TailOnlyAnalyzer:
    def validate_speech(self, audio_path, expected_text):
        with wave.open(str(audio_path), "rb") as source:
            duration_ms = round(
                source.getnframes() * 1000 / source.getframerate()
            )
        return {
            "transcript": expected_text,
            "audio_duration_ms": duration_ms,
            "words": [
                {
                    "text": expected_text.rstrip("。"),
                    "start_ms": 0,
                    "end_ms": 480,
                }
            ],
            "clipped": False,
            "long_silence_ms": 0,
        }


class _StaticAnalyzer:
    def __init__(self, transcript, *, tail_ms=100):
        self.transcript = transcript
        self.tail_ms = tail_ms

    def validate_speech(self, audio_path, expected_text):
        with wave.open(str(audio_path), "rb") as source:
            duration_ms = round(
                source.getnframes() * 1000 / source.getframerate()
            )
        return {
            "transcript": self.transcript,
            "audio_duration_ms": duration_ms,
            "words": [
                {
                    "text": self.transcript.rstrip("。")[-1],
                    "start_ms": 0,
                    "end_ms": duration_ms - self.tail_ms,
                }
            ],
            "clipped": False,
            "long_silence_ms": 0,
        }


class _EquivalentReviewer:
    def review(self, expected_text, transcript, words):
        return {
            "equivalent": True,
            "reason": "ASR retained the English spelling for the same reading",
            "canonical_heard_text": expected_text,
            "model_decision": True,
        }


class _FakeAssembler:
    ffmpeg = shutil.which("ffmpeg")

    def video_duration_ms(self, video_path):
        return 4000

    def assemble_voice_track(
        self, scheduled, artifacts, output, *, video_duration_ms
    ):
        _write_wav(output, duration_ms=video_duration_ms)
        return {
            "duration_ms": video_duration_ms,
            "segments": len(scheduled),
            "speech_crop": False,
        }

    def mux(
        self,
        video_path,
        voice_track,
        background_audio,
        output,
        *,
        video_duration_ms,
    ):
        output.write_bytes(b"fake-mp4")
        return {
            "ok": True,
            "duration_ms": video_duration_ms,
            "duration_error_ms": 0,
        }


class _NoMuxAssembler(_FakeAssembler):
    def mux(self, *args, **kwargs):
        raise AssertionError("voice-only regression must not mux video")


class _FakeSemanticSpeechPlanner:
    def __init__(self, boundaries):
        self.boundaries = boundaries
        self.calls = 0

    def plan(self, source_cues, master_cues, workdir):
        self.calls += 1
        tokens = build_semantic_speech_tokens(master_cues)
        payload = {
            "ok": True,
            "protocol": SEMANTIC_SPEECH_PLAN_PROTOCOL,
            "end_token_ids": self.boundaries(tokens),
        }
        (workdir / "semantic_speech_plan.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
        return payload


def _write_wav(path: Path, *, duration_ms: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rate = 16000
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(rate)
        target.writeframes(b"\x01\x00" * round(rate * duration_ms / 1000))


def test_voxcpm_uses_model_boundaries_and_voice_only_never_muxes(tmp_path) -> None:
    settings = replace(
        load_settings("config.example.toml"),
        root=tmp_path,
        voxcpm_min_reference_ms=1,
        voxcpm_min_reference_rms=0.0,
    )
    workdir = tmp_path / "localization"
    workdir.mkdir()
    source_cues = [
        SubtitleCue(1, 0, 4000, "Actual position. Here is the simulation.")
    ]
    master_cues = [SubtitleCue(1, 0, 4000, "真实位置。下面是模拟画面。")]
    source_srt = tmp_path / "source.srt"
    target_srt = workdir / "target_language_srt.srt"
    source_srt.write_text(format_srt(source_cues), encoding="utf-8")
    target_srt.write_text(format_srt(master_cues), encoding="utf-8")
    write_chinese_master_script(
        parse_srt(target_srt.read_text(encoding="utf-8")),
        workdir / "chinese_master_script.json",
    )
    source_audio = workdir / "speech.wav"
    video = workdir / "origin_video.mp4"
    _write_wav(source_audio, duration_ms=4000)
    video.write_bytes(b"video")
    semantic_planner = _FakeSemanticSpeechPlanner(
        lambda tokens: [len("真实位置。"), tokens[-1].token_id]
    )
    client = _FakeVoxClient()
    pipeline = VoxCPMReferencePipeline(
        settings,
        client=client,
        analyzer=_FakeAnalyzer(),
        assembler=_NoMuxAssembler(),
        semantic_speech_planner=semantic_planner,
    )

    result = pipeline.run(
        target_srt,
        source_srt,
        video,
        source_audio,
        workdir,
        background_audio=None,
        voice_only=True,
    )

    plan = json.loads(
        (workdir / "voxcpm_sentence_plan.json").read_text(encoding="utf-8")
    )
    assert semantic_planner.calls == 1
    assert [call["target_text"] for call in client.calls] == [
        "真实位置。",
        "下面是模拟画面。",
    ]
    assert result["voice_only"] is True
    assert result["outputs"]["dubbed_video"] == ""
    assert result["mix"]["skipped"] is True
    assert not (workdir / "video_with_tts.mp4").exists()
    assert plan["semantic_source"] == SEMANTIC_SPEECH_PLAN_PROTOCOL


def test_voxcpm_pipeline_falls_back_and_skips_a_valid_completed_run(
    tmp_path,
) -> None:
    settings = replace(
        load_settings("config.example.toml"),
        root=tmp_path,
        voxcpm_min_reference_ms=1200,
        voxcpm_min_reference_rms=0.5,
    )
    workdir = tmp_path / "localization"
    workdir.mkdir()
    source_cues = [
        SubtitleCue(1, 0, 400, "Hello."),
        SubtitleCue(2, 1000, 3000, "World."),
    ]
    master_cues = [
        SubtitleCue(1, 0, 400, "你好。"),
        SubtitleCue(2, 1000, 3000, "世界。"),
    ]
    source_srt = tmp_path / "source.srt"
    target_srt = workdir / "target_language_srt.srt"
    source_srt.write_text(format_srt(source_cues), encoding="utf-8")
    target_srt.write_text(format_srt(master_cues), encoding="utf-8")
    write_chinese_master_script(
        parse_srt(target_srt.read_text(encoding="utf-8")),
        workdir / "chinese_master_script.json",
    )
    source_audio = workdir / "speech.wav"
    background = workdir / "background.wav"
    video = workdir / "origin_video.mp4"
    _write_wav(source_audio, duration_ms=4000)
    _write_wav(background, duration_ms=4000)
    video.write_bytes(b"video")
    client = _FakeVoxClient()
    pipeline = VoxCPMReferencePipeline(
        settings,
        client=client,
        analyzer=_FakeAnalyzer(),
        assembler=_FakeAssembler(),
    )

    first = pipeline.run(
        target_srt,
        source_srt,
        video,
        source_audio,
        workdir,
        background_audio=background,
    )
    call_count = len(client.calls)
    second = pipeline.run(
        target_srt,
        source_srt,
        video,
        source_audio,
        workdir,
        background_audio=background,
    )

    plan = json.loads(
        (workdir / "voxcpm_sentence_plan.json").read_text(encoding="utf-8")
    )
    assert first["reference_fallback_count"] == 1
    assert plan["sentences"][0]["reference_sentence_id"] == "sentence-0002"
    assert client.calls[0]["prompt_text"] == "World."
    assert client.calls[0]["target_duration_ms"] == 400
    assert all(
        not {
            "speaker_id",
            "person_id",
            "role",
            "emotion",
            "voice_id",
        }.intersection(item)
        for item in plan["sentences"]
    )
    assert second["cached"] is True
    assert len(client.calls) == call_count


def test_voxcpm_retries_semantically_valid_audio_that_breaks_timeline(
    tmp_path,
) -> None:
    settings = replace(
        load_settings("config.example.toml"),
        root=tmp_path,
        voxcpm_min_reference_ms=1,
        voxcpm_min_reference_rms=0.0,
    )
    workdir = tmp_path / "localization"
    workdir.mkdir()
    source_cues = [
        SubtitleCue(1, 0, 1000, "First."),
        SubtitleCue(2, 1000, 2000, "Second."),
    ]
    master_cues = [
        SubtitleCue(1, 0, 1000, "第一句。"),
        SubtitleCue(2, 1000, 2000, "第二句。"),
    ]
    source_srt = tmp_path / "source.srt"
    target_srt = workdir / "target_language_srt.srt"
    source_srt.write_text(format_srt(source_cues), encoding="utf-8")
    target_srt.write_text(format_srt(master_cues), encoding="utf-8")
    write_chinese_master_script(
        parse_srt(target_srt.read_text(encoding="utf-8")),
        workdir / "chinese_master_script.json",
    )
    source_audio = workdir / "speech.wav"
    background = workdir / "background.wav"
    video = workdir / "origin_video.mp4"
    _write_wav(source_audio, duration_ms=4000)
    _write_wav(background, duration_ms=4000)
    video.write_bytes(b"video")
    client = _TimingRetryVoxClient()
    pipeline = VoxCPMReferencePipeline(
        settings,
        client=client,
        analyzer=_FakeAnalyzer(),
        assembler=_FakeAssembler(),
    )

    result = pipeline.run(
        target_srt,
        source_srt,
        video,
        source_audio,
        workdir,
        background_audio=background,
    )

    plan = json.loads(
        (workdir / "voxcpm_sentence_plan.json").read_text(encoding="utf-8")
    )
    assert result["ok"] is True
    assert len(client.calls) == 3
    assert plan["sentences"][0]["timing_rejection_count"] == 0
    assert plan["sentences"][1]["timing_rejection_count"] == 1
    assert plan["sentences"][1]["timing_rejections"][0]["error"]
    receipt = json.loads(
        (
            workdir
            / "voxcpm_segments"
            / "sentence-0002.json"
        ).read_text(encoding="utf-8")
    )
    assert receipt["timeline_fit"] is True


def test_voxcpm_server_bounds_generation_by_scheduled_duration(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("VOXCPM_MODEL_DIR", str(tmp_path / "model"))
    monkeypatch.setenv("VOXCPM_ALLOWED_ROOT", str(tmp_path))
    server_path = (
        Path(__file__).parents[1] / "scripts" / "voxcpm_native_server.py"
    )
    spec = importlib.util.spec_from_file_location(
        "voxcpm_native_server_duration_test",
        server_path,
    )
    assert spec and spec.loader
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)
    assert "/v1/synthesize" not in {
        route.path for route in server.app.routes
    }

    assert server._max_generation_tokens(2_276) == 159
    assert server._max_generation_tokens(12_000) == 766
    assert server._max_generation_tokens(120_000) == 1_024
    with pytest.raises(ValueError, match="positive"):
        server._max_generation_tokens(0)


def test_voxcpm_server_deduplicates_active_synthesis_jobs(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("VOXCPM_MODEL_DIR", str(tmp_path / "model"))
    monkeypatch.setenv("VOXCPM_ALLOWED_ROOT", str(tmp_path))
    server_path = (
        Path(__file__).parents[1] / "scripts" / "voxcpm_native_server.py"
    )
    spec = importlib.util.spec_from_file_location(
        "voxcpm_native_server_job_test",
        server_path,
    )
    assert spec and spec.loader
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)
    started = threading.Event()
    release = threading.Event()
    calls = 0

    def fake_synthesize(request):
        nonlocal calls
        calls += 1
        started.set()
        assert release.wait(2)
        return {
            "ok": True,
            "protocol": server.PROTOCOL,
            "input_hash": request.input_hash,
        }

    monkeypatch.setattr(server, "_synthesize_impl", fake_synthesize)
    request = server.SynthesisRequest(
        input_hash="same-job",
        target_text="你好",
        prompt_text="hello",
        reference_path=str(tmp_path / "reference.wav"),
        output_path=str(tmp_path / "output.wav"),
        target_duration_ms=1_000,
    )
    first = server.submit_synthesis_job(request)
    assert started.wait(1)
    second = server.submit_synthesis_job(request)

    assert first["status"] in {"queued", "running"}
    assert second["status"] == "running"
    assert calls == 1

    release.set()
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        completed = server.synthesis_job("same-job")
        if completed["status"] == "succeeded":
            break
        time.sleep(0.01)
    assert completed["receipt"]["input_hash"] == "same-job"
    assert calls == 1
    server._SYNTHESIS_EXECUTOR.shutdown(wait=True)


class _FakeHttpResponse:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        return None

    def json(self):
        return self.body


class _PollingHttpClient:
    def __init__(self):
        self.status_polls = 0

    def get(self, path):
        if path == "/health":
            return _FakeHttpResponse(
                {"protocol": VOXCPM_REFERENCE_PROTOCOL}
            )
        self.status_polls += 1
        return _FakeHttpResponse(
            {
                "ok": True,
                "job_id": "job-hash",
                "status": "succeeded",
                "receipt": {
                    "ok": True,
                    "protocol": VOXCPM_REFERENCE_PROTOCOL,
                    "input_hash": "job-hash",
                },
            }
        )

    def post(self, path, *, json):
        assert path == "/v1/synthesis-jobs"
        assert json["input_hash"] == "job-hash"
        return _FakeHttpResponse(
            {
                "ok": True,
                "job_id": "job-hash",
                "status": "running",
            }
        )


def test_voxcpm_client_polls_long_running_job_instead_of_waiting_on_request(
    tmp_path,
    monkeypatch,
) -> None:
    settings = replace(
        load_settings("config.example.toml"),
        root=tmp_path,
    )
    http_client = _PollingHttpClient()
    client = VoxCPMServiceClient(settings, client=http_client)
    monkeypatch.setattr(voxcpm_module.time, "sleep", lambda _seconds: None)

    result = client.synthesize(
        input_hash="job-hash",
        target_text="你好",
        prompt_text="hello",
        reference_path=tmp_path / "reference.wav",
        output_path=tmp_path / "output.wav",
        target_duration_ms=1_000,
    )

    assert result["input_hash"] == "job-hash"
    assert http_client.status_polls == 1


def test_voxcpm_validation_cache_is_bound_to_validation_policy(
    tmp_path,
    monkeypatch,
) -> None:
    settings = replace(
        load_settings("config.example.toml"),
        root=tmp_path,
    )
    audio = tmp_path / "sentence.wav"
    _write_wav(audio, duration_ms=500)
    analyzer = _FakeAnalyzer()
    calls = 0
    original_validate = analyzer.validate_speech

    def validate(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_validate(*args, **kwargs)

    analyzer.validate_speech = validate
    pipeline = VoxCPMReferencePipeline(
        settings,
        client=_FakeVoxClient(),
        analyzer=analyzer,
        assembler=_FakeAssembler(),
    )
    receipt = tmp_path / "validation.json"

    _first, first_hit = pipeline._validate(
        audio, "测试。", receipt, "synthesis-hash"
    )
    _second, second_hit = pipeline._validate(
        audio, "测试。", receipt, "synthesis-hash"
    )
    monkeypatch.setattr(
        voxcpm_module,
        "VOXCPM_VALIDATION_PROTOCOL",
        "voxcpm-speech-validation-next",
    )
    _third, third_hit = pipeline._validate(
        audio, "测试。", receipt, "synthesis-hash"
    )

    assert (first_hit, second_hit, third_hit) == (False, True, False)
    assert calls == 2


def test_voxcpm_repairs_tail_only_without_resynthesizing(
    tmp_path,
) -> None:
    settings = replace(
        load_settings("config.example.toml"),
        root=tmp_path,
        voxcpm_min_reference_ms=100,
        voxcpm_min_reference_rms=0.1,
    )
    workdir = tmp_path / "localization"
    workdir.mkdir()
    source_srt = tmp_path / "source.srt"
    target_srt = workdir / "target_language_srt.srt"
    source_srt.write_text(
        format_srt([SubtitleCue(1, 0, 2_000, "Test.")]),
        encoding="utf-8",
    )
    target_srt.write_text(
        format_srt([SubtitleCue(1, 0, 2_000, "测试。")]),
        encoding="utf-8",
    )
    write_chinese_master_script(
        parse_srt(target_srt.read_text(encoding="utf-8")),
        workdir / "chinese_master_script.json",
    )
    source_audio = workdir / "speech.wav"
    background = workdir / "background.wav"
    video = workdir / "origin_video.mp4"
    _write_wav(source_audio, duration_ms=4_000)
    _write_wav(background, duration_ms=4_000)
    video.write_bytes(b"video")
    client = _FakeVoxClient()
    pipeline = VoxCPMReferencePipeline(
        settings,
        client=client,
        analyzer=_TailOnlyAnalyzer(),
        assembler=_FakeAssembler(),
    )

    result = pipeline.run(
        target_srt,
        source_srt,
        video,
        source_audio,
        workdir,
        background_audio=background,
    )

    segment_receipt = json.loads(
        (workdir / "voxcpm_segments" / "sentence-0001.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(client.calls) == 1
    assert segment_receipt["tail_repair_reason"] == "tail_margin_only"
    assert segment_receipt["tail_repair_added_ms"] >= 80
    assert result["ok"] is True


def test_voxcpm_validation_accepts_audited_homophones_but_not_missing_ascii(
    tmp_path,
) -> None:
    settings = replace(load_settings("config.example.toml"), root=tmp_path)
    audio = tmp_path / "sentence.wav"
    _write_wav(audio, duration_ms=500)
    pipeline = VoxCPMReferencePipeline(
        settings,
        client=_FakeVoxClient(),
        analyzer=_StaticAnalyzer("专名弘毅留下来。"),
        assembler=_FakeAssembler(),
    )

    homophone, _hit = pipeline._validate(
        audio,
        "专名「宏毅」留下来。",
        tmp_path / "homophone.json",
        "homophone",
    )
    pipeline.analyzer = _StaticAnalyzer("这里有一个IP地址。")
    separated_ascii, _hit = pipeline._validate(
        audio,
        "这里有一个I-P地址。",
        tmp_path / "separated-ascii.json",
        "separated-ascii",
    )
    pipeline.analyzer = _StaticAnalyzer("这个机构留下来。")
    missing_ascii, _hit = pipeline._validate(
        audio,
        "NASA这个机构留下来。",
        tmp_path / "ascii.json",
        "ascii",
    )
    pipeline.analyzer = _StaticAnalyzer("专名弘毅留下来。", tail_ms=20)
    short_tail, _hit = pipeline._validate(
        audio,
        "专名「宏毅」留下来。",
        tmp_path / "tail.json",
        "tail",
    )

    assert homophone.passed is True
    assert homophone.missing_protected_terms == ()
    assert homophone.model_adjudication["phonetic_equivalent"] is True
    assert separated_ascii.passed is True
    assert separated_ascii.missing_protected_terms == ()
    assert missing_ascii.passed is False
    assert "NASA" in missing_ascii.missing_protected_terms
    assert short_tail.passed is False
    assert "tail_margin" in short_tail.failures


def test_voxcpm_uses_semantic_review_for_code_switch_asr_spelling(
    tmp_path,
) -> None:
    settings = replace(load_settings("config.example.toml"), root=tmp_path)
    audio = tmp_path / "sentence.wav"
    _write_wav(audio, duration_ms=500)
    pipeline = VoxCPMReferencePipeline(
        settings,
        client=_FakeVoxClient(),
        analyzer=_StaticAnalyzer("有的语言像 Python 会自动判断类型。"),
        assembler=_FakeAssembler(),
        speech_equivalence_reviewer=_EquivalentReviewer(),
    )

    result, _hit = pipeline._validate(
        audio,
        "有的语言像派森会自动判断类型。",
        tmp_path / "code-switch.json",
        "code-switch",
    )

    assert result.passed is True
    assert result.failures == ()
    assert result.model_adjudication["equivalent"] is True
    assert result.model_adjudication["model_decision"] is True


def test_voxcpm_reviews_cached_semantic_failure_without_rerunning_asr(
    tmp_path,
) -> None:
    settings = replace(load_settings("config.example.toml"), root=tmp_path)
    audio = tmp_path / "sentence.wav"
    receipt = tmp_path / "code-switch.json"
    _write_wav(audio, duration_ms=500)
    first = VoxCPMReferencePipeline(
        settings,
        client=_FakeVoxClient(),
        analyzer=_StaticAnalyzer("有的语言像 Python 会自动判断类型。"),
        assembler=_FakeAssembler(),
    )
    failed, _hit = first._validate(
        audio,
        "有的语言像派森会自动判断类型。",
        receipt,
        "code-switch",
    )

    class _NoSecondAsr:
        def validate_speech(self, *_args, **_kwargs):
            raise AssertionError("cached ASR evidence should be reused")

    second = VoxCPMReferencePipeline(
        settings,
        client=_FakeVoxClient(),
        analyzer=_NoSecondAsr(),
        assembler=_FakeAssembler(),
        speech_equivalence_reviewer=_EquivalentReviewer(),
    )
    reviewed, cache_hit = second._validate(
        audio,
        "有的语言像派森会自动判断类型。",
        receipt,
        "code-switch",
    )

    assert failed.passed is False
    assert reviewed.passed is True
    assert cache_hit is False


def test_low_quality_reference_is_repointed_to_same_speaker_sample() -> None:
    selected = [0, 1, 2]
    durations = [3_000, 3_000, 3_000]
    rms_levels = [100.0, 5_000.0, 5_000.0]
    speaker_ids = ["spk-1", "spk-1", "spk-2"]

    count = replace_low_quality_references_same_speaker(
        durations_ms=durations,
        rms_levels=rms_levels,
        speaker_ids=speaker_ids,
        selected=selected,
        min_reference_ms=1_200,
        reference_rms_threshold=600.0,
    )

    assert count == 1
    assert selected == [1, 1, 2]


def test_low_quality_reference_keeps_selection_without_same_speaker_sample() -> None:
    selected = [0, 1]
    durations = [3_000, 3_000]
    rms_levels = [100.0, 5_000.0]
    speaker_ids = ["spk-1", "spk-2"]

    count = replace_low_quality_references_same_speaker(
        durations_ms=durations,
        rms_levels=rms_levels,
        speaker_ids=speaker_ids,
        selected=selected,
        min_reference_ms=1_200,
        reference_rms_threshold=600.0,
    )

    assert count == 0
    assert selected == [0, 1]


def test_speaker_for_span_picks_most_overlapping_turn() -> None:
    analysis = SourceAudioAnalysis.from_dict(
        {
            "speaker_limit": 2,
            "turns": [
                {"speaker_id": "spk-a", "start_ms": 0, "end_ms": 1_000},
                {"speaker_id": "spk-b", "start_ms": 1_000, "end_ms": 2_000},
            ],
        }
    )

    assert (
        VoxCPMReferencePipeline._speaker_for_span(
            analysis,
            900,
            1_500,
        )
        == "spk-b"
    )
    assert (
        VoxCPMReferencePipeline._speaker_for_span(None, 0, 100) == ""
    )


def test_speaker_analysis_caches_diarization_results(tmp_path) -> None:
    settings = replace(load_settings("config.example.toml"), root=tmp_path)
    audio = tmp_path / "speech.wav"
    _write_wav(audio, duration_ms=1_000)
    calls = []

    class _DiarizingAnalyzer:
        def diarize(self, path):
            calls.append(path)
            return SourceAudioAnalysis.from_dict(
                {
                    "speaker_limit": 1,
                    "turns": [
                        {
                            "speaker_id": "spk-a",
                            "start_ms": 0,
                            "end_ms": 1_000,
                        }
                    ],
                }
            )

    pipeline = VoxCPMReferencePipeline(
        settings,
        client=_FakeVoxClient(),
        analyzer=_DiarizingAnalyzer(),
        assembler=_FakeAssembler(),
    )

    first = pipeline._speaker_analysis(audio, tmp_path)
    second = pipeline._speaker_analysis(audio, tmp_path)

    assert first is not None
    assert second is not None
    assert first.turns[0].speaker_id == "spk-a"
    assert len(calls) == 1


def test_speaker_analysis_falls_back_when_diarization_fails(tmp_path) -> None:
    settings = replace(load_settings("config.example.toml"), root=tmp_path)
    audio = tmp_path / "speech.wav"
    _write_wav(audio, duration_ms=1_000)

    class _FailingDiarizer:
        def diarize(self, path):
            raise RuntimeError("diarization unavailable")

    pipeline = VoxCPMReferencePipeline(
        settings,
        client=_FakeVoxClient(),
        analyzer=_FailingDiarizer(),
        assembler=_FakeAssembler(),
    )

    assert pipeline._speaker_analysis(audio, tmp_path) is None
