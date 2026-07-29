from __future__ import annotations

import json
import wave
from pathlib import Path

import pytest

from transfer_hub.config import Settings
from transfer_hub.dubbing import (
    SourceAudioAnalysis,
    SourceTurn,
    SynthesisResult,
)
from transfer_hub.dubbing.pipeline import (
    DubbingPipelineV2,
    ProviderSynthesisError,
)
from transfer_hub.dubbing.core import DubbingTimingError


def _settings(tmp_path: Path) -> Settings:
    refs = []
    for role in ("host", "guest_1", "guest_2", "guest_3"):
        ref = tmp_path / f"{role}.wav"
        _write_wav(ref, 0.1)
        refs.append(str(ref))
    return Settings(
        root=tmp_path,
        database=tmp_path / "db.sqlite",
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
        minimax_api_key="secret",
        minimax_enabled=True,
        tts_provider="minimax-tts",
        dubbing_cloud_voice_pool=(
            "voice-a",
            "voice-b",
            "voice-c",
            "voice-d",
        ),
        dubbing_local_voice_refs=tuple(refs),
        dubbing_tts_rpm=600_000,
        dubbing_tts_concurrency=2,
    )


def _write_wav(path: Path, seconds: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(24000)
        output.writeframes(b"\x00\x00" * round(24000 * seconds))


class FakeProvider:
    model_name = "fake-model"

    def __init__(self, name: str, *, fail_on_call: int | None = None) -> None:
        self.provider_name = name
        self.fail_on_call = fail_on_call
        self.calls: list[str] = []

    def preflight(self, _voice_ids):
        return {"available": True, "provider": self.provider_name}

    def synthesize_request(self, request, output):
        self.calls.append(request.spoken_text)
        if self.fail_on_call == len(self.calls):
            raise RuntimeError(f"{self.provider_name} unavailable")
        _write_wav(output, 0.5)
        return SynthesisResult(
            output=output,
            duration_ms=500,
            provider=self.provider_name,
            model=self.model_name,
            receipt={"ok": True, "text": request.spoken_text},
        )


class FakeAnalyzer:
    def __init__(
        self,
        analysis: SourceAudioAnalysis,
        *,
        fail_parent_validation: bool = False,
    ) -> None:
        self.analysis = analysis
        self.fail_parent_validation = fail_parent_validation
        self.analyze_calls = 0

    def analyze_source(self, _audio_path):
        self.analyze_calls += 1
        return self.analysis

    def validate_speech(self, audio_path, expected_text):
        parent_failed = (
            self.fail_parent_validation
            and "-retry-" not in audio_path.name
        )
        transcript = (
            expected_text[:-2] + expected_text[-1:]
            if parent_failed and len(expected_text) >= 2
            else expected_text
        )
        return {
            "transcript": transcript,
            "words": [
                {
                    "text": transcript,
                    "start_ms": 0,
                    "end_ms": 400,
                }
            ],
            "audio_duration_ms": 500,
            "clipped": False,
            "long_silence_ms": 0,
        }


class FakeAssembler:
    def video_duration_ms(self, _video):
        return 5000

    def assemble_voice_track(self, scheduled, artifacts, output, **_kwargs):
        assert len(scheduled) == len(artifacts)
        _write_wav(output, 5.0)
        return {"duration_ms": 5000, "segments": len(scheduled)}

    def mux(self, _video, _voice, _background, output, **_kwargs):
        output.write_bytes(b"video-with-v2-audio")
        return {"ok": True, "output": str(output)}


def _subtitle(path: Path, values: list[tuple[int, int, str]]) -> None:
    blocks = []
    for index, (start_ms, end_ms, text) in enumerate(values, start=1):
        blocks.append(
            f"{index}\n{_stamp(start_ms)} --> {_stamp(end_ms)}\n{text}"
        )
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def _stamp(value: int) -> str:
    hours, remainder = divmod(value, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def test_pipeline_excludes_audited_music_and_orphan_tail_cues_from_tts(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    subtitle = tmp_path / "target.srt"
    _subtitle(
        subtitle,
        [
            (0, 1000, "完整讲话。"),
            (2000, 3000, "[音乐]"),
            (4799, 6880, "你"),
        ],
    )
    source = tmp_path / "speech.wav"
    video = tmp_path / "video.mp4"
    _write_wav(source, 5.0)
    video.write_bytes(b"video")
    analysis = SourceAudioAnalysis(
        model_versions={"diarization": "sortformer"},
        turns=(SourceTurn("speaker_a", 0, 1000),),
    )
    provider = FakeProvider("minimax-speech-2.8")
    workdir = tmp_path / "localization"
    pipeline = DubbingPipelineV2(
        settings,
        primary_provider=provider,
        fallback_provider=FakeProvider("indextts2"),
        analyzer=FakeAnalyzer(analysis),
        assembler=FakeAssembler(),
    )

    receipt = pipeline.run(
        subtitle,
        video,
        source,
        workdir,
        background_audio=None,
        creator_id="creator",
    )

    assert provider.calls == ["完整讲话。"]
    assert receipt["cue_count"] == 3
    assert receipt["spoken_cue_count"] == 1
    assert receipt["excluded_cue_modes"] == {
        "non_speech_event": 1,
        "orphan_tail_caption": 1,
    }
    script = json.loads(
        (workdir / "dubbing_script.json").read_text(encoding="utf-8")
    )
    assert {
        item["mode"] for item in script["cue_reconciliations"]
    } >= {"non_speech_event", "orphan_tail_caption"}


def test_midrun_primary_failure_requires_a_new_whole_video_fallback_run(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    subtitle = tmp_path / "target.srt"
    _subtitle(
        subtitle,
        [
            (0, 1500, "主持人说完。"),
            (2000, 3500, "嘉宾接着说。"),
        ],
    )
    source = tmp_path / "speech.wav"
    background = tmp_path / "background.wav"
    video = tmp_path / "video.mp4"
    _write_wav(source, 4.0)
    _write_wav(background, 5.0)
    video.write_bytes(b"video")
    analysis = SourceAudioAnalysis(
        model_versions={"diarization": "sortformer"},
        turns=(
            SourceTurn("speaker_a", 0, 1500),
            SourceTurn("speaker_b", 2000, 3500),
        ),
    )
    primary = FakeProvider("minimax-speech-2.8", fail_on_call=2)
    fallback = FakeProvider("indextts2")
    workdir = tmp_path / "localization"
    analyzer = FakeAnalyzer(analysis)
    pipeline = DubbingPipelineV2(
        settings,
        primary_provider=primary,
        fallback_provider=fallback,
        analyzer=analyzer,
        assembler=FakeAssembler(),
    )

    with pytest.raises(ProviderSynthesisError):
        pipeline.run(
            subtitle,
            video,
            source,
            workdir,
            background_audio=background,
            creator_id="creator-1",
        )

    assert sorted(primary.calls) == sorted(["主持人说完。", "嘉宾接着说。"])
    assert fallback.calls == []
    interrupted = json.loads(
        (workdir / "dubbing_run_receipt.json").read_text(encoding="utf-8")
    )
    assert interrupted["status"] == "interrupted"
    assert interrupted["fallback_required"] is True
    assert interrupted["fallback_policy"] == "new-run-whole-video"
    assert interrupted["mixed_provider_output_allowed"] is False
    failed_run_id = interrupted["runs"][0]["provider_run_id"]

    result = pipeline.run(
        subtitle,
        video,
        source,
        workdir,
        background_audio=background,
        creator_id="creator-1",
    )

    assert sorted(fallback.calls) == sorted(["主持人说完。", "嘉宾接着说。"])
    assert result["provider"] == "indextts2"
    assert result["fallback_from"] == "minimax-speech-2.8"
    assert result["resumed_from_provider_run_id"] == failed_run_id
    assert result["analysis_cache_hit"] is True
    assert analyzer.analyze_calls == 1
    receipt = json.loads(
        (workdir / "dubbing_run_receipt.json").read_text(encoding="utf-8")
    )
    assert receipt["runs"][0]["provider"] == "indextts2"
    assert receipt["runs"][0]["provider_run_id"] != failed_run_id
    assert receipt["rollout_mode"] == "shadow"
    assert receipt["performance_gate_passed"] is True
    assert receipt["performance_budget_seconds"] == 1800
    final_script = json.loads(
        (workdir / "dubbing_script.json").read_text(encoding="utf-8")
    )
    assert final_script["quality_gate_version"] == (
        "speech-integrity-gate-v2.3"
    )
    assert len(final_script["cue_reconciliations"]) == 2
    assert all(
        item["mode"] == "direct"
        for item in final_script["cue_reconciliations"]
    )
    assert all(
        item["status"] == "validated"
        and item["validation"]["passed"]
        and item["elastic_end_ms"] > item["elastic_start_ms"]
        for item in final_script["utterances"]
    )


def test_validation_failure_splits_once_without_changing_text(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    subtitle = tmp_path / "target.srt"
    _subtitle(subtitle, [(0, 3000, "第一句。第二句。")])
    source = tmp_path / "speech.wav"
    background = tmp_path / "background.wav"
    video = tmp_path / "video.mp4"
    _write_wav(source, 3.0)
    _write_wav(background, 5.0)
    video.write_bytes(b"video")
    provider = FakeProvider("minimax-speech-2.8")
    workdir = tmp_path / "localization"
    pipeline = DubbingPipelineV2(
        settings,
        primary_provider=provider,
        fallback_provider=FakeProvider("indextts2"),
        analyzer=FakeAnalyzer(
            SourceAudioAnalysis(
                model_versions={"diarization": "sortformer"},
                turns=(SourceTurn("speaker_a", 0, 3000),),
            ),
            fail_parent_validation=True,
        ),
        assembler=FakeAssembler(),
    )

    result = pipeline.run(
        subtitle,
        video,
        source,
        workdir,
        background_audio=background,
        creator_id="creator-1",
    )

    assert provider.calls == [
        "第一句。第二句。",
        "第一句。",
        "第二句。",
    ]
    validation = json.loads(
        (workdir / "dubbing_validation.json").read_text(encoding="utf-8")
    )
    assert validation["all_passed"] is True
    assert "".join(item["expected_text"] for item in validation["segments"]) == (
        "第一句。第二句。"
    )
    assert result["retry_count"] == 1


def test_tail_margin_only_failure_is_repaired_without_splitting(
    tmp_path: Path,
) -> None:
    class TailMarginAnalyzer(FakeAnalyzer):
        def __init__(self, analysis: SourceAudioAnalysis) -> None:
            super().__init__(analysis)
            self.validation_calls = 0

        def validate_speech(self, audio_path, expected_text):
            self.validation_calls += 1
            with wave.open(str(audio_path), "rb") as source_audio:
                duration_ms = round(
                    source_audio.getnframes()
                    * 1000
                    / source_audio.getframerate()
                )
            return {
                "transcript": expected_text,
                "words": [
                    {
                        "text": expected_text,
                        "start_ms": 0,
                        "end_ms": 460,
                    }
                ],
                "audio_duration_ms": duration_ms,
                "clipped": False,
                "long_silence_ms": 0,
            }

    settings = _settings(tmp_path)
    subtitle = tmp_path / "target.srt"
    _subtitle(subtitle, [(0, 3000, "第一句。第二句。")])
    source = tmp_path / "speech.wav"
    background = tmp_path / "background.wav"
    video = tmp_path / "video.mp4"
    _write_wav(source, 3.0)
    _write_wav(background, 5.0)
    video.write_bytes(b"video")
    provider = FakeProvider("minimax-speech-2.8")
    analyzer = TailMarginAnalyzer(
        SourceAudioAnalysis(
            model_versions={"diarization": "sortformer"},
            turns=(SourceTurn("speaker_a", 0, 3000),),
        )
    )
    workdir = tmp_path / "localization"
    pipeline = DubbingPipelineV2(
        settings,
        primary_provider=provider,
        fallback_provider=FakeProvider("indextts2"),
        analyzer=analyzer,
        assembler=FakeAssembler(),
    )

    result = pipeline.run(
        subtitle,
        video,
        source,
        workdir,
        background_audio=background,
        creator_id="creator-1",
    )

    assert provider.calls == ["第一句。第二句。"]
    assert analyzer.validation_calls == 2
    assert result["retry_count"] == 0
    receipts = list(
        (workdir / "dubbing_segments" / "minimax-speech-2.8").glob("*.json")
    )
    receipt = json.loads(receipts[0].read_text(encoding="utf-8"))
    assert receipt["tail_validation_repair"]["passed"] is True
    assert receipt["tail_validation_repair"]["added_silence_ms"] == 80


def test_timing_recalibration_uses_fresh_measured_pass_until_schedulable(
    tmp_path: Path,
    monkeypatch,
) -> None:
    settings = _settings(tmp_path)
    subtitle = tmp_path / "target.srt"
    _subtitle(subtitle, [(0, 3000, "完整的一句话。")])
    source = tmp_path / "speech.wav"
    background = tmp_path / "background.wav"
    video = tmp_path / "video.mp4"
    _write_wav(source, 3.0)
    _write_wav(background, 5.0)
    video.write_bytes(b"video")
    provider = FakeProvider("minimax-speech-2.8")
    pipeline = DubbingPipelineV2(
        settings,
        primary_provider=provider,
        fallback_provider=FakeProvider("indextts2"),
        analyzer=FakeAnalyzer(
            SourceAudioAnalysis(
                model_versions={"diarization": "sortformer"},
                turns=(SourceTurn("speaker_a", 0, 3000),),
            )
        ),
        assembler=FakeAssembler(),
    )
    real_scheduler = pipeline.scheduler

    class FailTwiceScheduler:
        def __init__(self) -> None:
            self.calls = 0

        def schedule(self, *args, **kwargs):
            self.calls += 1
            if self.calls <= 2:
                raise DubbingTimingError("nonlinear measured duration")
            return real_scheduler.schedule(*args, **kwargs)

    scheduler = FailTwiceScheduler()
    pipeline.scheduler = scheduler  # type: ignore[assignment]
    monkeypatch.setattr(
        pipeline,
        "_timing_speed_multiplier",
        lambda *_args, **_kwargs: 1.1,
    )

    result = pipeline.run(
        subtitle,
        video,
        source,
        tmp_path / "localization",
        background_audio=background,
        creator_id="creator-1",
    )

    assert scheduler.calls == 3
    assert len(provider.calls) == 3
    timing_runs = [
        item
        for item in result["runs"]
        if item.get("reason") == "measured_timeline_recalibration"
    ]
    assert [item["recalibration_pass"] for item in timing_runs] == [1, 2]
    assert timing_runs[-1]["speed_multiplier"] == pytest.approx(1.21)


def test_model_reviewer_accepts_semantically_equivalent_asr_text(
    tmp_path: Path,
) -> None:
    class NumericAnalyzer(FakeAnalyzer):
        def validate_speech(self, _audio_path, _expected_text):
            return {
                "transcript": "一百个苹果",
                "words": [
                    {"text": "一百", "start_ms": 0, "end_ms": 200},
                    {"text": "苹果", "start_ms": 200, "end_ms": 400},
                ],
                "audio_duration_ms": 500,
                "clipped": False,
                "long_silence_ms": 0,
            }

    class ApprovingReviewer:
        def review(self, expected_text, transcript, words):
            assert expected_text == "100个苹果"
            assert transcript == "一百个苹果"
            assert words == ["一百", "苹果"]
            return {
                "equivalent": True,
                "reason": "数字与中文数词的可听语义一致",
                "canonical_heard_text": transcript,
                "model": "MiniMax-M3",
                "model_decision": True,
            }

    settings = _settings(tmp_path)
    subtitle = tmp_path / "target.srt"
    _subtitle(subtitle, [(0, 1000, "100个苹果")])
    source = tmp_path / "speech.wav"
    video = tmp_path / "video.mp4"
    _write_wav(source, 1.0)
    video.write_bytes(b"video")
    analysis = SourceAudioAnalysis(
        model_versions={"diarization": "sortformer"},
        turns=(SourceTurn("speaker_a", 0, 1000),),
    )
    provider = FakeProvider("minimax-speech-2.8")
    workdir = tmp_path / "localization"
    pipeline = DubbingPipelineV2(
        settings,
        primary_provider=provider,
        fallback_provider=FakeProvider("indextts2"),
        analyzer=NumericAnalyzer(analysis),
        assembler=FakeAssembler(),
        speech_equivalence_reviewer=ApprovingReviewer(),
    )

    pipeline.run(
        subtitle,
        video,
        source,
        workdir,
        background_audio=None,
        creator_id="creator",
    )

    assert provider.calls == ["100个苹果"]
    validation = json.loads(
        (workdir / "dubbing_validation.json").read_text(encoding="utf-8")
    )
    segment = validation["segments"][0]
    assert segment["passed"] is True
    assert segment["model_adjudication"]["equivalent"] is True
