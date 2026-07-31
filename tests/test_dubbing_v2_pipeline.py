from __future__ import annotations

import json
import wave
from pathlib import Path

import pytest

from transfer_hub.config import Settings
from transfer_hub.dubbing import (
    PROTOCOL,
    SourceAudioAnalysis,
    SourceTurn,
    SubtitleCue,
    SynthesisResult,
)
from transfer_hub.dubbing.pipeline import (
    DubbingPipelineV2,
    ProviderSynthesisError,
    _StartRateLimiter,
)
from transfer_hub.dubbing.core import DubbingScriptBuilder, DubbingTimingError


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
    def __init__(self):
        self.preserved_source_spans = ()

    def video_duration_ms(self, _video):
        return 5000

    def assemble_voice_track(self, scheduled, artifacts, output, **kwargs):
        assert len(scheduled) == len(artifacts)
        self.preserved_source_spans = kwargs.get(
            "preserved_source_spans", ()
        )
        _write_wav(output, 5.0)
        return {
            "duration_ms": 5000,
            "segments": len(scheduled),
            "preserved_source_spans": len(self.preserved_source_spans),
            "preserved_source_duration_ms": sum(
                item.end_ms - item.start_ms
                for item in self.preserved_source_spans
            ),
        }

    def mux(self, _video, _voice, _background, output, **_kwargs):
        output.write_bytes(b"video-with-v2-audio")
        return {"ok": True, "output": str(output)}


def test_unmetered_local_rate_limiter_never_sleeps(monkeypatch) -> None:
    monkeypatch.setattr(
        "transfer_hub.dubbing.pipeline.time.sleep",
        lambda _seconds: pytest.fail(
            "local provider must not inherit the cloud RPM delay"
        ),
    )

    _StartRateLimiter(None).acquire()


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


def test_pipeline_excludes_an_enclosed_credit_without_local_speech(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    subtitle = tmp_path / "target.srt"
    _subtitle(
        subtitle,
        [
            (0, 500, "完整讲话。"),
            (4000, 4500, "（字幕由 Anonymous 制作并校时）"),
        ],
    )
    source = tmp_path / "speech.wav"
    video = tmp_path / "video.mp4"
    _write_wav(source, 25.0)
    video.write_bytes(b"video")
    analysis = SourceAudioAnalysis(
        model_versions={"diarization": "sortformer"},
        turns=(SourceTurn("speaker_a", 0, 500),),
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
    assert receipt["spoken_cue_count"] == 1
    assert receipt["excluded_cue_modes"] == {
        "no_local_speech_annotation": 1,
    }
    script = json.loads(
        (workdir / "dubbing_script.json").read_text(encoding="utf-8")
    )
    assert any(
        item["cue_id"] == 2
        and item["mode"] == "no_local_speech_annotation"
        for item in script["cue_reconciliations"]
    )


def test_pipeline_preserves_analyzed_vocals_outside_localized_dialogue(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    subtitle = tmp_path / "target.srt"
    _subtitle(subtitle, [(1000, 3000, "需要本地化的对白。")])
    source = tmp_path / "speech.wav"
    video = tmp_path / "video.mp4"
    _write_wav(source, 5.0)
    video.write_bytes(b"video")
    analysis = SourceAudioAnalysis(
        model_versions={"diarization": "sortformer"},
        turns=(
            SourceTurn("performer", 0, 1000),
            SourceTurn("narrator", 1000, 3000),
            SourceTurn("performer", 3000, 5000),
        ),
    )
    assembler = FakeAssembler()
    pipeline = DubbingPipelineV2(
        settings,
        primary_provider=FakeProvider("minimax-speech-2.8"),
        fallback_provider=FakeProvider("indextts2"),
        analyzer=FakeAnalyzer(analysis),
        assembler=assembler,
    )
    workdir = tmp_path / "localization"

    receipt = pipeline.run(
        subtitle,
        video,
        source,
        workdir,
        background_audio=None,
        creator_id="creator",
    )

    assert [
        (item.start_ms, item.end_ms)
        for item in assembler.preserved_source_spans
    ] == [(0, 1000), (3000, 5000)]
    assert receipt["source_content_plan"]["preserved_duration_ms"] == 3000
    plan = json.loads(
        (workdir / "source_content_plan.json").read_text(encoding="utf-8")
    )
    assert plan["unassigned_vocal_duration_ms"] == 0
    assert [
        item["action"] for item in plan["dispositions"]
    ] == ["preserve", "translate", "preserve"]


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


def test_transient_primary_preflight_routes_whole_video_to_fallback(
    tmp_path: Path,
) -> None:
    class TransientPreflightProvider(FakeProvider):
        def preflight(self, _voice_ids):
            return {
                "available": False,
                "retryable": True,
                "provider": self.provider_name,
                "error": "MiniMax TTS network error: ConnectError",
            }

    settings = _settings(tmp_path)
    subtitle = tmp_path / "target.srt"
    _subtitle(subtitle, [(0, 2000, "主提供方应在网络恢复后重试。")])
    source = tmp_path / "speech.wav"
    background = tmp_path / "background.wav"
    video = tmp_path / "video.mp4"
    _write_wav(source, 2.0)
    _write_wav(background, 5.0)
    video.write_bytes(b"video")
    fallback = FakeProvider("indextts2")
    workdir = tmp_path / "localization"
    pipeline = DubbingPipelineV2(
        settings,
        primary_provider=TransientPreflightProvider(
            "minimax-speech-2.8"
        ),
        fallback_provider=fallback,
        analyzer=FakeAnalyzer(
            SourceAudioAnalysis(
                model_versions={"diarization": "sortformer"},
                turns=(SourceTurn("speaker_a", 0, 2000),),
            )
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

    assert fallback.calls == ["主提供方应在网络恢复后重试。"]
    assert result["provider"] == "indextts2"
    assert result["fallback_from"] == "minimax-speech-2.8"
    receipt = json.loads(
        (workdir / "dubbing_run_receipt.json").read_text(encoding="utf-8")
    )
    assert receipt["ok"] is True
    assert receipt["runs"][0]["status"] == "unavailable"
    assert receipt["runs"][1]["provider"] == "indextts2"


@pytest.mark.parametrize(
    "stored_version",
    [None, "semantic-segmentation-v0"],
    ids=["missing", "mismatched"],
)
def test_fallback_resume_rejects_stale_semantic_segmentation(
    tmp_path: Path,
    stored_version: str | None,
) -> None:
    settings = _settings(tmp_path)
    workdir = tmp_path / "localization"
    workdir.mkdir()
    cues = [SubtitleCue(1, 0, 2_000, "必须保留完整语义。")]
    analysis = SourceAudioAnalysis(
        model_versions={"diarization": "sortformer"},
        turns=(SourceTurn("speaker_a", 0, 2_000),),
    )
    script = DubbingScriptBuilder().build(
        cues,
        analysis,
        {
            "speaker_a": {
                "role": "host",
                "cloud_voice_id": "voice-a",
                "local_voice_ref": "a.wav",
            }
        },
    )
    payload = script.to_dict()
    if stored_version is None:
        payload.pop("semantic_segmentation_version")
    else:
        payload["semantic_segmentation_version"] = stored_version
    (workdir / "dubbing_script.json").write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )
    (workdir / "speaker_cast.json").write_text("{}", encoding="utf-8")
    pipeline = DubbingPipelineV2(
        settings,
        primary_provider=FakeProvider("minimax-speech-2.8"),
        fallback_provider=FakeProvider("indextts2"),
        analyzer=FakeAnalyzer(analysis),
        assembler=FakeAssembler(),
    )

    with pytest.raises(RuntimeError, match="frozen input"):
        pipeline._load_resume_script(workdir, cues)


def test_transient_primary_network_failure_routes_next_run_to_fallback(
    tmp_path: Path,
) -> None:
    pipeline = DubbingPipelineV2(
        _settings(tmp_path),
        primary_provider=FakeProvider("minimax-speech-2.8"),
        fallback_provider=FakeProvider("indextts2"),
        analyzer=FakeAnalyzer(
            SourceAudioAnalysis(
                model_versions={},
                turns=(SourceTurn("speaker_a", 0, 2_000),),
            )
        ),
        assembler=FakeAssembler(),
    )
    workdir = tmp_path / "localization"
    workdir.mkdir()
    (workdir / "dubbing_run_receipt.json").write_text(
        json.dumps(
                {
                    "status": "interrupted",
                    "protocol": PROTOCOL,
                    "spoken_text_protocol": (
                        "master-script-spoken-text-v1"
                    ),
                    "fallback_required": True,
                "provider": "minimax-speech-2.8",
                "runs": [
                    {
                        "first_error": (
                            "RuntimeError: MiniMax TTS network error: ConnectError"
                        )
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    assert pipeline._fallback_resume_receipt(workdir) is not None


def test_transient_primary_retry_reuses_frozen_script_for_whole_video_fallback(
    tmp_path: Path,
) -> None:
    class NetworkFlapProvider(FakeProvider):
        def synthesize_request(self, request, output):
            self.calls.append(request.spoken_text)
            if len(self.calls) == 1:
                raise RuntimeError(
                    "MiniMax TTS network error: ConnectError"
                )
            _write_wav(output, 0.5)
            return SynthesisResult(
                output=output,
                duration_ms=500,
                provider=self.provider_name,
                model=self.model_name,
                receipt={"ok": True, "text": request.spoken_text},
            )

    class CountingPlanner:
        def __init__(self) -> None:
            self.calls = 0

        def plan(self, script, _workdir):
            self.calls += 1
            return script

    settings = _settings(tmp_path)
    subtitle = tmp_path / "target.srt"
    _subtitle(subtitle, [(0, 2000, "网络恢复后继续同一份冻结脚本。")])
    source = tmp_path / "speech.wav"
    video = tmp_path / "video.mp4"
    _write_wav(source, 2.0)
    video.write_bytes(b"video")
    provider = NetworkFlapProvider("minimax-speech-2.8")
    planner = CountingPlanner()
    workdir = tmp_path / "localization"
    pipeline = DubbingPipelineV2(
        settings,
        primary_provider=provider,
        fallback_provider=FakeProvider("indextts2"),
        analyzer=FakeAnalyzer(
            SourceAudioAnalysis(
                model_versions={"diarization": "sortformer"},
                turns=(SourceTurn("speaker_a", 0, 2000),),
            )
        ),
        assembler=FakeAssembler(),
        spoken_text_planner=planner,
    )

    with pytest.raises(ProviderSynthesisError, match="network error"):
        pipeline.run(
            subtitle,
            video,
            source,
            workdir,
            background_audio=None,
            creator_id="creator",
        )

    result = pipeline.run(
        subtitle,
        video,
        source,
        workdir,
        background_audio=None,
        creator_id="creator",
    )

    assert planner.calls == 1
    assert provider.calls == ["网络恢复后继续同一份冻结脚本。"]
    assert pipeline.fallback_provider.calls == [
        "网络恢复后继续同一份冻结脚本。"
    ]
    assert result["provider"] == "indextts2"
    assert result["fallback_from"] == "minimax-speech-2.8"
    assert result["frozen_script_resumed"] is True


def test_local_validation_503_retries_primary_instead_of_routing_fallback(
    tmp_path: Path,
) -> None:
    class UnavailableValidationAnalyzer(FakeAnalyzer):
        def validate_speech(self, _audio_path, _expected_text):
            raise RuntimeError(
                "503 Service Unavailable from local speech validation"
            )

    settings = _settings(tmp_path)
    subtitle = tmp_path / "target.srt"
    _subtitle(subtitle, [(0, 2000, "本地校验服务恢复后应重试。")])
    source = tmp_path / "speech.wav"
    video = tmp_path / "video.mp4"
    _write_wav(source, 2.0)
    video.write_bytes(b"video")
    workdir = tmp_path / "localization"
    pipeline = DubbingPipelineV2(
        settings,
        primary_provider=FakeProvider("minimax-speech-2.8"),
        fallback_provider=FakeProvider("indextts2"),
        analyzer=UnavailableValidationAnalyzer(
            SourceAudioAnalysis(
                model_versions={"diarization": "sortformer"},
                turns=(SourceTurn("speaker_a", 0, 2000),),
            )
        ),
        assembler=FakeAssembler(),
    )

    with pytest.raises(ProviderSynthesisError, match="503 Service"):
        pipeline.run(
            subtitle,
            video,
            source,
            workdir,
            background_audio=None,
            creator_id="creator",
        )

    interrupted = json.loads(
        (workdir / "dubbing_run_receipt.json").read_text(encoding="utf-8")
    )
    assert interrupted["fallback_required"] is False
    assert interrupted["retryable"] is True
    assert interrupted["fallback_policy"] == "retry-primary-preflight"
    assert pipeline._fallback_resume_receipt(workdir) is None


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


def test_failed_split_child_is_resynthesized_once_without_lowering_quality(
    tmp_path: Path,
) -> None:
    class OneFlakyChildAnalyzer(FakeAnalyzer):
        def __init__(self, analysis: SourceAudioAnalysis) -> None:
            super().__init__(analysis)
            self.calls_by_text: dict[str, int] = {}

        def validate_speech(self, _audio_path, expected_text):
            call = self.calls_by_text.get(expected_text, 0) + 1
            self.calls_by_text[expected_text] = call
            is_parent = "。" in expected_text[:-1]
            is_first_child_first_attempt = (
                expected_text.startswith("第一句") and call == 1
            )
            transcript = (
                expected_text[:-2] + expected_text[-1:]
                if is_parent or is_first_child_first_attempt
                else expected_text
            )
            return {
                "transcript": transcript,
                "words": [
                    {"text": transcript, "start_ms": 0, "end_ms": 400}
                ],
                "audio_duration_ms": 500,
                "clipped": False,
                "long_silence_ms": 0,
            }

    settings = _settings(tmp_path)
    subtitle = tmp_path / "target.srt"
    text = "第一句足够长用于校验。第二句也足够长用于校验。"
    _subtitle(subtitle, [(0, 3000, text)])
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
        analyzer=OneFlakyChildAnalyzer(
            SourceAudioAnalysis(
                model_versions={"diarization": "sortformer"},
                turns=(SourceTurn("speaker_a", 0, 3000),),
            )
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
        text,
        "第一句足够长用于校验。",
        "第二句也足够长用于校验。",
        "第一句足够长用于校验。",
    ]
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


def test_recalibration_validation_failure_routes_next_run_to_fallback(
    tmp_path: Path,
    monkeypatch,
) -> None:
    class FailOnlyRecalibratedValidation(FakeAnalyzer):
        def __init__(self, analysis):
            super().__init__(analysis)
            self.validation_calls = 0

        def validate_speech(self, _audio_path, expected_text):
            self.validation_calls += 1
            transcript = (
                ""
                if self.validation_calls == 2
                else expected_text
            )
            return {
                "transcript": transcript,
                "words": (
                    [
                        {
                            "text": transcript,
                            "start_ms": 0,
                            "end_ms": 400,
                        }
                    ]
                    if transcript
                    else []
                ),
                "audio_duration_ms": 500,
                "clipped": False,
                "long_silence_ms": 0,
            }

    settings = _settings(tmp_path)
    subtitle = tmp_path / "target.srt"
    _subtitle(subtitle, [(0, 3000, "嗨。")])
    source = tmp_path / "speech.wav"
    background = tmp_path / "background.wav"
    video = tmp_path / "video.mp4"
    _write_wav(source, 3.0)
    _write_wav(background, 5.0)
    video.write_bytes(b"video")
    primary = FakeProvider("minimax-speech-2.8")
    fallback = FakeProvider("indextts2")
    analyzer = FailOnlyRecalibratedValidation(
        SourceAudioAnalysis(
            model_versions={"diarization": "sortformer"},
            turns=(SourceTurn("speaker_a", 0, 3000),),
        )
    )
    pipeline = DubbingPipelineV2(
        settings,
        primary_provider=primary,
        fallback_provider=fallback,
        analyzer=analyzer,
        assembler=FakeAssembler(),
    )
    real_scheduler = pipeline.scheduler

    class FailFirstSchedule:
        def __init__(self) -> None:
            self.calls = 0

        def schedule(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise DubbingTimingError("force measured recalibration")
            return real_scheduler.schedule(*args, **kwargs)

    pipeline.scheduler = FailFirstSchedule()  # type: ignore[assignment]
    monkeypatch.setattr(
        pipeline,
        "_timing_speed_multiplier",
        lambda *_args, **_kwargs: 1.1,
    )
    workdir = tmp_path / "localization"

    with pytest.raises(ProviderSynthesisError, match="validation"):
        pipeline.run(
            subtitle,
            video,
            source,
            workdir,
            background_audio=background,
            creator_id="creator-1",
        )

    interrupted = json.loads(
        (workdir / "dubbing_run_receipt.json").read_text(encoding="utf-8")
    )
    assert interrupted["fallback_required"] is True
    assert interrupted["retryable"] is False
    assert interrupted["runs"][0]["first_error"].startswith(
        "DubbingValidationError:"
    )

    result = pipeline.run(
        subtitle,
        video,
        source,
        workdir,
        background_audio=background,
        creator_id="creator-1",
    )

    assert primary.calls == ["嗨。", "嗨。"]
    assert fallback.calls == ["嗨。"]
    assert result["provider"] == "indextts2"
    assert result["fallback_from"] == "minimax-speech-2.8"
    assert result["frozen_script_resumed"] is True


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
