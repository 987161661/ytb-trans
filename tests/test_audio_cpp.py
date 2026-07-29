from __future__ import annotations

import io
import hashlib
import json
import wave
from pathlib import Path

import httpx
import pytest

from transfer_hub.adapters.krillinai import KrillinAIAdapter
from transfer_hub.config import Settings
from transfer_hub.dubbing.contracts import SynthesisRequest
from transfer_hub.dubbing.fallback.indextts2 import IndexTTS2Provider
from transfer_hub.dubbing.subtitles import parse_srt


def wav_bytes(seconds: float = 0.1, sample_rate: int = 24000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(b"\x00\x00" * round(seconds * sample_rate))
    return buffer.getvalue()


def audio_settings(root: Path) -> Settings:
    references = root / "synthetic_voices"
    references.mkdir()
    voice_refs = tuple(
        str(references / f"{role}.wav")
        for role in ("host", "guest_1", "guest_2", "guest_3")
    )
    for value in voice_refs:
        Path(value).write_bytes(wav_bytes())
    (references / "manifest.json").write_text(
        json.dumps(
            {
                "source_audio_used": False,
                "contains_real_person_embedding": False,
                "voices": {
                    Path(value).stem: {
                        "path": str(Path(value).resolve()),
                        "sha256": hashlib.sha256(
                            Path(value).read_bytes()
                        ).hexdigest(),
                    }
                    for value in voice_refs
                },
            }
        ),
        encoding="utf-8",
    )
    return Settings(
        root=root,
        database=root / "data.db",
        work_dir=root / "work",
        model_path=root / "model.json",
        tts_provider="index-tts2",
        minimax_api_key="cloud-key",
        audio_cpp_base_url="http://audio.test",
        audio_cpp_model="index-tts2",
        dubbing_local_voice_refs=voice_refs,
        krillin_repo=root / "KrillinAI",
        krillin_executable=root / "krillinai-cli.exe",
    )


def test_index_fallback_sends_only_synthetic_reference(
    tmp_path: Path,
) -> None:
    observed: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/audio/speech":
            observed.update(json.loads(request.content))
            return httpx.Response(200, content=wav_bytes())
        raise AssertionError(request.url)

    settings = audio_settings(tmp_path)
    provider = IndexTTS2Provider(
        settings,
        client=httpx.Client(
            base_url=settings.audio_cpp_base_url,
            transport=httpx.MockTransport(handler),
        ),
    )
    output = tmp_path / "speech.wav"
    provider.synthesize_request(
        SynthesisRequest(
            utterance_id="utt-1",
            spoken_text="你好，欢迎回来。",
            voice_id="unused-cloud-voice",
            local_voice_ref=settings.dubbing_local_voice_refs[0],
            speed=1.15,
            pitch=0,
            volume=1.0,
            emotion="happy",
        ),
        output,
    )

    assert output.read_bytes()[:4] == b"RIFF"
    assert observed["voice_ref"] == settings.dubbing_local_voice_refs[0]
    assert observed["input"] == "你好，欢迎回来。"
    assert observed["speed"] == 1.0
    assert "source_audio" not in observed
    assert "api_key" not in observed


@pytest.mark.parametrize(
    ("manifest_change", "expected_error"),
    [
        ({"source_audio_used": True}, "synthetic non-biometric origin"),
        ({"tamper_wav": True}, "SHA-256"),
    ],
)
def test_index_fallback_rejects_unverified_or_source_derived_reference(
    tmp_path: Path,
    manifest_change: dict[str, bool],
    expected_error: str,
) -> None:
    settings = audio_settings(tmp_path)
    reference = Path(settings.dubbing_local_voice_refs[0])
    manifest_path = reference.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest_change.get("source_audio_used"):
        manifest["source_audio_used"] = True
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    if manifest_change.get("tamper_wav"):
        reference.write_bytes(reference.read_bytes() + b"tampered")

    provider = IndexTTS2Provider(settings)

    with pytest.raises(ValueError, match=expected_error):
        provider.synthesize_request(
            SynthesisRequest(
                utterance_id="utt-untrusted",
                spoken_text="这段文字不能使用未经验证的参考声音。",
                voice_id="unused-cloud-voice",
                local_voice_ref=str(reference),
                speed=1.0,
                pitch=0,
                volume=1.0,
                emotion="neutral",
            ),
            tmp_path / "must-not-exist.wav",
        )


def test_neutral_srt_parser_keeps_timing_and_text() -> None:
    cues = parse_srt(
        """1
00:00:01,250 --> 00:00:03,500
<b>第一句话。</b>

2
00:00:04.000 --> 00:00:05.250
第二句话。"""
    )

    assert [(cue.start_ms, cue.end_ms, cue.text) for cue in cues] == [
        (1250, 3500, "第一句话。"),
        (4000, 5250, "第二句话。"),
    ]


def test_krillin_plan_routes_index_only_through_whole_video_fallback(
    tmp_path: Path,
) -> None:
    settings = audio_settings(tmp_path)
    plan = KrillinAIAdapter(settings).plan(
        "https://www.youtube.com/watch?v=authorized",
        tmp_path / "job",
    )

    tts = next(command for command in plan if command[0] == "dubbing-v2")
    assert "--fallback-provider" in tts
    assert "indextts2" in tts
    assert "audio.cpp-http" not in " ".join(tts)
    assert "target_language_srt.srt" in " ".join(tts)
