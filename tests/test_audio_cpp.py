from __future__ import annotations

import io
import wave
from pathlib import Path

import httpx

from transfer_hub.adapters.audio_cpp import AudioCppTTSAdapter
from transfer_hub.adapters.krillinai import KrillinAIAdapter
from transfer_hub.config import Settings


def wav_bytes(seconds: float = 0.1, sample_rate: int = 24000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(b"\x00\x00" * round(seconds * sample_rate))
    return buffer.getvalue()


def audio_settings(root: Path) -> Settings:
    voice = root / "voice.wav"
    voice.write_bytes(wav_bytes())
    return Settings(
        root=root,
        database=root / "data.db",
        work_dir=root / "work",
        model_path=root / "model.json",
        tts_provider="index-tts2",
        audio_cpp_base_url="http://audio.test",
        audio_cpp_model="index-tts2",
        audio_cpp_voice_ref=voice,
        krillin_repo=root / "KrillinAI",
        krillin_executable=root / "krillinai-cli.exe",
    )


def test_index_tts2_openai_speech_contract(tmp_path: Path) -> None:
    observed = {}

    def handler(request: httpx.Request) -> httpx.Response:
        observed.update(__import__("json").loads(request.content))
        return httpx.Response(200, content=wav_bytes())

    settings = audio_settings(tmp_path)
    client = httpx.Client(
        base_url=settings.audio_cpp_base_url,
        transport=httpx.MockTransport(handler),
    )
    adapter = AudioCppTTSAdapter(settings, client)
    output = tmp_path / "speech.wav"

    result = adapter.synthesize("你好，欢迎来到科学频道。", output)

    assert result["ok"] is True
    assert output.read_bytes()[:4] == b"RIFF"
    assert observed["model"] == "index-tts2"
    assert observed["language"] == "zh"
    assert observed["voice_ref"] == str(settings.audio_cpp_voice_ref)
    assert "api_key" not in observed


def test_srt_parser_keeps_timing_and_text() -> None:
    cues = AudioCppTTSAdapter.parse_srt(
        """1
00:00:01,250 --> 00:00:03,500
<b>第一句话。</b>

2
00:00:04.000 --> 00:00:05.250
第二句话。
"""
    )

    assert [(cue.start_ms, cue.end_ms, cue.text) for cue in cues] == [
        (1250, 3500, "第一句话。"),
        (4000, 5250, "第二句话。"),
    ]


def test_krillin_plan_routes_tts_to_audio_cpp(tmp_path: Path) -> None:
    settings = audio_settings(tmp_path)
    plan = KrillinAIAdapter(settings).plan(
        "https://www.youtube.com/watch?v=authorized",
        tmp_path / "job",
    )

    tts = next(command for command in plan if command[0] == "audio.cpp-http")
    assert tts[0:2] == ["audio.cpp-http", "tts"]
    assert "--model" in tts
    assert "edge-tts" not in " ".join(tts)


def test_valid_aligned_wav_is_reusable_after_retry(tmp_path: Path) -> None:
    cached = tmp_path / "00001.wav"
    cached.write_bytes(wav_bytes())

    assert AudioCppTTSAdapter._usable_wav(cached) is True

    cached.write_bytes(b"partial")

    assert AudioCppTTSAdapter._usable_wav(cached) is False
