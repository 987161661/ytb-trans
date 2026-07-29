from pathlib import Path

import httpx

from transfer_hub.dubbing.analysis import LocalAudioAnalysisClient
from transfer_hub.dubbing.subtitles import (
    parse_srt,
    srt_from_transcription,
    subtitle_overlap_count,
)


def test_local_audio_analysis_transcribe_uses_dedicated_contract(tmp_path: Path):
    audio = tmp_path / "native.wav"
    audio.write_bytes(b"wav")
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = request.read().decode()
        return httpx.Response(
            200,
            json={
                "transcript": "这是本地语音识别。",
                "words": [{"text": "这是本地语音识别。", "start_ms": 0, "end_ms": 1200}],
                "model_versions": {"asr": "qwen3-asr-1.7b"},
            },
        )

    client = LocalAudioAnalysisClient(
        "http://127.0.0.1:8081",
        client=httpx.Client(
            base_url="http://127.0.0.1:8081",
            transport=httpx.MockTransport(handler),
        ),
    )

    result = client.transcribe(audio)

    assert seen["path"] == "/v1/transcribe"
    assert '"language":"zh"' in seen["body"]
    assert result["transcript"] == "这是本地语音识别。"


def test_srt_from_transcription_requires_real_timestamps_and_reflows_chinese():
    words = [
        {"text": "这是第一句话，", "start_ms": 0, "end_ms": 900},
        {
            "text": "它会被真实的词级时间戳驱动。",
            "start_ms": 900,
            "end_ms": 2400,
        },
        {
            "text": "这是第二句话，而且长度足够用于检查排版。",
            "start_ms": 2500,
            "end_ms": 4800,
        },
    ]

    rendered = srt_from_transcription(
        "这是第一句话，它会被真实的词级时间戳驱动。"
        "这是第二句话，而且长度足够用于检查排版。",
        words,
    )
    cues = parse_srt(rendered)

    assert cues
    assert subtitle_overlap_count(cues) == 0
    assert all(len(cue.text.replace(" ", "")) <= 28 for cue in cues)
    assert "".join(cue.text for cue in cues).replace(" ", "") == (
        "这是第一句话，它会被真实的词级时间戳驱动。"
        "这是第二句话，而且长度足够用于检查排版。"
    )


def test_srt_from_transcription_rejects_transcript_without_timestamps():
    try:
        srt_from_transcription("不能伪造时间轴", [])
    except ValueError as exc:
        assert "timestamp" in str(exc).lower()
    else:
        raise AssertionError("timestamp-free ASR must fail closed")
