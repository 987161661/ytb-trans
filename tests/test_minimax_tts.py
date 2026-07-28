from __future__ import annotations

import json
import wave
from io import BytesIO
from pathlib import Path

import httpx
import pytest

from transfer_hub.adapters.audio_cpp import DubbingTimingError, SubtitleCue
from transfer_hub.adapters import minimax
from transfer_hub.adapters.minimax import MiniMaxClient
from transfer_hub.adapters.minimax_tts import MiniMaxTTSAdapter, tts_endpoint_for
from transfer_hub.config import Settings


def _wav_bytes(seconds: float = 0.01) -> bytes:
    target = BytesIO()
    with wave.open(target, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(24000)
        handle.writeframes(b"\x00\x00" * round(24000 * seconds))
    return target.getvalue()


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        root=tmp_path,
        database=tmp_path / "db.sqlite",
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
        minimax_enabled=True,
        minimax_region="cn",
        minimax_api_key="configured-secret",
        minimax_tts_model="speech-2.8-hd",
        minimax_tts_voice_id="male-qn-qingse",
        tts_provider="minimax-tts",
    )


def test_tts_endpoint_is_region_whitelisted() -> None:
    assert tts_endpoint_for("cn") == "https://api.minimaxi.com/v1/t2a_v2"
    assert tts_endpoint_for("global") == "https://api.minimax.io/v1/t2a_v2"


def test_minimax_stream_uses_configured_https_proxy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: dict = {}

    class Response:
        is_success = True
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        @staticmethod
        def iter_lines():
            return [
                'data: {"choices":[{"delta":{"content":"OK"}}],'
                '"base_resp":{"status_code":0}}',
                "data: [DONE]",
            ]

    class Client:
        def __init__(self, **kwargs):
            observed.update(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        @staticmethod
        def stream(*_args, **_kwargs):
            return Response()

    monkeypatch.setattr(minimax.httpx, "Client", Client)
    client = MiniMaxClient(
        api_key="configured-secret",
        region="cn",
        https_proxy="http://127.0.0.1:7890",
    )

    result = client._complete(
        [{"role": "user", "content": "OK"}],
        max_completion_tokens=256,
        temperature=0.01,
        stream=True,
        max_attempts=1,
    )

    assert result == "OK"
    assert observed["proxy"] == "http://127.0.0.1:7890"


def test_minimax_empty_stream_is_classified_as_transient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Response:
        is_success = True
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        @staticmethod
        def iter_lines():
            return ["data: [DONE]"]

    class Client:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        @staticmethod
        def stream(*_args, **_kwargs):
            return Response()

    monkeypatch.setattr(minimax.httpx, "Client", Client)
    client = MiniMaxClient(api_key="configured-secret", region="cn")

    with pytest.raises(
        minimax.MiniMaxTransientError,
        match="stream returned no content",
    ):
        client._http_stream_transport(
            client.stream_endpoint,
            {"Authorization": "Bearer configured-secret"},
            {"model": "MiniMax-M3", "stream": True},
            30,
        )


def test_minimax_tts_client_uses_configured_https_proxy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    observed: dict = {}

    class Client:
        def __init__(self, **kwargs):
            observed.update(kwargs)

    monkeypatch.setattr(httpx, "Client", Client)
    settings = Settings(
        **{
            **_settings(tmp_path).__dict__,
            "network_https_proxy": "http://127.0.0.1:7890",
        }
    )

    MiniMaxTTSAdapter(settings)

    assert observed["proxy"] == "http://127.0.0.1:7890"


def test_synthesize_uses_token_plan_key_and_writes_valid_wav(
    tmp_path: Path,
) -> None:
    observed: dict = {}
    wav = _wav_bytes()

    def transport(request: httpx.Request) -> httpx.Response:
        observed["authorization"] = request.headers.get("authorization")
        observed["url"] = str(request.url)
        observed["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "data": {"audio": wav.hex(), "status": 2},
                "extra_info": {"usage_characters": 2, "audio_length": 10},
                "trace_id": "trace-test",
                "base_resp": {"status_code": 0, "status_msg": "success"},
            },
        )

    settings = _settings(tmp_path)
    client = httpx.Client(transport=httpx.MockTransport(transport))
    adapter = MiniMaxTTSAdapter(settings, client=client)
    output = tmp_path / "probe.wav"

    result = adapter.synthesize("你好", output)

    assert observed["authorization"] == "Bearer configured-secret"
    assert observed["url"] == "https://api.minimaxi.com/v1/t2a_v2"
    assert observed["payload"]["model"] == "speech-2.8-hd"
    assert observed["payload"]["voice_setting"]["voice_id"] == "male-qn-qingse"
    assert observed["payload"]["audio_setting"]["format"] == "wav"
    assert observed["payload"]["subtitle_enable"] is True
    assert observed["payload"]["subtitle_type"] == "word"
    assert output.read_bytes() == wav
    assert result["trace_id"] == "trace-test"


def test_semantic_chunking_keeps_subtitle_cues_but_groups_spoken_sentences(
    tmp_path: Path,
) -> None:
    settings = Settings(
        **{
            **_settings(tmp_path).__dict__,
            "tts_chunk_min_seconds": 6.0,
            "tts_chunk_target_seconds": 14.0,
            "tts_chunk_max_seconds": 22.0,
            "tts_chunk_gap_ms": 800,
        }
    )
    adapter = MiniMaxTTSAdapter(settings)
    chunks = adapter.plan_dubbing_chunks(
        [
            SubtitleCue(1, 0, 4000, "这是第一句话，"),
            SubtitleCue(2, 4000, 8000, "现在把它自然地说完。"),
            SubtitleCue(3, 9000, 12000, "明显停顿后是下一段。"),
        ]
    )

    assert [chunk.cue_indices for chunk in chunks] == [(1, 2), (3,)]
    assert chunks[0].text == "这是第一句话， 现在把它自然地说完。"
    assert chunks[0].start_ms == 0
    assert chunks[0].end_ms == 8000


def test_dubbing_rewrite_is_single_call_and_preserves_protected_terms() -> None:
    calls = []

    def transport(endpoint, headers, payload, timeout):
        calls.append(payload)
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {"text": "Euler在1736年给出这个结论。"},
                            ensure_ascii=False,
                        )
                    }
                }
            ],
            "base_resp": {"status_code": 0},
        }

    client = MiniMaxClient(
        api_key="configured-secret",
        region="cn",
        model="MiniMax-M3",
        transport=transport,
    )

    rewritten = client.shorten_dubbing_text(
        "数学家Euler在1736年正式给出了这个重要结论。",
        target_ratio=0.75,
    )

    assert rewritten == "Euler在1736年给出这个结论。"
    assert len(calls) == 1
    assert calls[0]["stream"] is True
    assert calls[0]["max_completion_tokens"] == 8192


def test_dubbing_rewrite_retries_three_transient_stream_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0
    sleeps: list[float] = []
    monkeypatch.setattr(minimax.time, "sleep", sleeps.append)

    def transport(_endpoint, _headers, _payload, _timeout):
        nonlocal attempts
        attempts += 1
        if attempts < 4:
            raise minimax.MiniMaxTransientError("proxy TLS reset")
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {"text": "保留原意的更短表达。"},
                            ensure_ascii=False,
                        )
                    }
                }
            ],
            "base_resp": {"status_code": 0},
        }

    client = MiniMaxClient(
        api_key="configured-secret",
        region="cn",
        transport=transport,
    )

    result = client.shorten_dubbing_text(
        "这是需要保留原意但明显更长的一段中文表达。",
        target_ratio=0.7,
    )

    assert result == "保留原意的更短表达。"
    assert attempts == 4
    assert sleeps == [5.0, 10.0, 20.0]


def test_dubbing_rewrite_regenerates_only_after_invalid_json() -> None:
    attempts = 0

    def transport(_endpoint, _headers, _payload, _timeout):
        nonlocal attempts
        attempts += 1
        content = (
            "not-json"
            if attempts == 1
            else json.dumps(
                {"text": "保留事实的简短表达。"},
                ensure_ascii=False,
            )
        )
        return {
            "choices": [{"message": {"content": content}}],
            "base_resp": {"status_code": 0},
        }

    client = MiniMaxClient(
        api_key="configured-secret",
        region="cn",
        transport=transport,
    )

    result = client.shorten_dubbing_text(
        "这是一段需要保留全部事实但明显更长的中文表达。",
        target_ratio=0.7,
    )

    assert result == "保留事实的简短表达。"
    assert attempts == 2


def test_overlong_chunk_rewrite_failure_persists_exact_recovery_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    adapter = MiniMaxTTSAdapter(settings)
    subtitle = tmp_path / "target.srt"
    subtitle.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n这是一段过长的中文配音。\n",
        encoding="utf-8",
    )
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    monkeypatch.setattr(
        "transfer_hub.adapters.audio_cpp.shutil.which",
        lambda _name: "ffmpeg",
    )

    def synthesize(_text: str, output: Path) -> dict:
        output.write_bytes(_wav_bytes(2.0))
        return {"ok": True, "output": str(output)}

    adapter.synthesize = synthesize
    adapter.repair_overlong_chunk = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        RuntimeError("MiniMax response has no usable content")
    )

    with pytest.raises(RuntimeError, match="no usable content"):
        adapter.dub_srt(subtitle, video, tmp_path)

    failures = list((tmp_path / "minimax_tts_segments").glob("*.receipt.json"))
    assert len(failures) == 1
    receipt = json.loads(failures[0].read_text(encoding="utf-8"))
    assert receipt["status"] == "failed"
    assert receipt["stage"] == "rewrite_overlong_chunk"
    assert receipt["chunk"] == 1
    assert receipt["cue_indices"] == [1]
    assert receipt["input_hash"]
    assert receipt["raw_audio"].endswith(".raw.wav")


def test_overlong_chunk_uses_measured_second_rewrite_before_fitting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = MiniMaxTTSAdapter(_settings(tmp_path))
    subtitle = tmp_path / "target.srt"
    subtitle.write_text(
        "1\n00:00:00,000 --> 00:00:10,000\n"
        "这是一段需要按真实语音时长逐步压缩的中文配音。\n",
        encoding="utf-8",
    )
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    monkeypatch.setattr(
        "transfer_hub.adapters.audio_cpp.shutil.which",
        lambda _name: "ffmpeg",
    )

    def synthesize(_text: str, output: Path) -> dict:
        output.write_bytes(_wav_bytes(2.0))
        return {"ok": True, "output": str(output)}

    repair_calls: list[float] = []

    def repair(text: str, *, required_tempo: float, maximum_tempo: float):
        repair_calls.append(required_tempo)
        return text[:-2]

    fit_calls = 0

    def fit(
        _ffmpeg,
        _source,
        output,
        _slot_seconds,
        **_kwargs,
    ):
        nonlocal fit_calls
        fit_calls += 1
        if fit_calls == 1:
            raise DubbingTimingError(1.20, 1.08)
        if fit_calls == 2:
            raise DubbingTimingError(1.124, 1.08)
        output.write_bytes(_wav_bytes())
        return {"required_tempo": 1.05, "applied_tempo": 1.05}

    adapter.synthesize = synthesize
    adapter.repair_overlong_chunk = repair
    adapter._fit_segment = fit
    adapter._assemble_track = lambda _segments, output: output.write_bytes(
        _wav_bytes()
    )

    class Mux:
        returncode = 0
        stderr = ""

    adapter._mux_track = lambda *_args, **_kwargs: Mux()
    adapter._update_manifest = lambda *_args, **_kwargs: None

    stage_events = []
    adapter.dub_srt(
        subtitle,
        video,
        tmp_path,
        stage_callback=lambda stage, status, payload: stage_events.append(
            (stage, status, payload)
        ),
    )

    assert repair_calls == [1.20, 1.124]
    assert [(stage, status) for stage, status, _ in stage_events] == [
        ("dubbing", "started"),
        ("dubbing", "succeeded"),
        ("mix", "started"),
        ("mix", "succeeded"),
    ]
    receipt_path = next(
        (tmp_path / "minimax_tts_segments").glob("*.receipt.json")
    )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert len(receipt["rewrite_plans"]) == 2
    assert len(receipt["rewrite_generations"]) == 2


def test_krillin_plan_routes_tts_to_minimax(tmp_path: Path) -> None:
    from transfer_hub.adapters.krillinai import KrillinAIAdapter

    settings = _settings(tmp_path)
    adapter = KrillinAIAdapter(settings)
    plan = adapter.plan("https://youtube.test/video", tmp_path)

    tts = next(command for command in plan if command[0] == "minimax-http")
    assert "speech-2.8-hd" in tts
    assert any("--full" in command for command in plan)
    assert adapter.active_tts_protocol == "semantic-chunk-dubbing-v1"


def test_krillin_prepares_full_context_subtitle_for_dubbing(
    tmp_path: Path,
) -> None:
    from transfer_hub.adapters.krillinai import KrillinAIAdapter

    adapter = KrillinAIAdapter(_settings(tmp_path))
    prepared = tmp_path / "prepared.srt"
    prepared.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n自然中文。\n",
        encoding="utf-8",
    )
    workdir = tmp_path / "localization"

    def download_video(_source_url: str, target: Path) -> Path:
        target.mkdir(parents=True, exist_ok=True)
        video = target / "origin_video.mp4"
        video.write_bytes(b"video")
        return video

    adapter._download_origin_video = download_video
    result = adapter._prepare_contextual_caption(
        "https://youtube.test/video",
        workdir,
        prepared,
    )
    assert result["caption_source"] == "minimax_full_context"
    assert (workdir / "target_language_srt.srt").read_text(
        encoding="utf-8"
    ).endswith("自然中文。\n")
    assert (workdir / "bilingual_srt.srt").exists()


def test_krillin_production_run_rejects_missing_contextual_subtitle(
    tmp_path: Path,
) -> None:
    from transfer_hub.adapters.krillinai import KrillinAIAdapter

    adapter = KrillinAIAdapter(_settings(tmp_path))
    with pytest.raises(
        ValueError,
        match="requires a validated full-context subtitle",
    ):
        adapter.run(
            "https://youtube.test/video",
            tmp_path / "localization",
            dry_run=False,
        )
