from __future__ import annotations

import json
import os
import wave
from io import BytesIO
from pathlib import Path

import httpx
import pytest

from transfer_hub.adapters import minimax
from transfer_hub.adapters.minimax import MiniMaxClient
from transfer_hub.adapters import minimax_tts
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
    monkeypatch.setattr(minimax.sys, "platform", "linux")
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
    monkeypatch.setattr(minimax.sys, "platform", "linux")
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


def test_minimax_stream_falls_back_to_windows_curl_after_openssl_eof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Client:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        @staticmethod
        def stream(*_args, **_kwargs):
            raise httpx.ConnectError(
                "[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred"
            )

    monkeypatch.setattr(minimax.httpx, "Client", Client)
    monkeypatch.setattr(minimax.sys, "platform", "win32")
    monkeypatch.setattr(minimax.shutil, "which", lambda name: "curl.exe")
    client = MiniMaxClient(api_key="configured-secret", region="cn")
    observed = {}

    def curl_transport(endpoint, headers, payload, timeout):
        observed.update(
            endpoint=endpoint,
            headers=headers,
            payload=payload,
            timeout=timeout,
        )
        return {
            "choices": [{"message": {"content": "OK"}}],
            "base_resp": {"status_code": 0},
        }

    monkeypatch.setattr(client, "_curl_stream_transport", curl_transport)

    result = client._complete(
        [{"role": "user", "content": "OK"}],
        max_completion_tokens=256,
        temperature=0.01,
        stream=True,
        max_attempts=1,
    )

    assert result == "OK"
    assert observed["endpoint"] == client.stream_endpoint
    assert observed["payload"]["stream"] is True


def test_minimax_windows_stream_prefers_curl_before_httpx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(minimax.sys, "platform", "win32")
    monkeypatch.setattr(minimax.shutil, "which", lambda name: "curl.exe")

    class Client:
        def __init__(self, **_kwargs):
            raise AssertionError("Windows stream must not start with OpenSSL")

    monkeypatch.setattr(minimax.httpx, "Client", Client)
    client = MiniMaxClient(api_key="configured-secret", region="cn")
    monkeypatch.setattr(
        client,
        "_curl_stream_transport",
        lambda *_args: {
            "choices": [{"message": {"content": "OK"}}],
            "base_resp": {"status_code": 0},
        },
    )

    result = client._complete(
        [{"role": "user", "content": "OK"}],
        max_completion_tokens=256,
        temperature=0.01,
        stream=True,
        max_attempts=1,
    )

    assert result == "OK"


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


def test_minimax_tts_windows_prefers_curl_before_httpx(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    adapter = MiniMaxTTSAdapter(settings)
    observed: dict = {}
    monkeypatch.setattr(minimax_tts.sys, "platform", "win32")
    monkeypatch.setattr(
        minimax_tts.shutil,
        "which",
        lambda name: "C:/Windows/System32/curl.exe",
    )

    def curl_post(endpoint, payload):
        observed.update(endpoint=endpoint, payload=payload)
        return {
            "system_voice": [{"voice_id": settings.minimax_tts_voice_id}],
            "base_resp": {"status_code": 0},
        }

    monkeypatch.setattr(adapter, "_curl_post_json", curl_post)

    def httpx_post(*_args, **_kwargs):
        raise AssertionError("Windows production TTS must not start with OpenSSL")

    monkeypatch.setattr(adapter.client, "post", httpx_post)

    assert adapter.available_system_voices() == (
        settings.minimax_tts_voice_id,
    )
    assert observed["endpoint"] == adapter.voice_endpoint
    assert observed["payload"] == {"voice_type": "system"}


def test_minimax_tts_injected_client_remains_authoritative_on_windows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(minimax_tts.sys, "platform", "win32")
    monkeypatch.setattr(
        minimax_tts.shutil,
        "which",
        lambda name: "C:/Windows/System32/curl.exe",
    )
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(
                200,
                json={
                    "system_voice": [{"voice_id": "male-qn-qingse"}],
                    "base_resp": {"status_code": 0},
                },
            )
        )
    )
    adapter = MiniMaxTTSAdapter(_settings(tmp_path), client=client)

    monkeypatch.setattr(
        adapter,
        "_curl_post_json",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("injected test client must remain authoritative")
        ),
    )

    assert adapter.available_system_voices() == ("male-qn-qingse",)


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
    assert output.read_bytes()[:4] == b"RIFF"
    with wave.open(str(output), "rb") as generated:
        assert generated.getnframes() >= round(0.01 * 24000)
    assert result["trace_id"] == "trace-test"


def test_minimax_adapter_has_no_legacy_chunk_or_dub_production_path(
    tmp_path: Path,
) -> None:
    adapter = MiniMaxTTSAdapter(_settings(tmp_path))

    assert not hasattr(adapter, "plan_dubbing_chunks")
    assert not hasattr(adapter, "repair_overlong_chunk")
    assert not hasattr(adapter, "dub_srt")


def test_krillin_plan_routes_tts_to_minimax(tmp_path: Path) -> None:
    from transfer_hub.adapters.krillinai import KrillinAIAdapter

    settings = _settings(tmp_path)
    adapter = KrillinAIAdapter(settings)
    plan = adapter.plan("https://youtube.test/video", tmp_path)

    tts = next(command for command in plan if command[0] == "dubbing-v2")
    assert "minimax-speech-2.8" in tts
    assert "indextts2" in tts
    assert any("--full" in command for command in plan)
    assert adapter.active_tts_protocol == "speaker-aware-elastic-dubbing-v2"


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
    master = json.loads(
        (workdir / "chinese_master_script.json").read_text(encoding="utf-8")
    )
    assert master["semantic_rewrite_allowed"] is False
    assert master["cues"][0]["text"] in (
        workdir / "target_language_srt.srt"
    ).read_text(encoding="utf-8")


def test_production_uses_frozen_master_text_instead_of_model_rewriting(
    tmp_path: Path,
) -> None:
    from transfer_hub.dubbing.spoken_text import (
        IdentitySpokenTextPlanner,
        MiniMaxSpokenTextPlanner,
    )
    from transfer_hub.service import TransferService

    service = TransferService(_settings(tmp_path))

    assert isinstance(
        service.krillin.dubbing_v2.spoken_text_planner,
        IdentitySpokenTextPlanner,
    )
    assert isinstance(
        service.krillin.voxcpm_dubbing.spoken_text_planner,
        MiniMaxSpokenTextPlanner,
    )


def test_native_localization_deterministically_selects_prepared_subtitle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from transfer_hub.adapters import krillinai as krillin_module
    from transfer_hub.adapters.krillinai import KrillinAIAdapter

    executable = tmp_path / "krillinai-cli.exe"
    executable.write_bytes(b"synthetic executable")
    configured = Settings(
        **{
            **_settings(tmp_path).__dict__,
            "krillin_executable": executable,
            "krillin_repo": tmp_path,
        }
    )
    adapter = KrillinAIAdapter(configured)
    adapter._yt_dlp_executable = lambda: "yt-dlp"
    workdir = tmp_path / "localization"
    workdir.mkdir()
    (workdir / "origin_video.mp4").write_bytes(b"native video")
    prepared = tmp_path / "minimax-reviewed.srt"
    prepared.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nMiniMax全文审校字幕。\n",
        encoding="utf-8",
    )
    stale_official = workdir / "native_target_subtitle.zh-TW.srt"
    stale_official.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n旧官方字幕。\n",
        encoding="utf-8",
    )
    future_ns = prepared.stat().st_mtime_ns + 10_000_000_000
    os.utime(stale_official, ns=(future_ns, future_ns))

    class Completed:
        returncode = 0
        stdout = '{"ok": true}\n'
        stderr = ""

    monkeypatch.setattr(
        krillin_module.subprocess,
        "run",
        lambda *_args, **_kwargs: Completed(),
    )

    result = adapter.run_native_localization(
        "https://youtube.test/video",
        workdir,
        {
            "mode": "native_audio_official_subtitle",
            "audio_language": "zh-CN",
            "subtitle_language": "zh-TW",
            "audio_format_id": "audio-zh",
            "video_format_id": "video-1080",
        },
        prepared_subtitle=prepared,
        dry_run=False,
    )

    selected = Path(result["artifacts"]["native_target_subtitle"])
    target = Path(result["artifacts"]["target_subtitle"])
    assert selected.name == "native_target_subtitle.asr.srt"
    assert "MiniMax全文审校字幕。" in selected.read_text(encoding="utf-8")
    assert "MiniMax全文审校字幕。" in target.read_text(encoding="utf-8")
    assert "旧官方字幕。" not in target.read_text(encoding="utf-8")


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
