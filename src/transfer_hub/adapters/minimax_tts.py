from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Mapping

import httpx

from ..config import Settings
from ..dubbing import (
    PROTOCOL,
    SynthesisRequest,
    SynthesisResult,
)
from ..dubbing.wav import ensure_tail_margin


TTS_ENDPOINTS = {
    "cn": "https://api.minimaxi.com/v1/t2a_v2",
    "global": "https://api.minimax.io/v1/t2a_v2",
}
VOICE_ENDPOINTS = {
    "cn": "https://api.minimaxi.com/v1/get_voice",
    "global": "https://api.minimax.io/v1/get_voice",
}


class MiniMaxTTSTransientError(RuntimeError):
    pass


def tts_endpoint_for(region: str) -> str:
    try:
        return TTS_ENDPOINTS[region.casefold()]
    except KeyError as exc:
        raise ValueError("MiniMax region must be 'cn' or 'global'") from exc


def voice_endpoint_for(region: str) -> str:
    try:
        return VOICE_ENDPOINTS[region.casefold()]
    except KeyError as exc:
        raise ValueError("MiniMax region must be 'cn' or 'global'") from exc


class MiniMaxTTSAdapter:
    """MiniMax Speech 2.8 provider for the neutral dubbing V2 contract."""

    SAMPLE_RATE = 24000
    CHANNELS = 1
    provider_name = "minimax-speech-2.8"
    dubbing_protocol = PROTOCOL

    def __init__(
        self,
        settings: Settings,
        client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings
        self.endpoint = tts_endpoint_for(settings.minimax_region)
        self.voice_endpoint = voice_endpoint_for(settings.minimax_region)
        self._client_injected = client is not None
        self.client = client or httpx.Client(
            headers={
                "Authorization": f"Bearer {settings.minimax_api_key}",
                "Content-Type": "application/json",
            },
            timeout=settings.minimax_tts_timeout_seconds,
            proxy=settings.network_https_proxy or None,
        )

    @property
    def model_name(self) -> str:
        return self.settings.minimax_tts_model

    def status(self) -> dict[str, Any]:
        configured = bool(self.settings.minimax_api_key)
        return {
            "provider": self.provider_name,
            "model": self.model_name,
            "region": self.settings.minimax_region,
            "endpoint_host": httpx.URL(self.endpoint).host,
            "credential_configured": configured,
            "available": configured,
            "model_available": configured,
            "dubbing_protocol": self.dubbing_protocol,
            "source_audio_upload": False,
        }

    def available_system_voices(self) -> tuple[str, ...]:
        if not self.settings.minimax_api_key:
            raise RuntimeError("MiniMax Token Plan credential is not configured")
        body = self._post_json(
            self.voice_endpoint,
            {"voice_type": "system"},
            attempts=self.settings.minimax_max_transient_attempts,
        )
        voices = tuple(
            str(item.get("voice_id"))
            for item in body.get("system_voice") or ()
            if isinstance(item, Mapping) and item.get("voice_id")
        )
        if not voices:
            raise RuntimeError("MiniMax returned no usable system voices")
        return voices

    def preflight(self, voice_ids: tuple[str, ...]) -> Mapping[str, Any]:
        if not self.settings.minimax_api_key:
            return {
                "available": False,
                "provider": self.provider_name,
                "model": self.model_name,
                "error": "credential_not_configured",
            }
        try:
            available = self.available_system_voices()
        except MiniMaxTTSTransientError as exc:
            return {
                "available": False,
                "retryable": True,
                "provider": self.provider_name,
                "model": self.model_name,
                "error": f"{type(exc).__name__}: {exc}",
            }
        except (httpx.HTTPError, RuntimeError, ValueError) as exc:
            return {
                "available": False,
                "retryable": False,
                "provider": self.provider_name,
                "model": self.model_name,
                "error": f"{type(exc).__name__}: {exc}",
            }
        missing = tuple(voice for voice in voice_ids if voice not in available)
        return {
            "available": not missing,
            "provider": self.provider_name,
            "model": self.model_name,
            "available_voice_ids": available,
            "missing_voice_ids": missing,
            "source_audio_upload": False,
        }

    def synthesize(self, text: str, output: Path) -> dict[str, Any]:
        """Compatibility probe; production uses synthesize_request."""

        result = self.synthesize_request(
            SynthesisRequest(
                utterance_id="probe",
                spoken_text=text,
                voice_id=self.settings.minimax_tts_voice_id,
                speed=self.settings.minimax_tts_speed,
                pitch=self.settings.minimax_tts_pitch,
                volume=self.settings.minimax_tts_volume,
                emotion=self.settings.minimax_tts_emotion or "neutral",
            ),
            output,
        )
        return dict(result.receipt)

    def synthesize_request(
        self,
        request: SynthesisRequest,
        output: Path,
    ) -> SynthesisResult:
        cleaned = request.spoken_text.strip()
        if not cleaned:
            raise ValueError("MiniMax TTS input text is empty")
        if not self.settings.minimax_api_key:
            raise RuntimeError("MiniMax Token Plan credential is not configured")
        provider_text = cleaned + "".join(
            f"({self._sound_tag(tag)})"
            for tag in request.sound_tags
            if self._sound_tag(tag)
        )
        payload: dict[str, Any] = {
            "model": self.model_name,
            "text": provider_text,
            "stream": False,
            "voice_setting": {
                "voice_id": request.voice_id,
                "speed": min(max(float(request.speed), 0.5), 2.0),
                "vol": min(max(float(request.volume), 0.1), 10.0),
                "pitch": min(max(int(request.pitch), -12), 12),
            },
            "audio_setting": {
                "sample_rate": self.SAMPLE_RATE,
                "bitrate": 128000,
                "format": "wav",
                "channel": self.CHANNELS,
            },
            "language_boost": "Chinese",
            "subtitle_enable": True,
            "subtitle_type": "word",
            "output_format": "hex",
        }
        if self.settings.minimax_tts_pronunciations:
            payload["pronunciation_dict"] = {
                "tone": self.settings.minimax_tts_pronunciations
            }
        body = self._post_json(
            self.endpoint,
            payload,
            attempts=self.settings.minimax_max_transient_attempts,
        )
        encoded = (body.get("data") or {}).get("audio")
        if not isinstance(encoded, str) or not encoded:
            raise RuntimeError("MiniMax TTS response has no audio data")
        try:
            content = bytes.fromhex(encoded)
        except ValueError as exc:
            raise RuntimeError("MiniMax TTS returned invalid hex audio") from exc
        self._validate_wav_bytes(content)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".part")
        temporary.write_bytes(content)
        temporary.replace(output)
        tail_padding = ensure_tail_margin(output, margin_ms=120)
        duration_ms = self._wav_duration_ms(output)
        extra = body.get("extra_info") or {}
        receipt = {
            "ok": True,
            "provider": self.provider_name,
            "model": self.model_name,
            "voice_id": request.voice_id,
            "utterance_id": request.utterance_id,
            "characters": int(extra.get("usage_characters") or len(cleaned)),
            "duration_ms": duration_ms,
            "bytes": len(content),
            "trace_id": body.get("trace_id"),
            "provider_subtitle": (body.get("data") or {}).get("subtitle_file"),
            "source_audio_uploaded": False,
            "emotion_transport": "prosody_controls_and_sound_tags",
            "tail_padding": tail_padding,
            "output": str(output),
        }
        return SynthesisResult(
            output=output,
            duration_ms=duration_ms,
            provider=self.provider_name,
            model=self.model_name,
            receipt=receipt,
        )

    def _post_json(
        self,
        endpoint: str,
        payload: Mapping[str, Any],
        *,
        attempts: int,
    ) -> dict[str, Any]:
        if (
            not self._client_injected
            and sys.platform == "win32"
            and shutil.which("curl.exe")
        ):
            return self._curl_post_json(endpoint, payload)
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                response = self.client.post(
                    endpoint,
                    json=dict(payload),
                    headers={
                        "Authorization": f"Bearer {self.settings.minimax_api_key}",
                        "Content-Type": "application/json",
                    },
                )
                response.raise_for_status()
                body = response.json()
                base_resp = body.get("base_resp") or {}
                if int(base_resp.get("status_code") or 0) != 0:
                    message = str(
                        base_resp.get("status_msg") or "provider error"
                    )
                    if "rate limit" in message.casefold():
                        if attempt + 1 < attempts:
                            time.sleep(5 * (attempt + 1))
                            continue
                        raise MiniMaxTTSTransientError(
                            f"MiniMax TTS provider error: {message}"
                        )
                    raise RuntimeError(
                        f"MiniMax TTS provider error: {message}"
                    )
                return body
            except httpx.HTTPStatusError as exc:
                error_type = (
                    MiniMaxTTSTransientError
                    if exc.response.status_code == 429
                    or exc.response.status_code >= 500
                    else RuntimeError
                )
                last_error = error_type(
                    f"MiniMax TTS HTTP {exc.response.status_code}: request rejected"
                )
                if (
                    exc.response.status_code == 429
                    or exc.response.status_code >= 500
                ) and attempt + 1 < attempts:
                    retry_after = exc.response.headers.get("Retry-After")
                    delay = self._retry_after_seconds(
                        retry_after,
                        fallback=5.0 * (attempt + 1),
                    )
                    time.sleep(delay)
                    continue
                raise last_error from exc
            except httpx.HTTPError as exc:
                last_error = MiniMaxTTSTransientError(
                    f"MiniMax TTS network error: {type(exc).__name__}"
                )
                if attempt + 1 < attempts:
                    time.sleep(2 * (attempt + 1))
                    continue
                raise last_error from exc
            except ValueError as exc:
                raise RuntimeError(
                    "MiniMax TTS returned non-JSON content"
                ) from exc
        raise last_error or RuntimeError(
            "MiniMax TTS request ended without a response"
        )

    def _curl_post_json(
        self,
        endpoint: str,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        curl = shutil.which("curl.exe")
        if not curl:
            raise MiniMaxTTSTransientError("MiniMax TTS curl.exe is unavailable")
        timeout = max(1, int(self.settings.minimax_tts_timeout_seconds))
        status_marker = "__MINIMAX_TTS_HTTP_STATUS__:"
        config_lines = [
            "silent",
            "show-error",
            'request = "POST"',
            f'url = "{endpoint}"',
            f'connect-timeout = "{max(1, min(timeout, 30))}"',
            f'max-time = "{timeout}"',
            f'retry = "{max(0, self.settings.minimax_max_transient_attempts - 1)}"',
            "retry-all-errors",
            'retry-delay = "2"',
            f'retry-max-time = "{max(1, min(timeout, 120))}"',
            'header = "Content-Type: application/json"',
            (
                'header = "Authorization: Bearer '
                f'{self.settings.minimax_api_key}"'
            ),
            f'write-out = "\\n{status_marker}%{{http_code}}"',
        ]
        if self.settings.network_https_proxy:
            config_lines.append(
                f'proxy = "{self.settings.network_https_proxy}"'
            )
        config_path = ""
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                prefix="minimax-tts-curl-",
                suffix=".conf",
                delete=False,
            ) as handle:
                handle.write("\n".join(config_lines))
                config_path = handle.name
            creationflags = (
                subprocess.CREATE_NO_WINDOW
                if sys.platform == "win32"
                and hasattr(subprocess, "CREATE_NO_WINDOW")
                else 0
            )
            result = subprocess.run(
                [curl, "--config", config_path, "--data-binary", "@-"],
                input=json.dumps(dict(payload), ensure_ascii=False),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout + 10,
                creationflags=creationflags,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise MiniMaxTTSTransientError(
                "MiniMax TTS curl transport failed: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        finally:
            if config_path:
                try:
                    os.unlink(config_path)
                except OSError:
                    pass
        if result.returncode != 0:
            raise MiniMaxTTSTransientError(
                f"MiniMax TTS curl transport exited {result.returncode}: "
                f"{result.stderr[-500:]}"
            )
        marker_index = result.stdout.rfind(status_marker)
        if marker_index < 0:
            raise MiniMaxTTSTransientError(
                "MiniMax TTS curl transport returned no HTTP status"
            )
        raw_body = result.stdout[:marker_index].rstrip()
        try:
            status_code = int(
                result.stdout[marker_index + len(status_marker) :].strip()
            )
        except ValueError as exc:
            raise MiniMaxTTSTransientError(
                "MiniMax TTS curl transport returned an invalid HTTP status"
            ) from exc
        try:
            body = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "MiniMax TTS returned non-JSON content"
            ) from exc
        if not 200 <= status_code < 300:
            error_type = (
                MiniMaxTTSTransientError
                if status_code == 429 or status_code >= 500
                else RuntimeError
            )
            raise error_type(
                f"MiniMax TTS HTTP {status_code}: request rejected"
            )
        base_resp = body.get("base_resp") or {}
        if int(base_resp.get("status_code") or 0) != 0:
            message = str(base_resp.get("status_msg") or "provider error")
            error_type = (
                MiniMaxTTSTransientError
                if "rate limit" in message.casefold()
                else RuntimeError
            )
            raise error_type(f"MiniMax TTS provider error: {message}")
        return body

    @staticmethod
    def _retry_after_seconds(
        value: str | None,
        *,
        fallback: float,
    ) -> float:
        if value:
            try:
                return min(max(float(value), 0.0), 120.0)
            except ValueError:
                try:
                    target = parsedate_to_datetime(value)
                    if target.tzinfo is None:
                        target = target.replace(tzinfo=timezone.utc)
                    return min(
                        max(
                            (
                                target
                                - datetime.now(timezone.utc)
                            ).total_seconds(),
                            0.0,
                        ),
                        120.0,
                    )
                except (TypeError, ValueError, OverflowError):
                    pass
        return fallback

    @staticmethod
    def _sound_tag(value: str) -> str:
        aliases = {
            "laugh": "laughs",
            "laughter": "laughs",
            "laughs": "laughs",
            "cry": "crying",
            "cough": "coughs",
            "sneeze": "sneezes",
            "breathing": "breath",
            "inhale": "inhale",
            "sigh": "sighs",
            "sighing": "sighs",
            "gasp": "gasps",
            "sniff": "sniffs",
            "groan": "groans",
            "whistle": "whistles",
            "clear_throat": "clear-throat",
            "lip_smacking": "lip-smacking",
        }
        normalized = value.strip().casefold().replace(" ", "_")
        supported = {
            "laughs",
            "chuckle",
            "coughs",
            "clear-throat",
            "groans",
            "breath",
            "pant",
            "inhale",
            "exhale",
            "gasps",
            "sniffs",
            "sighs",
            "snorts",
            "burps",
            "lip-smacking",
            "humming",
            "hissing",
            "emm",
            "whistles",
            "sneezes",
            "crying",
            "applause",
        }
        tag = aliases.get(normalized, normalized)
        return tag if tag in supported else ""

    @staticmethod
    def _validate_wav_bytes(content: bytes) -> None:
        if (
            len(content) < 44
            or content[:4] != b"RIFF"
            or content[8:12] != b"WAVE"
        ):
            raise RuntimeError("MiniMax TTS returned an invalid WAV response")

    @staticmethod
    def _wav_duration_ms(path: Path) -> int:
        with wave.open(str(path), "rb") as handle:
            return round(
                handle.getnframes() * 1000 / max(handle.getframerate(), 1)
            )
