from __future__ import annotations

from pathlib import Path
import re
import time
from typing import Any

import httpx

from ..config import Settings
from .audio_cpp import (
    AudioCppTTSAdapter,
    DubbingChunk,
    SubtitleCue,
)
from .minimax import MiniMaxClient


TTS_ENDPOINTS = {
    "cn": "https://api.minimaxi.com/v1/t2a_v2",
    "global": "https://api.minimax.io/v1/t2a_v2",
}


def tts_endpoint_for(region: str) -> str:
    try:
        return TTS_ENDPOINTS[region.casefold()]
    except KeyError as exc:
        raise ValueError("MiniMax region must be 'cn' or 'global'") from exc


class MiniMaxTTSAdapter(AudioCppTTSAdapter):
    """MiniMax Speech 2.8 client reusing deterministic SRT timing/mux logic."""

    provider_name = "minimax-tts"
    segment_directory = "minimax_tts_segments"
    receipt_filename = "minimax_tts_receipt.json"
    dubbing_protocol = "semantic-chunk-dubbing-v1"

    def __init__(
        self,
        settings: Settings,
        client: httpx.Client | None = None,
        text_client: MiniMaxClient | None = None,
    ) -> None:
        self.settings = settings
        endpoint = tts_endpoint_for(settings.minimax_region)
        self.client = client or httpx.Client(
            headers={
                "Authorization": f"Bearer {settings.minimax_api_key}",
                "Content-Type": "application/json",
            },
            timeout=settings.minimax_tts_timeout_seconds,
            proxy=settings.network_https_proxy or None,
        )
        self.endpoint = endpoint
        self.text_client = text_client or MiniMaxClient(
            api_key=settings.minimax_api_key,
            region=settings.minimax_region,
            model=settings.minimax_model,
            timeout_seconds=settings.minimax_timeout_seconds,
            https_proxy=settings.network_https_proxy,
        )

    @property
    def model_name(self) -> str:
        return self.settings.minimax_tts_model

    @property
    def timeout_seconds(self) -> float:
        return self.settings.minimax_tts_timeout_seconds

    def status(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name,
            "model": self.model_name,
            "region": self.settings.minimax_region,
            "endpoint_host": httpx.URL(self.endpoint).host,
            "credential_configured": bool(self.settings.minimax_api_key),
            "available": bool(self.settings.minimax_api_key),
            "model_available": bool(self.settings.minimax_api_key),
            "dubbing_protocol": self.dubbing_protocol,
        }

    @property
    def dubbing_tempo_min(self) -> float:
        return self.settings.tts_tempo_min

    @property
    def dubbing_tempo_max(self) -> float:
        return self.settings.tts_tempo_max

    @property
    def dubbing_boundary_fade_seconds(self) -> float:
        return self.settings.tts_boundary_fade_ms / 1000

    def _cache_identity(self) -> dict[str, Any]:
        return {
            **super()._cache_identity(),
            "voice_id": self.settings.minimax_tts_voice_id,
            "speed": self.settings.minimax_tts_speed,
            "volume": self.settings.minimax_tts_volume,
            "pitch": self.settings.minimax_tts_pitch,
            "emotion": self.settings.minimax_tts_emotion,
            "pronunciations": self.settings.minimax_tts_pronunciations,
            "tempo_min": self.dubbing_tempo_min,
            "tempo_max": self.dubbing_tempo_max,
            "boundary_fade_ms": self.settings.tts_boundary_fade_ms,
        }

    def plan_dubbing_chunks(
        self, cues: list[SubtitleCue]
    ) -> list[DubbingChunk]:
        if not cues:
            return []
        minimum_ms = round(self.settings.tts_chunk_min_seconds * 1000)
        target_ms = round(self.settings.tts_chunk_target_seconds * 1000)
        maximum_ms = max(
            target_ms, round(self.settings.tts_chunk_max_seconds * 1000)
        )
        maximum_chars = self.settings.tts_chunk_max_chars
        gap_limit = self.settings.tts_chunk_gap_ms
        pending: list[SubtitleCue] = []
        chunks: list[DubbingChunk] = []

        def duration(values: list[SubtitleCue]) -> int:
            return values[-1].end_ms - values[0].start_ms

        def emit() -> None:
            if not pending:
                return
            chunks.append(
                DubbingChunk(
                    index=len(chunks) + 1,
                    start_ms=pending[0].start_ms,
                    end_ms=pending[-1].end_ms,
                    text=" ".join(cue.text.strip() for cue in pending),
                    cue_indices=tuple(cue.index for cue in pending),
                )
            )
            pending.clear()

        for cue in cues:
            if pending:
                gap_ms = max(cue.start_ms - pending[-1].end_ms, 0)
                projected_duration = cue.end_ms - pending[0].start_ms
                projected_chars = sum(len(item.text) for item in pending) + len(
                    cue.text
                )
                if (
                    gap_ms >= gap_limit
                    or projected_duration > maximum_ms
                    or projected_chars > maximum_chars
                ):
                    emit()
            pending.append(cue)
            current_duration = duration(pending)
            if current_duration >= maximum_ms:
                emit()
            elif (
                current_duration >= minimum_ms
                and self._ends_sentence(cue.text)
                and (current_duration >= target_ms or len(pending) >= 2)
            ):
                emit()
        emit()
        return chunks

    @staticmethod
    def _ends_sentence(text: str) -> bool:
        return bool(re.search(r"[。！？!?；;…][”’」』）)]?\s*$", text.strip()))

    def repair_overlong_chunk(
        self,
        text: str,
        *,
        required_tempo: float,
        maximum_tempo: float,
    ) -> str | None:
        target_ratio = min(maximum_tempo / required_tempo, 0.98)
        return self.text_client.shorten_dubbing_text(
            text,
            target_ratio=target_ratio,
        )

    def synthesize(self, text: str, output: Path) -> dict[str, Any]:
        cleaned = " ".join(text.split()).strip()
        if not cleaned:
            raise ValueError("MiniMax TTS input text is empty")
        if not self.settings.minimax_api_key:
            raise RuntimeError("MiniMax Token Plan credential is not configured")
        payload = {
            "model": self.model_name,
            "text": cleaned,
            "stream": False,
            "voice_setting": {
                "voice_id": self.settings.minimax_tts_voice_id,
                "speed": self.settings.minimax_tts_speed,
                "vol": self.settings.minimax_tts_volume,
                "pitch": self.settings.minimax_tts_pitch,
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
        if self.settings.minimax_tts_emotion:
            payload["voice_setting"]["emotion"] = (
                self.settings.minimax_tts_emotion
            )
        if self.settings.minimax_tts_pronunciations:
            payload["pronunciation_dict"] = {
                "tone": self.settings.minimax_tts_pronunciations
            }
        body: dict[str, Any] | None = None
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                response = self.client.post(
                    self.endpoint,
                    json=payload,
                    headers={
                        "Authorization": f"Bearer {self.settings.minimax_api_key}",
                        "Content-Type": "application/json",
                    },
                )
                response.raise_for_status()
                body = response.json()
                base_resp = body.get("base_resp") or {}
                if int(base_resp.get("status_code") or 0) != 0:
                    message = str(base_resp.get("status_msg") or "provider error")
                    if "rate limit" in message.casefold() and attempt < 2:
                        time.sleep(5 * (attempt + 1))
                        continue
                    raise RuntimeError(f"MiniMax TTS provider error: {message}")
                break
            except httpx.HTTPStatusError as exc:
                last_error = RuntimeError(
                    f"MiniMax TTS HTTP {exc.response.status_code}: request rejected"
                )
                if exc.response.status_code == 429 and attempt < 2:
                    time.sleep(5 * (attempt + 1))
                    continue
                raise last_error from exc
            except httpx.HTTPError as exc:
                last_error = RuntimeError(
                    f"MiniMax TTS network error: {type(exc).__name__}"
                )
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))
                    continue
                raise last_error from exc
            except ValueError as exc:
                raise RuntimeError("MiniMax TTS returned non-JSON content") from exc
        if body is None:
            raise last_error or RuntimeError("MiniMax TTS request ended without a response")
        encoded = (body.get("data") or {}).get("audio")
        if not isinstance(encoded, str) or not encoded:
            raise RuntimeError("MiniMax TTS response has no audio data")
        try:
            content = bytes.fromhex(encoded)
        except ValueError as exc:
            raise RuntimeError("MiniMax TTS returned invalid hex audio") from exc
        if len(content) < 44 or content[:4] != b"RIFF" or content[8:12] != b"WAVE":
            raise RuntimeError("MiniMax TTS returned an invalid WAV response")

        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".part")
        temporary.write_bytes(content)
        temporary.replace(output)
        extra = body.get("extra_info") or {}
        return {
            "ok": True,
            "provider": self.provider_name,
            "model": self.model_name,
            "voice_id": self.settings.minimax_tts_voice_id,
            "characters": int(extra.get("usage_characters") or len(cleaned)),
            "duration_ms": int(extra.get("audio_length") or 0),
            "bytes": len(content),
            "trace_id": body.get("trace_id"),
            "provider_subtitle": (body.get("data") or {}).get("subtitle_file"),
            "output": str(output),
        }
