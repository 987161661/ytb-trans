from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlparse

import httpx

from .contracts import SourceAudioAnalysis


class LocalAudioAnalysisClient:
    """Path-only client for the loopback analysis service; audio never leaves disk."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 900,
        client: httpx.Client | None = None,
    ) -> None:
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or parsed.hostname not in {
            "127.0.0.1",
            "localhost",
            "::1",
        }:
            raise ValueError("audio analysis service must use a loopback URL")
        self.base_url = base_url.rstrip("/")
        self.client = client or httpx.Client(
            base_url=self.base_url,
            timeout=timeout_seconds,
            trust_env=False,
        )

    def health(self) -> Mapping[str, Any]:
        response = self.client.get("/health")
        response.raise_for_status()
        return response.json()

    def diarize(self, audio_path: Path) -> SourceAudioAnalysis:
        resolved = self._audio_path(audio_path)
        body = self._post("/v1/diarize", {"audio_path": str(resolved)})
        body.setdefault("audio_sha256", self._sha256(resolved))
        return SourceAudioAnalysis.from_dict(body)

    def analyze_source(self, audio_path: Path) -> SourceAudioAnalysis:
        resolved = self._audio_path(audio_path)
        diarization = self.diarize(resolved)
        body = self._post(
            "/v1/analyze-prosody",
            {
                "audio_path": str(resolved),
                "turns": [
                    {
                        "speaker_id": turn.speaker_id,
                        "start_ms": turn.start_ms,
                        "end_ms": turn.end_ms,
                        "overlap": turn.overlap,
                    }
                    for turn in diarization.turns
                ],
            },
        )
        body.setdefault("speaker_limit", diarization.speaker_limit)
        body.setdefault(
            "speaker_limit_saturated",
            diarization.speaker_limit_saturated,
        )
        body.setdefault("turns", diarization.to_dict()["turns"])
        versions = dict(diarization.model_versions)
        versions.update(
            {
                str(key): str(value)
                for key, value in (body.get("model_versions") or {}).items()
            }
        )
        body["model_versions"] = versions
        body["audio_sha256"] = diarization.audio_sha256
        return SourceAudioAnalysis.from_dict(body)

    def validate_speech(
        self,
        audio_path: Path,
        expected_text: str,
    ) -> Mapping[str, Any]:
        resolved = self._audio_path(audio_path)
        return self._post(
            "/v1/validate-speech",
            {
                "audio_path": str(resolved),
                "expected_text": expected_text,
                "language": "zh",
            },
        )

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str = "zh",
    ) -> Mapping[str, Any]:
        resolved = self._audio_path(audio_path)
        return self._post(
            "/v1/transcribe",
            {
                "audio_path": str(resolved),
                "language": language,
            },
        )

    def release_models(self) -> Mapping[str, Any]:
        return self._post("/v1/release-models", {})

    def _post(
        self, path: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        response = self.client.post(path, json=dict(payload))
        response.raise_for_status()
        body = response.json()
        if not isinstance(body, dict):
            raise RuntimeError(f"analysis service returned invalid JSON for {path}")
        return body

    @staticmethod
    def _audio_path(path: Path) -> Path:
        resolved = path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"local analysis audio is missing: {resolved}")
        return resolved

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
