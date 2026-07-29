from __future__ import annotations

import hashlib
import json
import wave
from pathlib import Path
from typing import Any, Mapping

import httpx

from ...config import Settings
from ..contracts import SynthesisRequest, SynthesisResult
from ..wav import ensure_tail_margin


class IndexTTS2Provider:
    """Whole-video fallback provider using only pre-generated synthetic references."""

    provider_name = "indextts2"

    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings
        self.client = client or httpx.Client(
            base_url=settings.audio_cpp_base_url,
            timeout=settings.audio_cpp_timeout_seconds,
            trust_env=False,
        )

    @property
    def model_name(self) -> str:
        return self.settings.audio_cpp_model

    def preflight(self, voice_ids: tuple[str, ...]) -> Mapping[str, Any]:
        missing_refs = tuple(
            value for value in voice_ids if not Path(value).is_file()
        )
        invalid_refs = tuple(
            f"{value}: {error}"
            for value in voice_ids
            if Path(value).is_file()
            for error in [self._synthetic_reference_error(Path(value))]
            if error
        )
        try:
            health = self.client.get("/health")
            health.raise_for_status()
            models_response = self.client.get("/v1/models")
            models_response.raise_for_status()
            model_ids = tuple(
                str(item.get("id"))
                for item in models_response.json().get("data") or ()
                if isinstance(item, Mapping) and item.get("id")
            )
        except (httpx.HTTPError, ValueError) as exc:
            return {
                "available": False,
                "provider": self.provider_name,
                "model": self.model_name,
                "missing_voice_refs": missing_refs,
                "invalid_voice_refs": invalid_refs,
                "error": f"{type(exc).__name__}: {exc}",
            }
        return {
            "available": (
                self.model_name in model_ids
                and not missing_refs
                and not invalid_refs
            ),
            "provider": self.provider_name,
            "model": self.model_name,
            "models": model_ids,
            "missing_voice_refs": missing_refs,
            "invalid_voice_refs": invalid_refs,
            "source_audio_upload": False,
        }

    def synthesize_request(
        self,
        request: SynthesisRequest,
        output: Path,
    ) -> SynthesisResult:
        reference = self._verified_synthetic_reference(
            Path(request.local_voice_ref)
        )
        payload: dict[str, Any] = {
            "model": self.model_name,
            "input": request.spoken_text.strip(),
            "language": self.settings.audio_cpp_language,
            "voice_ref": str(reference),
            "response_format": "wav",
            "emotion": self._emotion(request.emotion),
            "emotion_strength": self._emotion_strength(request.emotion),
            # The installed IndexTTS2 release rejects `speed` as an unused
            # generation kwarg when it differs from 1.0. Timing is corrected
            # later by the provider-neutral scheduler/post-tempo stage.
            "speed": 1.0,
        }
        response = self.client.post("/v1/audio/speech", json=payload)
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail = response.text.strip()[:1000]
            raise RuntimeError(
                "IndexTTS2 gateway rejected "
                f"{request.utterance_id} with HTTP {response.status_code}: "
                f"{detail or '<empty response>'}"
            ) from exc
        content = response.content
        if (
            len(content) < 44
            or content[:4] != b"RIFF"
            or content[8:12] != b"WAVE"
        ):
            raise RuntimeError("IndexTTS2 returned an invalid WAV response")
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".part")
        temporary.write_bytes(content)
        temporary.replace(output)
        tail_padding = ensure_tail_margin(output, margin_ms=120)
        with wave.open(str(output), "rb") as handle:
            duration_ms = round(
                handle.getnframes() * 1000 / max(handle.getframerate(), 1)
            )
        receipt = {
            "ok": True,
            "provider": self.provider_name,
            "model": self.model_name,
            "utterance_id": request.utterance_id,
            "voice_ref": str(reference),
            "duration_ms": duration_ms,
            "bytes": len(content),
            "source_audio_uploaded": False,
            "synthetic_reference_verified": True,
            "requested_speed": float(request.speed),
            "applied_speed": 1.0,
            "speed_control": "provider-neutral-post-tempo",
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

    @staticmethod
    def _emotion(value: str) -> str:
        aliases = {
            "joy": "happy",
            "happiness": "happy",
            "anger": "angry",
            "sadness": "sad",
            "fear": "fearful",
            "surprise": "surprised",
        }
        normalized = value.strip().casefold() or "neutral"
        return aliases.get(normalized, normalized)

    @staticmethod
    def _emotion_strength(value: str) -> float:
        return 0.35 if not value or value.casefold() == "neutral" else 0.65

    @classmethod
    def _verified_synthetic_reference(cls, value: Path) -> Path:
        reference = value.expanduser().resolve()
        if not reference.is_file():
            raise FileNotFoundError(
                f"synthetic IndexTTS2 voice reference not found: {reference}"
            )
        error = cls._synthetic_reference_error(reference)
        if error:
            raise ValueError(
                f"IndexTTS2 voice reference failed provenance: {error}"
            )
        return reference

    @staticmethod
    def _synthetic_reference_error(reference: Path) -> str:
        manifest_path = reference.parent / "manifest.json"
        if not manifest_path.is_file():
            return f"missing {manifest_path}"
        try:
            manifest = json.loads(
                manifest_path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError) as exc:
            return f"invalid manifest: {exc}"
        if (
            manifest.get("source_audio_used") is not False
            or manifest.get("contains_real_person_embedding") is not False
        ):
            return "manifest does not prove synthetic non-biometric origin"
        entry = next(
            (
                item
                for item in (manifest.get("voices") or {}).values()
                if isinstance(item, Mapping)
                and Path(str(item.get("path") or "")).resolve()
                == reference.resolve()
            ),
            None,
        )
        if not entry:
            return "reference is not declared in manifest"
        digest = hashlib.sha256()
        with reference.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        if str(entry.get("sha256") or "") != digest.hexdigest():
            return "reference SHA-256 does not match manifest"
        return ""
