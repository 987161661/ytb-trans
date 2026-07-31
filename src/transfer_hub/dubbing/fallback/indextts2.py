from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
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
    synthesis_revision = "indextts2-post-tempo-v1"
    unmetered_local_provider = True

    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings
        self.ffmpeg = shutil.which("ffmpeg")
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
        output.parent.mkdir(parents=True, exist_ok=True)
        raw_path = self._raw_cache_path(output.parent, payload)
        raw_cache_hit = self._valid_wav(raw_path)
        raw_cache_source = "raw_cache" if raw_cache_hit else "provider"
        if not raw_cache_hit:
            legacy = self._recover_legacy_natural_audio(
                output.parent,
                request,
                reference,
            )
            if legacy is not None:
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                raw_temporary = raw_path.with_name(
                    f"{raw_path.stem}.{request.utterance_id}.legacy.part.wav"
                )
                shutil.copyfile(legacy, raw_temporary)
                raw_temporary.replace(raw_path)
                raw_cache_hit = True
                raw_cache_source = "validated_legacy_natural_audio"
        if not raw_cache_hit:
            response = self.client.post("/v1/audio/speech", json=payload)
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                detail = response.text.strip()[:1000]
                raise RuntimeError(
                    "IndexTTS2 gateway rejected "
                    f"{request.utterance_id} with HTTP "
                    f"{response.status_code}: {detail or '<empty response>'}"
                ) from exc
            content = response.content
            if not self._valid_wav_bytes(content):
                raise RuntimeError("IndexTTS2 returned an invalid WAV response")
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_temporary = raw_path.with_name(
                f"{raw_path.stem}.{request.utterance_id}.part.wav"
            )
            raw_temporary.write_bytes(content)
            raw_temporary.replace(raw_path)
        shutil.copyfile(raw_path, output)
        requested_speed = min(max(float(request.speed), 0.5), 2.0)
        if abs(requested_speed - 1.0) >= 0.0001:
            self._apply_post_tempo(output, requested_speed)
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
            "bytes": output.stat().st_size,
            "raw_cache_hit": raw_cache_hit,
            "raw_cache_path": str(raw_path),
            "raw_cache_source": raw_cache_source,
            "source_audio_uploaded": False,
            "synthetic_reference_verified": True,
            "requested_speed": requested_speed,
            "applied_speed": requested_speed,
            "speed_control": "provider-neutral-post-tempo",
            "synthesis_revision": self.synthesis_revision,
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

    def _raw_cache_path(
        self,
        provider_dir: Path,
        payload: Mapping[str, Any],
    ) -> Path:
        raw_hash = hashlib.sha256(
            json.dumps(
                {
                    "revision": "indextts2-raw-v1",
                    **dict(payload),
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        return provider_dir / "_raw" / f"{raw_hash}.wav"

    def _recover_legacy_natural_audio(
        self,
        provider_dir: Path,
        request: SynthesisRequest,
        reference: Path,
    ) -> Path | None:
        provider_root = provider_dir.resolve()
        expected_reference = reference.resolve()
        receipts = sorted(
            provider_dir.glob(f"{request.utterance_id}-*.json"),
            key=lambda path: path.stat().st_mtime_ns,
            reverse=True,
        )
        for receipt_path in receipts:
            try:
                receipt = json.loads(
                    receipt_path.read_text(encoding="utf-8")
                )
                utterance = receipt.get("utterance") or {}
                synthesis = receipt.get("synthesis") or {}
                validation = receipt.get("validation") or {}
                audio_path = Path(
                    str(synthesis.get("output") or "")
                ).resolve()
                audio_path.relative_to(provider_root)
                stored_reference = Path(
                    str(utterance.get("local_voice_ref") or "")
                ).resolve()
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                continue
            if (
                receipt.get("ok") is True
                and receipt.get("provider") == self.provider_name
                and receipt.get("model") == self.model_name
                and utterance.get("utterance_id") == request.utterance_id
                and utterance.get("spoken_text") == request.spoken_text
                and stored_reference == expected_reference
                and str(utterance.get("emotion") or "neutral")
                == request.emotion
                and validation.get("passed") is True
                and float(synthesis.get("applied_speed") or 0.0) == 1.0
                and not synthesis.get("synthesis_revision")
                and synthesis.get("source_audio_uploaded") is False
                and synthesis.get("synthetic_reference_verified") is True
                and self._valid_wav(audio_path)
            ):
                return audio_path
        return None

    @staticmethod
    def _valid_wav(path: Path) -> bool:
        try:
            content = path.read_bytes()
        except OSError:
            return False
        return IndexTTS2Provider._valid_wav_bytes(content)

    @staticmethod
    def _valid_wav_bytes(content: bytes) -> bool:
        return (
            len(content) >= 44
            and content[:4] == b"RIFF"
            and content[8:12] == b"WAVE"
        )

    def _apply_post_tempo(self, output: Path, speed: float) -> None:
        if not self.ffmpeg:
            raise FileNotFoundError(
                "ffmpeg is required for IndexTTS2 post-tempo"
            )
        temporary = output.with_suffix(".tempo.wav")
        try:
            result = subprocess.run(
                [
                    self.ffmpeg,
                    "-y",
                    "-i",
                    str(output),
                    "-filter:a",
                    f"atempo={speed:.6f}",
                    "-ac",
                    "1",
                    "-ar",
                    "24000",
                    "-c:a",
                    "pcm_s16le",
                    str(temporary),
                ],
                capture_output=True,
                text=True,
                timeout=180,
            )
            if result.returncode:
                raise RuntimeError(
                    "IndexTTS2 post-tempo failed: "
                    f"{result.stderr[-1500:]}"
                )
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)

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
