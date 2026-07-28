from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import wave
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx

from ..config import Settings


DubbingStageCallback = Callable[[str, str, dict[str, Any]], None]


@dataclass(frozen=True)
class SubtitleCue:
    index: int
    start_ms: int
    end_ms: int
    text: str


@dataclass(frozen=True)
class DubbingChunk:
    index: int
    start_ms: int
    end_ms: int
    text: str
    cue_indices: tuple[int, ...]


class DubbingTimingError(RuntimeError):
    def __init__(self, required_tempo: float, maximum_tempo: float):
        self.required_tempo = required_tempo
        self.maximum_tempo = maximum_tempo
        super().__init__(
            "generated speech exceeds the chunk timing budget: "
            f"requires {required_tempo:.3f}x tempo, maximum is "
            f"{maximum_tempo:.3f}x"
        )


class AudioCppTTSAdapter:
    """OpenAI-compatible IndexTTS2 client plus deterministic SRT alignment."""

    SAMPLE_RATE = 24000
    CHANNELS = 1
    SAMPLE_WIDTH = 2
    provider_name = "audio.cpp"
    segment_directory = "index_tts2_segments"
    receipt_filename = "index_tts2_receipt.json"
    dubbing_protocol = "cue-by-cue-v1"

    def __init__(
        self, settings: Settings, client: httpx.Client | None = None
    ) -> None:
        self.settings = settings
        self.client = client or httpx.Client(
            base_url=settings.audio_cpp_base_url,
            timeout=settings.audio_cpp_timeout_seconds,
            trust_env=False,
        )

    def status(self) -> dict[str, Any]:
        configured = {
            "provider": "audio.cpp",
            "model": self.settings.audio_cpp_model,
            "base_url": self.settings.audio_cpp_base_url,
            "voice_ref_exists": self.settings.audio_cpp_voice_ref.is_file(),
        }
        try:
            status_timeout = min(self.settings.audio_cpp_timeout_seconds, 2.0)
            health = self.client.get("/health", timeout=status_timeout)
            health.raise_for_status()
            models_response = self.client.get("/v1/models", timeout=status_timeout)
            models_response.raise_for_status()
            models = models_response.json().get("data", [])
            model_ids = [
                str(item.get("id"))
                for item in models
                if isinstance(item, dict) and item.get("id")
            ]
            return {
                **configured,
                "available": True,
                "model_available": self.settings.audio_cpp_model in model_ids,
                "models": model_ids,
                "health": health.json(),
            }
        except (httpx.HTTPError, ValueError) as exc:
            return {
                **configured,
                "available": False,
                "model_available": False,
                "models": [],
                "error": f"{type(exc).__name__}: {exc}",
            }

    @property
    def model_name(self) -> str:
        return self.settings.audio_cpp_model

    @property
    def timeout_seconds(self) -> float:
        return self.settings.audio_cpp_timeout_seconds

    def synthesize(self, text: str, output: Path) -> dict[str, Any]:
        cleaned = " ".join(text.split()).strip()
        if not cleaned:
            raise ValueError("IndexTTS2 input text is empty")
        if not self.settings.audio_cpp_voice_ref.is_file():
            raise FileNotFoundError(
                f"IndexTTS2 voice reference not found: {self.settings.audio_cpp_voice_ref}"
            )
        payload: dict[str, Any] = {
            "model": self.settings.audio_cpp_model,
            "input": cleaned,
            "language": self.settings.audio_cpp_language,
            "voice_ref": str(self.settings.audio_cpp_voice_ref),
            "response_format": "wav",
        }
        if self.settings.audio_cpp_reference_text:
            payload["reference_text"] = self.settings.audio_cpp_reference_text
        response = self.client.post("/v1/audio/speech", json=payload)
        response.raise_for_status()
        content = response.content
        if len(content) < 44 or content[:4] != b"RIFF" or content[8:12] != b"WAVE":
            raise RuntimeError("audio.cpp returned an invalid WAV response")
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".part")
        temporary.write_bytes(content)
        temporary.replace(output)
        return {
            "ok": True,
            "model": self.settings.audio_cpp_model,
            "characters": len(cleaned),
            "bytes": len(content),
            "output": str(output),
        }

    def dub_srt(
        self,
        srt_path: Path,
        video_path: Path,
        workdir: Path,
        *,
        background_audio: Path | None = None,
        stage_callback: DubbingStageCallback | None = None,
    ) -> dict[str, Any]:
        cues = self.parse_srt(srt_path.read_text(encoding="utf-8-sig"))
        if not cues:
            raise ValueError(f"no usable subtitle cues in {srt_path}")
        chunks = self.plan_dubbing_chunks(cues)
        if not chunks:
            raise ValueError(f"no usable dubbing chunks in {srt_path}")
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise FileNotFoundError("ffmpeg is required for IndexTTS2 alignment")

        if stage_callback:
            stage_callback(
                "dubbing",
                "started",
                {"provider": self.provider_name, "chunk_count": len(chunks)},
            )
        segment_dir = workdir / self.segment_directory
        segment_dir.mkdir(parents=True, exist_ok=True)
        chunk_plan_path = workdir / "dubbing_chunk_plan.json"
        chunk_plan_path.write_text(
            json.dumps(
                {
                    "protocol": self.dubbing_protocol,
                    "source_srt": str(srt_path),
                    "source_srt_sha256": hashlib.sha256(
                        srt_path.read_bytes()
                    ).hexdigest(),
                    "cue_count": len(cues),
                    "chunk_count": len(chunks),
                    "chunks": [
                        {
                            "chunk": chunk.index,
                            "cue_indices": list(chunk.cue_indices),
                            "start_ms": chunk.start_ms,
                            "end_ms": chunk.end_ms,
                            "slot_duration_ms": chunk.end_ms - chunk.start_ms,
                            "text": chunk.text,
                            "input_hash": self._chunk_input_hash(chunk),
                        }
                        for chunk in chunks
                    ],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        normalized: list[tuple[DubbingChunk, Path]] = []
        segment_receipts = []
        for chunk in chunks:
            input_hash = self._chunk_input_hash(chunk)
            cue_span = (
                f"{chunk.cue_indices[0]:05d}-{chunk.cue_indices[-1]:05d}"
            )
            stem = f"{chunk.index:04d}-{cue_span}-{input_hash[:12]}"
            raw_path = segment_dir / f"{stem}.raw.wav"
            fitted_path = segment_dir / f"{stem}.wav"
            segment_receipt_path = segment_dir / f"{stem}.receipt.json"
            slot_seconds = max((chunk.end_ms - chunk.start_ms) / 1000, 0.1)
            cache_level = ""
            cached_receipt = self._cached_chunk_receipt(
                segment_receipt_path, fitted_path, input_hash
            )
            if cached_receipt is not None:
                receipt = cached_receipt
                cache_level = "aligned_segment"
            else:
                if self._usable_wav(raw_path):
                    receipt = {
                        "ok": True,
                        "provider": self.provider_name,
                        "model": self.model_name,
                        "output": str(raw_path),
                    }
                    cache_level = "raw_segment"
                else:
                    receipt = self.synthesize(chunk.text, raw_path)
                rewritten_text = None
                rewrite_receipt = None
                rewrite_plan_path: Path | None = None
                rewrite_generations: list[dict[str, Any]] = []
                rewrite_plan_paths: list[str] = []
                try:
                    fit = self._fit_segment(
                        ffmpeg,
                        raw_path,
                        fitted_path,
                        slot_seconds,
                        tempo_min=self.dubbing_tempo_min,
                        tempo_max=self.dubbing_tempo_max,
                        boundary_fade_seconds=self.dubbing_boundary_fade_seconds,
                    )
                except DubbingTimingError as exc:
                    rewrite_plan_path = segment_dir / f"{stem}.rewrite.json"
                    rewritten_text = self._cached_rewrite_text(
                        rewrite_plan_path, input_hash
                    )
                    if rewritten_text is None:
                        try:
                            rewritten_text = self.repair_overlong_chunk(
                                chunk.text,
                                required_tempo=exc.required_tempo,
                                maximum_tempo=exc.maximum_tempo,
                            )
                        except Exception as rewrite_exc:
                            failure = {
                                "ok": False,
                                "status": "failed",
                                "provider": self.provider_name,
                                "model": self.model_name,
                                "protocol": self.dubbing_protocol,
                                "stage": "rewrite_overlong_chunk",
                                "input_hash": input_hash,
                                "chunk": chunk.index,
                                "cue_indices": list(chunk.cue_indices),
                                "start_ms": chunk.start_ms,
                                "end_ms": chunk.end_ms,
                                "raw_audio": str(raw_path),
                                "required_tempo": exc.required_tempo,
                                "maximum_tempo": exc.maximum_tempo,
                                "error_type": type(rewrite_exc).__name__,
                                "error": str(rewrite_exc),
                                "failed_at": datetime.now(
                                    timezone.utc
                                ).isoformat(),
                            }
                            segment_receipt_path.write_text(
                                json.dumps(
                                    failure, ensure_ascii=False, indent=2
                                ),
                                encoding="utf-8",
                            )
                            raise
                    if not rewritten_text:
                        raise
                    rewrite_hash = hashlib.sha256(
                        rewritten_text.encode("utf-8")
                    ).hexdigest()
                    rewrite_plan_path.write_text(
                        json.dumps(
                            {
                                "protocol": self.dubbing_protocol,
                                "input_hash": input_hash,
                                "text": rewritten_text,
                                "text_sha256": rewrite_hash,
                                "required_tempo": exc.required_tempo,
                                "maximum_tempo": exc.maximum_tempo,
                            },
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    retry_raw = (
                        segment_dir / f"{stem}.rewrite-{rewrite_hash[:12]}.raw.wav"
                    )
                    if self._usable_wav(retry_raw):
                        rewrite_receipt = {
                            "ok": True,
                            "provider": self.provider_name,
                            "model": self.model_name,
                            "output": str(retry_raw),
                            "cache_hit": True,
                            "cache_level": "rewrite_raw_segment",
                        }
                    else:
                        rewrite_receipt = self.synthesize(
                            rewritten_text, retry_raw
                        )
                    rewrite_generations.append(rewrite_receipt)
                    rewrite_plan_paths.append(str(rewrite_plan_path))
                    try:
                        fit = self._fit_segment(
                            ffmpeg,
                            retry_raw,
                            fitted_path,
                            slot_seconds,
                            tempo_min=self.dubbing_tempo_min,
                            tempo_max=self.dubbing_tempo_max,
                            boundary_fade_seconds=self.dubbing_boundary_fade_seconds,
                        )
                    except DubbingTimingError as retry_exc:
                        second_input_hash = hashlib.sha256(
                            rewritten_text.encode("utf-8")
                        ).hexdigest()
                        second_plan_path = (
                            segment_dir / f"{stem}.rewrite-2.json"
                        )
                        second_rewritten_text = self._cached_rewrite_text(
                            second_plan_path, second_input_hash
                        )
                        if second_rewritten_text is None:
                            second_rewritten_text = self.repair_overlong_chunk(
                                rewritten_text,
                                required_tempo=retry_exc.required_tempo,
                                maximum_tempo=retry_exc.maximum_tempo,
                            )
                        if not second_rewritten_text:
                            raise
                        second_rewrite_hash = hashlib.sha256(
                            second_rewritten_text.encode("utf-8")
                        ).hexdigest()
                        second_plan_path.write_text(
                            json.dumps(
                                {
                                    "protocol": self.dubbing_protocol,
                                    "input_hash": second_input_hash,
                                    "root_input_hash": input_hash,
                                    "text": second_rewritten_text,
                                    "text_sha256": second_rewrite_hash,
                                    "required_tempo": retry_exc.required_tempo,
                                    "maximum_tempo": retry_exc.maximum_tempo,
                                },
                                ensure_ascii=False,
                                indent=2,
                            ),
                            encoding="utf-8",
                        )
                        second_raw = segment_dir / (
                            f"{stem}.rewrite-2-{second_rewrite_hash[:12]}.raw.wav"
                        )
                        if self._usable_wav(second_raw):
                            second_receipt = {
                                "ok": True,
                                "provider": self.provider_name,
                                "model": self.model_name,
                                "output": str(second_raw),
                                "cache_hit": True,
                                "cache_level": "rewrite_raw_segment",
                            }
                        else:
                            second_receipt = self.synthesize(
                                second_rewritten_text, second_raw
                            )
                        rewrite_generations.append(second_receipt)
                        rewrite_plan_paths.append(str(second_plan_path))
                        try:
                            fit = self._fit_segment(
                                ffmpeg,
                                second_raw,
                                fitted_path,
                                slot_seconds,
                                tempo_min=self.dubbing_tempo_min,
                                tempo_max=self.dubbing_tempo_max,
                                boundary_fade_seconds=self.dubbing_boundary_fade_seconds,
                            )
                        except DubbingTimingError as final_exc:
                            failure = {
                                "ok": False,
                                "status": "failed",
                                "provider": self.provider_name,
                                "model": self.model_name,
                                "protocol": self.dubbing_protocol,
                                "stage": "rewrite_timing_budget",
                                "input_hash": input_hash,
                                "chunk": chunk.index,
                                "cue_indices": list(chunk.cue_indices),
                                "start_ms": chunk.start_ms,
                                "end_ms": chunk.end_ms,
                                "raw_audio": str(second_raw),
                                "required_tempo": final_exc.required_tempo,
                                "maximum_tempo": final_exc.maximum_tempo,
                                "rewrite_attempts": 2,
                                "rewrite_plans": rewrite_plan_paths,
                                "error_type": type(final_exc).__name__,
                                "error": str(final_exc),
                                "failed_at": datetime.now(
                                    timezone.utc
                                ).isoformat(),
                            }
                            segment_receipt_path.write_text(
                                json.dumps(
                                    failure, ensure_ascii=False, indent=2
                                ),
                                encoding="utf-8",
                            )
                            raise
                        rewritten_text = second_rewritten_text
                        rewrite_receipt = second_receipt
                        rewrite_plan_path = second_plan_path
                receipt = {
                    **receipt,
                    "ok": True,
                    "protocol": self.dubbing_protocol,
                    "input_hash": input_hash,
                    "chunk": chunk.index,
                    "cue_indices": list(chunk.cue_indices),
                    "start_ms": chunk.start_ms,
                    "end_ms": chunk.end_ms,
                    "text_sha256": hashlib.sha256(
                        chunk.text.encode("utf-8")
                    ).hexdigest(),
                    "rewritten": rewritten_text is not None,
                    "rewritten_text_sha256": (
                        hashlib.sha256(rewritten_text.encode("utf-8")).hexdigest()
                        if rewritten_text
                        else None
                    ),
                    "rewrite_generation": rewrite_receipt,
                    "rewrite_generations": rewrite_generations,
                    "rewrite_plan": (
                        str(rewrite_plan_path) if rewrite_plan_path else None
                    ),
                    "rewrite_plans": rewrite_plan_paths,
                    "fit": fit,
                    "cache_hit": bool(cache_level),
                    "cache_level": cache_level,
                    "output": str(fitted_path),
                }
                segment_receipt_path.write_text(
                    json.dumps(receipt, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            normalized.append((chunk, fitted_path))
            segment_receipts.append(receipt)

        track_path = workdir / "tts_final_audio.wav"
        self._assemble_track(normalized, track_path)
        if stage_callback:
            stage_callback(
                "dubbing",
                "succeeded",
                {
                    "provider": self.provider_name,
                    "chunk_count": len(chunks),
                    "tts_audio": str(track_path),
                },
            )
        dubbed_video = workdir / "video_with_tts.mp4"
        if stage_callback:
            stage_callback(
                "mix",
                "started",
                {
                    "background_audio": (
                        str(background_audio) if background_audio else None
                    )
                },
            )
        mux = self._mux_track(
            ffmpeg,
            video_path,
            track_path,
            dubbed_video,
            background_audio=background_audio,
        )
        if mux.returncode:
            raise RuntimeError(f"{self.provider_name} mux failed: {mux.stderr[-2000:]}")
        if stage_callback:
            stage_callback(
                "mix",
                "succeeded",
                {
                    "dubbed_video": str(dubbed_video),
                    "mix_mode": (
                        "background_plus_chinese_voice"
                        if background_audio
                        else "voice_replaces_source_audio"
                    ),
                },
            )
        self._update_manifest(
            workdir,
            track_path,
            dubbed_video,
            background_audio=background_audio,
            protocol=self.dubbing_protocol,
            chunk_count=len(chunks),
        )
        result = {
            "ok": True,
            "provider": self.provider_name,
            "model": self.model_name,
            "cue_count": len(cues),
            "chunk_count": len(chunks),
            "protocol": self.dubbing_protocol,
            "chunk_plan": str(chunk_plan_path),
            "tts_audio": str(track_path),
            "video_with_tts": str(dubbed_video),
            "background_audio": (
                str(background_audio.resolve()) if background_audio else None
            ),
            "mix_mode": (
                "background_plus_chinese_voice"
                if background_audio
                else "voice_replaces_source_audio"
            ),
            "background_volume": self.settings.background_mix_volume,
            "voice_volume": self.settings.voice_mix_volume,
            "segments": segment_receipts,
        }
        (workdir / self.receipt_filename).write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return result

    def plan_dubbing_chunks(
        self, cues: list[SubtitleCue]
    ) -> list[DubbingChunk]:
        return [
            DubbingChunk(
                index=index,
                start_ms=cue.start_ms,
                end_ms=cue.end_ms,
                text=cue.text,
                cue_indices=(cue.index,),
            )
            for index, cue in enumerate(cues, start=1)
        ]

    @property
    def dubbing_tempo_min(self) -> float:
        return 1.0

    @property
    def dubbing_tempo_max(self) -> float | None:
        return None

    @property
    def dubbing_boundary_fade_seconds(self) -> float:
        return 0.0

    def repair_overlong_chunk(
        self,
        text: str,
        *,
        required_tempo: float,
        maximum_tempo: float,
    ) -> str | None:
        return None

    def _cache_identity(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name,
            "model": self.model_name,
        }

    def _chunk_input_hash(self, chunk: DubbingChunk) -> str:
        payload = {
            "protocol": self.dubbing_protocol,
            "start_ms": chunk.start_ms,
            "end_ms": chunk.end_ms,
            "cue_indices": chunk.cue_indices,
            "text": chunk.text,
            "synthesis": self._cache_identity(),
        }
        encoded = json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @classmethod
    def _cached_chunk_receipt(
        cls, receipt_path: Path, fitted_path: Path, input_hash: str
    ) -> dict[str, Any] | None:
        if not cls._usable_wav(fitted_path) or not receipt_path.is_file():
            return None
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if receipt.get("input_hash") != input_hash or not receipt.get("ok"):
            return None
        receipt["cache_hit"] = True
        receipt["cache_level"] = "aligned_segment"
        return receipt

    @staticmethod
    def _cached_rewrite_text(
        rewrite_plan_path: Path, input_hash: str
    ) -> str | None:
        if not rewrite_plan_path.is_file():
            return None
        try:
            plan = json.loads(rewrite_plan_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        text = str(plan.get("text") or "").strip()
        if plan.get("input_hash") != input_hash or not text:
            return None
        expected_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if plan.get("text_sha256") != expected_hash:
            return None
        return text

    def _mux_track(
        self,
        ffmpeg: str,
        video_path: Path,
        voice_track: Path,
        output: Path,
        *,
        background_audio: Path | None,
    ) -> subprocess.CompletedProcess[str]:
        timeout = max(300, int(self.timeout_seconds))
        if background_audio is None:
            return subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-i",
                    str(video_path),
                    "-i",
                    str(voice_track),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-af",
                    "apad",
                    "-shortest",
                    str(output),
                ],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        if not background_audio.is_file():
            raise FileNotFoundError(
                f"separated background audio is missing: {background_audio}"
            )
        mix_filter = (
            f"[1:a]aresample=48000,volume={self.settings.background_mix_volume:.4f}"
            "[background];"
            f"[2:a]aresample=48000,volume={self.settings.voice_mix_volume:.4f}"
            "[voice];"
            "[background][voice]"
            "amix=inputs=2:duration=longest:dropout_transition=0:normalize=0,"
            "alimiter=limit=0.95[mixed]"
        )
        return subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(video_path),
                "-i",
                str(background_audio),
                "-i",
                str(voice_track),
                "-filter_complex",
                mix_filter,
                "-map",
                "0:v:0",
                "-map",
                "[mixed]",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-shortest",
                str(output),
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    @classmethod
    def parse_srt(cls, content: str) -> list[SubtitleCue]:
        blocks = re.split(r"\r?\n\s*\r?\n", content.strip())
        cues: list[SubtitleCue] = []
        timestamp = re.compile(
            r"(?P<start>\d{1,2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*"
            r"(?P<end>\d{1,2}:\d{2}:\d{2}[,.]\d{3})"
        )
        for fallback_index, block in enumerate(blocks, start=1):
            lines = [line.strip() for line in block.splitlines() if line.strip()]
            if len(lines) < 2:
                continue
            match_index = next(
                (index for index, line in enumerate(lines) if timestamp.search(line)),
                None,
            )
            if match_index is None:
                continue
            match = timestamp.search(lines[match_index])
            assert match is not None
            text = " ".join(lines[match_index + 1 :]).strip()
            text = re.sub(r"<[^>]+>", "", text)
            if not text:
                continue
            try:
                cue_index = int(lines[0]) if match_index else fallback_index
            except ValueError:
                cue_index = fallback_index
            start_ms = cls._timestamp_ms(match.group("start"))
            end_ms = cls._timestamp_ms(match.group("end"))
            if end_ms <= start_ms:
                continue
            cues.append(SubtitleCue(cue_index, start_ms, end_ms, text))
        return sorted(cues, key=lambda cue: (cue.start_ms, cue.index))

    @staticmethod
    def _timestamp_ms(value: str) -> int:
        hours, minutes, seconds = re.split(r":", value)
        whole, millis = re.split(r"[,.]", seconds)
        return (
            int(hours) * 3_600_000
            + int(minutes) * 60_000
            + int(whole) * 1000
            + int(millis)
        )

    def _fit_segment(
        self,
        ffmpeg: str,
        source: Path,
        output: Path,
        slot_seconds: float,
        *,
        tempo_min: float = 1.0,
        tempo_max: float | None = None,
        boundary_fade_seconds: float = 0.0,
    ) -> dict[str, Any]:
        source_seconds = self._wav_seconds(source)
        required_tempo = source_seconds / slot_seconds
        if tempo_max is not None and required_tempo > tempo_max:
            raise DubbingTimingError(required_tempo, tempo_max)
        filters = [f"aresample={self.SAMPLE_RATE}"]
        applied_tempo = 1.0
        if source_seconds > slot_seconds * 1.05:
            applied_tempo = required_tempo
            filters.extend(self._atempo_filters(applied_tempo))
        elif source_seconds < slot_seconds * 0.95 and tempo_min < 1.0:
            applied_tempo = max(required_tempo, tempo_min)
            filters.extend(self._atempo_filters(applied_tempo))
        adjusted_speech_seconds = source_seconds / applied_tempo
        fade_seconds = min(
            max(boundary_fade_seconds, 0.0),
            max(adjusted_speech_seconds / 4, 0.0),
        )
        if fade_seconds >= 0.005:
            fade_out_start = max(adjusted_speech_seconds - fade_seconds, 0.0)
            filters.extend(
                [
                    f"afade=t=in:st=0:d={fade_seconds:.3f}",
                    f"afade=t=out:st={fade_out_start:.3f}:d={fade_seconds:.3f}",
                ]
            )
        filters.extend(["apad", f"atrim=duration={slot_seconds:.3f}"])
        result = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(source),
                "-filter:a",
                ",".join(filters),
                "-ac",
                str(self.CHANNELS),
                "-ar",
                str(self.SAMPLE_RATE),
                "-c:a",
                "pcm_s16le",
                str(output),
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if result.returncode:
            raise RuntimeError(
                f"{self.provider_name} segment alignment failed: {result.stderr[-1500:]}"
            )
        return {
            "source_duration_ms": round(source_seconds * 1000),
            "slot_duration_ms": round(slot_seconds * 1000),
            "required_tempo": round(required_tempo, 5),
            "applied_tempo": round(applied_tempo, 5),
            "tempo_min": tempo_min,
            "tempo_max": tempo_max,
            "boundary_fade_ms": round(fade_seconds * 1000),
        }

    @staticmethod
    def _atempo_filters(rate: float) -> list[str]:
        if rate <= 0:
            raise ValueError("tempo rate must be positive")
        filters: list[str] = []
        remaining = rate
        while remaining > 2.0:
            filters.append("atempo=2.0")
            remaining /= 2.0
        while remaining < 0.5:
            filters.append("atempo=0.5")
            remaining /= 0.5
        filters.append(f"atempo={remaining:.5f}")
        return filters

    @staticmethod
    def _wav_seconds(path: Path) -> float:
        with wave.open(str(path), "rb") as handle:
            return handle.getnframes() / max(handle.getframerate(), 1)

    @classmethod
    def _usable_wav(cls, path: Path) -> bool:
        if not path.is_file() or path.stat().st_size < 44:
            return False
        try:
            with wave.open(str(path), "rb") as handle:
                return (
                    handle.getnframes() > 0
                    and handle.getnchannels() == cls.CHANNELS
                    and handle.getsampwidth() == cls.SAMPLE_WIDTH
                    and handle.getframerate() == cls.SAMPLE_RATE
                )
        except (OSError, EOFError, wave.Error):
            return False

    def _assemble_track(
        self, segments: list[tuple[DubbingChunk, Path]], output: Path
    ) -> None:
        silence = b"\x00" * self.SAMPLE_WIDTH
        cursor = 0
        with wave.open(str(output), "wb") as target:
            target.setnchannels(self.CHANNELS)
            target.setsampwidth(self.SAMPLE_WIDTH)
            target.setframerate(self.SAMPLE_RATE)
            for cue, path in segments:
                start_sample = round(cue.start_ms * self.SAMPLE_RATE / 1000)
                if start_sample > cursor:
                    target.writeframes(silence * (start_sample - cursor))
                    cursor = start_sample
                with wave.open(str(path), "rb") as source:
                    if (
                        source.getnchannels() != self.CHANNELS
                        or source.getsampwidth() != self.SAMPLE_WIDTH
                        or source.getframerate() != self.SAMPLE_RATE
                    ):
                        raise RuntimeError(f"unexpected aligned WAV format: {path}")
                    frames = source.readframes(source.getnframes())
                if start_sample < cursor:
                    overlap_bytes = (cursor - start_sample) * self.SAMPLE_WIDTH
                    frames = frames[overlap_bytes:]
                target.writeframes(frames)
                cursor += len(frames) // self.SAMPLE_WIDTH

    def _update_manifest(
        self,
        workdir: Path,
        track_path: Path,
        video_path: Path,
        *,
        background_audio: Path | None = None,
        protocol: str | None = None,
        chunk_count: int | None = None,
    ) -> None:
        manifest_path = workdir / "krillinai_manifest.json"
        manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.exists()
            else {"workdir": str(workdir), "outputs": {}, "stages": {}}
        )
        manifest.setdefault("outputs", {}).update(
            {
                "tts_audio": str(track_path),
                "video_with_tts": str(video_path),
                "tts_receipt": str(workdir / self.receipt_filename),
                "tts_chunk_plan": str(workdir / "dubbing_chunk_plan.json"),
            }
        )
        if background_audio is not None:
            manifest["outputs"]["background_audio"] = str(background_audio)
        manifest.setdefault("provider", {})["tts"] = (
            f"{self.provider_name}/{self.model_name}"
        )
        manifest.setdefault("stages", {})["tts"] = {
            "ok": True,
            "updated": datetime.now(timezone.utc).isoformat(),
            "protocol": protocol or self.dubbing_protocol,
            "chunk_count": chunk_count,
            "mix_mode": (
                "background_plus_chinese_voice"
                if background_audio
                else "voice_replaces_source_audio"
            ),
        }
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
