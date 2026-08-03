from __future__ import annotations

import json
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..config import Settings
from .contracts import (
    ScheduledUtterance,
    SourceAudioAnalysis,
    SynthesisResult,
)


class TrackAssembler:
    """Assemble complete speech and mix it without trimming voiced frames."""

    SAMPLE_RATE = 24000
    CHANNELS = 1
    SAMPLE_WIDTH = 2

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.ffmpeg = shutil.which("ffmpeg")
        self.ffprobe = shutil.which("ffprobe")

    def video_duration_ms(self, video_path: Path) -> int:
        if not self.ffprobe:
            raise FileNotFoundError("ffprobe is required for elastic dubbing")
        result = subprocess.run(
            [
                self.ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode:
            raise RuntimeError(f"ffprobe failed: {result.stderr[-1000:]}")
        duration = float(json.loads(result.stdout)["format"]["duration"])
        return round(duration * 1000)

    def assemble_voice_track(
        self,
        scheduled: Sequence[ScheduledUtterance],
        artifacts: Sequence[SynthesisResult],
        output: Path,
        *,
        video_duration_ms: int,
        source_audio: Path | None = None,
        source_analysis: SourceAudioAnalysis | None = None,
    ) -> dict[str, Any]:
        if not self.ffmpeg:
            raise FileNotFoundError("ffmpeg is required for elastic dubbing")
        if len(scheduled) != len(artifacts):
            raise ValueError("every scheduled utterance requires one audio artifact")
        total_samples = round(video_duration_ms * self.SAMPLE_RATE / 1000)
        mix = np.zeros(total_samples, dtype=np.int32)
        normalized_dir = output.parent / "dubbing_normalized"
        normalized_dir.mkdir(parents=True, exist_ok=True)
        placements: list[dict[str, Any]] = []
        for item, artifact in zip(scheduled, artifacts, strict=True):
            normalized = normalized_dir / f"{item.utterance.utterance_id}.wav"
            self._normalize_speech(
                artifact.output,
                normalized,
                tempo=item.tempo,
            )
            frames = self._read_pcm(normalized)
            start_sample = round(item.start_ms * self.SAMPLE_RATE / 1000)
            end_sample = start_sample + len(frames)
            silent_rounding_trim_samples = 0
            if end_sample > total_samples:
                overrun_samples = end_sample - total_samples
                rounding_tolerance_samples = round(
                    self.SAMPLE_RATE * 20 / 1000
                )
                overrun = frames[-overrun_samples:]
                if (
                    overrun_samples <= rounding_tolerance_samples
                    and not np.any(np.abs(overrun.astype(np.int32)) >= 98)
                ):
                    # ffmpeg's atempo filter may round a boundary by a handful
                    # of silent PCM samples. Never classify that as cropped
                    # speech, but keep rejecting any audible overrun.
                    frames = frames[:-overrun_samples]
                    end_sample = total_samples
                    silent_rounding_trim_samples = overrun_samples
                else:
                    raise RuntimeError(
                        f"{item.utterance.utterance_id} exceeds final video duration; "
                        "speech was not cropped"
                    )
            audible_indices = np.flatnonzero(
                np.abs(frames.astype(np.int32)) >= 98
            )
            audible_start_sample = (
                start_sample + int(audible_indices[0])
                if audible_indices.size
                else start_sample
            )
            audible_end_sample = (
                start_sample + int(audible_indices[-1]) + 1
                if audible_indices.size
                else start_sample
            )
            mix[start_sample:end_sample] += frames.astype(np.int32)
            placements.append(
                {
                    "utterance_id": item.utterance.utterance_id,
                    "start_ms": item.start_ms,
                    "end_ms": item.end_ms,
                    "audio_end_ms": round(
                        end_sample * 1000 / self.SAMPLE_RATE
                    ),
                    "audible_start_ms": round(
                        audible_start_sample * 1000 / self.SAMPLE_RATE
                    ),
                    "audible_end_ms": round(
                        audible_end_sample * 1000 / self.SAMPLE_RATE
                    ),
                    "samples": len(frames),
                    "tempo": item.tempo,
                    "silent_rounding_trim_samples": (
                        silent_rounding_trim_samples
                    ),
                }
            )
        event_count = 0
        skipped_english_events = 0
        if (
            source_audio is not None
            and source_analysis is not None
            and source_audio.is_file()
        ):
            for index, event in enumerate(source_analysis.events, start=1):
                if event.contains_english:
                    skipped_english_events += 1
                    continue
                if event.end_ms <= event.start_ms:
                    continue
                event_path = normalized_dir / f"source-event-{index:04d}.wav"
                self._extract_event(source_audio, event_path, event.start_ms, event.end_ms)
                frames = self._read_pcm(event_path)
                start_sample = round(event.start_ms * self.SAMPLE_RATE / 1000)
                end_sample = min(start_sample + len(frames), total_samples)
                if end_sample > start_sample:
                    mix[start_sample:end_sample] += frames[
                        : end_sample - start_sample
                    ].astype(np.int32)
                    event_count += 1
        output.parent.mkdir(parents=True, exist_ok=True)
        peak_before = int(np.max(np.abs(mix), initial=0))
        voice_gain = (
            min(1.0, (32767 * 0.98) / peak_before)
            if peak_before
            else 1.0
        )
        pcm = np.rint(mix.astype(np.float64) * voice_gain)
        pcm = np.clip(pcm, -32768, 32767).astype(np.int16)
        with wave.open(str(output), "wb") as target:
            target.setnchannels(self.CHANNELS)
            target.setsampwidth(self.SAMPLE_WIDTH)
            target.setframerate(self.SAMPLE_RATE)
            target.writeframes(pcm.tobytes())
        actual_duration_ms = round(len(pcm) * 1000 / self.SAMPLE_RATE)
        if abs(actual_duration_ms - video_duration_ms) > 100:
            raise RuntimeError(
                "assembled audio duration differs from video by more than 100ms"
            )
        return {
            "duration_ms": actual_duration_ms,
            "segments": len(placements),
            "source_events_reinserted": event_count,
            "source_events_skipped_english": skipped_english_events,
            "voice_peak_before_limiter": peak_before,
            "voice_limiter_gain": voice_gain,
            "placements": placements,
            "speech_crop": False,
        }

    def mux(
        self,
        video_path: Path,
        voice_track: Path,
        background_audio: Path | None,
        output: Path,
        *,
        video_duration_ms: int,
    ) -> dict[str, Any]:
        if not self.ffmpeg:
            raise FileNotFoundError("ffmpeg is required for elastic dubbing")
        duration_seconds = video_duration_ms / 1000
        if background_audio is None:
            command = [
                self.ffmpeg,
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
                "-t",
                f"{duration_seconds:.3f}",
                str(output),
            ]
            mode = "voice_replaces_source_audio"
        else:
            if not background_audio.is_file():
                raise FileNotFoundError(
                    f"separated background audio is missing: {background_audio}"
                )
            mix_filter = (
                f"[1:a]aresample=48000,volume={self.settings.background_mix_volume:.4f}"
                "[background];"
                f"[2:a]aresample=48000,volume={self.settings.voice_mix_volume:.4f},"
                "asplit=2[voice][sidechain];"
                "[background][sidechain]sidechaincompress="
                f"threshold={self.settings.dubbing_sidechain_threshold:.4f}:"
                f"ratio={self.settings.dubbing_sidechain_ratio:.2f}:"
                "attack=20:release=250[ducked];"
                "[ducked][voice]amix=inputs=2:duration=longest:"
                "dropout_transition=0:normalize=0,"
                "alimiter=limit=0.95[mixed]"
            )
            command = [
                self.ffmpeg,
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
                "-t",
                f"{duration_seconds:.3f}",
                str(output),
            ]
            mode = "ducked_background_plus_chinese_voice"
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=max(300, int(self.settings.voxcpm_request_timeout_seconds)),
        )
        if result.returncode:
            raise RuntimeError(f"VoxCPM mux failed: {result.stderr[-2000:]}")
        actual_duration_ms = self.video_duration_ms(output)
        duration_error_ms = abs(actual_duration_ms - video_duration_ms)
        if duration_error_ms > 100:
            raise RuntimeError(
                "dubbed video duration differs from the source by more than 100ms"
            )
        return {
            "ok": True,
            "output": str(output),
            "mix_mode": mode,
            "sidechain": background_audio is not None,
            "duration_ms": actual_duration_ms,
            "target_duration_ms": video_duration_ms,
            "duration_error_ms": duration_error_ms,
        }

    def _normalize_speech(
        self,
        source: Path,
        output: Path,
        *,
        tempo: float,
    ) -> None:
        if not self.settings.dubbing_post_tempo_min <= tempo <= self.settings.dubbing_post_tempo_max:
            raise ValueError("post tempo is outside the configured range")
        filters = [f"aresample={self.SAMPLE_RATE}"]
        if abs(tempo - 1.0) >= 0.0001:
            filters.append(f"atempo={tempo:.5f}")
        result = subprocess.run(
            [
                self.ffmpeg,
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
                f"speech normalization failed: {result.stderr[-1500:]}"
            )

    def _extract_event(
        self,
        source: Path,
        output: Path,
        start_ms: int,
        end_ms: int,
    ) -> None:
        result = subprocess.run(
            [
                self.ffmpeg,
                "-y",
                "-ss",
                f"{start_ms / 1000:.3f}",
                "-i",
                str(source),
                "-t",
                f"{max(end_ms - start_ms, 1) / 1000:.3f}",
                "-filter:a",
                f"aresample={self.SAMPLE_RATE}",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(output),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode:
            raise RuntimeError(
                f"source event extraction failed: {result.stderr[-1000:]}"
            )

    @staticmethod
    def _read_pcm(path: Path) -> np.ndarray:
        with wave.open(str(path), "rb") as source:
            if (
                source.getnchannels() != 1
                or source.getsampwidth() != 2
                or source.getframerate() != TrackAssembler.SAMPLE_RATE
            ):
                raise RuntimeError(f"unexpected normalized WAV format: {path}")
            return np.frombuffer(
                source.readframes(source.getnframes()),
                dtype=np.int16,
            ).copy()
