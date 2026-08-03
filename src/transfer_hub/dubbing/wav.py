from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np


def wav_duration_ms(path: Path) -> int:
    with wave.open(str(path), "rb") as source:
        if source.getnframes() <= 0 or source.getframerate() <= 0:
            return 0
        return round(
            source.getnframes() * 1000 / source.getframerate()
        )


def ensure_tail_margin(
    path: Path,
    *,
    margin_ms: int = 120,
    voiced_threshold: float = 0.003,
) -> dict[str, Any]:
    """Append silence only when a PCM WAV lacks the requested audible tail."""

    with wave.open(str(path), "rb") as source:
        channels = source.getnchannels()
        sample_width = source.getsampwidth()
        sample_rate = source.getframerate()
        frame_count = source.getnframes()
        content = source.readframes(frame_count)
    if sample_width != 2:
        raise ValueError("tail padding currently requires PCM16 WAV")
    samples = np.frombuffer(content, dtype="<i2")
    if channels > 1:
        frames = samples.reshape(-1, channels)
        voiced = np.any(
            np.abs(frames) >= round(voiced_threshold * 32768),
            axis=1,
        )
    else:
        frames = samples.reshape(-1, 1)
        voiced = np.abs(frames[:, 0]) >= round(voiced_threshold * 32768)
    if not np.any(voiced):
        existing_tail_frames = frame_count
    else:
        existing_tail_frames = frame_count - int(np.flatnonzero(voiced)[-1]) - 1
    required_frames = round(sample_rate * max(margin_ms, 0) / 1000)
    added_frames = max(required_frames - existing_tail_frames, 0)
    if added_frames:
        temporary = path.with_suffix(path.suffix + ".tail.part")
        with wave.open(str(temporary), "wb") as target:
            target.setnchannels(channels)
            target.setsampwidth(sample_width)
            target.setframerate(sample_rate)
            target.writeframes(content)
            target.writeframes(
                b"\x00" * added_frames * channels * sample_width
            )
        temporary.replace(path)
    return {
        "required_margin_ms": margin_ms,
        "existing_tail_ms": round(existing_tail_frames * 1000 / sample_rate),
        "added_silence_ms": round(added_frames * 1000 / sample_rate),
    }


def append_silence(path: Path, *, duration_ms: int) -> int:
    """Append an exact amount of silence to a PCM WAV and return its duration."""

    requested_ms = max(int(duration_ms), 0)
    if requested_ms == 0:
        return 0
    with wave.open(str(path), "rb") as source:
        channels = source.getnchannels()
        sample_width = source.getsampwidth()
        sample_rate = source.getframerate()
        content = source.readframes(source.getnframes())
    added_frames = round(sample_rate * requested_ms / 1000)
    temporary = path.with_suffix(path.suffix + ".silence.part")
    with wave.open(str(temporary), "wb") as target:
        target.setnchannels(channels)
        target.setsampwidth(sample_width)
        target.setframerate(sample_rate)
        target.writeframes(content)
        target.writeframes(b"\x00" * added_frames * channels * sample_width)
    temporary.replace(path)
    return round(added_frames * 1000 / sample_rate)


def trim_validated_edge_silence(
    path: Path,
    *,
    leading_silence_ms: int = 0,
    trailing_silence_ms: int = 0,
    keep_leading_ms: int = 80,
    keep_trailing_ms: int = 120,
) -> dict[str, int]:
    """Remove only silence already measured by speech alignment.

    The caller supplies the aligned head/tail margins.  This helper never
    searches for speech on its own, so low-volume syllables cannot be mistaken
    for silence.  Small retained margins avoid hard cuts and keep the validator's
    audible-tail contract intact.
    """

    with wave.open(str(path), "rb") as source:
        channels = source.getnchannels()
        sample_width = source.getsampwidth()
        sample_rate = source.getframerate()
        frame_count = source.getnframes()
        content = source.readframes(frame_count)
    if sample_width != 2:
        raise ValueError("edge trimming currently requires PCM16 WAV")
    remove_leading_frames = min(
        round(
            sample_rate
            * max(int(leading_silence_ms) - max(int(keep_leading_ms), 0), 0)
            / 1000
        ),
        frame_count,
    )
    remaining_frames = frame_count - remove_leading_frames
    remove_trailing_frames = min(
        round(
            sample_rate
            * max(int(trailing_silence_ms) - max(int(keep_trailing_ms), 0), 0)
            / 1000
        ),
        remaining_frames,
    )
    if remove_leading_frames + remove_trailing_frames >= frame_count:
        raise ValueError("validated edge trimming would remove the whole WAV")
    if remove_leading_frames or remove_trailing_frames:
        frame_width = channels * sample_width
        start = remove_leading_frames * frame_width
        end = (frame_count - remove_trailing_frames) * frame_width
        temporary = path.with_suffix(path.suffix + ".edges.part")
        with wave.open(str(temporary), "wb") as target:
            target.setnchannels(channels)
            target.setsampwidth(sample_width)
            target.setframerate(sample_rate)
            target.writeframes(content[start:end])
        temporary.replace(path)
    removed_leading_ms = round(remove_leading_frames * 1000 / sample_rate)
    removed_trailing_ms = round(remove_trailing_frames * 1000 / sample_rate)
    return {
        "removed_leading_ms": removed_leading_ms,
        "removed_trailing_ms": removed_trailing_ms,
        "duration_ms": round(
            (frame_count - remove_leading_frames - remove_trailing_frames)
            * 1000
            / sample_rate
        ),
    }
