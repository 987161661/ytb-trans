from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from transfer_hub.dubbing.wav import (
    append_silence,
    ensure_tail_margin,
    trim_validated_edge_silence,
    wav_duration_ms,
)


def test_tail_padding_only_adds_silence_after_voiced_samples(
    tmp_path: Path,
) -> None:
    path = tmp_path / "speech.wav"
    sample_rate = 24_000
    samples = (
        np.sin(2 * np.pi * 220 * np.arange(sample_rate // 10) / sample_rate)
        * 0.2
        * 32767
    ).astype("<i2")
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(sample_rate)
        target.writeframes(samples.tobytes())

    result = ensure_tail_margin(path, margin_ms=120)

    with wave.open(str(path), "rb") as source:
        output = np.frombuffer(
            source.readframes(source.getnframes()),
            dtype="<i2",
        )
    assert result["added_silence_ms"] >= 119
    assert np.array_equal(output[: samples.size], samples)
    assert np.count_nonzero(output[samples.size :]) == 0


def test_append_silence_adds_exact_requested_duration(
    tmp_path: Path,
) -> None:
    path = tmp_path / "speech.wav"
    sample_rate = 24_000
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(sample_rate)
        target.writeframes(b"\x00\x00" * round(sample_rate * 0.12))

    added_ms = append_silence(path, duration_ms=57)

    assert added_ms == 57
    assert wav_duration_ms(path) == 177


def test_validated_edge_trim_preserves_voice_and_small_margins(
    tmp_path: Path,
) -> None:
    path = tmp_path / "speech.wav"
    sample_rate = 24_000
    leading = np.zeros(round(sample_rate * 0.4), dtype="<i2")
    voice = np.full(round(sample_rate * 0.5), 2_000, dtype="<i2")
    trailing = np.zeros(round(sample_rate * 0.7), dtype="<i2")
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(sample_rate)
        target.writeframes(np.concatenate([leading, voice, trailing]).tobytes())

    result = trim_validated_edge_silence(
        path,
        leading_silence_ms=400,
        trailing_silence_ms=700,
        keep_leading_ms=80,
        keep_trailing_ms=120,
    )

    assert result == {
        "removed_leading_ms": 320,
        "removed_trailing_ms": 580,
        "duration_ms": 700,
    }
    with wave.open(str(path), "rb") as source:
        output = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
    assert np.all(output[round(sample_rate * 0.08) : round(sample_rate * 0.58)] == 2_000)
