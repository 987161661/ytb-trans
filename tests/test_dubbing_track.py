from __future__ import annotations

import json
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from transfer_hub.config import Settings
from transfer_hub.dubbing.contracts import (
    DubbingUtterance,
    ScheduledUtterance,
    SourceAudioAnalysis,
    SourceEvent,
    SynthesisResult,
)
from transfer_hub.dubbing.track import TrackAssembler


def write_tone(
    path: Path,
    *,
    seconds: float,
    sample_rate: int = 24_000,
    frequency: float = 220,
    amplitude: float = 0.15,
) -> None:
    positions = np.arange(round(seconds * sample_rate))
    audio = amplitude * np.sin(
        2 * np.pi * frequency * positions / sample_rate
    )
    pcm = (audio * 32767).astype("<i2")
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(sample_rate)
        target.writeframes(pcm.tobytes())


def settings(tmp_path: Path) -> Settings:
    return Settings(
        root=tmp_path,
        database=tmp_path / "db.sqlite",
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
        background_mix_volume=0.6,
        voice_mix_volume=1.0,
        dubbing_sidechain_threshold=0.08,
        dubbing_sidechain_ratio=3.0,
    )


def utterance() -> DubbingUtterance:
    return DubbingUtterance(
        utterance_id="utt-00001",
        cue_ids=(1,),
        speaker_id="speaker_1",
        role="host",
        spoken_text="完整的一句话。",
        subtitle_text="完整的一句话。",
        original_start_ms=600,
        original_end_ms=1100,
        elastic_start_ms=600,
        elastic_end_ms=1100,
        emotion="neutral",
        speech_rate=1.0,
        energy=0.5,
        relative_pitch=0.0,
        pause_ms=0,
        cloud_voice_id="voice-a",
        local_voice_ref="host.wav",
    )


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="ffmpeg and ffprobe are required",
)
def test_track_assembly_and_sidechain_mux_preserve_video_duration(
    tmp_path: Path,
) -> None:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg
    video = tmp_path / "origin.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x180:r=25:d=2.5",
            "-c:v",
            "mpeg4",
            "-t",
            "2.500",
            str(video),
        ],
        check=True,
        timeout=30,
    )
    segment = tmp_path / "segment.wav"
    background = tmp_path / "background.wav"
    source_events = tmp_path / "source-events.wav"
    write_tone(segment, seconds=0.5, frequency=260)
    write_tone(background, seconds=2.5, frequency=90, amplitude=0.08)
    write_tone(source_events, seconds=2.5, frequency=440, amplitude=0.05)

    item = utterance()
    scheduled = ScheduledUtterance(
        utterance=item,
        start_ms=600,
        end_ms=1100,
        drift_ms=0,
        tempo=1.0,
    )
    synthesis = SynthesisResult(
        output=segment,
        duration_ms=500,
        provider="fake",
        model="fake",
        receipt={},
    )
    analysis = SourceAudioAnalysis(
        model_versions={},
        turns=(),
        events=(
            SourceEvent("laugh", 1200, 1350, contains_english=False),
            SourceEvent("laugh", 1600, 1750, contains_english=True),
        ),
    )
    assembler = TrackAssembler(settings(tmp_path))
    track = tmp_path / "tts_final_audio.wav"
    receipt = assembler.assemble_voice_track(
        [scheduled],
        [synthesis],
        track,
        video_duration_ms=2500,
        source_audio=source_events,
        source_analysis=analysis,
    )

    assert receipt["speech_crop"] is False
    assert receipt["duration_ms"] == 2500
    assert receipt["source_events_reinserted"] == 1
    assert receipt["source_events_skipped_english"] == 1
    with wave.open(str(track), "rb") as audio:
        assert audio.getnframes() == 60_000

    output = tmp_path / "video_with_tts.mp4"
    mix = assembler.mux(
        video,
        track,
        background,
        output,
        video_duration_ms=2500,
    )
    probe = subprocess.run(
        [
            shutil.which("ffprobe") or "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    duration_ms = round(
        float(json.loads(probe.stdout)["format"]["duration"]) * 1000
    )

    assert mix["mix_mode"] == "ducked_background_plus_chinese_voice"
    assert abs(duration_ms - 2500) <= 100


def test_assembly_trims_only_silent_sample_rounding_overrun(
    tmp_path: Path,
    monkeypatch,
) -> None:
    segment = tmp_path / "segment.wav"
    sample_rate = 24_000
    voice = np.full(round(sample_rate * 0.9), 2_000, dtype="<i2")
    silence = np.zeros(2_432, dtype="<i2")
    with wave.open(str(segment), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(sample_rate)
        target.writeframes(np.concatenate([voice, silence]).tobytes())
    assembler = TrackAssembler(settings(tmp_path))
    assembler.ffmpeg = "available-for-test"
    monkeypatch.setattr(
        assembler,
        "_normalize_speech",
        lambda source, output, *, tempo: shutil.copyfile(source, output),
    )
    scheduled = ScheduledUtterance(
        utterance=utterance(),
        start_ms=0,
        end_ms=1_000,
        drift_ms=0,
        tempo=1.0,
    )
    synthesis = SynthesisResult(
        output=segment,
        duration_ms=1_001,
        provider="fake",
        model="fake",
        receipt={},
    )

    receipt = assembler.assemble_voice_track(
        [scheduled],
        [synthesis],
        tmp_path / "voice.wav",
        video_duration_ms=1_000,
    )

    assert receipt["placements"][0]["silent_rounding_trim_samples"] == 32
    assert receipt["speech_crop"] is False
