from __future__ import annotations

import json
import subprocess
from pathlib import Path

from transfer_hub.adapters.audio_cpp import AudioCppTTSAdapter
from transfer_hub.adapters.audio_separator import (
    STAGE_VERSION,
    AudioSeparatorAdapter,
)
from transfer_hub.config import Settings
from scripts.audio_separator_smoke import shared_runtime_bin


def _settings(tmp_path: Path) -> Settings:
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "audio_separator_model_manifest.json").write_text(
        json.dumps({"status": "completed"}),
        encoding="utf-8",
    )
    return Settings(
        root=tmp_path,
        database=tmp_path / "db.sqlite",
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
        audio_separator_python=tmp_path / "separator-python.exe",
        audio_separator_script=tmp_path / "audio_separator_stage.py",
        audio_separator_model_dir=model_dir,
        background_mix_volume=0.8,
        voice_mix_volume=1.1,
    )


def test_completed_audio_separation_receipt_is_reused(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    adapter = AudioSeparatorAdapter(settings)
    source = tmp_path / "origin_video.mp4"
    source.write_bytes(b"source-video")
    output_dir = tmp_path / "audio_separation"
    output_dir.mkdir()
    background = output_dir / "background_preserved.wav"
    speech = output_dir / "speech_removed.wav"
    background.write_bytes(b"RIFF" + b"\0" * 64)
    speech.write_bytes(b"RIFF" + b"\1" * 64)
    input_hash = adapter.input_hash(source)
    (output_dir / "audio_separator_receipt.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "stage_version": STAGE_VERSION,
                "input_hash": input_hash,
                "outputs": {
                    "background_preserved": {
                        "path": str(background),
                        "duration_seconds": 12.0,
                    },
                    "speech_removed": {
                        "path": str(speech),
                        "duration_seconds": 12.0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    result = adapter.separate(source, output_dir)

    assert result["cache_hit"] is True
    assert result["stage_version"] == STAGE_VERSION


def test_audio_separator_ffmpeg_runtime_is_shared_across_jobs(
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "work" / "audio_separator_models"

    assert shared_runtime_bin(model_dir) == (
        tmp_path / "work" / "audio_separator_runtime" / "bin"
    )


def test_tts_mux_mixes_separated_background_and_chinese_voice(
    tmp_path: Path, monkeypatch
) -> None:
    settings = _settings(tmp_path)
    adapter = AudioCppTTSAdapter(settings)
    video = tmp_path / "video.mp4"
    voice = tmp_path / "voice.wav"
    background = tmp_path / "background.wav"
    output = tmp_path / "mixed.mp4"
    for path in (video, voice, background):
        path.write_bytes(b"present")
    observed: dict[str, list[str]] = {}

    def fake_run(command, **_kwargs):
        observed["command"] = command
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(
        "transfer_hub.adapters.audio_cpp.subprocess.run", fake_run
    )

    adapter._mux_track(
        "ffmpeg",
        video,
        voice,
        output,
        background_audio=background,
    )

    command = observed["command"]
    assert command.count("-i") == 3
    assert str(background) in command
    assert str(voice) in command
    mix_filter = command[command.index("-filter_complex") + 1]
    assert "amix=inputs=2" in mix_filter
    assert "volume=0.8000" in mix_filter
    assert "volume=1.1000" in mix_filter
    assert "alimiter=limit=0.95" in mix_filter
