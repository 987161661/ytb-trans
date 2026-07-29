from __future__ import annotations

import json
import subprocess
from pathlib import Path

from transfer_hub.adapters.krillinai import KrillinAIAdapter
from transfer_hub.config import Settings
from transfer_hub.dubbing.contracts import PROTOCOL


class FakeDubbingPipeline:
    def __init__(self) -> None:
        self.call: dict[str, object] = {}

    def run(
        self,
        subtitle_path: Path,
        video_path: Path,
        source_speech_path: Path,
        workdir: Path,
        *,
        background_audio: Path | None,
        creator_id: str,
        stage_callback,
    ) -> dict[str, object]:
        self.call = {
            "subtitle": subtitle_path,
            "video": video_path,
            "source_speech": source_speech_path,
            "background": background_audio,
            "creator_id": creator_id,
        }
        stage_callback("dubbing", "started", {})
        (workdir / "dubbing_subtitle.srt").write_text(
            "1\n00:00:00,100 --> 00:00:00,700\n实际语音字幕。\n",
            encoding="utf-8",
        )
        (workdir / "video_with_tts.mp4").write_bytes(b"dubbed")
        (workdir / "dubbing_run_receipt.json").write_text(
            json.dumps(
                {
                    "ok": True,
                    "protocol": "speaker-aware-elastic-dubbing-v2",
                }
            ),
            encoding="utf-8",
        )
        (workdir / "krillinai_manifest.json").write_text(
            "{}",
            encoding="utf-8",
        )
        stage_callback("dubbing", "succeeded", {})
        return {"ok": True, "provider": "minimax-speech-2.8"}


def test_dubbing_protocol_is_not_selected_by_legacy_tts_provider(
    tmp_path: Path,
) -> None:
    adapter = KrillinAIAdapter(
        Settings(
            root=tmp_path,
            database=tmp_path / "db.sqlite",
            work_dir=tmp_path / "work",
            model_path=tmp_path / "model.json",
            tts_provider="edge-tts",
            dubbing_protocol=PROTOCOL,
        )
    )

    assert adapter.active_tts_protocol == PROTOCOL


def test_krillin_renders_actual_dubbing_subtitle_and_uses_isolated_speech(
    tmp_path: Path,
    monkeypatch,
) -> None:
    executable = tmp_path / "krillinai-cli.exe"
    executable.write_bytes(b"placeholder")
    settings = Settings(
        root=tmp_path,
        database=tmp_path / "db.sqlite",
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
        minimax_api_key="configured",
        tts_provider="minimax-tts",
        krillin_repo=tmp_path,
        krillin_executable=executable,
        audio_separator_enabled=True,
    )
    adapter = KrillinAIAdapter(settings)
    fake_pipeline = FakeDubbingPipeline()
    adapter.dubbing_v2 = fake_pipeline

    workdir = tmp_path / "job"
    separation = workdir / "audio_separation"
    separation.mkdir(parents=True)
    (workdir / "origin_video.mp4").write_bytes(b"origin")
    isolated_speech = separation / "speech_removed.wav"
    isolated_speech.write_bytes(b"speech")
    background = separation / "background_preserved.wav"
    background.write_bytes(b"background")
    prepared = tmp_path / "translated.srt"
    prepared.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n上游中文字幕。\n",
        encoding="utf-8",
    )
    commands: list[list[str]] = []

    def fake_run(command, **_kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(
            command,
            0,
            json.dumps({"ok": True}),
            "",
        )

    monkeypatch.setattr(
        "transfer_hub.adapters.krillinai.subprocess.run",
        fake_run,
    )

    result = adapter.run(
        "https://www.youtube.com/watch?v=authorized",
        workdir,
        dry_run=False,
        prepared_subtitle=prepared,
        prepared_background=background,
        creator_id="creator-42",
    )

    assert result["ok"] is True
    assert fake_pipeline.call["source_speech"] == isolated_speech
    assert fake_pipeline.call["background"] == background
    assert fake_pipeline.call["creator_id"] == "creator-42"
    render = next(command for command in commands if "render-horizontal" in command)
    assert render[render.index("--subtitle") + 1] == str(
        workdir / "dubbing_subtitle.srt"
    )
    assert render[render.index("--video") + 1] == str(
        workdir / "video_with_tts.mp4"
    )


def test_native_render_cache_preserves_unchanged_subtitle_mtime(
    tmp_path: Path,
) -> None:
    subtitle = tmp_path / "target.srt"
    subtitle.write_text("字幕", encoding="utf-8")
    original_mtime = subtitle.stat().st_mtime_ns

    changed = KrillinAIAdapter._write_text_if_changed(
        subtitle,
        "字幕",
    )

    assert changed is False
    assert subtitle.stat().st_mtime_ns == original_mtime


def test_native_render_cache_requires_nonempty_newer_output(
    tmp_path: Path,
) -> None:
    video = tmp_path / "origin.mp4"
    subtitle = tmp_path / "target.srt"
    output = tmp_path / "horizontal_dubbed.mp4"
    video.write_bytes(b"video")
    subtitle.write_text("字幕", encoding="utf-8")
    output.write_bytes(b"rendered")

    assert KrillinAIAdapter._render_cache_is_current(
        output,
        (video, subtitle),
    )

    output.write_bytes(b"")
    assert not KrillinAIAdapter._render_cache_is_current(
        output,
        (video, subtitle),
    )
