from __future__ import annotations

from pathlib import Path

from transfer_hub.adapters.krillinai import KrillinAIAdapter


def test_native_render_cache_preserves_unchanged_subtitle_mtime(
    tmp_path: Path,
) -> None:
    subtitle = tmp_path / "target.srt"
    subtitle.write_text("字幕", encoding="utf-8")
    original_mtime = subtitle.stat().st_mtime_ns

    changed = KrillinAIAdapter._write_text_if_changed(subtitle, "字幕")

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
