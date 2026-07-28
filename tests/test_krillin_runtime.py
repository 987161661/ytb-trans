from pathlib import Path

from transfer_hub.adapters.krillinai import KrillinAIAdapter


def test_yt_dlp_runtime_discovery_is_safe_when_user_scripts_are_inaccessible(
    monkeypatch,
):
    monkeypatch.setattr("transfer_hub.adapters.krillinai.shutil.which", lambda _: None)

    discovered = KrillinAIAdapter._yt_dlp_executable()

    assert discovered is None or Path(discovered).name in {"yt-dlp", "yt-dlp.exe"}


def test_origin_video_format_prefers_h264_mp4_before_generic_fallback():
    formats = KrillinAIAdapter.ORIGIN_VIDEO_FORMAT.split("/")

    assert formats[0].startswith("bv*[vcodec^=avc1][ext=mp4]")
    assert formats[-1] == "b"


def test_collect_artifacts_exposes_tts_audio_contract(tmp_path):
    tts_audio = tmp_path / "tts_final_audio.wav"
    tts_audio.write_bytes(b"wav")

    artifacts = KrillinAIAdapter._collect_artifacts(tmp_path, {})

    assert artifacts["tts_audio"] == str(tts_audio)
