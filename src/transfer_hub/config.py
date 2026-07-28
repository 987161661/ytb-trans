from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .credentials import get_minimax_key, get_seedream_key, get_youtube_key


@dataclass(frozen=True)
class Settings:
    root: Path
    database: Path
    work_dir: Path
    model_path: Path
    publish_enabled: bool = False
    unattended_mode: bool = False
    embedded_worker: bool = False
    prediction_min_samples: int = 20
    prediction_success_smape: float = 0.30
    network_https_proxy: str = ""
    youtube_api_key: str = ""
    youtube_region: str = "US"
    youtube_language: str = "zh-Hans"
    youtube_max_results: int = 25
    youtube_radar_lookback_days: int = 30
    youtube_radar_per_source_limit: int = 5
    youtube_radar_categories: list[str] = field(
        default_factory=lambda: [
            "biology documentary",
            "physics explainer",
            "mathematics visualization",
            "artificial intelligence",
        ]
    )
    dedupe_timeout_seconds: float = 20
    dedupe_max_results: int = 20
    trendradar_database_glob: str = "components/TrendRadar/output/news/**/*.db"
    radar_default_topics: list[str] = field(
        default_factory=lambda: ["生物", "物理", "数学", "人工智能", "AI"]
    )
    radar_max_items: int = 100
    worker_lease_seconds: int = 900
    minimax_enabled: bool = False
    minimax_region: str = "cn"
    minimax_credential_product: str = "token_plan"
    minimax_api_key: str = ""
    minimax_model: str = "MiniMax-M3"
    minimax_timeout_seconds: float = 60
    minimax_vision_command: str = "uvx"
    minimax_vision_package: str = "minimax-coding-plan-mcp"
    minimax_vision_timeout_seconds: float = 120
    minimax_tts_model: str = "speech-2.8-hd"
    minimax_tts_voice_id: str = "male-qn-qingse"
    minimax_tts_speed: float = 1.0
    minimax_tts_volume: float = 1.0
    minimax_tts_pitch: int = 0
    minimax_tts_timeout_seconds: float = 120
    minimax_tts_emotion: str = ""
    minimax_tts_pronunciations: list[str] = field(default_factory=list)
    tts_chunk_min_seconds: float = 6.0
    tts_chunk_target_seconds: float = 14.0
    tts_chunk_max_seconds: float = 22.0
    tts_chunk_gap_ms: int = 800
    tts_chunk_max_chars: int = 120
    tts_tempo_min: float = 0.92
    tts_tempo_max: float = 1.08
    tts_boundary_fade_ms: int = 40
    audio_separator_enabled: bool = True
    audio_separator_python: Path = Path(
        ".venv-audio-separator/Scripts/python.exe"
    )
    audio_separator_script: Path = Path("scripts/audio_separator_smoke.py")
    audio_separator_model_dir: Path = Path("work/audio_separator_models")
    audio_separator_preset: str = "instrumental_clean"
    audio_separator_timeout_seconds: int = 21600
    background_mix_volume: float = 1.0
    voice_mix_volume: float = 1.0
    krillin_repo: Path = Path("components/KrillinAI")
    krillin_executable: Path = Path("components/KrillinAI/build/krillinai-cli.exe")
    origin_language: str = "en"
    target_language: str = "zh_cn"
    tts_provider: str = "edge-tts"
    tts_voice: str = "zh-CN-YunxiNeural"
    audio_cpp_base_url: str = "http://127.0.0.1:8080"
    audio_cpp_model: str = "index-tts2"
    audio_cpp_voice_ref: Path = Path(
        "D:/tts/references/__hearme_8s.wav"
    )
    audio_cpp_reference_text: str = ""
    audio_cpp_language: str = "zh"
    audio_cpp_timeout_seconds: float = 300
    social_repo: Path = Path("components/social-auto-upload")
    social_python: Path = Path(".venv/Scripts/python.exe")
    bilibili_account: str = "creator"
    bilibili_tid: int = 201
    bilibili_upload_line: str = "cnbd"
    bilibili_upload_limit: int = 1
    tags: list[str] = field(default_factory=lambda: ["知识", "科普", "翻译"])
    cover_width: int = 1920
    cover_height: int = 1080
    cover_brand: str = "知识译站"
    cover_accent: str = "#00A1D6"
    cover_ai_enabled: bool = False
    cover_seedream_api_key: str = ""
    cover_seedream_region: str = "ap-southeast-1"
    cover_seedream_model: str = "dola-seedream-5-0-pro-260628"
    cover_seedream_size: str = ""
    cover_seedream_timeout_seconds: float = 180
    cover_seedream_watermark: bool = False


def load_settings(path: str | Path = "config.toml") -> Settings:
    config_path = Path(path).resolve()
    root = config_path.parent
    raw: dict = {}
    if config_path.exists():
        with config_path.open("rb") as handle:
            raw = tomllib.load(handle)
    app = raw.get("app", {})
    youtube = raw.get("youtube", {})
    youtube_radar = raw.get("youtube_radar", {})
    minimax = raw.get("minimax", {})
    minimax_tts = raw.get("minimax_tts", {})
    audio_separator = raw.get("audio_separator", {})
    krillin = raw.get("krillinai", {})
    social = raw.get("social_auto_upload", {})
    cover = raw.get("cover", {})
    dedupe = raw.get("dedupe", {})
    radar = raw.get("radar", {})
    tasks = raw.get("tasks", {})
    audio_cpp = raw.get("audio_cpp", {})
    network = raw.get("network", {})

    def resolved(value: str) -> Path:
        candidate = Path(value)
        return candidate if candidate.is_absolute() else (root / candidate).resolve()

    api_env = youtube.get("api_key_env", "YOUTUBE_DATA_API_KEY")
    minimax_region = minimax.get("region", "cn")
    minimax_product = minimax.get("credential_product", "token_plan")
    minimax_api_key = os.getenv(
        minimax.get("api_key_env", "MINIMAX_API_KEY"), ""
    ) or get_minimax_key(minimax_region, minimax_product)
    return Settings(
        root=root,
        database=resolved(app.get("database", "data/transfer_hub.db")),
        work_dir=resolved(app.get("work_dir", "work")),
        model_path=resolved(app.get("model_path", "data/models/engagement_mlp.json")),
        publish_enabled=bool(app.get("publish_enabled", False)),
        unattended_mode=bool(app.get("unattended_mode", False)),
        embedded_worker=bool(app.get("embedded_worker", False)),
        prediction_min_samples=int(app.get("prediction_min_samples", 20)),
        prediction_success_smape=float(app.get("prediction_success_smape", 0.30)),
        network_https_proxy=(
            os.getenv("TRANSFER_HUB_HTTPS_PROXY", "")
            or str(network.get("https_proxy", "")).strip()
        ),
        youtube_api_key=os.getenv(api_env, "") or get_youtube_key(),
        youtube_region=youtube.get("region_code", "US"),
        youtube_language=youtube.get("relevance_language", "zh-Hans"),
        youtube_max_results=int(youtube.get("max_results", 25)),
        youtube_radar_lookback_days=max(
            1, int(youtube_radar.get("lookback_days", 30))
        ),
        youtube_radar_per_source_limit=max(
            1, int(youtube_radar.get("per_source_limit", 5))
        ),
        youtube_radar_categories=list(
            youtube_radar.get(
                "categories",
                [
                    "biology documentary",
                    "physics explainer",
                    "mathematics visualization",
                    "artificial intelligence",
                ],
            )
        ),
        dedupe_timeout_seconds=float(dedupe.get("timeout_seconds", 20)),
        dedupe_max_results=int(dedupe.get("max_results", 20)),
        trendradar_database_glob=radar.get(
            "database_glob", "components/TrendRadar/output/news/**/*.db"
        ),
        radar_default_topics=list(
            radar.get("topics", ["生物", "物理", "数学", "人工智能", "AI"])
        ),
        radar_max_items=int(radar.get("max_items", 100)),
        worker_lease_seconds=int(tasks.get("lease_seconds", 900)),
        minimax_enabled=bool(minimax.get("enabled", False)),
        minimax_region=minimax_region,
        minimax_credential_product=minimax_product,
        minimax_api_key=minimax_api_key,
        minimax_model=minimax.get("model", "MiniMax-M3"),
        minimax_timeout_seconds=float(minimax.get("timeout_seconds", 60)),
        minimax_vision_command=minimax.get("vision_command", "uvx"),
        minimax_vision_package=minimax.get(
            "vision_package", "minimax-coding-plan-mcp"
        ),
        minimax_vision_timeout_seconds=float(
            minimax.get("vision_timeout_seconds", 120)
        ),
        minimax_tts_model=minimax_tts.get("model", "speech-2.8-hd"),
        minimax_tts_voice_id=minimax_tts.get("voice_id", "male-qn-qingse"),
        minimax_tts_speed=float(minimax_tts.get("speed", 1.0)),
        minimax_tts_volume=float(minimax_tts.get("volume", 1.0)),
        minimax_tts_pitch=int(minimax_tts.get("pitch", 0)),
        minimax_tts_timeout_seconds=float(
            minimax_tts.get("timeout_seconds", 120)
        ),
        minimax_tts_emotion=str(minimax_tts.get("emotion", "")).strip(),
        minimax_tts_pronunciations=[
            str(value).strip()
            for value in minimax_tts.get("pronunciations", [])
            if str(value).strip()
        ],
        tts_chunk_min_seconds=max(
            1.0, float(minimax_tts.get("chunk_min_seconds", 6.0))
        ),
        tts_chunk_target_seconds=max(
            2.0, float(minimax_tts.get("chunk_target_seconds", 14.0))
        ),
        tts_chunk_max_seconds=max(
            3.0, float(minimax_tts.get("chunk_max_seconds", 22.0))
        ),
        tts_chunk_gap_ms=max(
            0, int(minimax_tts.get("chunk_gap_ms", 800))
        ),
        tts_chunk_max_chars=max(
            20, int(minimax_tts.get("chunk_max_chars", 120))
        ),
        tts_tempo_min=min(
            1.0, max(0.5, float(minimax_tts.get("tempo_min", 0.92)))
        ),
        tts_tempo_max=max(
            1.0, min(2.0, float(minimax_tts.get("tempo_max", 1.08)))
        ),
        tts_boundary_fade_ms=max(
            0, min(250, int(minimax_tts.get("boundary_fade_ms", 40)))
        ),
        audio_separator_enabled=bool(audio_separator.get("enabled", True)),
        audio_separator_python=resolved(
            audio_separator.get(
                "python",
                ".venv-audio-separator/Scripts/python.exe",
            )
        ),
        audio_separator_script=resolved(
            audio_separator.get("script", "scripts/audio_separator_smoke.py")
        ),
        audio_separator_model_dir=resolved(
            audio_separator.get("model_dir", "work/audio_separator_models")
        ),
        audio_separator_preset=audio_separator.get(
            "preset", "instrumental_clean"
        ),
        audio_separator_timeout_seconds=max(
            300, int(audio_separator.get("timeout_seconds", 21600))
        ),
        background_mix_volume=float(
            audio_separator.get("background_volume", 1.0)
        ),
        voice_mix_volume=float(audio_separator.get("voice_volume", 1.0)),
        krillin_repo=resolved(krillin.get("repo_dir", "components/KrillinAI")),
        krillin_executable=resolved(
            krillin.get("executable", "components/KrillinAI/build/krillinai-cli.exe")
        ),
        origin_language=krillin.get("origin_language", "en"),
        target_language=krillin.get("target_language", "zh_cn"),
        tts_provider=krillin.get("tts_provider", "edge-tts"),
        tts_voice=krillin.get("tts_voice", "zh-CN-YunxiNeural"),
        audio_cpp_base_url=audio_cpp.get(
            "base_url", "http://127.0.0.1:8080"
        ).rstrip("/"),
        audio_cpp_model=audio_cpp.get("model", "index-tts2"),
        audio_cpp_voice_ref=resolved(
            audio_cpp.get(
                "voice_ref",
                "D:/tts/references/__hearme_8s.wav",
            )
        ),
        audio_cpp_reference_text=audio_cpp.get("reference_text", ""),
        audio_cpp_language=audio_cpp.get("language", "zh"),
        audio_cpp_timeout_seconds=float(audio_cpp.get("timeout_seconds", 300)),
        social_repo=resolved(social.get("repo_dir", "components/social-auto-upload")),
        social_python=resolved(social.get("python", ".venv/Scripts/python.exe")),
        bilibili_account=social.get("account", "creator"),
        bilibili_tid=int(social.get("bilibili_tid", 201)),
        bilibili_upload_line=str(social.get("upload_line", "cnbd")).strip(),
        bilibili_upload_limit=max(1, int(social.get("upload_limit", 1))),
        tags=list(social.get("tags", ["知识", "科普", "翻译"])),
        cover_width=int(cover.get("width", 1920)),
        cover_height=int(cover.get("height", 1080)),
        cover_brand=cover.get("brand", "知识译站"),
        cover_accent=cover.get("accent", "#00A1D6"),
        cover_ai_enabled=bool(cover.get("ai_enabled", False)),
        cover_seedream_api_key=(
            os.getenv(cover.get("api_key_env", "ARK_API_KEY"), "")
            or get_seedream_key()
        ),
        cover_seedream_region=cover.get("region", "ap-southeast-1"),
        cover_seedream_model=cover.get(
            "model", "dola-seedream-5-0-pro-260628"
        ),
        cover_seedream_size=str(cover.get("request_size", "")).strip(),
        cover_seedream_timeout_seconds=float(cover.get("timeout_seconds", 180)),
        cover_seedream_watermark=bool(cover.get("watermark", False)),
    )
