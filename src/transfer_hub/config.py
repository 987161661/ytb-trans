from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .credentials import get_minimax_key, get_youtube_key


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
    selection_creator_sample_size: int = 10
    selection_videos_per_creator: int = 2
    selection_related_video_count: int = 10
    selection_related_topic_query_limit: int = 4
    selection_pi_enabled: bool = True
    selection_pi_node_command: str = "node"
    selection_pi_script: Path = Path(
        "components/pi-selection-agent/index.mjs"
    )
    selection_pi_timeout_seconds: float = 600
    selection_model_path: Path = Path(
        "data/models/topic_selection_weights.json"
    )
    selection_feedback_min_samples: int = 20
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
    worker_lease_seconds: int = 900
    worker_concurrency: int = 5
    production_localization_concurrency: int = 4
    production_campaign_wip: int = 5
    production_campaign_queue_limit: int = 8
    production_campaign_tick_seconds: int = 5
    gpu_memory_budget_gib: int = 20
    gpu_audio_separation_gib: int = 8
    gpu_dubbing_render_gib: int = 12
    gpu_dubbing_resident_gib: int = 4
    gpu_cover_generation_gib: int = 8
    minimax_enabled: bool = False
    minimax_region: str = "cn"
    minimax_credential_product: str = "token_plan"
    minimax_api_key: str = ""
    minimax_model: str = "MiniMax-M3"
    minimax_timeout_seconds: float = 60
    minimax_max_transient_attempts: int = 6
    subtitle_translation_max_parallel: int = 4
    minimax_vision_command: str = "uvx"
    minimax_vision_package: str = "minimax-coding-plan-mcp"
    minimax_vision_timeout_seconds: float = 120
    dubbing_max_drift_seconds: float = 3.0
    dubbing_post_tempo_min: float = 0.97
    dubbing_post_tempo_max: float = 1.5
    dubbing_asr_max_cer: float = 0.02
    dubbing_tail_margin_ms: int = 80
    dubbing_analysis_url: str = "http://127.0.0.1:8081"
    dubbing_analysis_timeout_seconds: float = 360
    voxcpm_base_url: str = "http://127.0.0.1:8090"
    voxcpm_python: Path = Path(
        "components/YouDub-webui/.venv/Scripts/python.exe"
    )
    voxcpm_server_script: Path = Path("scripts/voxcpm_native_server.py")
    voxcpm_model_dir: Path = Path(
        "components/YouDub-webui/data/modelscope/OpenBMB__VoxCPM2"
    )
    voxcpm_startup_timeout_seconds: float = 120
    voxcpm_request_timeout_seconds: float = 600
    voxcpm_min_reference_ms: int = 1200
    voxcpm_min_reference_rms: float = 100.0
    voxcpm_max_continuation_gap_ms: int = 1200
    voxcpm_reference_rms_threshold: float = 2500.0
    voxcpm_speaker_reference_fallback: bool = True
    voxcpm_cfg_value: float = 2.0
    voxcpm_inference_timesteps: int = 20
    dubbing_analysis_models: dict[str, str] = field(
        default_factory=lambda: {
            "gateway": "local-audio-analysis-v2.4-managed-bounded-asr",
            "diarization": "sortformer-4spk-v1",
            "asr": "qwen3-asr-1.7b",
            "forced_aligner": "qwen3-forced-aligner-0.6b",
            "emotion_events": "sensevoice-small",
        }
    )
    dubbing_sidechain_threshold: float = 0.08
    dubbing_sidechain_ratio: float = 3.0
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
    social_repo: Path = Path("components/social-auto-upload")
    social_python: Path = Path(".venv/Scripts/python.exe")
    bilibili_account: str = "creator"
    bilibili_tid: int = 201
    bilibili_upload_line: str = "cnbd"
    bilibili_upload_limit: int = 1
    bilibili_submit_mode: str = "web"
    bilibili_min_submit_interval_seconds: int = 3600
    bilibili_https_proxy: str = ""
    tags: list[str] = field(default_factory=lambda: ["知识", "科普", "翻译"])
    cover_width: int = 1920
    cover_height: int = 1080
    cover_brand: str = "知识译站"
    cover_accent: str = "#00A1D6"
    cover_ai_enabled: bool = False
    cover_comfyui_url: str = "http://127.0.0.1:8188"
    cover_comfyui_timeout_seconds: float = 1200
    cover_comfyui_unet: str = "flux-2-klein-base-4b.safetensors"
    cover_comfyui_clip: str = "qwen_3_4b.safetensors"
    cover_comfyui_vae: str = "flux2-vae.safetensors"
    cover_comfyui_steps: int = 20
    localization_default_engine: str = "youtome"
    localization_youtome_profile: str = "youtome-production"
    localization_quality_gate_version: str = "localization-quality-v1"
    youdub_repo: Path = Path("components/YouDub-webui")
    youdub_python: Path = Path(
        "components/YouDub-webui/.venv/Scripts/python.exe"
    )
    youdub_machine_script: Path = Path("scripts/youdub-machine-interface.py")
    youdub_profile: str = "default"
    youdub_timeout_seconds: int = 21600
    youdub_translate_concurrency: int = 4
    acceptance_per_engine: int = 2
    acceptance_max_attempts: int = 8
    acceptance_max_duration_seconds: int = 300
    acceptance_seed: str = "transfer-hub-modular-v1"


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
    selection = raw.get("selection", {})
    minimax = raw.get("minimax", {})
    subtitle_translation = raw.get("subtitle_translation", {})
    for retired_key in ("strategy", "batch_tokens"):
        if retired_key in subtitle_translation:
            raise ValueError(
                f"subtitle_translation.{retired_key} was retired; "
                "parallel-semantic is the only native translation strategy"
            )
    dubbing = raw.get("dubbing", {})
    voxcpm = raw.get("voxcpm", {})
    audio_separator = raw.get("audio_separator", {})
    krillin = raw.get("krillinai", {})
    social = raw.get("social_auto_upload", {})
    cover = raw.get("cover", {})
    cover_typography = raw.get("cover_typography", {})
    dedupe = raw.get("dedupe", {})
    radar = raw.get("radar", {})
    tasks = raw.get("tasks", {})
    resources = raw.get("resources", {})
    network = raw.get("network", {})
    localization = raw.get("localization", {})
    youdub = raw.get("youdub", {})
    acceptance = raw.get("acceptance", {})
    localization_default_engine = str(
        localization.get("default_engine", "youtome")
    ).strip().lower()
    if localization_default_engine not in {"youtome", "youdub"}:
        raise ValueError(
            "localization.default_engine must be 'youtome' or 'youdub'; "
            "the native engine is retired"
        )
    bilibili_submit_mode = str(social.get("submit", "web")).strip().lower()
    if bilibili_submit_mode not in {"app", "web", "b-cut-android"}:
        raise ValueError(
            "social_auto_upload.submit must be 'app', 'web', or 'b-cut-android'"
        )

    def resolved(value: str) -> Path:
        candidate = Path(value)
        return candidate if candidate.is_absolute() else (root / candidate).resolve()

    api_env = youtube.get("api_key_env", "YOUTUBE_DATA_API_KEY")
    minimax_region = minimax.get("region", "cn")
    minimax_product = minimax.get("credential_product", "token_plan")
    minimax_api_key = os.getenv(
        minimax.get("api_key_env", "MINIMAX_API_KEY"), ""
    ) or get_minimax_key(minimax_region, minimax_product)
    network_https_proxy = (
        os.getenv("TRANSFER_HUB_HTTPS_PROXY", "")
        or str(network.get("https_proxy", "")).strip()
    )
    gpu_memory_budget_gib = max(
        1, min(64, int(resources.get("gpu_memory_budget_gib", 20)))
    )

    def gpu_units(name: str, default: int) -> int:
        return max(
            1,
            min(gpu_memory_budget_gib, int(resources.get(name, default))),
        )

    gpu_dubbing_render_gib = gpu_units("gpu_dubbing_render_gib", 12)
    gpu_dubbing_resident_gib = max(
        1,
        min(
            gpu_dubbing_render_gib,
            int(resources.get("gpu_dubbing_resident_gib", 4)),
        ),
    )
    worker_concurrency = max(
        1, min(8, int(tasks.get("worker_concurrency", 5)))
    )
    production_localization_concurrency = max(
        1,
        min(
            worker_concurrency,
            int(
                tasks.get(
                    "production_localization_concurrency",
                    max(worker_concurrency - 1, 1),
                )
            ),
        ),
    )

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
        network_https_proxy=network_https_proxy,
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
        selection_creator_sample_size=max(
            1, int(selection.get("creator_sample_size", 10))
        ),
        selection_videos_per_creator=max(
            1, int(selection.get("videos_per_creator", 2))
        ),
        selection_related_video_count=max(
            1, int(selection.get("related_video_count", 10))
        ),
        selection_related_topic_query_limit=max(
            1, int(selection.get("related_topic_query_limit", 4))
        ),
        selection_pi_enabled=bool(selection.get("pi_enabled", True)),
        selection_pi_node_command=str(
            selection.get("node_command", "node")
        ).strip()
        or "node",
        selection_pi_script=resolved(
            selection.get(
                "pi_script",
                "components/pi-selection-agent/index.mjs",
            )
        ),
        selection_pi_timeout_seconds=max(
            30.0, float(selection.get("pi_timeout_seconds", 600))
        ),
        selection_model_path=resolved(
            selection.get(
                "model_path",
                "data/models/topic_selection_weights.json",
            )
        ),
        selection_feedback_min_samples=max(
            6, int(selection.get("feedback_min_samples", 20))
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
        worker_lease_seconds=max(1, int(tasks.get("lease_seconds", 900))),
        worker_concurrency=worker_concurrency,
        production_localization_concurrency=(
            production_localization_concurrency
        ),
        production_campaign_wip=max(
            1, min(5, int(tasks.get("production_campaign_wip", 5)))
        ),
        production_campaign_queue_limit=max(
            1, min(100, int(tasks.get("production_campaign_queue_limit", 8)))
        ),
        production_campaign_tick_seconds=max(
            1, min(60, int(tasks.get("campaign_tick_seconds", 5)))
        ),
        gpu_memory_budget_gib=gpu_memory_budget_gib,
        gpu_audio_separation_gib=gpu_units("gpu_audio_separation_gib", 8),
        gpu_dubbing_render_gib=gpu_dubbing_render_gib,
        gpu_dubbing_resident_gib=gpu_dubbing_resident_gib,
        gpu_cover_generation_gib=gpu_units("gpu_cover_generation_gib", 8),
        minimax_enabled=bool(minimax.get("enabled", False)),
        minimax_region=minimax_region,
        minimax_credential_product=minimax_product,
        minimax_api_key=minimax_api_key,
        minimax_model=minimax.get("model", "MiniMax-M3"),
        minimax_timeout_seconds=float(minimax.get("timeout_seconds", 60)),
        minimax_max_transient_attempts=max(
            1, int(minimax.get("max_transient_attempts", 6))
        ),
        subtitle_translation_max_parallel=max(
            1,
            min(8, int(subtitle_translation.get("max_parallel", 4))),
        ),
        minimax_vision_command=minimax.get("vision_command", "uvx"),
        minimax_vision_package=minimax.get(
            "vision_package", "minimax-coding-plan-mcp"
        ),
        minimax_vision_timeout_seconds=float(
            minimax.get("vision_timeout_seconds", 120)
        ),
        dubbing_max_drift_seconds=min(
            3.0,
            max(0.0, float(dubbing.get("max_drift_seconds", 3.0))),
        ),
        dubbing_post_tempo_min=max(
            0.97,
            min(
                1.0,
                float(dubbing.get("post_tempo_min", 0.97)),
            ),
        ),
        dubbing_post_tempo_max=min(
            1.5,
            max(
                1.0,
                float(dubbing.get("post_tempo_max", 1.2)),
            ),
        ),
        dubbing_asr_max_cer=min(
            0.02,
            max(0.0, float(dubbing.get("asr_max_cer", 0.02))),
        ),
        dubbing_tail_margin_ms=max(
            80, int(dubbing.get("tail_margin_ms", 80))
        ),
        dubbing_analysis_url=str(
            dubbing.get("analysis_url", "http://127.0.0.1:8081")
        ).rstrip("/"),
        dubbing_analysis_timeout_seconds=max(
            30.0,
            float(dubbing.get("analysis_timeout_seconds", 360)),
        ),
        voxcpm_base_url=str(
            voxcpm.get("base_url", "http://127.0.0.1:8090")
        ).rstrip("/"),
        voxcpm_python=resolved(
            voxcpm.get(
                "python",
                "components/YouDub-webui/.venv/Scripts/python.exe",
            )
        ),
        voxcpm_server_script=resolved(
            voxcpm.get("server_script", "scripts/voxcpm_native_server.py")
        ),
        voxcpm_model_dir=resolved(
            voxcpm.get(
                "model_dir",
                "components/YouDub-webui/data/modelscope/OpenBMB__VoxCPM2",
            )
        ),
        voxcpm_startup_timeout_seconds=max(
            10.0, float(voxcpm.get("startup_timeout_seconds", 120))
        ),
        voxcpm_request_timeout_seconds=max(
            60.0, float(voxcpm.get("request_timeout_seconds", 600))
        ),
        voxcpm_min_reference_ms=max(
            200, int(voxcpm.get("min_reference_ms", 1200))
        ),
        voxcpm_min_reference_rms=max(
            0.0, float(voxcpm.get("min_reference_rms", 100.0))
        ),
        voxcpm_max_continuation_gap_ms=max(
            100, int(voxcpm.get("max_continuation_gap_ms", 1200))
        ),
        voxcpm_reference_rms_threshold=max(
            0.0, float(voxcpm.get("reference_rms_threshold", 2500.0))
        ),
        voxcpm_speaker_reference_fallback=bool(
            voxcpm.get("speaker_reference_fallback", True)
        ),
        voxcpm_cfg_value=max(
            0.1, float(voxcpm.get("cfg_value", 2.0))
        ),
        voxcpm_inference_timesteps=max(
            1, int(voxcpm.get("inference_timesteps", 20))
        ),
        dubbing_analysis_models={
            str(key): str(value)
            for key, value in dubbing.get(
                "analysis_models",
                {
                    "gateway": "local-audio-analysis-v2.4-managed-bounded-asr",
                    "diarization": "sortformer-4spk-v1",
                    "asr": "qwen3-asr-0.6b",
                    "forced_aligner": "qwen3-forced-aligner-0.6b",
                    "emotion_events": "sensevoice-small",
                },
            ).items()
        },
        dubbing_sidechain_threshold=min(
            1.0,
            max(
                0.001,
                float(dubbing.get("sidechain_threshold", 0.08)),
            ),
        ),
        dubbing_sidechain_ratio=max(
            1.0, float(dubbing.get("sidechain_ratio", 3.0))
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
        social_repo=resolved(social.get("repo_dir", "components/social-auto-upload")),
        social_python=resolved(social.get("python", ".venv/Scripts/python.exe")),
        bilibili_account=social.get("account", "creator"),
        bilibili_tid=int(social.get("bilibili_tid", 201)),
        bilibili_upload_line=str(social.get("upload_line", "cnbd")).strip(),
        bilibili_upload_limit=max(1, int(social.get("upload_limit", 1))),
        bilibili_submit_mode=bilibili_submit_mode,
        bilibili_min_submit_interval_seconds=max(
            0,
            min(
                6 * 60 * 60,
                int(social.get("min_submit_interval_seconds", 3600)),
            ),
        ),
        bilibili_https_proxy=str(social.get("https_proxy", "")).strip(),
        tags=list(social.get("tags", ["知识", "科普", "翻译"])),
        cover_width=int(cover.get("width", 1920)),
        cover_height=int(cover.get("height", 1080)),
        cover_brand=cover.get("brand", "知识译站"),
        cover_accent=cover.get("accent", "#00A1D6"),
        cover_ai_enabled=bool(cover.get("ai_enabled", False)),
        cover_comfyui_url=str(
            cover_typography.get("comfyui_url", "http://127.0.0.1:8188")
        ).rstrip("/"),
        cover_comfyui_timeout_seconds=float(
            cover_typography.get("timeout_seconds", 1200)
        ),
        cover_comfyui_unet=str(
            cover_typography.get(
                "unet", "flux-2-klein-base-4b.safetensors"
            )
        ).strip(),
        cover_comfyui_clip=str(
            cover_typography.get("clip", "qwen_3_4b.safetensors")
        ).strip(),
        cover_comfyui_vae=str(
            cover_typography.get("vae", "flux2-vae.safetensors")
        ).strip(),
        cover_comfyui_steps=max(
            1, int(cover_typography.get("steps", 20))
        ),
        localization_default_engine=localization_default_engine,
        localization_youtome_profile=str(
            localization.get("youtome_profile", "youtome-production")
        ).strip(),
        localization_quality_gate_version=str(
            localization.get(
                "quality_gate_version", "localization-quality-v1"
            )
        ).strip(),
        youdub_repo=resolved(
            youdub.get("repo_dir", "components/YouDub-webui")
        ),
        youdub_python=resolved(
            youdub.get(
                "python", "components/YouDub-webui/.venv/Scripts/python.exe"
            )
        ),
        youdub_machine_script=resolved(
            youdub.get(
                "machine_script", "scripts/youdub-machine-interface.py"
            )
        ),
        youdub_profile=str(youdub.get("profile", "default")).strip(),
        youdub_timeout_seconds=max(
            60, int(youdub.get("timeout_seconds", 21600))
        ),
        youdub_translate_concurrency=max(
            1, min(32, int(youdub.get("translate_concurrency", 4)))
        ),
        acceptance_per_engine=max(
            1, int(acceptance.get("per_engine", 2))
        ),
        acceptance_max_attempts=max(
            1, int(acceptance.get("max_attempts", 8))
        ),
        acceptance_max_duration_seconds=max(
            15, int(acceptance.get("max_duration_seconds", 300))
        ),
        acceptance_seed=str(
            acceptance.get("seed", "transfer-hub-modular-v1")
        ).strip(),
    )
