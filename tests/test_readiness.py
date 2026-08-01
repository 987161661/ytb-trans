from pathlib import Path

from transfer_hub.config import Settings
from transfer_hub.dubbing.voxcpm import VOXCPM_REFERENCE_PROTOCOL
from transfer_hub.readiness import RuntimeReadiness


def test_readiness_never_exposes_credentials(tmp_path: Path) -> None:
    secret = "secret-value-that-must-not-leak"
    settings = Settings(
        root=tmp_path,
        database=tmp_path / "data" / "transfer.db",
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
        youtube_api_key=secret,
        minimax_enabled=True,
        minimax_api_key=secret,
        minimax_model="MiniMax-M3",
    )
    settings.database.parent.mkdir()

    result = RuntimeReadiness(settings).inspect({"available": False})

    assert secret not in str(result)
    checks = {check["name"]: check for check in result["checks"]}
    assert checks["youtube_api"]["status"] == "ready"
    assert checks["minimax_m3"]["status"] == "ready"


def test_live_publish_requires_binary_flag_and_account(tmp_path: Path) -> None:
    social = tmp_path / "components" / "social-auto-upload"
    social.mkdir(parents=True)
    (social / "sau_cli.py").write_text("", encoding="utf-8")
    krillin = tmp_path / "krillin.exe"
    krillin.write_text("", encoding="utf-8")
    database = tmp_path / "data" / "transfer.db"
    database.parent.mkdir()
    settings = Settings(
        root=tmp_path,
        database=database,
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
        youtube_api_key="configured",
        minimax_enabled=True,
        minimax_api_key="configured",
        krillin_executable=krillin,
        social_repo=social,
        publish_enabled=False,
    )

    result = RuntimeReadiness(settings).inspect({"available": True, "source": "fixture"})

    assert result["live_publish_ready"] is False
    checks = {check["name"]: check for check in result["checks"]}
    assert checks["social_auto_upload"]["status"] == "degraded"
    assert checks["bilibili_account"]["status"] == "blocked"
    assert checks["trend_radar"]["status"] == "ready"


def test_ai_cover_is_a_live_publish_blocker_without_local_comfyui(
    tmp_path: Path,
) -> None:
    settings = Settings(
        root=tmp_path,
        database=tmp_path / "data" / "transfer.db",
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
        cover_ai_enabled=True,
        minimax_enabled=True,
        minimax_api_key="configured",
        cover_comfyui_url="http://127.0.0.1:1",
        cover_comfyui_timeout_seconds=0.1,
    )
    settings.database.parent.mkdir()

    result = RuntimeReadiness(settings).inspect({})

    checks = {check["name"]: check for check in result["checks"]}
    assert checks["cover_generation"]["status"] == "blocked"
    assert result["live_publish_ready"] is False


def test_minimax_tts_readiness_reuses_configured_token_plan_key(
    tmp_path: Path,
) -> None:
    database = tmp_path / "data" / "transfer.db"
    database.parent.mkdir()
    settings = Settings(
        root=tmp_path,
        database=database,
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
        minimax_enabled=True,
        minimax_api_key="configured-secret",
    )

    result = RuntimeReadiness(settings).inspect(
        audio_tts_status={"available": True, "model_available": True}
    )

    checks = {check["name"]: check for check in result["checks"]}
    assert checks["minimax_tts"]["status"] == "ready"
    assert "configured-secret" not in str(result)


def test_dubbing_v2_readiness_requires_primary_fallback_and_analysis(
    tmp_path: Path,
) -> None:
    references = []
    for role in ("host", "guest_1", "guest_2", "guest_3"):
        path = tmp_path / f"{role}.wav"
        path.write_bytes(b"synthetic")
        references.append(str(path))
    settings = Settings(
        root=tmp_path,
        database=tmp_path / "data" / "transfer.db",
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
        minimax_api_key="configured",
        dubbing_local_voice_refs=tuple(references),
    )

    result = RuntimeReadiness(settings).inspect(
        audio_tts_status={
            "primary": {"available": True, "model_available": True},
            "fallback": {"available": True, "models": ["index-tts2"]},
            "analysis": {
                "status": "ok",
                "protocol": "speaker-aware-elastic-dubbing-v2",
                "missing": [],
            },
        }
    )

    checks = {check["name"]: check for check in result["checks"]}
    assert checks["minimax_tts"]["status"] == "ready"
    assert checks["indextts2_fallback"]["status"] == "ready"
    assert checks["dubbing_analysis_v2"]["status"] == "ready"


def test_voxcpm_readiness_uses_active_local_services_without_edge_tts(
    tmp_path: Path,
) -> None:
    settings = Settings(
        root=tmp_path,
        database=tmp_path / "data" / "transfer.db",
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
        dubbing_protocol=VOXCPM_REFERENCE_PROTOCOL,
    )
    settings.database.parent.mkdir()

    result = RuntimeReadiness(settings).inspect(
        audio_tts_status={
            "voxcpm": {
                "status": "ok",
                "protocol": VOXCPM_REFERENCE_PROTOCOL,
            },
            "analysis": {
                "status": "ok",
                "protocol": "speaker-aware-elastic-dubbing-v2",
                "missing": [],
            },
        }
    )

    checks = {check["name"]: check for check in result["checks"]}
    assert checks["voxcpm"]["status"] == "ready"
    assert checks["dubbing_analysis_v2"]["status"] == "ready"
    assert "tool_edge-tts" not in checks
