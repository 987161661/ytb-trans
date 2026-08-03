from __future__ import annotations

from pathlib import Path

import pytest

from transfer_hub.config import load_settings


def test_modular_localization_defaults_select_youtome_engine(
    tmp_path: Path,
) -> None:
    config = tmp_path / "config.toml"
    config.write_text("[app]\ndatabase='hub.sqlite'\n", encoding="utf-8")

    settings = load_settings(config)

    assert settings.localization_default_engine == "youtome"
    assert settings.localization_youtome_profile == "youtome-production"
    assert settings.youdub_profile == "default"
    assert settings.acceptance_per_engine == 2
    assert settings.acceptance_max_attempts == 8
    assert settings.youdub_repo == (tmp_path / "components/YouDub-webui").resolve()
    assert settings.worker_concurrency == 5
    assert settings.production_localization_concurrency == 4
    assert settings.production_campaign_wip == 5
    assert settings.production_campaign_tick_seconds == 5
    assert settings.gpu_memory_budget_gib == 20
    assert settings.gpu_audio_separation_gib == 8
    assert settings.gpu_dubbing_render_gib == 12
    assert settings.gpu_dubbing_resident_gib == 4
    assert settings.gpu_cover_generation_gib == 8


def test_parallel_production_limits_are_bounded(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text(
        """
[app]
database = "hub.sqlite"

[tasks]
worker_concurrency = 99
production_campaign_wip = 0
campaign_tick_seconds = 999

[resources]
gpu_memory_budget_gib = 10
gpu_audio_separation_gib = 99
gpu_dubbing_render_gib = 0
gpu_dubbing_resident_gib = 9
gpu_cover_generation_gib = 6
""",
        encoding="utf-8",
    )

    settings = load_settings(config)

    assert settings.worker_concurrency == 8
    assert settings.production_localization_concurrency == 7
    assert settings.production_campaign_wip == 1
    assert settings.production_campaign_tick_seconds == 60
    assert settings.gpu_memory_budget_gib == 10
    assert settings.gpu_audio_separation_gib == 10
    assert settings.gpu_dubbing_render_gib == 1
    assert settings.gpu_dubbing_resident_gib == 1
    assert settings.gpu_cover_generation_gib == 6


def test_modular_localization_config_resolves_paths_without_secret_fields(
    tmp_path: Path,
) -> None:
    config = tmp_path / "config.toml"
    config.write_text(
        """
[app]
database = "hub.sqlite"

[localization]
default_engine = "youdub"
youtome_profile = "quality"
quality_gate_version = "gate-v2"

[youdub]
repo_dir = "vendor/youdub"
python = "vendor/youdub/.venv/Scripts/python.exe"
machine_script = "scripts/youdub-machine-interface.py"
profile = "en-zh"
timeout_seconds = 123

[acceptance]
per_engine = 3
max_attempts = 9
max_duration_seconds = 240
seed = "stable"
""",
        encoding="utf-8",
    )

    settings = load_settings(config)

    assert settings.localization_default_engine == "youdub"
    assert settings.localization_youtome_profile == "quality"
    assert settings.localization_quality_gate_version == "gate-v2"
    assert settings.youdub_profile == "en-zh"
    assert settings.youdub_timeout_seconds == 123
    assert settings.acceptance_per_engine == 3
    assert settings.acceptance_max_duration_seconds == 240
    assert settings.acceptance_seed == "stable"


def test_native_cannot_be_configured_as_default_engine(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text(
        "[localization]\ndefault_engine='native'\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="native engine is retired"):
        load_settings(config)


@pytest.mark.parametrize(
    ("deprecated_section", "expected_message"),
    [
        (
            "[subtitle_translation]\nstrategy='token-segment-parallel'\n",
            "subtitle_translation.strategy",
        ),
        (
            "[subtitle_translation]\nbatch_tokens=8000\n",
            "subtitle_translation.batch_tokens",
        ),
    ],
)
def test_config_rejects_retired_translation_options(
    tmp_path: Path,
    deprecated_section: str,
    expected_message: str,
) -> None:
    config = tmp_path / "config.toml"
    config.write_text(
        "[app]\ndatabase='hub.sqlite'\n" + deprecated_section,
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=expected_message):
        load_settings(config)
