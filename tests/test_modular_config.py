from __future__ import annotations

from pathlib import Path

import pytest

from transfer_hub.config import load_settings


def test_modular_localization_defaults_select_native_engine(
    tmp_path: Path,
) -> None:
    config = tmp_path / "config.toml"
    config.write_text("[app]\ndatabase='hub.sqlite'\n", encoding="utf-8")

    settings = load_settings(config)

    assert settings.localization_default_engine == "native"
    assert settings.localization_native_profile == "native-production"
    assert settings.youdub_profile == "default"
    assert settings.acceptance_per_engine == 2
    assert settings.acceptance_max_attempts == 8
    assert settings.youdub_repo == (tmp_path / "components/YouDub-webui").resolve()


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
native_profile = "quality"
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
    assert settings.localization_native_profile == "quality"
    assert settings.localization_quality_gate_version == "gate-v2"
    assert settings.youdub_profile == "en-zh"
    assert settings.youdub_timeout_seconds == 123
    assert settings.acceptance_per_engine == 3
    assert settings.acceptance_max_duration_seconds == 240
    assert settings.acceptance_seed == "stable"


def test_config_rejects_unknown_dubbing_protocol(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text(
        "[app]\ndatabase='hub.sqlite'\n"
        "[dubbing_v2]\nprotocol='retired-provider-v1'\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="dubbing_v2.protocol"):
        load_settings(config)
