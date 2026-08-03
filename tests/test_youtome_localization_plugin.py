from __future__ import annotations

import json
from pathlib import Path

import pytest

from transfer_hub.core.localization import LocalizationRequest
from transfer_hub.plugins.localization.quality import LocalizationQualityGate
from transfer_hub.plugins.localization.native import (
    NativeLocalizationEngine,
    RunnerLocalizationEngine,
)
from transfer_hub.plugins.localization.youtome import (
    YOUTOME_REQUIRED_MODULE_SLOTS,
    YoutomeLocalizationEngine,
    YoutomeModuleBinding,
    YoutomeModuleLock,
)


def test_youtome_uses_neutral_runner_base_not_retired_native_identity() -> None:
    assert issubclass(YoutomeLocalizationEngine, RunnerLocalizationEngine)
    assert not issubclass(YoutomeLocalizationEngine, NativeLocalizationEngine)


class Runtime:
    def __init__(self) -> None:
        self.checkpoint = None

    def report_stage(self, _stage, _status, _payload) -> None:
        pass

    def save_checkpoint(self, state) -> None:
        self.checkpoint = dict(state)

    def load_checkpoint(self):
        return self.checkpoint

    def is_cancelled(self) -> bool:
        return False


def binding(slot: str, version: str = "1.0.0") -> YoutomeModuleBinding:
    return YoutomeModuleBinding(
        slot=slot,
        provider_id=f"test.{slot}",
        provider_version=version,
        interface_id=f"youtome.{slot}",
        interface_version="1.0.0",
        input_schema_versions={f"{slot}-input": "1"},
        output_schema_versions={f"{slot}-artifact": "1"},
    )


def module_lock(**versions: str) -> YoutomeModuleLock:
    return YoutomeModuleLock(
        tuple(binding(slot, versions.get(slot, "1.0.0")) for slot in YOUTOME_REQUIRED_MODULE_SLOTS)
    )


def request(workspace: Path) -> LocalizationRequest:
    return LocalizationRequest(
        run_id="run-youtome-1",
        job_id="job-youtome-1",
        candidate_id="candidate-youtome-1",
        source_url="https://www.youtube.com/watch?v=authorized",
        source_video=None,
        source_language="en",
        target_language="zh-CN",
        workspace=workspace,
        prepared_subtitle=None,
        profile="youtome-production",
        idempotency_key="localization:candidate-youtome-1:youtome",
    )


def test_youtome_freezes_module_lock_and_uses_common_engine_contract(
    tmp_path: Path,
) -> None:
    final_video = tmp_path / "final.mp4"
    target_subtitle = tmp_path / "target.srt"
    final_video.write_bytes(b"video")
    target_subtitle.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n中文配音\n",
        encoding="utf-8",
    )
    frozen_modules = module_lock()

    def runner(_request, *, stage_callback, checkpoint):
        assert checkpoint is None
        stage_callback("render", "succeeded", {})
        return {
            "ok": True,
            "route": "generated_localization",
            "artifacts": {
                "final_video": final_video,
                "target_subtitle": target_subtitle,
            },
        }

    engine = YoutomeLocalizationEngine(
        runner,
        module_lock=frozen_modules,
        engine_version="1.2.0",
        configuration_fingerprint="configuration-sha256",
    )

    result = engine.execute(request(tmp_path), Runtime())

    assert result.engine_id == "youtome"
    assert result.engine_version == "1.2.0"
    assert engine.descriptor.artifact_schema_versions["final_video"] == "1"
    assert (
        "replaceable_translation_and_separation_modules"
        in engine.descriptor.capabilities
    )
    receipt_path = result.artifact("engine_receipt").path
    assert receipt_path.name == "youtome_engine_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["engine_metadata"]["module_lock"] == frozen_modules.to_dict()
    assert (
        receipt["engine_metadata"]["module_lock_fingerprint"]
        == frozen_modules.fingerprint
    )
    assert receipt["engine_metadata"]["hot_swappable_slots"] == [
        "subtitle-translation",
        "audio-separation",
    ]

    quality = LocalizationQualityGate(
        allowed_root=tmp_path,
        media_probe=lambda _path: {
            "video_stream": True,
            "audio_stream": True,
            "duration_seconds": 1.0,
        },
    ).validate(result)
    assert quality.passed is True
    assert quality.evidence["engine_specific"]["module_lock_verified"] is True


def test_youtome_module_lock_requires_every_slot_and_changes_fingerprint() -> None:
    with pytest.raises(ValueError, match="missing=render"):
        YoutomeModuleLock(
            tuple(
                binding(slot)
                for slot in YOUTOME_REQUIRED_MODULE_SLOTS
                if slot != "render"
            )
        )

    first = module_lock()
    changed = module_lock(dubbing="2.0.0")

    assert first.fingerprint != changed.fingerprint
