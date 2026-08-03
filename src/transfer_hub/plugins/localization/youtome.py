"""YouToMe modular localization engine and frozen internal module assembly."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

from .native import NativeLocalizationRunner, RunnerLocalizationEngine


YOUTOME_ENGINE_ID = "youtome"
YOUTOME_MODULE_LOCK_SCHEMA_VERSION = "1.0.0"
YOUTOME_REQUIRED_MODULE_SLOTS = (
    "source-input",
    "subtitle-translation",
    "semantic-segmentation",
    "audio-separation",
    "dubbing",
    "render",
)


@dataclass(frozen=True, slots=True)
class YoutomeModuleBinding:
    """One provider frozen into a named YouToMe engine module slot."""

    slot: str
    provider_id: str
    provider_version: str
    interface_id: str
    interface_version: str
    input_schema_versions: Mapping[str, str]
    output_schema_versions: Mapping[str, str]

    def __post_init__(self) -> None:
        required = {
            "slot": self.slot,
            "provider_id": self.provider_id,
            "provider_version": self.provider_version,
            "interface_id": self.interface_id,
            "interface_version": self.interface_version,
        }
        missing = tuple(key for key, value in required.items() if not value.strip())
        if missing:
            raise ValueError(
                "YouToMe module binding is missing: " + ", ".join(missing)
            )
        if any(
            not str(kind).strip() or not str(version).strip()
            for kind, version in {
                **self.input_schema_versions,
                **self.output_schema_versions,
            }.items()
        ):
            raise ValueError("YouToMe artifact schema versions must not be empty")
        object.__setattr__(
            self,
            "input_schema_versions",
            MappingProxyType(dict(self.input_schema_versions)),
        )
        object.__setattr__(
            self,
            "output_schema_versions",
            MappingProxyType(dict(self.output_schema_versions)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot": self.slot,
            "provider_id": self.provider_id,
            "provider_version": self.provider_version,
            "interface_id": self.interface_id,
            "interface_version": self.interface_version,
            "inputs": dict(self.input_schema_versions),
            "outputs": dict(self.output_schema_versions),
        }


@dataclass(frozen=True, slots=True)
class YoutomeModuleLock:
    """Immutable provider selection used by one YouToMe engine run."""

    bindings: tuple[YoutomeModuleBinding, ...]
    schema_version: str = YOUTOME_MODULE_LOCK_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.schema_version.strip():
            raise ValueError("YouToMe module lock schema version must not be empty")
        slots = tuple(binding.slot for binding in self.bindings)
        if len(slots) != len(set(slots)):
            raise ValueError("YouToMe module lock contains duplicate slots")
        missing = set(YOUTOME_REQUIRED_MODULE_SLOTS) - set(slots)
        unknown = set(slots) - set(YOUTOME_REQUIRED_MODULE_SLOTS)
        if missing or unknown:
            details = []
            if missing:
                details.append("missing=" + ",".join(sorted(missing)))
            if unknown:
                details.append("unknown=" + ",".join(sorted(unknown)))
            raise ValueError("invalid YouToMe module lock: " + "; ".join(details))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "bindings": [
                binding.to_dict()
                for binding in sorted(self.bindings, key=lambda item: item.slot)
            ],
        }

    @property
    def fingerprint(self) -> str:
        encoded = json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


class YoutomeLocalizationEngine(RunnerLocalizationEngine):
    """Transfer Hub's modular engine behind the shared localization seam.

    Provider selection is frozen in ``module_lock``. Replacing a provider is
    therefore hot for future runs without mutating an already-started run.
    """

    engine_id = YOUTOME_ENGINE_ID

    def __init__(
        self,
        runner: NativeLocalizationRunner,
        *,
        module_lock: YoutomeModuleLock,
        engine_version: str = "1.0.0",
        profiles: tuple[str, ...] = ("default", "youtome-production"),
        configuration_fingerprint: str = "",
    ) -> None:
        self.module_lock = module_lock
        super().__init__(
            runner,
            engine_version=engine_version,
            profiles=profiles,
            configuration_fingerprint=configuration_fingerprint,
            engine_metadata={
                "module_lock": module_lock.to_dict(),
                "module_lock_fingerprint": module_lock.fingerprint,
                "checkpoint_compatibility": "same-engine-same-module-lock",
                "hot_swappable_slots": [
                    "subtitle-translation",
                    "audio-separation",
                ],
                "builtin_locked_slots": [
                    "source-input",
                    "semantic-segmentation",
                    "dubbing",
                    "render",
                ],
            },
            artifact_schema_versions={
                "final_video": "1",
                "target_subtitle": "1",
                "engine_receipt": "1",
                "background_audio": "1",
                "dubbed_audio": "1",
                "translation": "1",
                "timings": "1",
            },
        )

    def capabilities(self) -> tuple[str, ...]:
        return (
            *super().capabilities(),
            "end_to_end_localization",
            "frozen_internal_module_lock",
            "replaceable_translation_and_separation_modules",
            "versioned_internal_module_slots",
            "engine_isolated_workspace",
        )
