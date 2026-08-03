from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from .acceptance import UnattendedLocalizationAcceptanceRunner
from .localization import LocalizationApplication
from ..adapters.audio_separator import STAGE_VERSION
from ..adapters.krillinai import SourceCaptionUnavailableError
from ..config import Settings
from ..core.errors import SourceNotLocalizableError
from ..core.localization import LocalizationRequest
from ..core.plugins import Capability, PluginDescriptor, PluginHealth
from ..credential_safety import build_credential_guard, create_verified_snapshot
from ..credentials import get_minimax_key, get_youtube_key
from ..dubbing.analysis import LocalAudioAnalysisClient
from ..dubbing.contracts import SEMANTIC_SEGMENTATION_VERSION
from ..dubbing.semantic_speech import SEMANTIC_SPEECH_PLAN_PROTOCOL
from ..dubbing.spoken_text import (
    MASTER_SCRIPT_SPOKEN_TEXT_PROTOCOL,
    SPOKEN_TEXT_PROTOCOL,
)
from ..dubbing.subtitles import parse_srt, srt_from_transcription, subtitle_overlap_count
from ..dubbing.voxcpm import (
    VOXCPM_GENERATION_POLICY,
    VOXCPM_REFERENCE_PROTOCOL,
    VOXCPM_SERVICE_GENERATION_POLICY,
)
from ..internal_module_manifest import (
    LOCALIZATION_QUALITY_MODULE_ID,
    LOCALIZATION_RUN_CONTROLLER_MODULE_ID,
    YOUTOME_ENGINE_MODULE_ID,
    YOUDUB_ENGINE_MODULE_ID,
)
from ..models import LicenseStatus, utc_now
from ..plugins.localization.native import NativeLocalizationEngine
from ..plugins.localization.quality import LocalizationQualityGate
from ..plugins.localization.youtome import (
    YoutomeLocalizationEngine,
    YoutomeModuleBinding,
    YoutomeModuleLock,
)
from ..plugins.localization.youdub import YouDubLocalizationEngine, YouDubMachineClient
from ..runtime.registry import PluginRegistry, configuration_fingerprint
from ..runtime.resources import PRIMARY_GPU_RESOURCE
from ..subtitle_translation import PARALLEL_SEMANTIC_PROTOCOL


FULL_CONTEXT_SUBTITLE_PROTOCOL = PARALLEL_SEMANTIC_PROTOCOL
SUBTITLE_POLICY = "native-source-language-minimax-required"
LOCALIZATION_BYPASS_PROTOCOL = "source-video-no-caption-passthrough-v1"
StageCallback = Callable[[str, str, dict[str, Any]], None]


class _LocalizationEnginePlugin:
    def __init__(self, engine: Any) -> None:
        self.engine = engine
        descriptor = engine.descriptor
        self._descriptor = PluginDescriptor(
            plugin_id=descriptor.engine_id,
            plugin_version=descriptor.engine_version,
            capabilities=(Capability.VIDEO_LOCALIZATION,),
            profiles=tuple(descriptor.profiles),
            configuration_schema_version=descriptor.configuration_schema_version,
            artifact_schema_versions=dict(descriptor.artifact_schema_versions),
        )

    @property
    def descriptor(self) -> PluginDescriptor:
        return self._descriptor

    def health(self) -> PluginHealth:
        return PluginHealth(available=True, status="ready")

    def preflight(self, configuration: dict[str, Any]) -> dict[str, Any]:
        return {
            "ready": True,
            "plugin_id": self._descriptor.plugin_id,
            "plugin_version": self._descriptor.plugin_version,
            "configuration_schema_version": (
                self._descriptor.configuration_schema_version
            ),
            "configuration_keys": tuple(sorted(configuration)),
        }


class LocalizationWorkflowApplication:
    """Own engine selection, frozen execution, bypass and migration paths."""

    def __init__(
        self,
        *,
        settings: Settings,
        store: Any,
        krillin: Any,
        module_catalog: Any,
        subtitle_translation: Any,
        audio_separation: Any,
        candidate_approval: Any,
        acceptance_service: Any | None = None,
        quality_gate_factory: Callable[..., Any] = LocalizationQualityGate,
    ) -> None:
        self.settings = settings
        self.store = store
        self.krillin = krillin
        self.module_catalog = module_catalog
        self._subtitle_translation = subtitle_translation
        self._audio_separation = audio_separation
        self._candidate_approval = candidate_approval
        self._acceptance_service = acceptance_service or self
        self.quality_gate_factory = quality_gate_factory
        self.subtitle_policy = SUBTITLE_POLICY
        self.subtitle_protocol = FULL_CONTEXT_SUBTITLE_PROTOCOL

    def translate_subtitles_once(
        self, candidate_id: str, *, reference_language: str | None = None
    ) -> dict[str, Any]:
        return self._subtitle_translation.translate_subtitles_once(
            candidate_id, reference_language=reference_language
        )

    def separate_audio(self, candidate_id: str) -> dict[str, Any]:
        return self._audio_separation.separate_audio(candidate_id)

    def _require_approved(self, candidate: dict[str, Any]) -> None:
        self._candidate_approval.require_approved(candidate)

    def assert_localization_modules_ready(
        self, engine_id: str | None = None
    ) -> None:
        selected_engine = (
            engine_id or self.localization_default_engine()
        ).strip().lower()
        engine_module_id = {
            "youtome": YOUTOME_ENGINE_MODULE_ID,
            "youdub": YOUDUB_ENGINE_MODULE_ID,
        }.get(selected_engine)
        roots = [
            LOCALIZATION_RUN_CONTROLLER_MODULE_ID,
            LOCALIZATION_QUALITY_MODULE_ID,
        ]
        if engine_module_id:
            roots.append(engine_module_id)
        self.module_catalog.assert_compatible(tuple(roots))

    def localize_or_bypass_missing_captions(
        self,
        candidate_id: str,
        *,
        engine_id: str | None = None,
        profile: str | None = None,
        job_id: str = "",
        stage_callback: StageCallback | None = None,
        subtitle_translator: Any | None = None,
        audio_separator: Any | None = None,
        resource_manager: Any | None = None,
        resource_owner: str = "",
        allow_legacy_engine: bool = False,
    ) -> dict[str, Any]:
        """Bypass translation/dubbing/render when YouTube has no captions."""
        self.module_catalog.assert_compatible(
            (LOCALIZATION_RUN_CONTROLLER_MODULE_ID,)
        )
        candidate = self.store.get_candidate(candidate_id)
        subtitle_dir = (
            self.settings.work_dir / candidate_id / "subtitle-comparison"
        )
        try:
            self.krillin.download_english_subtitle(
                candidate["source_url"],
                subtitle_dir,
                stem="english_official",
            )
        except SourceCaptionUnavailableError as exc:
            return self._bypass_localization(
                candidate_id,
                reason=str(exc),
                reason_code="no_source_captions",
                stage_callback=stage_callback,
            )
        try:
            return self.localize_with_engine(
                candidate_id,
                engine_id=engine_id,
                profile=profile,
                job_id=job_id,
                stage_callback=stage_callback,
                subtitle_translator=subtitle_translator,
                audio_separator=audio_separator,
                resource_manager=resource_manager,
                resource_owner=resource_owner,
                allow_legacy_engine=allow_legacy_engine,
            )
        except SourceNotLocalizableError as exc:
            if exc.reason_code not in {
                "no_dialogue",
                "non_substantive_dialogue",
                "non_speech_captions_only",
            }:
                raise
            return self._bypass_localization(
                candidate_id,
                reason=str(exc),
                reason_code=exc.reason_code,
                stage_callback=stage_callback,
            )
    def _bypass_localization(
        self,
        candidate_id: str,
        *,
        reason: str,
        reason_code: str,
        stage_callback: StageCallback | None = None,
    ) -> dict[str, Any]:
        candidate = self.store.get_candidate(candidate_id)
        self._require_approved(candidate)
        workdir = self.settings.work_dir / candidate_id / "localization"
        workdir.mkdir(parents=True, exist_ok=True)
        started = utc_now()
        origin_video = self.krillin.ensure_origin_video(
            candidate["source_url"], workdir
        )
        source_sha256 = self._file_sha256(origin_video)
        input_hash = self._hash(
            {
                "protocol": LOCALIZATION_BYPASS_PROTOCOL,
                "candidate_id": candidate_id,
                "source_url": candidate["source_url"],
                "source_video_sha256": source_sha256,
                "reason_code": reason_code,
            }
        )
        receipt = {
            "ok": True,
            "protocol": LOCALIZATION_BYPASS_PROTOCOL,
            "input_hash": input_hash,
            "bypassed": True,
            "reason": reason,
            "reason_code": reason_code,
            "translation_bypassed": True,
            "dubbing_bypassed": True,
            "render_bypassed": True,
            "source_video_sha256": source_sha256,
            "final_video_sha256": source_sha256,
            "final_video_is_source_video": True,
            "artifacts": {
                "origin_video": str(origin_video),
                "source_passthrough_video": str(origin_video),
                "final_video": str(origin_video),
            },
        }
        receipt_path = workdir / "localization_bypass_receipt.json"
        receipt_path.write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        for kind in (
            "origin_video",
            "source_passthrough_video",
            "final_video",
        ):
            self.store.save_artifact(candidate_id, kind, origin_video)
        self.store.save_artifact(
            candidate_id, "localization_bypass_receipt", receipt_path
        )
        metadata = dict(candidate.get("metadata") or {})
        metadata["localization_bypass"] = {
            "protocol": LOCALIZATION_BYPASS_PROTOCOL,
            "reason": reason,
            "reason_code": reason_code,
            "source_video_sha256": source_sha256,
            "created_at": utc_now(),
        }
        self.store.update_candidate(candidate_id, metadata=metadata)
        self.store.add_receipt(
            candidate_id,
            "localize",
            "succeeded",
            input_hash,
            receipt,
            started,
        )
        for stage in (
            "subtitle_full_context",
            "audio_separation",
            "dubbing",
            "mix",
            "render",
        ):
            self._notify_stage(
                stage_callback,
                stage,
                "succeeded",
                result={
                    "bypassed": True,
                    "reason": reason,
                    "reason_code": reason_code,
                },
            )
        return receipt
    def localize(
        self,
        candidate_id: str,
        dry_run: bool = True,
        *,
        stage_callback: StageCallback | None = None,
        subtitle_translator: Any | None = None,
        audio_separator: Any | None = None,
        resource_manager: Any | None = None,
        resource_owner: str = "",
        _persist_projection: bool = True,
        _allow_audio_rework: bool = False,
        _workspace: Path | None = None,
    ) -> dict[str, Any]:
        self.module_catalog.assert_compatible(
            (LOCALIZATION_RUN_CONTROLLER_MODULE_ID, YOUTOME_ENGINE_MODULE_ID)
        )
        candidate = self.store.get_candidate(candidate_id)
        if _allow_audio_rework:
            if (
                not str(candidate.get("authorization_ref") or "").strip()
                or str(candidate.get("license_status") or "")
                not in {
                    LicenseStatus.OWNED.value,
                    LicenseStatus.AUTHORIZED.value,
                    LicenseStatus.CC_ALLOWED.value,
                }
            ):
                raise PermissionError(
                    "audio rework requires the candidate's existing "
                    "authorization evidence"
                )
        else:
            self._require_approved(candidate)
        workdir = (
            _workspace.resolve()
            if _workspace is not None
            else self.settings.work_dir / candidate_id / "localization"
        )
        started = utc_now()
        input_hash = self._hash(
            {
                "url": candidate["source_url"],
                "origin": self.settings.origin_language,
                "target": self.settings.target_language,
                "subtitle_policy": self.subtitle_policy,
                "subtitle_protocol": self.subtitle_protocol,
                "subtitle_model": self.settings.minimax_model,
                "subtitle_translation_max_parallel": (
                    self.settings.subtitle_translation_max_parallel
                ),
                "dubbing_protocol": self.krillin.active_tts_protocol,
                "semantic_segmentation_version": (
                    SEMANTIC_SEGMENTATION_VERSION
                ),
                "spoken_text_protocol": SPOKEN_TEXT_PROTOCOL,
                "tts_model": str(self.settings.voxcpm_model_dir),
                "tts_cfg_value": self.settings.voxcpm_cfg_value,
                "tts_inference_timesteps": (
                    self.settings.voxcpm_inference_timesteps
                ),
                "tts_max_drift_seconds": (
                    self.settings.dubbing_max_drift_seconds
                ),
                "tts_post_tempo_min": self.settings.dubbing_post_tempo_min,
                "tts_post_tempo_max": self.settings.dubbing_post_tempo_max,
                "tts_asr_max_cer": self.settings.dubbing_asr_max_cer,
                "tts_tail_margin_ms": self.settings.dubbing_tail_margin_ms,
                "tts_analysis_models": self.settings.dubbing_analysis_models,
                "audio_separation_stage": STAGE_VERSION,
                "audio_separation_preset": self.settings.audio_separator_preset,
                "capability_plugins": {
                    "subtitle_translator": self._plugin_identity(
                        subtitle_translator
                    ),
                    "audio_separator": self._plugin_identity(
                        audio_separator
                    ),
                },
                "background_mix_volume": self.settings.background_mix_volume,
                "voice_mix_volume": self.settings.voice_mix_volume,
            }
        )
        translate_subtitle = (
            subtitle_translator.translate
            if subtitle_translator is not None
            else self.translate_subtitles_once
        )
        separate_source_audio = (
            audio_separator.separate
            if audio_separator is not None
            else self.separate_audio
        )

        def dubbing_resource_guard():
            if resource_manager is None or not resource_owner:
                raise RuntimeError("dubbing resource guard is not configured")
            return resource_manager.reservation(
                PRIMARY_GPU_RESOURCE,
                f"{resource_owner}:dubbing-synthesis",
                capacity=self.settings.gpu_memory_budget_gib,
                active_units=self.settings.gpu_dubbing_render_gib,
                idle_units=self.settings.gpu_dubbing_resident_gib,
            )

        try:
            subtitle_stage = None
            prepared_subtitle = None
            audio_stage = None
            prepared_background = None
            localization_route = self.krillin.resolve_localization_route(
                candidate["source_url"],
                override=candidate.get("metadata", {}).get("native_localization"),
                probe=not dry_run,
            )
            route_mode = localization_route["mode"]
            if route_mode == "native_audio_official_subtitle":
                if dry_run:
                    subtitle_stage = {
                        "protocol": self.subtitle_protocol,
                        "model": self.settings.minimax_model,
                        "source": (
                            "minimax_full_context_from_english_"
                            "official_comparison"
                        ),
                        "reference_language": localization_route[
                            "subtitle_language"
                        ],
                        "target_locale": self.settings.target_language,
                        "generated": True,
                        "planned": True,
                    }
                else:
                    self._notify_stage(
                        stage_callback, "subtitle_full_context", "started"
                    )
                    subtitle_stage = dict(
                        translate_subtitle(
                            candidate_id,
                            reference_language=localization_route[
                                "subtitle_language"
                            ],
                        )
                    )
                    prepared_subtitle = Path(
                        subtitle_stage["translated_subtitle"]
                    )
                    self._notify_stage(
                        stage_callback,
                        "subtitle_full_context",
                        "succeeded",
                        result=subtitle_stage,
                    )
                audio_stage = {
                    "stage_version": STAGE_VERSION,
                    "planned": False,
                    "bypassed": True,
                    "reason": "native_target_audio",
                }
                if not dry_run:
                    self._notify_stage(
                        stage_callback,
                        "audio_separation",
                        "succeeded",
                        result=audio_stage,
                    )
                    for stage in ("dubbing", "mix"):
                        self._notify_stage(
                            stage_callback,
                            stage,
                            "succeeded",
                            result={
                                "bypassed": True,
                                "reason": "native_target_audio",
                            },
                        )
                result = self.krillin.run_native_localization(
                    candidate["source_url"],
                    workdir,
                    localization_route,
                    prepared_subtitle=prepared_subtitle,
                    dry_run=dry_run,
                    stage_callback=stage_callback if not dry_run else None,
                )
                if prepared_subtitle is not None:
                    result["artifacts"]["minimax_contextual_subtitle"] = str(
                        prepared_subtitle
                    )
            elif route_mode == "native_audio_asr_subtitle" and not dry_run:
                self._notify_stage(
                    stage_callback, "subtitle_full_context", "started"
                )
                origin_video = self.krillin.acquire_native_audio_video(
                    candidate["source_url"], workdir, localization_route
                )
                subtitle_stage = self._transcribe_native_chinese_audio(
                    origin_video, workdir
                )
                self._notify_stage(
                    stage_callback,
                    "subtitle_full_context",
                    "succeeded",
                    result=subtitle_stage,
                )
                audio_stage = {
                    "stage_version": STAGE_VERSION,
                    "planned": False,
                    "bypassed": True,
                    "reason": "native_target_audio",
                }
                self._notify_stage(
                    stage_callback,
                    "audio_separation",
                    "succeeded",
                    result=audio_stage,
                )
                for stage in ("dubbing", "mix"):
                    self._notify_stage(
                        stage_callback,
                        stage,
                        "succeeded",
                        result={
                            "bypassed": True,
                            "reason": "native_target_audio",
                        },
                    )
                result = self.krillin.run_native_localization(
                    candidate["source_url"],
                    workdir,
                    localization_route,
                    prepared_subtitle=Path(
                        subtitle_stage["translated_subtitle"]
                    ),
                    dry_run=False,
                    stage_callback=stage_callback,
                )
                result["artifacts"]["native_audio_transcription_receipt"] = (
                    subtitle_stage["receipt"]
                )
                result["artifacts"]["native_audio_for_asr"] = str(
                    workdir / "native_audio_for_asr.wav"
                )
            elif not dry_run:
                operations: dict[str, Callable[[], dict[str, Any]]] = {}
                if _allow_audio_rework:
                    existing_artifacts = self.store.artifacts(candidate_id)
                    prepared_subtitle = Path(
                        existing_artifacts.get(
                            "target_subtitle",
                            str(workdir / "target_language_srt.srt"),
                        )
                    )
                    if not prepared_subtitle.is_file():
                        raise FileNotFoundError(
                            "audio rework requires the preserved target subtitle: "
                            f"{prepared_subtitle}"
                        )
                    subtitle_stage = {
                        "translated_subtitle": str(prepared_subtitle),
                        "protocol": "audio-rework-preserved-inputs-v1",
                        "reused": True,
                    }
                    self._notify_stage(
                        stage_callback, "subtitle_full_context", "started"
                    )
                    self._notify_stage(
                        stage_callback,
                        "subtitle_full_context",
                        "succeeded",
                        result=subtitle_stage,
                    )
                    if self.settings.audio_separator_enabled:
                        prepared_background = Path(
                            existing_artifacts.get(
                                "background_audio",
                                str(
                                    workdir
                                    / "audio_separation"
                                    / "background_preserved.wav"
                                ),
                            )
                        )
                        if not prepared_background.is_file():
                            raise FileNotFoundError(
                                "audio rework requires the preserved background "
                                f"track: {prepared_background}"
                            )
                        audio_stage = {
                            "stage_version": STAGE_VERSION,
                            "outputs": {
                                "background_preserved": {
                                    "path": str(prepared_background)
                                }
                            },
                            "protocol": "audio-rework-preserved-inputs-v1",
                            "reused": True,
                        }
                        self._notify_stage(
                            stage_callback, "audio_separation", "started"
                        )
                        self._notify_stage(
                            stage_callback,
                            "audio_separation",
                            "succeeded",
                            result=audio_stage,
                        )
                else:
                    operations["subtitle_full_context"] = (
                        (
                            lambda: dict(
                                translate_subtitle(
                                    candidate_id,
                                    reference_language=localization_route[
                                        "subtitle_language"
                                    ],
                                )
                            )
                        )
                        if route_mode == "official_subtitle_dubbing"
                        else lambda: dict(translate_subtitle(candidate_id))
                    )
                    if self.settings.audio_separator_enabled:
                        operations["audio_separation"] = lambda: dict(
                            separate_source_audio(candidate_id)
                        )

                def run_stage(
                    stage: str, operation: Callable[[], dict[str, Any]]
                ) -> dict[str, Any]:
                    self._notify_stage(stage_callback, stage, "started")
                    try:
                        stage_result = operation()
                    except Exception as exc:
                        self._notify_stage(
                            stage_callback,
                            stage,
                            "failed",
                            error=f"{type(exc).__name__}: {exc}",
                        )
                        raise
                    self._notify_stage(
                        stage_callback,
                        stage,
                        "succeeded",
                        result=stage_result,
                    )
                    return stage_result

                parallel_results: dict[str, dict[str, Any]] = {}
                if operations:
                    with ThreadPoolExecutor(
                        max_workers=len(operations),
                        thread_name_prefix=f"localize-{candidate_id[:8]}",
                    ) as executor:
                        futures = {
                            executor.submit(
                                run_stage, stage, operation
                            ): stage
                            for stage, operation in operations.items()
                        }
                        for future in as_completed(futures):
                            parallel_results[futures[future]] = future.result()
                if not _allow_audio_rework:
                    subtitle_stage = parallel_results[
                        "subtitle_full_context"
                    ]
                    prepared_subtitle = Path(
                        subtitle_stage["translated_subtitle"]
                    )
                    if self.settings.audio_separator_enabled:
                        audio_stage = parallel_results["audio_separation"]
                        prepared_background = Path(
                            audio_stage["outputs"]["background_preserved"][
                                "path"
                            ]
                        )
                run_kwargs: dict[str, Any] = {
                    "dry_run": False,
                    "prepared_subtitle": prepared_subtitle,
                    "prepared_background": prepared_background,
                    "creator_id": str(
                        candidate.get("creator_id")
                        or candidate.get("channel_id")
                        or candidate["source_url"]
                    ),
                    "stage_callback": stage_callback,
                }
                if resource_manager is not None and resource_owner:
                    run_kwargs["dubbing_resource_guard"] = (
                        dubbing_resource_guard
                    )
                result = self.krillin.run(
                    candidate["source_url"],
                    workdir,
                    **run_kwargs,
                )
                if route_mode == "official_subtitle_dubbing":
                    result["artifacts"]["minimax_contextual_subtitle"] = str(
                        prepared_subtitle
                    )
            else:
                result = self.krillin.run(
                    candidate["source_url"],
                    workdir,
                    dry_run=True,
                    prepared_subtitle=None,
                    prepared_background=None,
                    creator_id=str(
                        candidate.get("creator_id")
                        or candidate.get("channel_id")
                        or candidate["source_url"]
                    ),
                    stage_callback=None,
                )
            result["subtitle_stage"] = subtitle_stage or {
                "protocol": self.subtitle_protocol,
                "model": self.settings.minimax_model,
                "planned": True,
            }
            result["audio_separation_stage"] = audio_stage or {
                "stage_version": STAGE_VERSION,
                "preset": self.settings.audio_separator_preset,
                "planned": self.settings.audio_separator_enabled,
            }
            if _persist_projection:
                for kind, path in result.get("artifacts", {}).items():
                    self.store.save_artifact(candidate_id, kind, Path(path))
                status = "planned" if dry_run else "succeeded"
                self.store.add_receipt(
                    candidate_id, "localize", status, input_hash, result, started
                )
            return result
        except Exception as exc:
            if _persist_projection:
                self.store.add_receipt(
                    candidate_id,
                    "localize",
                    "failed",
                    input_hash,
                    {"error": str(exc)},
                    started,
                )
            raise
    def localize_with_engine(
        self,
        candidate_id: str,
        *,
        engine_id: str | None = None,
        profile: str | None = None,
        job_id: str = "",
        stage_callback: StageCallback | None = None,
        subtitle_translator: Any | None = None,
        audio_separator: Any | None = None,
        resource_manager: Any | None = None,
        resource_owner: str = "",
        allow_legacy_engine: bool = False,
    ) -> dict[str, Any]:
        """Run one frozen, recoverable end-to-end localization engine."""
        candidate = self.store.get_candidate(candidate_id)
        self._require_approved(candidate)
        selected_engine = (
            engine_id or self.localization_default_engine()
        ).strip().lower()
        if selected_engine == "native" and not allow_legacy_engine:
            raise ValueError(
                "native localization engine is retired; use youtome or youdub"
            )
        if selected_engine not in {"youtome", "youdub", "native"}:
            raise ValueError(f"unsupported localization engine: {selected_engine}")
        self.assert_localization_modules_ready(selected_engine)
        selected_profile = (
            profile
            or (
                self.settings.localization_youtome_profile
                if selected_engine == "youtome"
                else (
                    "native-production"
                    if selected_engine == "native"
                    else self.settings.youdub_profile
                )
            )
        ).strip()
        youtome_module_lock = (
            self._build_youtome_module_lock(
                subtitle_translator=subtitle_translator,
                audio_separator=audio_separator,
            )
            if selected_engine == "youtome"
            else None
        )
        engine_configuration = self._localization_engine_configuration(
            selected_engine, selected_profile
        )
        engine_configuration["capability_plugins"] = {
            "subtitle_translator": self._plugin_identity(
                subtitle_translator
            ),
            "audio_separator": self._plugin_identity(audio_separator),
        }
        if youtome_module_lock is not None:
            engine_configuration["module_lock"] = youtome_module_lock.to_dict()
            engine_configuration["module_lock_fingerprint"] = (
                youtome_module_lock.fingerprint
            )
        engine = self._build_localization_engine(
            selected_engine,
            configuration_fingerprint=configuration_fingerprint(
                engine_configuration
            ),
            stage_callback=stage_callback,
            subtitle_translator=subtitle_translator,
            audio_separator=audio_separator,
            youtome_module_lock=youtome_module_lock,
            resource_manager=resource_manager,
            resource_owner=resource_owner,
        )
        plugin = _LocalizationEnginePlugin(engine)
        registry = PluginRegistry(allowed_plugin_ids={selected_engine})
        registry.register(plugin)
        frozen = registry.freeze(
            Capability.VIDEO_LOCALIZATION,
            plugin_id=selected_engine,
            profile=selected_profile,
            configuration=engine_configuration,
            expected_version=plugin.descriptor.plugin_version,
        )
        configuration_fingerprint_value = (
            frozen.configuration_fingerprint
        )
        idempotency_key = (
            "localization-engine:v2:"
            f"{candidate_id}:{frozen.plugin_id}:"
            f"{frozen.plugin_version}:{frozen.profile}:"
            f"{configuration_fingerprint_value}:"
            f"{self.settings.localization_quality_gate_version}"
        )
        run_id = str(uuid.uuid5(uuid.NAMESPACE_URL, idempotency_key))
        workspace = (
            self.settings.work_dir
            / candidate_id
            / "localization"
            / selected_engine
        )
        if selected_engine == "native":
            # The native engine owns the established cache-aware workspace.
            workspace = self.settings.work_dir / candidate_id / "localization"
        workspace.mkdir(parents=True, exist_ok=True)
        effective_job_id = job_id.strip() or f"direct-{run_id}"
        request = LocalizationRequest(
            run_id=run_id,
            job_id=effective_job_id,
            candidate_id=candidate_id,
            source_url=str(candidate["source_url"]),
            source_video=None,
            source_language=self.settings.origin_language,
            target_language=self.settings.target_language,
            workspace=workspace,
            prepared_subtitle=None,
            profile=selected_profile,
            idempotency_key=idempotency_key,
        )
        application = LocalizationApplication(
            self.store,
            engine,
            self.quality_gate_factory(allowed_root=workspace),
            configuration_fingerprint=configuration_fingerprint_value,
            quality_gate_version=self.settings.localization_quality_gate_version,
        )
        result = application.execute(request)
        run = self.store.get_localization_run(run_id)
        return {
            "ok": True,
            "candidate_id": candidate_id,
            "run_id": run_id,
            "engine_id": result.engine_id,
            "engine_version": result.engine_version,
            "profile": result.profile,
            "route": result.route,
            "artifacts": {
                artifact.kind: str(artifact.path)
                for artifact in result.artifacts
            },
            "quality": dict((run.get("result") or {}).get("quality") or {}),
            "published": False,
        }
    def localization_default_engine(self) -> str:
        return str(
            self.store.localization_engine_control(
                self.settings.localization_default_engine
            )["engine_id"]
        )
    def localization_engine_control(self) -> dict[str, Any]:
        return self.store.localization_engine_control(
            self.settings.localization_default_engine
        )
    def set_localization_default_engine(
        self, engine_id: str
    ) -> dict[str, Any]:
        return self.store.set_localization_default_engine(engine_id)
    def run_localization_acceptance(
        self,
        *,
        report_path: str | Path = (
            "work/acceptance/localization-acceptance.json"
        ),
    ) -> dict[str, Any]:
        """Produce the bounded 2+2 engine acceptance matrix without publishing."""
        destination = Path(report_path)
        if not destination.is_absolute():
            destination = self.settings.root / destination
        runner = UnattendedLocalizationAcceptanceRunner(
            self._acceptance_service,
            credential_fingerprint=self.credential_fingerprint,
            seed=self.settings.acceptance_seed,
            per_engine=self.settings.acceptance_per_engine,
            max_attempts=self.settings.acceptance_max_attempts,
            max_duration_seconds=(
                self.settings.acceptance_max_duration_seconds
            ),
        )
        snapshot, _verification = create_verified_snapshot(self.settings)
        guard = build_credential_guard(self.settings)
        try:
            report = runner.run(destination)
        except Exception:
            current = guard.verify_snapshot(snapshot.path)
            if not current.matches_current:
                guard.restore_snapshot(snapshot.path)
            raise
        current = guard.verify_snapshot(snapshot.path)
        if not current.matches_current:
            guard.restore_snapshot(snapshot.path)
            raise RuntimeError(
                "credential guard detected drift after acceptance and "
                "restored the verified snapshot"
            )
        return report.to_dict()
    def credential_fingerprint(self) -> dict[str, Any]:
        """Return only presence and hashes for credential-bearing state."""
        credential_files = {
            "transfer_config": self.settings.root / "config.toml",
            "transfer_dpapi": (
                self.settings.root / "data" / "credentials.dpapi.json"
            ),
            "youdub_env": self.settings.youdub_repo / ".env",
            "bilibili_cookie": (
                self.settings.social_repo
                / "cookies"
                / f"bilibili_{self.settings.bilibili_account}.json"
            ),
        }
        inventory: dict[str, Any] = {
            name: self._credential_file_fingerprint(path)
            for name, path in credential_files.items()
        }
        inventory["youdub_cookies"] = self._credential_directory_fingerprint(
            self.settings.youdub_repo / "data" / "cookies"
        )
        inventory["youdub_settings"] = self._youdub_settings_fingerprint(
            self.settings.youdub_repo / "data" / "youdub.sqlite"
        )
        inventory["effective_credentials"] = {
            name: {
                "present": bool(value),
                "sha256": (
                    hashlib.sha256(value.encode("utf-8")).hexdigest()
                    if value
                    else ""
                ),
            }
            for name, value in {
                "youtube": get_youtube_key(),
                "minimax": get_minimax_key(
                    self.settings.minimax_region,
                    self.settings.minimax_credential_product,
                ),
            }.items()
        }
        return inventory
    def _build_localization_engine(
        self,
        engine_id: str,
        *,
        configuration_fingerprint: str,
        stage_callback: StageCallback | None,
        subtitle_translator: Any | None = None,
        audio_separator: Any | None = None,
        youtome_module_lock: YoutomeModuleLock | None = None,
        resource_manager: Any | None = None,
        resource_owner: str = "",
    ):
        if engine_id in {"native", "youtome"}:

            def native_runner(
                request: LocalizationRequest,
                *,
                stage_callback: Callable[[str, str, dict[str, Any]], None],
                checkpoint: dict[str, Any] | None,
            ) -> dict[str, Any]:
                del checkpoint

                def combined_callback(
                    stage: str, status: str, payload: dict[str, Any]
                ) -> None:
                    stage_callback(stage, status, payload)
                    if stage_callback_outer is not None:
                        stage_callback_outer(stage, status, payload)

                stage_callback_outer = stage_callback_for_call
                localization_dependencies: dict[str, Any] = {}
                if subtitle_translator is not None:
                    localization_dependencies["subtitle_translator"] = (
                        subtitle_translator
                    )
                if audio_separator is not None:
                    localization_dependencies["audio_separator"] = (
                        audio_separator
                    )
                if engine_id == "youtome":
                    localization_dependencies["_workspace"] = request.workspace
                if resource_manager is not None:
                    localization_dependencies["resource_manager"] = (
                        resource_manager
                    )
                if resource_owner:
                    localization_dependencies["resource_owner"] = resource_owner
                return self.localize(
                    request.candidate_id,
                    dry_run=False,
                    stage_callback=combined_callback,
                    _persist_projection=False,
                    **localization_dependencies,
                )

            stage_callback_for_call = stage_callback
            engine_version = (
                f"krillin+{VOXCPM_REFERENCE_PROTOCOL}+"
                f"{VOXCPM_GENERATION_POLICY}"
            )
            if engine_id == "youtome":
                if youtome_module_lock is None:
                    raise ValueError("YouToMe engine requires a frozen module lock")
                return YoutomeLocalizationEngine(
                    native_runner,
                    module_lock=youtome_module_lock,
                    engine_version=engine_version,
                    profiles=(
                        "default",
                        "youtome-production",
                        self.settings.localization_youtome_profile,
                    ),
                    configuration_fingerprint=configuration_fingerprint,
                )
            return NativeLocalizationEngine(
                native_runner,
                engine_version=engine_version,
                profiles=(
                    "default",
                    "native-production",
                ),
                configuration_fingerprint=configuration_fingerprint,
            )
        machine = YouDubMachineClient(
            self.settings.youdub_python,
            self.settings.youdub_repo,
            self.settings.youdub_machine_script,
            command_timeout_seconds=min(
                300, self.settings.youdub_timeout_seconds
            ),
            environment_loader=lambda: {
                "OPENAI_API_KEY": get_minimax_key(
                    self.settings.minimax_region,
                    self.settings.minimax_credential_product,
                ),
                "TRANSFER_HUB_YOUDUB_TRANSLATE_CONCURRENCY": str(
                    self.settings.youdub_translate_concurrency
                ),
            },
        )
        return YouDubLocalizationEngine(
            machine,
            configuration_fingerprint=configuration_fingerprint,
            max_runtime_seconds=self.settings.youdub_timeout_seconds,
        )
    def _localization_engine_configuration(
        self, engine_id: str, profile: str
    ) -> dict[str, Any]:
        common = {
            "engine_id": engine_id,
            "profile": profile,
            "origin_language": self.settings.origin_language,
            "target_language": self.settings.target_language,
        }
        if engine_id in {"native", "youtome"}:
            return {
                **common,
                "protocol": self.krillin.active_tts_protocol,
                "semantic_segmentation_version": (
                    SEMANTIC_SEGMENTATION_VERSION
                ),
                "spoken_text_protocol": MASTER_SCRIPT_SPOKEN_TEXT_PROTOCOL,
                "subtitle_policy": self.subtitle_policy,
                "subtitle_protocol": self.subtitle_protocol,
                "subtitle_translation_max_parallel": (
                    self.settings.subtitle_translation_max_parallel
                ),
                "tts_model": str(self.settings.voxcpm_model_dir),
                "separator_preset": self.settings.audio_separator_preset,
                "krillin_executable": str(self.settings.krillin_executable),
            }
        return {
            **common,
            "repo": str(self.settings.youdub_repo),
            "python": str(self.settings.youdub_python),
            "machine_interface": str(self.settings.youdub_machine_script),
        }
    def _build_youtome_module_lock(
        self,
        *,
        subtitle_translator: Any | None,
        audio_separator: Any | None,
    ) -> YoutomeModuleLock:
        translator = self._plugin_identity(subtitle_translator)
        separator = self._plugin_identity(audio_separator)

        def binding(
            slot: str,
            provider_id: str,
            provider_version: str,
            inputs: dict[str, str],
            outputs: dict[str, str],
        ) -> YoutomeModuleBinding:
            return YoutomeModuleBinding(
                slot=slot,
                provider_id=provider_id,
                provider_version=provider_version,
                interface_id=f"youtome.{slot}",
                interface_version="1.0.0",
                input_schema_versions=inputs,
                output_schema_versions=outputs,
            )

        return YoutomeModuleLock(
            bindings=(
                binding(
                    "source-input",
                    "transfer-hub.source-input",
                    "1.0.0",
                    {"source-url": "1", "source-video": "1"},
                    {"source-video": "1", "source-subtitle": "1"},
                ),
                binding(
                    "subtitle-translation",
                    translator.get(
                        "plugin_id", "minimax.parallel-semantic"
                    ),
                    translator.get(
                        "plugin_version", self.subtitle_protocol
                    ),
                    {"source-subtitle": "1"},
                    {"target-subtitle": "1", "translation-receipt": "1"},
                ),
                binding(
                    "semantic-segmentation",
                    "transfer-hub.semantic-speech",
                    SEMANTIC_SEGMENTATION_VERSION,
                    {"target-subtitle": "1"},
                    {"semantic-speech-plan": "1"},
                ),
                binding(
                    "audio-separation",
                    separator.get("plugin_id", "bs-roformer.audio-separator"),
                    separator.get("plugin_version", STAGE_VERSION),
                    {"source-video": "1"},
                    {"background-audio": "1", "source-vocals": "1"},
                ),
                binding(
                    "dubbing",
                    "transfer-hub.voxcpm-reference-aligned",
                    "2.0.0",
                    {"semantic-speech-plan": "1", "source-vocals": "1"},
                    {"dubbing-run": "2", "dubbed-audio": "1"},
                ),
                binding(
                    "render",
                    "transfer-hub.krillin-ffmpeg-render",
                    "1.0.0",
                    {
                        "source-video": "1",
                        "target-subtitle": "1",
                        "background-audio": "1",
                        "dubbed-audio": "1",
                    },
                    {"final-video": "1"},
                ),
            )
        )
    def _credential_file_fingerprint(path: Path) -> dict[str, Any]:
        if not path.is_file():
            return {"present": False, "sha256": "", "size": 0}
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
                size += len(chunk)
        return {
            "present": True,
            "sha256": digest.hexdigest(),
            "size": size,
        }
    def _credential_directory_fingerprint(
        cls, path: Path
    ) -> dict[str, Any]:
        if not path.is_dir():
            return {"present": False, "sha256": "", "file_count": 0}
        entries = []
        for item in sorted(
            (candidate for candidate in path.rglob("*") if candidate.is_file()),
            key=lambda candidate: candidate.as_posix(),
        ):
            fingerprint = cls._credential_file_fingerprint(item)
            entries.append(
                {
                    "relative_path": item.relative_to(path).as_posix(),
                    "sha256": fingerprint["sha256"],
                    "size": fingerprint["size"],
                }
            )
        return {
            "present": True,
            "sha256": cls._hash(entries),
            "file_count": len(entries),
        }
    def _youdub_settings_fingerprint(
        cls, database: Path
    ) -> dict[str, Any]:
        if not database.is_file():
            return {"present": False, "sha256": "", "row_count": 0}
        import sqlite3

        try:
            uri = f"{database.resolve().as_uri()}?mode=ro"
            with sqlite3.connect(uri, uri=True, timeout=5) as connection:
                rows = connection.execute(
                    "SELECT key, value FROM settings ORDER BY key"
                ).fetchall()
        except (OSError, sqlite3.Error):
            return {
                "present": True,
                "sha256": "",
                "row_count": 0,
                "readable": False,
            }
        return {
            "present": True,
            "sha256": cls._hash(
                [
                    {
                        "key": str(key),
                        "value_sha256": hashlib.sha256(
                            str(value).encode("utf-8")
                        ).hexdigest(),
                    }
                    for key, value in rows
                ]
            ),
            "row_count": len(rows),
            "readable": True,
        }
    def _transcribe_native_chinese_audio(
        self,
        origin_video: Path,
        workdir: Path,
    ) -> dict[str, Any]:
        """Transcribe preserved Chinese audio with an auditable local fallback."""

        protocol = "native-chinese-asr-v1"
        audio_path = workdir / "native_audio_for_asr.wav"
        subtitle_path = workdir / "native_audio_transcription.srt"
        receipt_path = workdir / "native_audio_transcription_receipt.json"
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise FileNotFoundError("ffmpeg is required for native audio ASR")
        if not audio_path.is_file():
            extracted = subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-i",
                    str(origin_video),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    str(audio_path),
                ],
                capture_output=True,
                text=True,
                timeout=60 * 30,
            )
            if extracted.returncode != 0:
                raise RuntimeError(
                    "native Chinese audio extraction failed: "
                    f"{extracted.stderr[-1000:]}"
                )
        audio_sha256 = self._file_sha256(audio_path)
        if receipt_path.is_file() and subtitle_path.is_file():
            try:
                cached = json.loads(
                    receipt_path.read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                cached = {}
            cached_cues = parse_srt(
                subtitle_path.read_text(encoding="utf-8-sig")
            )
            if (
                cached.get("protocol") == protocol
                and cached.get("input_audio_sha256") == audio_sha256
                and cached.get("provider") == "local-qwen3-asr-1.7b"
                and cached_cues
                and subtitle_overlap_count(cached_cues) == 0
            ):
                return {
                    "protocol": protocol,
                    "source": "local_qwen3_asr",
                    "generated": True,
                    "cached": True,
                    "translated_subtitle": str(subtitle_path),
                    "receipt": str(receipt_path),
                }

        cloud_capability = {
            "provider": "minimax-token-plan",
            "credential_product": self.settings.minimax_credential_product,
            "credential_configured": bool(self.settings.minimax_api_key),
            "status": "unsupported",
            "reason": "official_api_has_no_general_asr_contract",
        }
        started = time.monotonic()
        client = LocalAudioAnalysisClient(
            self.settings.dubbing_analysis_url,
            timeout_seconds=self.settings.dubbing_analysis_timeout_seconds,
        )
        transcription = dict(client.transcribe(audio_path, language="zh"))
        transcript = str(transcription.get("transcript") or "").strip()
        words = transcription.get("words") or []
        if not isinstance(words, list):
            raise ValueError("local ASR returned an invalid word timestamp list")
        rendered = srt_from_transcription(transcript, words)
        cues = parse_srt(rendered)
        visible = re.sub(r"\s+", "", "".join(cue.text for cue in cues))
        chinese_count = len(re.findall(r"[\u3400-\u9fff]", visible))
        if not visible or chinese_count / len(visible) < 0.35:
            raise ValueError(
                "local ASR did not produce a useful Chinese transcript"
            )
        subtitle_path.write_text(rendered, encoding="utf-8")
        model_versions = {
            str(key): str(value)
            for key, value in (
                transcription.get("model_versions") or {}
            ).items()
        }
        receipt = {
            "protocol": protocol,
            "input_audio_sha256": audio_sha256,
            "provider": "local-qwen3-asr-1.7b",
            "fallback_from": "minimax-token-plan",
            "cloud_capability": cloud_capability,
            "model_versions": model_versions,
            "transcript_sha256": hashlib.sha256(
                transcript.encode("utf-8")
            ).hexdigest(),
            "transcript_char_count": len(visible),
            "chinese_char_ratio": round(chinese_count / len(visible), 4),
            "word_timestamp_count": len(words),
            "cue_count": len(cues),
            "overlap_count": subtitle_overlap_count(cues),
            "transcription_chunk_count": int(
                transcription.get("transcription_chunk_count") or 1
            ),
            "transcription_window_seconds": int(
                transcription.get("transcription_window_seconds") or 0
            ),
            "transcription_overlap_seconds": int(
                transcription.get("transcription_overlap_seconds") or 0
            ),
            "transcription_execution": str(
                transcription.get("transcription_execution") or ""
            ),
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }
        receipt_path.write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return {
            "protocol": protocol,
            "source": "local_qwen3_asr",
            "generated": True,
            "cached": False,
            "translated_subtitle": str(subtitle_path),
            "receipt": str(receipt_path),
        }
    @staticmethod
    def _notify_stage(
        callback: StageCallback | None,
        stage: str,
        status: str,
        **payload: Any,
    ) -> None:
        if callback is not None:
            callback(stage, status, payload)

    @staticmethod
    def _plugin_identity(value: Any) -> dict[str, str]:
        if value is None:
            return {}
        descriptor = getattr(value, "descriptor", None)
        if descriptor is None:
            owner = getattr(value, "__self__", None)
            descriptor = getattr(owner, "descriptor", None)
        if descriptor is None:
            return {"implementation": type(value).__qualname__}
        return {
            "plugin_id": str(descriptor.plugin_id),
            "plugin_version": str(descriptor.plugin_version),
        }

    @staticmethod
    def _hash(payload: Any) -> str:
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _file_sha256(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()
