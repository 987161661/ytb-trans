from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..dubbing.contracts import normalize_spoken_text
from ..dubbing.master_script import load_chinese_master_script
from ..dubbing.semantic_speech import (
    SEMANTIC_SPEECH_BOUNDARY_COMPILER,
    SEMANTIC_SPEECH_PLAN_PROTOCOL,
)
from ..dubbing.spoken_text import SPOKEN_TEXT_PROTOCOL
from ..dubbing.subtitles import parse_srt
from ..dubbing.voxcpm import (
    VOXCPM_GENERATION_POLICY,
    VOXCPM_MEDIA_BOUNDARY_POLICY,
    VOXCPM_PERFORMANCE_PLAN_PROTOCOL,
    VOXCPM_REFERENCE_PROTOCOL,
    VOXCPM_TIMELINE_POLICY,
    inherit_adjacent_speaker_ids,
)


LOCALIZATION_BYPASS_PROTOCOL = "source-video-no-caption-passthrough-v1"


class LocalizationQualityEvidenceValidator:
    """Validate native localization evidence against frozen semantic rules."""

    MODULE_ID = "quality.localization"
    MODULE_VERSION = "1.0.0"

    def validate_bypass(
        self, artifacts: dict[str, str]
    ) -> dict[str, Any]:
        return self._validate_localization_bypass(artifacts)

    def validate_dubbing(
        self, artifacts: dict[str, str]
    ) -> dict[str, Any]:
        return self._validate_voxcpm_artifacts(artifacts)

    @staticmethod
    def required_artifacts(artifacts: dict[str, str]) -> tuple[str, ...]:
        if "localization_bypass_receipt" in artifacts:
            return (
                "cover",
                "description",
                "source_passthrough_video",
                "localization_bypass_receipt",
                "final_video",
            )
        if {
            "native_audio_video",
            "native_target_subtitle",
        } <= artifacts.keys():
            required = [
                "cover",
                "description",
                "native_audio_video",
                "native_target_subtitle",
                "final_video",
            ]
            if "native_audio_transcription_receipt" in artifacts:
                required[4:4] = [
                    "native_audio_for_asr",
                    "native_audio_transcription_receipt",
                ]
            return tuple(required)
        return (
            "cover",
            "description",
            "minimax_contextual_subtitle",
            "background_audio",
            "chinese_master_script",
            "semantic_speech_plan",
            "voxcpm_sentence_plan",
            "spoken_text_plan",
            "voxcpm_validation",
            "dubbing_subtitle",
            "dubbing_run_receipt",
            "tts_audio",
            "final_video",
        )

    def _validate_localization_bypass(
        self, artifacts: dict[str, str]
    ) -> dict[str, Any]:
        receipt = json.loads(
            Path(artifacts["localization_bypass_receipt"]).read_text(
                encoding="utf-8"
            )
        )
        if (
            receipt.get("ok") is not True
            or receipt.get("protocol") != LOCALIZATION_BYPASS_PROTOCOL
            or receipt.get("translation_bypassed") is not True
            or receipt.get("dubbing_bypassed") is not True
            or receipt.get("render_bypassed") is not True
            or receipt.get("final_video_is_source_video") is not True
        ):
            raise ValueError("quality gate found invalid localization bypass")
        source_sha256 = self._file_sha256(
            Path(artifacts["source_passthrough_video"])
        )
        final_sha256 = self._file_sha256(Path(artifacts["final_video"]))
        if (
            source_sha256 != final_sha256
            or receipt.get("source_video_sha256") != source_sha256
            or receipt.get("final_video_sha256") != final_sha256
        ):
            raise ValueError(
                "quality gate found localization bypass video divergence"
            )
        return {
            "mode": "source_video_passthrough",
            "translation_bypassed": True,
            "dubbing_bypassed": True,
            "render_bypassed": True,
            "reason": receipt.get("reason"),
            "reason_code": receipt.get("reason_code"),
            "source_video_sha256": source_sha256,
        }

    def _validate_dubbing_artifacts(
        self,
        artifacts: dict[str, str],
    ) -> dict[str, Any]:
        return self._validate_voxcpm_artifacts(artifacts)
    def _validate_voxcpm_artifacts(
        self,
        artifacts: dict[str, str],
    ) -> dict[str, Any]:
        try:
            plan = json.loads(
                Path(artifacts["voxcpm_sentence_plan"]).read_text(
                    encoding="utf-8"
                )
            )
            validation = json.loads(
                Path(artifacts["voxcpm_validation"]).read_text(
                    encoding="utf-8"
                )
            )
            receipt = json.loads(
                Path(artifacts["dubbing_run_receipt"]).read_text(
                    encoding="utf-8"
                )
            )
            pronunciation_plan = json.loads(
                Path(artifacts["spoken_text_plan"]).read_text(
                    encoding="utf-8"
                )
            )
            semantic_plan = json.loads(
                Path(artifacts["semantic_speech_plan"]).read_text(
                    encoding="utf-8"
                )
            )
            master_cues = load_chinese_master_script(
                Path(artifacts["chinese_master_script"])
            )
            target_cues = parse_srt(
                Path(artifacts["minimax_contextual_subtitle"]).read_text(
                    encoding="utf-8-sig"
                )
            )
            dubbed_cues = parse_srt(
                Path(artifacts["dubbing_subtitle"]).read_text(
                    encoding="utf-8-sig"
                )
            )
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"quality gate cannot read VoxCPM evidence: {exc}"
            ) from exc
        if any(
            item.get("protocol") != VOXCPM_REFERENCE_PROTOCOL
            for item in (plan, validation, receipt)
        ):
            raise ValueError("quality gate found a non-VoxCPM protocol")
        if master_cues != target_cues:
            raise ValueError(
                "quality gate found subtitle divergence from Chinese master "
                "script"
            )
        semantic_boundaries_valid = bool(
            semantic_plan.get("semantic_boundaries_owned_by_model") is True
            or semantic_plan.get("capacity_repair") is True
        )
        boundary_compiler = semantic_plan.get("boundary_compiler") or {}
        frozen_master_planner_valid = bool(
            semantic_plan.get("planning_mode")
            == "frozen-master-safe-compiler"
            and semantic_plan.get("model_decision") is False
            and boundary_compiler.get("protocol")
            == SEMANTIC_SPEECH_BOUNDARY_COMPILER
            and boundary_compiler.get("word_internal_boundaries_allowed")
            is False
            and not boundary_compiler.get("unsafe_boundaries_removed")
        )
        semantic_planner_valid = bool(
            (
                semantic_plan.get("model_decision") is True
                and semantic_boundaries_valid
            )
            or frozen_master_planner_valid
        )
        allowed_timeline_advance_ms = int(
            validation.get("max_continuation_head_advance_ms") or 0
        )
        if (
            not plan.get("ok")
            or not receipt.get("ok")
            or plan.get("performance_plan_protocol")
            != VOXCPM_PERFORMANCE_PLAN_PROTOCOL
            or validation.get("performance_plan_protocol")
            != VOXCPM_PERFORMANCE_PLAN_PROTOCOL
            or receipt.get("performance_plan_protocol")
            != VOXCPM_PERFORMANCE_PLAN_PROTOCOL
            or validation.get("timeline_policy")
            != VOXCPM_TIMELINE_POLICY
            or receipt.get("timeline_policy") != VOXCPM_TIMELINE_POLICY
            or receipt.get("generation_policy")
            != VOXCPM_GENERATION_POLICY
            or not receipt.get("text_conserved")
            or receipt.get("semantic_rewrite") is not False
            or receipt.get("pronunciation_plan_applied") is not True
            or pronunciation_plan.get("ok") is not True
            or pronunciation_plan.get("protocol") != SPOKEN_TEXT_PROTOCOL
            or pronunciation_plan.get("semantic_rewrite") is not False
            or pronunciation_plan.get("pronunciation_only") is not True
            or pronunciation_plan.get("reviewed_by_model") is not True
            or pronunciation_plan.get("single_model_pass") is not True
            or pronunciation_plan.get("semantic_conservation_attested")
            is not True
            or plan.get("media_boundary_policy")
            != VOXCPM_MEDIA_BOUNDARY_POLICY
            or plan.get("semantic_source")
            != SEMANTIC_SPEECH_PLAN_PROTOCOL
            or semantic_plan.get("ok") is not True
            or semantic_plan.get("protocol")
            != SEMANTIC_SPEECH_PLAN_PROTOCOL
            or not semantic_planner_valid
            or receipt.get("source_audio_uploaded") is not False
            or receipt.get("model_lifecycle")
            != "lazy-loaded-resident-service"
            or receipt.get("prompt_cache") is not True
            or receipt.get("stage_cache") != "content-hash"
        ):
            raise ValueError("quality gate found invalid VoxCPM run evidence")
        speaker_recognition = plan.get("speaker_recognition")
        if (
            not isinstance(speaker_recognition, bool)
            or receipt.get("speaker_recognition") is not speaker_recognition
        ):
            raise ValueError(
                "quality gate found inconsistent VoxCPM speaker analysis evidence"
            )
        for key in (
            "person_ids",
            "emotion_recognition",
            "system_voice_assignment",
        ):
            if plan.get(key) is not False or receipt.get(key) is not False:
                raise ValueError(
                    f"quality gate found forbidden VoxCPM stage: {key}"
                )
        sentences = plan.get("sentences") or []
        excluded = {
            int(key): str(value)
            for key, value in (plan.get("excluded_cues") or {}).items()
        }
        if not sentences or any(
            not isinstance(item, dict) for item in sentences
        ):
            raise ValueError("quality gate found an empty VoxCPM plan")
        if any(
            not str(item.get("semantic_sentence_id") or "")
            or not isinstance(item.get("continues_previous"), bool)
            or not item.get("performance_member_ids")
            or int(item.get("performance_unit_count") or 0)
            != len(item.get("performance_member_ids") or [])
            for item in sentences
        ):
            raise ValueError(
                "quality gate found missing semantic/performance ownership"
            )
        semantic_units = semantic_plan.get("units") or []
        expected_semantic_text = "".join(
            cue.text
            for cue in sorted(
                master_cues,
                key=lambda cue: (cue.start_ms, cue.index),
            )
            if cue.index not in excluded
        )
        if (
            not semantic_units
            or any(not isinstance(item, dict) for item in semantic_units)
            or "".join(str(item.get("text") or "") for item in semantic_units)
            != expected_semantic_text
            or "".join(str(item.get("display_text") or "") for item in sentences)
            != expected_semantic_text
        ):
            raise ValueError(
                "quality gate found semantic speech text loss, duplication, "
                "or reordering"
            )
        forbidden = {
            "person_id",
            "role",
            "emotion",
            "voice_id",
            "cloud_voice_id",
            "local_voice_ref",
        }
        if any(
            forbidden.intersection(item)
            for item in sentences
            if isinstance(item, dict)
        ):
            raise ValueError(
                "quality gate found speaker/emotion/voice metadata in VoxCPM "
                "sentence plan"
            )
        speaker_ids = [
            str(item.get("speaker_id") or "").strip()
            for item in sentences
            if isinstance(item, dict)
        ]
        if speaker_recognition:
            resolved_speaker_ids, _fallback_count = (
                inherit_adjacent_speaker_ids(speaker_ids)
            )
            if not resolved_speaker_ids or any(
                not value for value in resolved_speaker_ids
            ):
                raise ValueError(
                    "quality gate found incomplete anonymous speaker routing"
                )
        elif any(speaker_ids):
            raise ValueError(
                "quality gate found speaker routing without local analysis"
            )
        planned_ids = [
            int(cue_id)
            for item in sentences
            for cue_id in item.get("cue_ids") or []
        ]
        master_ids = [cue.index for cue in master_cues]
        if (
            sorted(set(planned_ids).union(excluded)) != sorted(master_ids)
            or any(
                value not in {
                    "non_dialogue_credit",
                    "non_speech_event",
                    "outside_media_duration",
                    "incomplete_trailing_fragment",
                }
                for value in excluded.values()
            )
        ):
            raise ValueError(
                "quality gate found missing VoxCPM cue IDs"
            )
        readings = {
            str(item.get("id") or ""): str(item.get("spoken_text") or "")
            for item in pronunciation_plan.get("utterances") or []
            if isinstance(item, dict)
        }
        frozen_display_hash = hashlib.sha256(
            "".join(
                str(item.get("display_text") or "")
                for item in sentences
            ).encode("utf-8")
        ).hexdigest()
        pronunciation_plan_hash = self._file_sha256(
            Path(artifacts["spoken_text_plan"])
        )
        semantic_plan_hash = self._file_sha256(
            Path(artifacts["semantic_speech_plan"])
        )
        if (
            len(readings) != len(sentences)
            or pronunciation_plan.get("frozen_subtitle_text_sha256")
            != frozen_display_hash
            or plan.get("pronunciation_plan_sha256")
            != pronunciation_plan_hash
            or receipt.get("pronunciation_plan_sha256")
            != pronunciation_plan_hash
            or plan.get("semantic_speech_plan")
            != artifacts["semantic_speech_plan"]
            or receipt.get("semantic_speech_plan_sha256")
            != semantic_plan_hash
        ):
            raise ValueError(
                "quality gate found an unbound VoxCPM pronunciation plan"
            )
        semantic_cursor = 0
        for item in sentences:
            merged_text = ""
            merged_cue_ids: list[int] = []
            first_semantic_id = ""
            while (
                len(merged_text) < len(str(item.get("display_text") or ""))
                and semantic_cursor < len(semantic_units)
            ):
                semantic_unit = semantic_units[semantic_cursor]
                semantic_cursor += 1
                if not first_semantic_id:
                    first_semantic_id = str(semantic_unit.get("id") or "")
                merged_text += str(semantic_unit.get("text") or "")
                merged_cue_ids.extend(
                    int(cue_id)
                    for cue_id in semantic_unit.get("cue_ids") or []
                    if int(cue_id) not in merged_cue_ids
                )
            if (
                str(item.get("id") or "") != first_semantic_id
                or item.get("display_text") != merged_text
                or [int(value) for value in item.get("cue_ids") or []]
                != merged_cue_ids
                or item.get("spoken_text")
                != readings.get(str(item.get("id") or ""))
                or not item.get("source_text")
                or not item.get("reference_path")
            ):
                raise ValueError(
                    "quality gate found VoxCPM master/reference divergence"
                )
        if semantic_cursor != len(semantic_units):
            raise ValueError(
                "quality gate found unconsumed VoxCPM semantic units"
            )
        segments = validation.get("segments") or []
        validation_by_id = {
            str(item.get("sentence_id") or ""): item
            for item in segments
            if isinstance(item, dict)
        }
        if (
            not validation.get("all_passed")
            or validation.get("semantic_continuity_passed") is not True
            or validation.get("semantic_continuity_violations") != []
            or validation.get("timeline_alignment_passed") is not True
            or validation.get("timeline_alignment_violations") != []
            or validation.get("acoustic_continuity_passed") is not True
            or validation.get("acoustic_continuity_violations") != []
            or validation.get("assembled_continuity_passed") is not True
            or validation.get("assembled_continuity_violations") != []
            or allowed_timeline_advance_ms <= 0
            or int(receipt.get("max_continuation_head_advance_ms") or 0)
            != allowed_timeline_advance_ms
            or int(receipt.get("max_timeline_advance_ms") or 0)
            > allowed_timeline_advance_ms
            or len(validation_by_id) != len(sentences)
            or any(
                not validation_by_id.get(str(item.get("id") or ""), {}).get(
                    "passed"
                )
                or validation_by_id[str(item.get("id") or "")].get(
                    "expected_text"
                )
                != item.get("spoken_text")
                for item in sentences
            )
        ):
            raise ValueError(
                "quality gate found failed or incomplete VoxCPM validation"
            )
        audible_display = normalize_spoken_text(
            "".join(str(item.get("display_text") or "") for item in sentences)
        )
        dubbed_text = normalize_spoken_text(
            "".join(cue.text for cue in dubbed_cues)
        )
        if not audible_display or audible_display != dubbed_text:
            raise ValueError(
                "quality gate found VoxCPM rolling-subtitle text divergence"
            )
        assembly = receipt.get("assembly") or {}
        mix = receipt.get("mix") or {}
        video_duration_ms = int(receipt.get("video_duration_ms") or 0)
        if (
            assembly.get("speech_crop") is not False
            or not mix.get("ok")
            or abs(int(assembly.get("duration_ms") or 0) - video_duration_ms)
            > 100
            or abs(int(mix.get("duration_ms") or 0) - video_duration_ms) > 100
        ):
            raise ValueError(
                "quality gate found VoxCPM audio/video duration failure"
            )
        return {
            "protocol": VOXCPM_REFERENCE_PROTOCOL,
            "segment_count": len(sentences),
            "reference_fallback_count": int(
                receipt.get("reference_fallback_count") or 0
            ),
            "prompt_cache_hits": int(
                receipt.get("prompt_cache_hits") or 0
            ),
            "semantic_sentence_count": int(
                receipt.get("semantic_sentence_count") or 0
            ),
            "max_timeline_advance_ms": int(
                receipt.get("max_timeline_advance_ms") or 0
            ),
            "text_conserved": True,
            "source_audio_uploaded": False,
            "duration_error_ms": abs(
                int(mix.get("duration_ms") or 0) - video_duration_ms
            ),
        }


    @staticmethod
    def _file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
