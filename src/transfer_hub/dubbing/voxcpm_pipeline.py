from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
import wave
from array import array
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Mapping, Sequence
from urllib.parse import urlparse

import httpx
from pypinyin import Style, lazy_pinyin

from ..config import Settings
from .analysis import LocalAudioAnalysisClient
from .contracts import (
    DubbingScript,
    DubbingUtterance,
    DUBBING_SCRIPT_PROTOCOL,
    QUALITY_GATE_VERSION,
    SEMANTIC_SEGMENTATION_VERSION,
    ScheduledUtterance,
    SourceAudioAnalysis,
    SpeechValidation,
    SubtitleCue,
    SynthesisResult,
    stable_hash,
)
from .core import DubbingScheduler, DubbingTimingError, SpeechValidator
from .master_script import (
    load_chinese_master_script,
    load_chinese_master_semantic_sentences,
)
from .semantic_speech import (
    SEMANTIC_SPEECH_PLAN_PROTOCOL,
    SemanticSpeechPlanner,
    build_reference_sentences_from_model_boundaries,
    is_sentence_final,
)
from .spoken_text import (
    IdentitySpokenTextPlanner,
    RejectingSpeechEquivalenceReviewer,
    SpeechEquivalenceReviewer,
    SpokenTextPlanner,
)
from .subtitles import (
    is_display_only_annotation,
    is_non_speech_caption,
    parse_srt,
    write_aligned_srt,
)
from .track import TrackAssembler
from .wav import append_silence, trim_validated_edge_silence

from .voxcpm_contracts import *
from .voxcpm_contracts import _CREDIT_ANNOTATION, _SENTENCE_END, _SOURCE_TURN_START

from .voxcpm_client import VoxCPMServiceClient
from .voxcpm_pipeline_parts import (VoxCPMReferenceAnalysisMixin, VoxCPMRuntimeMixin, VoxCPMValidationMixin)
from .voxcpm_planning import *
from .voxcpm_validation import *
from .voxcpm_validation import (
    _pcm16_mono_integrity,
    _phonetic_cer,
    _phonetic_contains,
    _phonetic_tokens,
    _protected_term_equivalent,
    _sha256,
    _speech_validation,
    _valid_cached_file,
    _wav_metrics,
    _write_json,
)

class VoxCPMReferencePipeline(
    VoxCPMReferenceAnalysisMixin,
    VoxCPMValidationMixin,
    VoxCPMRuntimeMixin,
):
    def __init__(
        self,
        settings: Settings,
        *,
        client: VoxCPMServiceClient | object | None = None,
        analyzer: LocalAudioAnalysisClient | object | None = None,
        assembler: TrackAssembler | object | None = None,
        semantic_speech_planner: SemanticSpeechPlanner | None = None,
        spoken_text_planner: SpokenTextPlanner | None = None,
        speech_equivalence_reviewer: SpeechEquivalenceReviewer | None = None,
    ) -> None:
        self.settings = settings
        self.client = client or VoxCPMServiceClient(settings)
        self.analyzer = analyzer or LocalAudioAnalysisClient(
            settings.dubbing_analysis_url,
            timeout_seconds=settings.dubbing_analysis_timeout_seconds,
        )
        self.assembler = assembler or TrackAssembler(settings)
        self.semantic_speech_planner = semantic_speech_planner
        self.spoken_text_planner = (
            spoken_text_planner or IdentitySpokenTextPlanner()
        )
        self.speech_equivalence_reviewer = (
            speech_equivalence_reviewer
            or RejectingSpeechEquivalenceReviewer()
        )
        self.validator = SpeechValidator(
            max_cer=settings.dubbing_asr_max_cer,
            tail_margin_ms=settings.dubbing_tail_margin_ms,
        )
        self.scheduler = DubbingScheduler(
            max_drift_ms=round(settings.dubbing_max_drift_seconds * 1000),
            tempo_min=settings.dubbing_post_tempo_min,
            tempo_max=settings.dubbing_post_tempo_max,
            media_end_guard_ms=VOXCPM_MEDIA_END_GUARD_MS,
        )

    def release_runtime(self) -> dict[str, object]:
        release = getattr(self.client, "release", None)
        if not callable(release):
            return {"ok": True, "released": False, "unsupported": True}
        return dict(release())

    def run(
        self,
        subtitle_path: Path,
        source_subtitle_path: Path,
        video_path: Path,
        source_speech_path: Path,
        workdir: Path,
        *,
        background_audio: Path | None,
        creator_id: str = "",
        stage_callback=None,
        voice_only: bool = False,
        plan_only: bool = False,
        plan_pronunciation: bool = True,
        synthesis_resource_acquire: Callable[[], None] | None = None,
        synthesis_resource_release: Callable[[], None] | None = None,
        synthesis_resource_wait: Callable[[], None] | None = None,
    ) -> dict[str, object]:
        del creator_id
        started = time.monotonic()
        self._report(stage_callback, "dubbing", "started")
        master_path = workdir / "chinese_master_script.json"
        master = load_chinese_master_script(master_path)
        semantic_sentences = load_chinese_master_semantic_sentences(
            master_path
        )
        target = parse_srt(subtitle_path.read_text(encoding="utf-8-sig"))
        source = parse_srt(
            source_subtitle_path.read_text(encoding="utf-8-sig")
        )
        if target != master:
            raise ValueError(
                "target subtitle differs from the frozen Chinese master script"
            )
        video_duration_ms = self.assembler.video_duration_ms(video_path)
        source_in_media, master_in_media, media_excluded = (
            exclude_cues_outside_media(
                source,
                master,
                media_duration_ms=video_duration_ms,
            )
        )
        (
            source_in_media,
            master_in_media,
            trailing_fragment_excluded,
        ) = exclude_incomplete_trailing_fragment(
            source_in_media,
            master_in_media,
            media_duration_ms=video_duration_ms,
        )
        media_excluded = {
            **media_excluded,
            **trailing_fragment_excluded,
        }
        semantic_plan_path = workdir / "semantic_speech_plan.json"
        if self.semantic_speech_planner is not None:
            excluded = {}
            speech_source: list[SubtitleCue] = []
            speech_master: list[SubtitleCue] = []
            for source_cue, master_cue in zip(
                source_in_media,
                master_in_media,
                strict=True,
            ):
                if (
                    is_non_speech_caption(master_cue.text)
                    or is_non_speech_caption(source_cue.text)
                ):
                    excluded[master_cue.index] = "non_speech_event"
                    continue
                if _CREDIT_ANNOTATION.fullmatch(master_cue.text) or (
                    _CREDIT_ANNOTATION.fullmatch(source_cue.text)
                ):
                    excluded[master_cue.index] = "non_dialogue_credit"
                    continue
                if is_display_only_annotation(
                    master_cue.text,
                    include_slash_wrapped=False,
                ) or is_display_only_annotation(
                    source_cue.text,
                    include_slash_wrapped=False,
                ):
                    excluded[master_cue.index] = "non_speech_event"
                    continue
                speech_source.append(source_cue)
                speech_master.append(master_cue)
            semantic_plan = self.semantic_speech_planner.plan(
                speech_source,
                speech_master,
                workdir,
            )
            sentences = build_reference_sentences_from_model_boundaries(
                speech_source,
                speech_master,
                semantic_plan.get("end_token_ids") or (),
                max_continuation_gap_ms=(
                    self.settings.voxcpm_max_continuation_gap_ms
                ),
            )
            semantic_source = SEMANTIC_SPEECH_PLAN_PROTOCOL
        else:
            semantic_sentences = clip_semantic_sentence_map(
                semantic_sentences,
                [cue.index for cue in master],
                [cue.index for cue in master_in_media],
            )
            sentences, excluded = build_reference_sentences(
                source_in_media,
                master_in_media,
                semantic_sentences=semantic_sentences,
            )
            semantic_source = "chinese-master-script-v2-semantic-map"
        sentences, excluded_semantic_sentence_ids = (
            exclude_display_only_reference_sentences(sentences)
        )
        if not sentences:
            raise ValueError(
                "semantic speech plan contains no audible sentences"
            )
        excluded = {**excluded, **media_excluded}
        speaker_analysis: SourceAudioAnalysis | None = None
        speaker_routing_fallback_count = 0
        if self.settings.voxcpm_speaker_reference_fallback and not plan_only:
            speaker_analysis = self._speaker_analysis(
                source_speech_path,
                workdir,
            )
        base_speaker_ids = [
            self._speaker_for_span(
                speaker_analysis,
                sentence.start_ms,
                sentence.end_ms,
            )
            for sentence in sentences
        ]
        if speaker_analysis is not None:
            base_speaker_ids, speaker_routing_fallback_count = (
                inherit_adjacent_speaker_ids(base_speaker_ids)
            )
        (
            sentences,
            performance_speaker_ids,
            performance_member_ids,
        ) = build_continuous_performance_units(
            sentences,
            base_speaker_ids,
            max_gap_ms=self.settings.voxcpm_max_continuation_gap_ms,
        )
        speaker_ids = (
            performance_speaker_ids
            if speaker_analysis is not None
            else []
        )
        pronunciation_script = DubbingScript(
            protocol=DUBBING_SCRIPT_PROTOCOL,
            quality_gate_version=QUALITY_GATE_VERSION,
            semantic_segmentation_version=SEMANTIC_SEGMENTATION_VERSION,
            source_text_sha256=_sha256(master_path),
            source_cue_count=len(master),
            speaker_limit=max(len(set(speaker_ids)), 1),
            utterances=tuple(
                DubbingUtterance(
                    utterance_id=sentence.sentence_id,
                    cue_ids=sentence.cue_ids,
                    speaker_id=(
                        speaker_ids[index]
                        if speaker_ids
                        else "voxcpm-reference-channel"
                    ),
                    role="",
                    spoken_text=sentence.display_text,
                    subtitle_text=sentence.display_text,
                    original_start_ms=sentence.start_ms,
                    original_end_ms=sentence.end_ms,
                    elastic_start_ms=sentence.start_ms,
                    elastic_end_ms=sentence.end_ms,
                    emotion="",
                    speech_rate=1.0,
                    energy=0.0,
                    relative_pitch=0.0,
                    pause_ms=0,
                    cloud_voice_id="",
                    local_voice_ref="",
                    continues_previous=sentence.continues_previous,
                    input_hash=stable_hash(
                        {
                            "id": sentence.sentence_id,
                            "cue_ids": list(sentence.cue_ids),
                            "display_text": sentence.display_text,
                            "performance_members": list(
                                performance_member_ids[index]
                            ),
                            "speaker_id": (
                                speaker_ids[index] if speaker_ids else ""
                            ),
                        }
                    ),
                )
                for index, sentence in enumerate(sentences)
            ),
        )
        active_spoken_text_planner = (
            self.spoken_text_planner
            if plan_pronunciation
            else IdentitySpokenTextPlanner()
        )
        planned_script = active_spoken_text_planner.plan(
            pronunciation_script,
            workdir,
        )
        if (
            len(planned_script.utterances) != len(sentences)
            or any(
                planned.utterance_id != sentence.sentence_id
                or planned.cue_ids != sentence.cue_ids
                or planned.subtitle_text != sentence.display_text
                for sentence, planned in zip(
                    sentences,
                    planned_script.utterances,
                    strict=True,
                )
            )
        ):
            raise ValueError(
                "pronunciation planner changed frozen subtitle ownership"
            )
        sentences = [
            ReferenceSentence(
                sentence_id=sentence.sentence_id,
                semantic_sentence_id=sentence.semantic_sentence_id,
                continues_previous=sentence.continues_previous,
                cue_ids=sentence.cue_ids,
                start_ms=sentence.start_ms,
                end_ms=sentence.end_ms,
                source_text=sentence.source_text,
                display_text=sentence.display_text,
                spoken_text=planned.spoken_text,
            )
            for sentence, planned in zip(
                sentences,
                planned_script.utterances,
                strict=True,
            )
        ]
        pronunciation_plan_path = workdir / "spoken_text_plan.json"
        if plan_only:
            display_text = "".join(item.display_text for item in sentences)
            spoken_text = "".join(item.spoken_text for item in sentences)
            if not display_text or not spoken_text:
                raise ValueError("dubbing plan contains empty audible text")
            if any(item.end_ms > video_duration_ms for item in sentences):
                raise ValueError("dubbing plan crosses the video duration")
            plan_path = workdir / "voxcpm_plan_only.json"
            plan_payload = {
                "ok": True,
                "plan_only": True,
                "protocol": VOXCPM_REFERENCE_PROTOCOL,
                "performance_plan_protocol": VOXCPM_PERFORMANCE_PLAN_PROTOCOL,
                "semantic_source": semantic_source,
                "semantic_speech_plan": (
                    str(semantic_plan_path)
                    if semantic_plan_path.is_file()
                    else ""
                ),
                "pronunciation_plan": str(pronunciation_plan_path),
                "video_duration_ms": video_duration_ms,
                "source_cue_count": len(source),
                "master_cue_count": len(master),
                "sentence_count": len(sentences),
                "semantic_sentence_count": len(
                    {item.semantic_sentence_id for item in sentences}
                ),
                "performance_member_ids": [
                    list(item) for item in performance_member_ids
                ],
                "text_ownership_conserved": all(
                    planned.utterance_id == sentence.sentence_id
                    and planned.cue_ids == sentence.cue_ids
                    and planned.subtitle_text == sentence.display_text
                    for sentence, planned in zip(
                        sentences,
                        planned_script.utterances,
                        strict=True,
                    )
                ),
                "display_text_sha256": hashlib.sha256(
                    display_text.encode("utf-8")
                ).hexdigest(),
                "spoken_text_sha256": hashlib.sha256(
                    spoken_text.encode("utf-8")
                ).hexdigest(),
                "excluded_cues": {
                    str(key): value for key, value in excluded.items()
                },
                "speaker_recognition": speaker_analysis is not None,
                "speaker_routing_fallback_count": (
                    speaker_routing_fallback_count
                ),
                "sentences": [item.to_dict() for item in sentences],
            }
            _write_json(plan_path, plan_payload)
            self._report(
                stage_callback, "dubbing", "succeeded", plan_only=True
            )
            return {**plan_payload, "output": str(plan_path)}
        run_hash = stable_hash(
            {
                "protocol": VOXCPM_REFERENCE_PROTOCOL,
                "performance_plan_protocol": (
                    VOXCPM_PERFORMANCE_PLAN_PROTOCOL
                ),
                "performance_target_ms": VOXCPM_PERFORMANCE_TARGET_MS,
                "performance_max_ms": VOXCPM_PERFORMANCE_MAX_MS,
                "performance_max_characters": (
                    VOXCPM_PERFORMANCE_MAX_CHARACTERS
                ),
                "performance_max_units": VOXCPM_PERFORMANCE_MAX_UNITS,
                "media_boundary_policy": VOXCPM_MEDIA_BOUNDARY_POLICY,
                "master": _sha256(master_path),
                "source_subtitle": _sha256(source_subtitle_path),
                "source_speech": _sha256(source_speech_path),
                "video": _sha256(video_path),
                "pronunciation_plan": _sha256(pronunciation_plan_path),
                "semantic_speech_plan": (
                    _sha256(semantic_plan_path)
                    if semantic_plan_path.is_file()
                    else ""
                ),
                "background": (
                    _sha256(background_audio)
                    if background_audio and background_audio.is_file()
                    else ""
                ),
                "cfg": self.settings.voxcpm_cfg_value,
                "steps": self.settings.voxcpm_inference_timesteps,
                "generation_policy": VOXCPM_GENERATION_POLICY,
                "execution_strategy": VOXCPM_EXECUTION_STRATEGY,
                "fast_validation_protocol": (
                    VOXCPM_FAST_VALIDATION_PROTOCOL
                ),
                "media_end_guard_ms": self.scheduler.media_end_guard_ms,
                "speaker_fallback": (
                    self.settings.voxcpm_speaker_reference_fallback
                ),
                "reference_rms_threshold": (
                    self.settings.voxcpm_reference_rms_threshold
                ),
                "voice_only": voice_only,
            }
        )
        receipt_path = workdir / "dubbing_run_receipt.json"
        cached = self._cached_run(
            receipt_path,
            run_hash,
            workdir,
            voice_only=voice_only,
        )
        if cached is not None:
            self._report(
                stage_callback, "dubbing", "succeeded", cached=True
            )
            return cached

        reference_started = time.monotonic()
        reference_dir = workdir / "voxcpm_references"
        segment_dir = workdir / "voxcpm_segments"
        reference_dir.mkdir(parents=True, exist_ok=True)
        segment_dir.mkdir(parents=True, exist_ok=True)
        reference_paths: list[Path] = []
        durations: list[int] = []
        rms_levels: list[float] = []
        reference_cache_hits = 0
        for sentence in sentences:
            path = reference_dir / f"{sentence.sentence_id}.wav"
            reference_hash = stable_hash(
                {
                    "source_sha256": _sha256(source_speech_path),
                    "start_ms": sentence.start_ms,
                    "end_ms": sentence.end_ms,
                }
            )
            hit = self._extract_reference(
                source_speech_path,
                path,
                sentence.start_ms,
                sentence.end_ms,
                reference_hash,
            )
            reference_cache_hits += int(hit)
            duration, rms = _wav_metrics(path)
            reference_paths.append(path)
            durations.append(duration)
            rms_levels.append(rms)
        selected = choose_reference_indices(
            durations_ms=durations,
            rms_levels=rms_levels,
            min_reference_ms=self.settings.voxcpm_min_reference_ms,
            min_rms=self.settings.voxcpm_min_reference_rms,
        )
        eligible_references = [
            index
            for index, (duration, rms) in enumerate(
                zip(durations, rms_levels, strict=True)
            )
            if duration >= self.settings.voxcpm_min_reference_ms
            and rms >= self.settings.voxcpm_min_reference_rms
        ]
        if not eligible_references:
            eligible_references = sorted(set(selected))
        speaker_replacement_count = 0
        if speaker_analysis is not None:
            speaker_replacement_count = (
                replace_low_quality_references_same_speaker(
                    durations_ms=durations,
                    rms_levels=rms_levels,
                    speaker_ids=speaker_ids,
                    selected=selected,
                    min_reference_ms=(
                        self.settings.voxcpm_min_reference_ms
                    ),
                    reference_rms_threshold=(
                        self.settings.voxcpm_reference_rms_threshold
                    ),
                )
            )
        plan_entries = []
        for index, sentence in enumerate(sentences):
            reference_index = selected[index]
            entry = {
                **sentence.to_dict(),
                "performance_member_ids": list(
                    performance_member_ids[index]
                ),
                "performance_unit_count": len(
                    performance_member_ids[index]
                ),
                "reference_sentence_id": (
                    sentences[reference_index].sentence_id
                ),
                "reference_path": str(reference_paths[reference_index]),
                "reference_duration_ms": durations[reference_index],
                "reference_rms": rms_levels[reference_index],
                "reference_fallback": reference_index != index,
                "reference_fallback_reason": (
                    "low_reference_rms_same_speaker"
                    if selected[index] != index
                    and (
                        rms_levels[index]
                        < self.settings.voxcpm_reference_rms_threshold
                        or durations[index]
                        < self.settings.voxcpm_min_reference_ms
                    )
                    else "below_reference_quality_gate"
                    if selected[index] != index
                    else ""
                ),
            }
            if speaker_ids:
                entry["speaker_id"] = speaker_ids[index]
            plan_entries.append(entry)
        plan = {
            "ok": True,
            "protocol": VOXCPM_REFERENCE_PROTOCOL,
            "performance_plan_protocol": VOXCPM_PERFORMANCE_PLAN_PROTOCOL,
            "performance_target_ms": VOXCPM_PERFORMANCE_TARGET_MS,
            "performance_max_ms": VOXCPM_PERFORMANCE_MAX_MS,
            "performance_max_characters": (
                VOXCPM_PERFORMANCE_MAX_CHARACTERS
            ),
            "performance_max_units": VOXCPM_PERFORMANCE_MAX_UNITS,
            "run_input_hash": run_hash,
            "semantic_source": semantic_source,
            "semantic_speech_plan": (
                str(semantic_plan_path) if semantic_plan_path.is_file() else ""
            ),
            "media_boundary_policy": VOXCPM_MEDIA_BOUNDARY_POLICY,
            "pronunciation_plan": str(pronunciation_plan_path),
            "pronunciation_plan_sha256": _sha256(pronunciation_plan_path),
            "semantic_speech_plan_sha256": (
                _sha256(semantic_plan_path)
                if semantic_plan_path.is_file()
                else ""
            ),
            "speaker_recognition": speaker_analysis is not None,
            "person_ids": False,
            "emotion_recognition": False,
            "system_voice_assignment": False,
            "source_audio_uploaded": False,
            "speaker_reference_replacement_count": (
                speaker_replacement_count
            ),
            "speaker_routing_fallback_count": (
                speaker_routing_fallback_count
            ),
            "excluded_cues": {
                str(key): value for key, value in excluded.items()
            },
            "excluded_semantic_sentence_ids": (
                excluded_semantic_sentence_ids
            ),
            "sentences": plan_entries,
        }
        _write_json(workdir / "voxcpm_sentence_plan.json", plan)

        timeline_utterances = tuple(
            DubbingUtterance(
                utterance_id=sentence.sentence_id,
                cue_ids=sentence.cue_ids,
                speaker_id="technical-timeline-channel",
                role="",
                spoken_text=sentence.spoken_text,
                subtitle_text=sentence.display_text,
                original_start_ms=sentence.start_ms,
                original_end_ms=sentence.end_ms,
                elastic_start_ms=sentence.start_ms,
                elastic_end_ms=sentence.end_ms,
                emotion="",
                speech_rate=1.0,
                energy=0.0,
                relative_pitch=0.0,
                pause_ms=0,
                cloud_voice_id="",
                local_voice_ref="",
                continues_previous=sentence.continues_previous,
            )
            for sentence in sentences
        )
        reference_elapsed = time.monotonic() - reference_started

        initial_requests: list[dict[str, object]] = []
        initial_synthesis_hashes: list[str] = []
        for index, sentence in enumerate(sentences):
            reference_index = selected[index]
            reference_sentence = sentences[reference_index]
            input_base = {
                "protocol": VOXCPM_REFERENCE_PROTOCOL,
                "target_text": sentence.spoken_text,
                "prompt_text": reference_sentence.source_text,
                "reference_sha256": _sha256(
                    reference_paths[reference_index]
                ),
                "cfg": self.settings.voxcpm_cfg_value,
                "steps": self.settings.voxcpm_inference_timesteps,
                "target_duration_ms": max(
                    sentence.end_ms - sentence.start_ms,
                    1,
                ),
                "generation_policy": VOXCPM_GENERATION_POLICY,
                "use_prompt_cache": (
                    bool(speaker_ids) or reference_index != index
                ),
            }
            synthesis_hash = stable_hash({**input_base, "attempt": 1})
            initial_synthesis_hashes.append(synthesis_hash)
            initial_requests.append(
                {
                    "input_hash": synthesis_hash,
                    "target_text": sentence.spoken_text,
                    "prompt_text": reference_sentence.source_text,
                    "reference_path": reference_paths[reference_index],
                    "output_path": (
                        segment_dir / f"{sentence.sentence_id}.wav"
                    ),
                    "target_duration_ms": max(
                        sentence.end_ms - sentence.start_ms,
                        1,
                    ),
                    "use_prompt_cache": (
                        bool(speaker_ids) or reference_index != index
                    ),
                }
            )
        initial_synthesis_started = time.monotonic()
        initial_resource_acquired = False
        try:
            if synthesis_resource_acquire is not None:
                synthesis_resource_acquire()
                initial_resource_acquired = True
            synthesize_batch = getattr(self.client, "synthesize_batch", None)
            if callable(synthesize_batch):
                initial_receipts = list(synthesize_batch(initial_requests))
            else:
                initial_receipts = [
                    self.client.synthesize(**request)
                    for request in initial_requests
                ]
        finally:
            if (
                initial_resource_acquired
                and synthesis_resource_release is not None
            ):
                synthesis_resource_release()
        if len(initial_receipts) != len(sentences):
            raise RuntimeError(
                "VoxCPM batch synthesis returned an incomplete first pass"
            )
        initial_synthesis_elapsed = (
            time.monotonic() - initial_synthesis_started
        )
        performance_progress_path = (
            workdir / "dubbing_performance_progress.json"
        )
        _write_json(
            performance_progress_path,
            {
                "ok": True,
                "protocol": VOXCPM_REFERENCE_PROTOCOL,
                "execution_strategy": VOXCPM_EXECUTION_STRATEGY,
                "status": "validating",
                "sentence_count": len(sentences),
                "validated_sentence_count": 0,
                "phase_timings_seconds": {
                    "reference_extraction": round(reference_elapsed, 3),
                    "initial_synthesis": round(
                        initial_synthesis_elapsed, 3
                    ),
                },
            },
        )

        validation_started = time.monotonic()
        (
            fast_validations,
            fast_validation_metrics,
        ) = self._fast_validate_initial_segments(
            sentences,
            [
                segment_dir / f"{sentence.sentence_id}.wav"
                for sentence in sentences
            ],
            workdir,
        )
        results: list[SynthesisResult] = []
        validations: list[SpeechValidation] = []
        synthesis_cache_hits = sum(
            int(bool(receipt.get("cache_hit")))
            for receipt in initial_receipts
        )
        prompt_cache_hits = sum(
            int(bool(receipt.get("prompt_cache_hit")))
            for receipt in initial_receipts
        )
        validation_cache_hits = 0
        recovery_synthesis_count = 0
        recovery_synthesis_seconds = 0.0
        for index, sentence in enumerate(sentences):
            output = segment_dir / f"{sentence.sentence_id}.wav"
            final_validation: SpeechValidation | None = None
            final_receipt: dict[str, object] = {}
            accepted = False
            accepted_duration_ms = 0
            accepted_head_advance_ms = 0
            accepted_continuation_repair_ms = 0
            timing_rejections: list[dict[str, object]] = []
            deterministic_timing_failure = False
            reference_candidates = [
                selected[index],
                *sorted(
                    (
                        candidate
                        for candidate in eligible_references
                        if candidate != selected[index]
                    ),
                    key=lambda candidate: (
                        abs(candidate - index),
                        -rms_levels[candidate],
                        candidate,
                    ),
                )[:2],
            ]
            actual_reference_index = reference_candidates[0]
            quality_fallback_attempts = 0
            for reference_rank, reference_index in enumerate(
                reference_candidates
            ):
                reference_sentence = sentences[reference_index]
                input_base = {
                    "protocol": VOXCPM_REFERENCE_PROTOCOL,
                    "target_text": sentence.spoken_text,
                    "prompt_text": reference_sentence.source_text,
                    "reference_sha256": _sha256(
                        reference_paths[reference_index]
                    ),
                    "cfg": self.settings.voxcpm_cfg_value,
                    "steps": self.settings.voxcpm_inference_timesteps,
                    "target_duration_ms": max(
                        sentence.end_ms - sentence.start_ms,
                        1,
                    ),
                    "generation_policy": VOXCPM_GENERATION_POLICY,
                    "use_prompt_cache": (
                        bool(speaker_ids) or reference_index != index
                    ),
                }
                for attempt in range(1, 3):
                    synthesis_hash = stable_hash(
                        {**input_base, "attempt": attempt}
                    )
                    is_initial_candidate = (
                        reference_rank == 0 and attempt == 1
                    )
                    if is_initial_candidate:
                        synthesis_hash = initial_synthesis_hashes[index]
                        final_receipt = dict(initial_receipts[index])
                    else:
                        recovery_started = time.monotonic()
                        recovery_resource_acquired = False
                        try:
                            recovery_acquire = (
                                synthesis_resource_wait
                                or synthesis_resource_acquire
                            )
                            if recovery_acquire is not None:
                                recovery_acquire()
                                recovery_resource_acquired = True
                            final_receipt = self.client.synthesize(
                                input_hash=synthesis_hash,
                                target_text=sentence.spoken_text,
                                prompt_text=reference_sentence.source_text,
                                reference_path=(
                                    reference_paths[reference_index]
                                ),
                                output_path=output,
                                target_duration_ms=max(
                                    sentence.end_ms - sentence.start_ms,
                                    1,
                                ),
                                use_prompt_cache=(
                                    bool(speaker_ids)
                                    or reference_index != index
                                ),
                            )
                        finally:
                            if (
                                recovery_resource_acquired
                                and synthesis_resource_release is not None
                            ):
                                synthesis_resource_release()
                        recovery_synthesis_seconds += (
                            time.monotonic() - recovery_started
                        )
                        recovery_synthesis_count += 1
                        synthesis_cache_hits += int(
                            bool(final_receipt.get("cache_hit"))
                        )
                        prompt_cache_hits += int(
                            bool(final_receipt.get("prompt_cache_hit"))
                        )
                    if is_initial_candidate and index in fast_validations:
                        final_validation = fast_validations[index]
                        validation_hit = False
                    else:
                        final_validation, validation_hit = self._validate(
                            output,
                            sentence.spoken_text,
                            workdir
                            / "voxcpm_validation_segments"
                            / f"{sentence.sentence_id}.json",
                            synthesis_hash,
                        )
                    validation_cache_hits += int(validation_hit)
                    if set(final_validation.failures) == {"tail_margin"}:
                        added_tail_ms = append_silence(
                            output,
                            duration_ms=max(
                                self.settings.dubbing_tail_margin_ms
                                - final_validation.tail_margin_ms
                                + 80,
                                80,
                            ),
                        )
                        duration_ms = _wav_metrics(output)[0]
                        final_receipt = {
                            **final_receipt,
                            "output_sha256": _sha256(output),
                            "duration_ms": duration_ms,
                            "tail_repair_added_ms": added_tail_ms,
                            "tail_repair_reason": "tail_margin_only",
                        }
                        _write_json(
                            output.with_suffix(".json"),
                            final_receipt,
                        )
                        final_validation, _repair_hit = self._validate(
                            output,
                            sentence.spoken_text,
                            workdir
                            / "voxcpm_validation_segments"
                            / f"{sentence.sentence_id}.json",
                            stable_hash(
                                {
                                    "synthesis_input_hash": synthesis_hash,
                                    "tail_repair_added_ms": added_tail_ms,
                                }
                            ),
                        )
                    if final_validation.passed:
                        validation_path = (
                            workdir
                            / "voxcpm_validation_segments"
                            / f"{sentence.sentence_id}.json"
                        )
                        final_validation, edge_repair = (
                            self._normalize_validated_edges(
                                output,
                                final_validation,
                                validation_path,
                            )
                        )
                        if edge_repair["removed_total_ms"]:
                            final_receipt = {
                                **final_receipt,
                                "output_sha256": _sha256(output),
                                "duration_ms": edge_repair["duration_ms"],
                                "edge_silence_repair": edge_repair,
                            }
                            _write_json(
                                output.with_suffix(".json"),
                                final_receipt,
                            )
                        candidate_duration_ms = _wav_metrics(output)[0]
                        try:
                            prefix_validations = validations + [
                                final_validation
                            ]
                            prefix_sentences = sentences[: index + 1]
                            prefix_scheduled = self.scheduler.schedule(
                                timeline_utterances[: index + 1],
                                [
                                    result.duration_ms
                                    for result in results
                                ]
                                + [candidate_duration_ms],
                                video_duration_ms=video_duration_ms,
                                continuation_gap_limits_ms=(
                                    continuation_gap_limits_from_validations(
                                        prefix_sentences,
                                        prefix_validations,
                                        minimum_tempo=(
                                            self.scheduler.tempo_min
                                        ),
                                        max_acoustic_gap_ms=(
                                            self.settings
                                            .voxcpm_max_continuation_gap_ms
                                        ),
                                    )
                                ),
                            )
                            timeline_violations = validate_timeline_alignment(
                                prefix_sentences,
                                prefix_scheduled,
                                max_segment_advance_ms=(
                                    self.scheduler
                                    .max_continuation_head_advance_ms
                                ),
                            )
                            if timeline_violations:
                                raise DubbingTimingError(
                                    "candidate accumulates excessive timeline "
                                    f"advance: {timeline_violations}"
                                )
                            acoustic_violations = (
                                validate_acoustic_semantic_continuity(
                                    prefix_sentences,
                                    prefix_scheduled,
                                    prefix_validations,
                                    max_acoustic_gap_ms=(
                                        self.settings
                                        .voxcpm_max_continuation_gap_ms
                                    ),
                                )
                            )
                            if acoustic_violations:
                                raise DubbingTimingError(
                                    "candidate exceeds semantic acoustic gap: "
                                    f"{acoustic_violations}"
                                )
                        except DubbingTimingError as exc:
                            retryable = bool(
                                getattr(exc, "retryable", True)
                            )
                            error_details = dict(
                                getattr(exc, "details", {}) or {}
                            )
                            timing_rejections.append(
                                {
                                    "reference_sentence_id": (
                                        reference_sentence.sentence_id
                                    ),
                                    "attempt": attempt,
                                    "duration_ms": candidate_duration_ms,
                                    "error": str(exc),
                                    "retryable": retryable,
                                    "details": error_details,
                                }
                            )
                            final_receipt = {
                                **final_receipt,
                                "timeline_fit": False,
                                "timeline_error": str(exc),
                                "timeline_error_retryable": retryable,
                                "timeline_error_details": error_details,
                                "timeline_prefix_count": index + 1,
                            }
                            _write_json(
                                output.with_suffix(".json"),
                                final_receipt,
                            )
                            if not retryable:
                                deterministic_timing_failure = True
                                break
                            continue
                        actual_reference_index = reference_index
                        quality_fallback_attempts = reference_rank
                        accepted_duration_ms = candidate_duration_ms
                        accepted_head_advance_ms = max(
                            sentence.start_ms - prefix_scheduled[-1].start_ms,
                            0,
                        )
                        accepted_continuation_repair_ms = max(
                            accepted_head_advance_ms
                            - self.scheduler.max_head_advance_ms,
                            0,
                        )
                        accepted = True
                        final_receipt = {
                            **final_receipt,
                            "timeline_fit": True,
                            "timeline_prefix_count": index + 1,
                            "timeline_head_advance_ms": (
                                accepted_head_advance_ms
                            ),
                            "timeline_continuation_repair_ms": (
                                accepted_continuation_repair_ms
                            ),
                        }
                        _write_json(
                            output.with_suffix(".json"),
                            final_receipt,
                        )
                        break
                if accepted or deterministic_timing_failure:
                    break
            assert final_validation is not None
            if not accepted and timing_rejections:
                _write_json(
                    performance_progress_path,
                    {
                        "ok": False,
                        "protocol": VOXCPM_REFERENCE_PROTOCOL,
                        "execution_strategy": VOXCPM_EXECUTION_STRATEGY,
                        "status": "failed",
                        "failed_sentence_id": sentence.sentence_id,
                        "failure": (
                            "timeline_constraints_unsatisfiable"
                            if deterministic_timing_failure
                            else "timeline"
                        ),
                        "timing_rejections": timing_rejections,
                        "sentence_count": len(sentences),
                        "validated_sentence_count": len(results),
                        "phase_timings_seconds": {
                            "reference_extraction": round(
                                reference_elapsed, 3
                            ),
                            "initial_synthesis": round(
                                initial_synthesis_elapsed, 3
                            ),
                            "validation_and_recovery": round(
                                time.monotonic() - validation_started, 3
                            ),
                            "recovery_synthesis": round(
                                recovery_synthesis_seconds, 3
                            ),
                        },
                    },
                )
                last_rejection = timing_rejections[-1]
                raise DubbingTimingError(
                    f"{sentence.sentence_id} remained unschedulable after "
                    f"{len(timing_rejections)} bounded synthesis candidates: "
                    f"{last_rejection['error']}",
                    retryable=not deterministic_timing_failure,
                    details=dict(last_rejection.get("details") or {}),
                )
            if not accepted:
                _write_json(
                    performance_progress_path,
                    {
                        "ok": False,
                        "protocol": VOXCPM_REFERENCE_PROTOCOL,
                        "execution_strategy": VOXCPM_EXECUTION_STRATEGY,
                        "status": "failed",
                        "failed_sentence_id": sentence.sentence_id,
                        "failure": "speech_validation",
                        "sentence_count": len(sentences),
                        "validated_sentence_count": len(results),
                        "phase_timings_seconds": {
                            "reference_extraction": round(
                                reference_elapsed, 3
                            ),
                            "initial_synthesis": round(
                                initial_synthesis_elapsed, 3
                            ),
                            "validation_and_recovery": round(
                                time.monotonic() - validation_started, 3
                            ),
                            "recovery_synthesis": round(
                                recovery_synthesis_seconds, 3
                            ),
                        },
                    },
                )
                raise RuntimeError(
                    f"{sentence.sentence_id} failed local speech validation "
                    "after reference-quality fallback: "
                    f"{final_validation.failures}"
                )
            plan_entries[index].update(
                {
                    "reference_sentence_id": (
                        sentences[actual_reference_index].sentence_id
                    ),
                    "reference_path": str(
                        reference_paths[actual_reference_index]
                    ),
                    "reference_duration_ms": durations[
                        actual_reference_index
                    ],
                    "reference_rms": rms_levels[actual_reference_index],
                    "reference_fallback": (
                        actual_reference_index != index
                    ),
                    "quality_fallback_attempts": quality_fallback_attempts,
                    "timing_rejection_count": len(timing_rejections),
                    "timing_rejections": timing_rejections,
                    "timeline_head_advance_ms": accepted_head_advance_ms,
                    "timeline_continuation_repair_ms": (
                        accepted_continuation_repair_ms
                    ),
                }
            )
            _write_json(workdir / "voxcpm_sentence_plan.json", plan)
            results.append(
                SynthesisResult(
                    output=output,
                    duration_ms=accepted_duration_ms,
                    provider="voxcpm-local",
                    model="VoxCPM2",
                    receipt=final_receipt,
                )
            )
            validations.append(final_validation)
            if len(results) % 10 == 0 or len(results) == len(sentences):
                _write_json(
                    performance_progress_path,
                    {
                        "ok": True,
                        "protocol": VOXCPM_REFERENCE_PROTOCOL,
                        "execution_strategy": VOXCPM_EXECUTION_STRATEGY,
                        "status": "validating",
                        "sentence_count": len(sentences),
                        "validated_sentence_count": len(results),
                        "phase_timings_seconds": {
                            "reference_extraction": round(
                                reference_elapsed, 3
                            ),
                            "initial_synthesis": round(
                                initial_synthesis_elapsed, 3
                            ),
                            "validation_and_recovery": round(
                                time.monotonic() - validation_started, 3
                            ),
                            "recovery_synthesis": round(
                                recovery_synthesis_seconds, 3
                            ),
                        },
                    },
                )

        validation_elapsed = time.monotonic() - validation_started

        utterances = timeline_utterances
        continuation_gap_limits_ms = (
            continuation_gap_limits_from_validations(
                sentences,
                validations,
                minimum_tempo=self.scheduler.tempo_min,
                max_acoustic_gap_ms=(
                    self.settings.voxcpm_max_continuation_gap_ms
                ),
            )
        )
        scheduled = self.scheduler.schedule(
            utterances,
            [result.duration_ms for result in results],
            video_duration_ms=video_duration_ms,
            continuation_gap_limits_ms=continuation_gap_limits_ms,
        )
        continuity_violations = validate_semantic_continuity(
            sentences,
            scheduled,
            max_continuation_gap_ms=1_500,
        )
        if continuity_violations:
            raise DubbingTimingError(
                "VoxCPM semantic continuation contains a long gap: "
                f"{continuity_violations}"
            )
        timeline_alignment_violations = validate_timeline_alignment(
            sentences,
            scheduled,
            max_segment_advance_ms=(
                self.scheduler.max_continuation_head_advance_ms
            ),
        )
        if timeline_alignment_violations:
            raise DubbingTimingError(
                "VoxCPM semantic timeline accumulated excessive advance: "
                f"{timeline_alignment_violations}"
            )
        acoustic_continuity_violations = (
            validate_acoustic_semantic_continuity(
                sentences,
                scheduled,
                validations,
            )
        )
        if acoustic_continuity_violations:
            raise DubbingTimingError(
                "VoxCPM semantic continuation contains excessive edge "
                f"silence: {acoustic_continuity_violations}"
            )
        assembly_started = time.monotonic()
        voice_path = workdir / "tts_final_audio.wav"
        assembly = self.assembler.assemble_voice_track(
            scheduled,
            results,
            voice_path,
            video_duration_ms=video_duration_ms,
        )
        assembled_continuity_violations = (
            validate_assembled_semantic_continuity(
                sentences,
                scheduled,
                assembly,
            )
        )
        if assembled_continuity_violations:
            raise DubbingTimingError(
                "VoxCPM final voice track breaks semantic continuation: "
                f"{assembled_continuity_violations}"
            )
        subtitle_output = workdir / "dubbing_subtitle.srt"
        write_aligned_srt(subtitle_output, scheduled, validations)
        video_output = workdir / "video_with_tts.mp4"
        if voice_only:
            mix = {
                "ok": True,
                "skipped": True,
                "reason": "voice_only_regression",
                "duration_ms": video_duration_ms,
                "target_duration_ms": video_duration_ms,
                "duration_error_ms": 0,
            }
        else:
            mix = self.assembler.mux(
                video_path,
                voice_path,
                background_audio,
                video_output,
                video_duration_ms=video_duration_ms,
            )
        assembly_elapsed = time.monotonic() - assembly_started
        validation_payload = {
            "ok": True,
            "protocol": VOXCPM_REFERENCE_PROTOCOL,
            "performance_plan_protocol": VOXCPM_PERFORMANCE_PLAN_PROTOCOL,
            "execution_strategy": VOXCPM_EXECUTION_STRATEGY,
            "timeline_policy": VOXCPM_TIMELINE_POLICY,
            "max_continuation_head_advance_ms": (
                self.scheduler.max_continuation_head_advance_ms
            ),
            "media_end_guard_ms": self.scheduler.media_end_guard_ms,
            "bounded_semantic_resets": [
                {
                    "sentence_id": sentence.sentence_id,
                    "start_ms": item.start_ms,
                    "original_start_ms": sentence.start_ms,
                    "head_advance_ms": sentence.start_ms - item.start_ms,
                }
                for sentence, item in zip(
                    sentences, scheduled, strict=True
                )
                if (
                    sentence.continues_previous
                    and not item.utterance.continues_previous
                )
            ],
            "all_passed": all(item.passed for item in validations),
            "semantic_continuity_passed": not continuity_violations,
            "semantic_continuity_violations": continuity_violations,
            "timeline_alignment_passed": not timeline_alignment_violations,
            "timeline_alignment_violations": (
                timeline_alignment_violations
            ),
            "acoustic_continuity_passed": (
                not acoustic_continuity_violations
            ),
            "acoustic_continuity_violations": (
                acoustic_continuity_violations
            ),
            "assembled_continuity_passed": (
                not assembled_continuity_violations
            ),
            "assembled_continuity_violations": (
                assembled_continuity_violations
            ),
            "segments": [
                {
                    "sentence_id": sentence.sentence_id,
                    **validation.to_dict(),
                }
                for sentence, validation in zip(
                    sentences, validations, strict=True
                )
            ],
        }
        _write_json(
            workdir / "voxcpm_validation.json", validation_payload
        )
        elapsed = time.monotonic() - started
        receipt = {
            "ok": True,
            "protocol": VOXCPM_REFERENCE_PROTOCOL,
            "performance_plan_protocol": VOXCPM_PERFORMANCE_PLAN_PROTOCOL,
            "generation_policy": VOXCPM_GENERATION_POLICY,
            "execution_strategy": VOXCPM_EXECUTION_STRATEGY,
            "timeline_policy": VOXCPM_TIMELINE_POLICY,
            "max_continuation_head_advance_ms": (
                self.scheduler.max_continuation_head_advance_ms
            ),
            "media_end_guard_ms": self.scheduler.media_end_guard_ms,
            "run_input_hash": run_hash,
            "text_conserved": True,
            "semantic_rewrite": False,
            "pronunciation_plan_applied": True,
            "pronunciation_plan": str(pronunciation_plan_path),
            "pronunciation_plan_sha256": _sha256(pronunciation_plan_path),
            "semantic_speech_plan": (
                str(semantic_plan_path) if semantic_plan_path.is_file() else ""
            ),
            "semantic_speech_plan_sha256": (
                _sha256(semantic_plan_path)
                if semantic_plan_path.is_file()
                else ""
            ),
            "speaker_recognition": speaker_analysis is not None,
            "person_ids": False,
            "emotion_recognition": False,
            "system_voice_assignment": False,
            "source_audio_uploaded": False,
            "speaker_reference_replacement_count": (
                speaker_replacement_count
            ),
            "speaker_routing_fallback_count": (
                speaker_routing_fallback_count
            ),
            "reference_fallback_count": sum(
                int(bool(item.get("reference_fallback")))
                for item in plan_entries
            ),
            "quality_reference_fallback_count": sum(
                int(item.get("quality_fallback_attempts") or 0) > 0
                for item in plan_entries
            ),
            "reference_cache_hits": reference_cache_hits,
            "synthesis_cache_hits": synthesis_cache_hits,
            "prompt_cache_hits": prompt_cache_hits,
            "direct_reference_segments": sum(
                not bool(item.get("reference_fallback"))
                for item in plan_entries
            ),
            "prompt_cache_segments": sum(
                bool(item.get("reference_fallback"))
                for item in plan_entries
            ),
            "validation_cache_hits": validation_cache_hits,
            "fast_validation_protocol": (
                VOXCPM_FAST_VALIDATION_PROTOCOL
            ),
            "fast_validation_asr_calls": (
                fast_validation_metrics["asr_calls"]
            ),
            "fast_validation_cache_hits": (
                fast_validation_metrics["cache_hits"]
            ),
            "fast_validation_accepted_segments": (
                fast_validation_metrics["accepted_segments"]
            ),
            "forced_alignment_fallback_segments": (
                fast_validation_metrics["fallback_segments"]
            ),
            "fast_validation_errors": fast_validation_metrics["errors"],
            "recovery_synthesis_count": recovery_synthesis_count,
            "phase_timings_seconds": {
                "reference_extraction": round(reference_elapsed, 3),
                "initial_synthesis": round(
                    initial_synthesis_elapsed, 3
                ),
                "validation_and_recovery": round(validation_elapsed, 3),
                "fast_asr_validation": fast_validation_metrics[
                    "elapsed_seconds"
                ],
                "recovery_synthesis": round(
                    recovery_synthesis_seconds, 3
                ),
                "assembly_and_mix": round(assembly_elapsed, 3),
            },
            "model_lifecycle": "lazy-loaded-resident-service",
            "prompt_cache": True,
            "stage_cache": "content-hash",
            "sentence_count": len(sentences),
            "semantic_sentence_count": len(
                {item.semantic_sentence_id for item in sentences}
            ),
            "max_timeline_advance_ms": max(
                (
                    max(item.start_ms - scheduled_item.start_ms, 0)
                    for item, scheduled_item in zip(
                        sentences,
                        scheduled,
                        strict=True,
                    )
                ),
                default=0,
            ),
            "excluded_cue_count": len(excluded),
            "video_duration_ms": video_duration_ms,
            "voice_only": voice_only,
            "assembly": assembly,
            "mix": mix,
            "elapsed_seconds": round(elapsed, 3),
            "outputs": {
                "tts_audio": str(voice_path),
                "dubbed_video": "" if voice_only else str(video_output),
                "dubbing_subtitle": str(subtitle_output),
                "plan": str(workdir / "voxcpm_sentence_plan.json"),
                "validation": str(workdir / "voxcpm_validation.json"),
            },
        }
        _write_json(receipt_path, receipt)
        self._report(stage_callback, "dubbing", "succeeded", cached=False)
        return receipt
