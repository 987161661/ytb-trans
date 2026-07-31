from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import uuid
import wave
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..config import Settings
from .analysis import LocalAudioAnalysisClient
from .contracts import (
    PROTOCOL,
    SEMANTIC_SEGMENTATION_VERSION,
    DubbingScript,
    DubbingUtterance,
    SourceAudioAnalysis,
    SpeechValidation,
    SynthesisRequest,
    SynthesisResult,
    TTSProvider,
    normalize_spoken_text,
    stable_hash,
)
from .core import (
    DubbingScheduler,
    DubbingScriptBuilder,
    DubbingTimingError,
    SpeechValidator,
    VoiceCaster,
    split_once_at_punctuation,
)
from .content import build_source_content_plan
from .fallback.indextts2 import IndexTTS2Provider
from .spoken_text import (
    MASTER_SCRIPT_SPOKEN_TEXT_PROTOCOL,
    IdentitySpokenTextPlanner,
    RejectingSpeechEquivalenceReviewer,
    SpeechEquivalenceReviewer,
    SpokenTextPlanner,
)
from .master_script import (
    load_chinese_master_script,
    write_chinese_master_script,
)
from .subtitles import parse_srt, reconcile_spoken_cues, write_aligned_srt
from .track import TrackAssembler
from .wav import append_silence, wav_duration_ms


DubbingStageCallback = Callable[[str, str, dict[str, Any]], None]
PERFORMANCE_BUDGET_SECONDS = 30 * 60
MAX_TTS_SPEED = 2.0


class DubbingValidationError(RuntimeError):
    pass


class ProviderSynthesisError(RuntimeError):
    def __init__(self, message: str, run_receipt: Mapping[str, Any]):
        self.run_receipt = dict(run_receipt)
        super().__init__(message)


@dataclass(frozen=True)
class _ValidatedSegment:
    utterance: DubbingUtterance
    synthesis: SynthesisResult
    validation: SpeechValidation
    retry_count: int


class _StartRateLimiter:
    def __init__(self, rpm: int | None) -> None:
        self.interval = 0.0 if rpm is None else 60.0 / max(rpm, 1)
        self._next_start = 0.0
        self._lock = threading.Lock()

    def acquire(self) -> None:
        if self.interval == 0.0:
            return
        with self._lock:
            now = time.monotonic()
            delay = max(self._next_start - now, 0.0)
            self._next_start = max(now, self._next_start) + self.interval
        if delay:
            time.sleep(delay)


class DubbingPipelineV2:
    """Run the recoverable speaker-aware dubbing vertical slice."""

    def __init__(
        self,
        settings: Settings,
        *,
        primary_provider: TTSProvider,
        fallback_provider: TTSProvider | None = None,
        analyzer: LocalAudioAnalysisClient | Any | None = None,
        assembler: TrackAssembler | Any | None = None,
        spoken_text_planner: SpokenTextPlanner | None = None,
        speech_equivalence_reviewer: SpeechEquivalenceReviewer | None = None,
    ) -> None:
        self.settings = settings
        self.primary_provider = primary_provider
        self.fallback_provider = fallback_provider or IndexTTS2Provider(settings)
        self.analyzer = analyzer or LocalAudioAnalysisClient(
            settings.dubbing_analysis_url,
            timeout_seconds=settings.dubbing_analysis_timeout_seconds,
        )
        self.assembler = assembler or TrackAssembler(settings)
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
        )

    def run(
        self,
        subtitle_path: Path,
        video_path: Path,
        source_speech_path: Path,
        workdir: Path,
        *,
        background_audio: Path | None,
        creator_id: str,
        stage_callback: DubbingStageCallback | None = None,
    ) -> dict[str, Any]:
        started_at = self._now()
        started_monotonic = time.monotonic()
        workdir.mkdir(parents=True, exist_ok=True)
        if self.settings.dubbing_protocol != PROTOCOL:
            raise ValueError(
                f"unsupported dubbing protocol: {self.settings.dubbing_protocol}"
            )
        source_cues = parse_srt(
            subtitle_path.read_text(encoding="utf-8-sig")
        )
        if not source_cues:
            raise ValueError(f"no usable subtitle cues in {subtitle_path}")
        master_script_path = workdir / "chinese_master_script.json"
        if master_script_path.is_file():
            master_cues = load_chinese_master_script(master_script_path)
            if master_cues != source_cues:
                raise ValueError(
                    "target subtitle differs from the frozen Chinese master "
                    "script"
                )
        else:
            write_chinese_master_script(source_cues, master_script_path)
        video_duration_ms = self.assembler.video_duration_ms(video_path)
        self._report(stage_callback, "dubbing", "started", protocol=PROTOCOL)
        interrupted_receipt = self._interrupted_primary_receipt(workdir)
        resume_receipt = self._fallback_resume_receipt(workdir)
        analysis, analysis_cache_hit = self._load_or_analyze_source(
            source_speech_path,
            workdir,
        )
        self._write_json(
            workdir / "source_audio_analysis.json",
            {
                "protocol": PROTOCOL,
                "analysis_input_hash": self._analysis_input_hash(analysis),
                **analysis.to_dict(),
            },
        )
        cues, cue_filter_audit = reconcile_spoken_cues(
            source_cues,
            analysis,
            video_duration_ms=video_duration_ms,
            max_speaker_gap_ms=round(
                self.settings.dubbing_max_drift_seconds * 1000
            ),
        )
        if not cues:
            raise ValueError(
                "subtitle input contains no locally verified spoken cues"
            )
        if interrupted_receipt is not None:
            script = self._load_resume_script(workdir, cues)
        else:
            caster = VoiceCaster(
                cloud_voice_pool=self.settings.dubbing_cloud_voice_pool,
                local_voice_refs=self.settings.dubbing_local_voice_refs,
                registry_path=(
                    self.settings.work_dir
                    / "_dubbing"
                    / "host_voice_registry.json"
                ),
            )
            voice_cast = caster.cast(analysis.turns, creator_id=creator_id)
            self._write_json(
                workdir / "speaker_cast.json",
                {
                    "protocol": PROTOCOL,
                    "creator_id": creator_id,
                    "biometric_data_persisted": False,
                    "speakers": voice_cast,
                },
            )
            script_builder = DubbingScriptBuilder(
                min_utterance_ms=round(
                    self.settings.dubbing_utterance_min_seconds * 1000
                ),
                max_chars=self.settings.dubbing_utterance_max_chars,
                max_utterance_ms=round(
                    self.settings.dubbing_utterance_max_seconds * 1000
                ),
                max_join_gap_ms=self.settings.dubbing_join_gap_ms,
                max_speaker_gap_ms=round(
                    self.settings.dubbing_max_drift_seconds * 1000
                ),
            )
            script = script_builder.build(cues, analysis, voice_cast)
            script = replace(
                script,
                cue_reconciliations=(
                    tuple(cue_filter_audit)
                    + script.cue_reconciliations
                ),
            )
            script = self.spoken_text_planner.plan(script, workdir)
            script.write(workdir / "dubbing_script.json")

        source_content_plan = build_source_content_plan(
            analysis,
            script.utterances,
            video_duration_ms=video_duration_ms,
        )
        self._write_json(
            workdir / "source_content_plan.json",
            source_content_plan.to_dict(),
        )
        cloud_voices = tuple(
            dict.fromkeys(
                item.cloud_voice_id for item in script.utterances
            )
        )
        runs: list[dict[str, Any]] = []
        fallback_from: str | None = None
        active_speed_multiplier = 1.0
        analysis_release: dict[str, Any] = {"ok": True, "supported": False}
        try:
            if resume_receipt is not None:
                fallback_from = self.primary_provider.provider_name
                active_speed_multiplier = (
                    self._load_timing_speed_plan(
                        workdir,
                        script,
                        self.fallback_provider,
                    )
                    or 1.0
                )
                segments, provider_run = self._run_fallback(
                    script.utterances,
                    analysis,
                    workdir,
                    speed_multiplier=active_speed_multiplier,
                )
                runs.append(provider_run)
                provider = self.fallback_provider
            else:
                primary_preflight = dict(
                    self.primary_provider.preflight(cloud_voices)
                )
                if primary_preflight.get("available"):
                    try:
                        active_speed_multiplier = (
                            self._load_timing_speed_plan(
                                workdir,
                                script,
                                self.primary_provider,
                            )
                            or 1.0
                        )
                        segments, provider_run = self._run_provider(
                            self.primary_provider,
                            script.utterances,
                            analysis,
                            workdir,
                            speed_multiplier=active_speed_multiplier,
                        )
                        runs.append(provider_run)
                        provider = self.primary_provider
                    except ProviderSynthesisError as exc:
                        runs.append(dict(exc.run_receipt))
                        retryable = self._is_transient_provider_failure(exc)
                        fallback_required = (
                            not retryable
                            or self._is_primary_transport_failure(exc)
                        )
                        self._write_interrupted_primary_receipt(
                            workdir,
                            started_at=started_at,
                            analysis_cache_hit=analysis_cache_hit,
                            failed_run=exc.run_receipt,
                            fallback_required=fallback_required,
                            retryable=retryable,
                        )
                        self._report(
                            stage_callback,
                            "dubbing",
                            "failed",
                            provider=self.primary_provider.provider_name,
                            fallback_required=fallback_required,
                            retryable=retryable,
                        )
                        raise
                else:
                    unavailable_run = {
                        "provider_run_id": uuid.uuid4().hex,
                        "provider": self.primary_provider.provider_name,
                        "model": self.primary_provider.model_name,
                        "status": "unavailable",
                        "preflight": primary_preflight,
                        "started_at": self._now(),
                        "ended_at": self._now(),
                    }
                    runs.append(unavailable_run)
                    fallback_from = self.primary_provider.provider_name
                    segments, provider_run = self._run_fallback(
                        script.utterances,
                        analysis,
                        workdir,
                    )
                    runs.append(provider_run)
                    provider = self.fallback_provider
        finally:
            release = getattr(self.analyzer, "release_models", None)
            if callable(release):
                analysis_release["supported"] = True
                try:
                    analysis_release["response"] = dict(release())
                except Exception as exc:
                    analysis_release = {
                        "ok": False,
                        "supported": True,
                        "error": f"{type(exc).__name__}: {exc}",
                    }

        effective_utterances = [segment.utterance for segment in segments]
        durations = [segment.synthesis.duration_ms for segment in segments]
        for recalibration_pass in range(1, 5):
            try:
                scheduled = self.scheduler.schedule(
                    effective_utterances,
                    durations,
                    video_duration_ms=video_duration_ms,
                )
                break
            except DubbingTimingError:
                if recalibration_pass == 4:
                    raise
            additional_multiplier = self._timing_speed_multiplier(
                effective_utterances,
                durations,
                video_duration_ms=video_duration_ms,
                current_speed_multiplier=active_speed_multiplier,
            )
            timing_speed_multiplier = (
                active_speed_multiplier * additional_multiplier
            )
            if timing_speed_multiplier <= active_speed_multiplier * 1.001:
                raise DubbingTimingError(
                    "measured speech still does not fit after reaching the "
                    "provider's effective speed ceiling"
                )
            self._write_timing_speed_plan(
                workdir,
                script,
                provider,
                timing_speed_multiplier,
            )
            try:
                segments, timing_run = self._run_provider(
                    provider,
                    script.utterances,
                    analysis,
                    workdir,
                    speed_multiplier=timing_speed_multiplier,
                )
            except ProviderSynthesisError as exc:
                if provider is self.primary_provider:
                    retryable = self._is_transient_provider_failure(exc)
                    fallback_required = (
                        not retryable
                        or self._is_primary_transport_failure(exc)
                    )
                    self._write_interrupted_primary_receipt(
                        workdir,
                        started_at=started_at,
                        analysis_cache_hit=analysis_cache_hit,
                        failed_run=exc.run_receipt,
                        fallback_required=fallback_required,
                        retryable=retryable,
                    )
                    self._report(
                        stage_callback,
                        "dubbing",
                        "failed",
                        provider=self.primary_provider.provider_name,
                        fallback_required=fallback_required,
                        retryable=retryable,
                    )
                raise
            timing_run["reason"] = "measured_timeline_recalibration"
            timing_run["speed_multiplier"] = timing_speed_multiplier
            timing_run["recalibration_pass"] = recalibration_pass
            runs.append(timing_run)
            active_speed_multiplier = timing_speed_multiplier
            effective_utterances = [
                segment.utterance for segment in segments
            ]
            durations = [
                segment.synthesis.duration_ms for segment in segments
            ]
        else:
            raise AssertionError("timing recalibration loop did not terminate")
        completed_utterances = tuple(
            replace(
                segment.utterance,
                elastic_start_ms=timing.start_ms,
                elastic_end_ms=timing.end_ms,
                status="validated",
                retry_count=segment.retry_count,
                validation=segment.validation.to_dict(),
            )
            for timing, segment in zip(scheduled, segments, strict=True)
        )
        final_script = replace(script, utterances=completed_utterances)
        final_script.write(workdir / "dubbing_script.json")
        track_path = workdir / "tts_final_audio.wav"
        assembly = self.assembler.assemble_voice_track(
            scheduled,
            [segment.synthesis for segment in segments],
            track_path,
            video_duration_ms=video_duration_ms,
            source_audio=source_speech_path,
            source_analysis=analysis,
            preserved_source_spans=tuple(
                item
                for item in source_content_plan.dispositions
                if item.action == "preserve"
            ),
        )
        subtitle_output = workdir / "dubbing_subtitle.srt"
        write_aligned_srt(
            subtitle_output,
            scheduled,
            [segment.validation for segment in segments],
        )
        validation_payload = {
            "protocol": PROTOCOL,
            "quality_gate_version": self.settings.dubbing_quality_gate_version,
            "all_passed": all(
                segment.validation.passed for segment in segments
            ),
            "segments": [
                {
                    "utterance_id": segment.utterance.utterance_id,
                    "expected_text": segment.utterance.spoken_text,
                    "retry_count": segment.retry_count,
                    **segment.validation.to_dict(),
                }
                for segment in segments
            ],
        }
        self._write_json(
            workdir / "dubbing_validation.json",
            validation_payload,
        )
        dubbed_video = workdir / "video_with_tts.mp4"
        self._report(
            stage_callback,
            "mix",
            "started",
            background_audio=str(background_audio) if background_audio else None,
        )
        mix = self.assembler.mux(
            video_path,
            track_path,
            background_audio,
            dubbed_video,
            video_duration_ms=video_duration_ms,
        )
        self._report(
            stage_callback,
            "mix",
            "succeeded",
            dubbed_video=str(dubbed_video),
        )
        elapsed_seconds = round(time.monotonic() - started_monotonic, 3)
        final_receipt = {
            "ok": True,
            "protocol": PROTOCOL,
            "spoken_text_protocol": MASTER_SCRIPT_SPOKEN_TEXT_PROTOCOL,
            "rollout_mode": self.settings.dubbing_rollout_mode,
            "quality_gate_version": self.settings.dubbing_quality_gate_version,
            "provider": provider.provider_name,
            "model": provider.model_name,
            "fallback_from": fallback_from,
            "frozen_script_resumed": interrupted_receipt is not None,
            "script_resumed_from_provider_run_id": (
                self._failed_provider_run_id(interrupted_receipt)
                if interrupted_receipt is not None
                else None
            ),
            "resumed_from_provider_run_id": (
                self._failed_provider_run_id(resume_receipt)
                if resume_receipt is not None
                else None
            ),
            "analysis_cache_hit": analysis_cache_hit,
            "started_at": started_at,
            "ended_at": self._now(),
            "elapsed_seconds": elapsed_seconds,
            "performance_budget_seconds": PERFORMANCE_BUDGET_SECONDS,
            "performance_gate_passed": (
                elapsed_seconds <= PERFORMANCE_BUDGET_SECONDS
            ),
            "runs": runs,
            "cue_count": len(source_cues),
            "spoken_cue_count": len(cues),
            "excluded_cue_modes": {
                mode: sum(
                    item.mode == mode for item in cue_filter_audit
                )
                for mode in sorted(
                    {item.mode for item in cue_filter_audit}
                )
            },
            "utterance_count": len(script.utterances),
            "segment_count": len(segments),
            "retry_count": sum(
                1
                for _ in {
                    segment.utterance.utterance_id.rsplit("-r1-", 1)[0]
                    for segment in segments
                    if segment.retry_count
                }
            ),
            "video_duration_ms": video_duration_ms,
            "text_conserved": (
                normalize_spoken_text(
                    "".join(
                        item.subtitle_text
                        for item in final_script.utterances
                    )
                )
                == normalize_spoken_text(
                    "".join(
                        item.spoken_text
                        for item in final_script.utterances
                    )
                )
            ),
            "spoken_text_plan_applied": (
                workdir / "spoken_text_plan.json"
            ).is_file(),
            "speech_cropped": False,
            "source_audio_uploaded": False,
            "source_content_plan": {
                "version": source_content_plan.version,
                "input_hash": source_content_plan.input_hash,
                "preserved_duration_ms": (
                    source_content_plan.preserved_duration_ms
                ),
                "translated_duration_ms": (
                    source_content_plan.translated_duration_ms
                ),
                "unassigned_vocal_duration_ms": (
                    source_content_plan.unassigned_vocal_duration_ms
                ),
            },
            "analysis_model_release": analysis_release,
            "assembly": assembly,
            "mix": mix,
            "artifacts": {
                "source_audio_analysis": str(
                    workdir / "source_audio_analysis.json"
                ),
                "source_content_plan": str(
                    workdir / "source_content_plan.json"
                ),
                "speaker_cast": str(workdir / "speaker_cast.json"),
                "chinese_master_script": str(master_script_path),
                "dubbing_script": str(workdir / "dubbing_script.json"),
                "dubbing_validation": str(
                    workdir / "dubbing_validation.json"
                ),
                "spoken_text_plan": str(
                    workdir / "spoken_text_plan.json"
                ),
                "dubbing_subtitle": str(subtitle_output),
                "tts_audio": str(track_path),
                "video_with_tts": str(dubbed_video),
            },
        }
        self._write_json(
            workdir / "dubbing_run_receipt.json",
            final_receipt,
        )
        self._update_manifest(workdir, final_receipt)
        self._report(
            stage_callback,
            "dubbing",
            "succeeded",
            provider=provider.provider_name,
            segment_count=len(segments),
            tts_audio=str(track_path),
            subtitle=str(subtitle_output),
        )
        return final_receipt

    def _load_or_analyze_source(
        self,
        source_speech_path: Path,
        workdir: Path,
    ) -> tuple[SourceAudioAnalysis, bool]:
        source_sha256 = self._file_sha256(source_speech_path)
        cache_path = workdir / "source_audio_analysis.json"
        health_models: dict[str, str] = {}
        health = getattr(self.analyzer, "health", None)
        if callable(health):
            try:
                health_payload = dict(health())
                health_models = {
                    str(key): str(value)
                    for key, value in (
                        health_payload.get("models") or {}
                    ).items()
                }
            except Exception:
                health_models = {}
        if cache_path.is_file():
            try:
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
                cached = SourceAudioAnalysis.from_dict(payload)
                stored_hash = str(payload.get("analysis_input_hash") or "")
                cached_hash_valid = (
                    not stored_hash
                    or stored_hash == self._analysis_input_hash(cached)
                )
                live_models_match = (
                    not health_models
                    or all(
                        cached.model_versions.get(key) == value
                        for key, value in health_models.items()
                    )
                )
                if (
                    payload.get("protocol") == PROTOCOL
                    and cached.audio_sha256 == source_sha256
                    and cached.speaker_limit
                    == self.settings.dubbing_speaker_limit
                    and cached_hash_valid
                    and live_models_match
                    and cached.turns
                ):
                    return cached, True
            except (OSError, TypeError, ValueError):
                pass
        analysis = self.analyzer.analyze_source(source_speech_path)
        if analysis.audio_sha256 and analysis.audio_sha256 != source_sha256:
            raise ValueError("analysis source hash does not match local source audio")
        if not analysis.audio_sha256:
            analysis = replace(analysis, audio_sha256=source_sha256)
        return analysis, False

    def _analysis_input_hash(
        self,
        analysis: SourceAudioAnalysis,
    ) -> str:
        return stable_hash(
            {
                "protocol": PROTOCOL,
                "quality_gate_version": (
                    self.settings.dubbing_quality_gate_version
                ),
                "source_audio_sha256": analysis.audio_sha256,
                "speaker_limit": analysis.speaker_limit,
                "analysis_models": dict(analysis.model_versions),
            }
        )

    def _fallback_resume_receipt(
        self,
        workdir: Path,
    ) -> dict[str, Any] | None:
        payload = self._interrupted_primary_receipt(workdir)
        if payload is None:
            return None
        if (
            payload.get("fallback_required") is True
            or self._is_primary_transport_failure(payload)
        ):
            return payload
        return None

    def _interrupted_primary_receipt(
        self,
        workdir: Path,
    ) -> dict[str, Any] | None:
        path = workdir / "dubbing_run_receipt.json"
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if (
            payload.get("protocol") == PROTOCOL
            and payload.get("spoken_text_protocol")
            == MASTER_SCRIPT_SPOKEN_TEXT_PROTOCOL
            and payload.get("status") == "interrupted"
            and payload.get("provider")
            == self.primary_provider.provider_name
        ):
            return payload
        return None

    def _load_resume_script(
        self,
        workdir: Path,
        cues: Sequence[Any],
    ) -> DubbingScript:
        path = workdir / "dubbing_script.json"
        cast_path = workdir / "speaker_cast.json"
        if not path.is_file() or not cast_path.is_file():
            raise RuntimeError(
                "fallback resume requires the original script and speaker cast"
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        script = DubbingScript.from_dict(payload)
        source_text = "".join(cue.text for cue in cues)
        expected_source_hash = hashlib.sha256(
            normalize_spoken_text(source_text).encode("utf-8")
        ).hexdigest()
        if (
            script.protocol != PROTOCOL
            or script.quality_gate_version
            != self.settings.dubbing_quality_gate_version
            or script.semantic_segmentation_version
            != SEMANTIC_SEGMENTATION_VERSION
            or script.source_text_sha256 != expected_source_hash
            or script.source_cue_count != len(cues)
            or script.speaker_limit != self.settings.dubbing_speaker_limit
            or not script.utterances
            or any(item.status != "planned" for item in script.utterances)
        ):
            raise RuntimeError(
                "fallback resume script no longer matches the frozen input"
            )
        return script

    def _write_interrupted_primary_receipt(
        self,
        workdir: Path,
        *,
        started_at: str,
        analysis_cache_hit: bool,
        failed_run: Mapping[str, Any],
        fallback_required: bool = True,
        retryable: bool = False,
    ) -> None:
        receipt = {
            "ok": False,
            "status": "interrupted",
            "protocol": PROTOCOL,
            "spoken_text_protocol": MASTER_SCRIPT_SPOKEN_TEXT_PROTOCOL,
            "rollout_mode": self.settings.dubbing_rollout_mode,
            "quality_gate_version": self.settings.dubbing_quality_gate_version,
            "provider": self.primary_provider.provider_name,
            "model": self.primary_provider.model_name,
            "fallback_required": fallback_required,
            "retryable": retryable,
            "fallback_provider": self.fallback_provider.provider_name,
            "fallback_policy": (
                "new-run-whole-video"
                if fallback_required
                else "retry-primary-preflight"
            ),
            "successful_segment_cache_preserved": True,
            "mixed_provider_output_allowed": False,
            "analysis_cache_hit": analysis_cache_hit,
            "started_at": started_at,
            "ended_at": self._now(),
            "runs": [dict(failed_run)],
            "artifacts": {
                "source_audio_analysis": str(
                    workdir / "source_audio_analysis.json"
                ),
                "speaker_cast": str(workdir / "speaker_cast.json"),
                "dubbing_script": str(workdir / "dubbing_script.json"),
            },
        }
        self._write_json(workdir / "dubbing_run_receipt.json", receipt)

    @staticmethod
    def _failed_provider_run_id(
        receipt: Mapping[str, Any] | None,
    ) -> str | None:
        if not receipt:
            return None
        runs = receipt.get("runs") or []
        if not runs or not isinstance(runs[-1], Mapping):
            return None
        return str(runs[-1].get("provider_run_id") or "") or None

    @staticmethod
    def _is_transient_provider_failure(exc: BaseException) -> bool:
        detail = str(exc).casefold()
        if isinstance(exc, ProviderSynthesisError):
            detail += " " + str(
                exc.run_receipt.get("first_error") or ""
            ).casefold()
        return any(
            marker in detail
            for marker in (
                "network error",
                "connecterror",
                "timeout",
                "unexpected_eof",
                "connection reset",
                "429 too many requests",
                "502 bad gateway",
                "503 service unavailable",
                "504 gateway timeout",
            )
        )

    @staticmethod
    def _is_primary_transport_failure(
        value: BaseException | Mapping[str, Any],
    ) -> bool:
        if isinstance(value, Mapping):
            runs = value.get("runs") or ()
            detail = " ".join(
                str(run.get("first_error") or "")
                for run in runs
                if isinstance(run, Mapping)
            ).casefold()
        else:
            detail = str(value).casefold()
            if isinstance(value, ProviderSynthesisError):
                detail += " " + str(
                    value.run_receipt.get("first_error") or ""
                ).casefold()
        return (
            "minimax tts network error" in detail
            or "minimax tts curl transport" in detail
            or "minimax tts provider error: rate limit" in detail
            or re.search(r"minimax tts http (?:429|5\d\d)", detail)
            is not None
        )

    def _run_fallback(
        self,
        utterances: Sequence[DubbingUtterance],
        analysis: SourceAudioAnalysis,
        workdir: Path,
        *,
        speed_multiplier: float = 1.0,
    ) -> tuple[list[_ValidatedSegment], dict[str, Any]]:
        local_refs = tuple(
            dict.fromkeys(item.local_voice_ref for item in utterances)
        )
        preflight = dict(self.fallback_provider.preflight(local_refs))
        if not preflight.get("available"):
            detail = (
                preflight.get("error")
                or preflight.get("invalid_voice_refs")
                or preflight.get("missing_voice_refs")
            )
            raise RuntimeError(
                "whole-video IndexTTS2 fallback is unavailable: "
                f"{detail}"
            )
        return self._run_provider(
            self.fallback_provider,
            utterances,
            analysis,
            workdir,
            speed_multiplier=speed_multiplier,
        )

    def _run_provider(
        self,
        provider: TTSProvider,
        utterances: Sequence[DubbingUtterance],
        analysis: SourceAudioAnalysis,
        workdir: Path,
        *,
        speed_multiplier: float = 1.0,
    ) -> tuple[list[_ValidatedSegment], dict[str, Any]]:
        run_id = uuid.uuid4().hex
        started_at = self._now()
        run_receipt: dict[str, Any] = {
            "provider_run_id": run_id,
            "provider": provider.provider_name,
            "model": provider.model_name,
            "status": "running",
            "started_at": started_at,
            "protocol": PROTOCOL,
            "quality_gate_version": self.settings.dubbing_quality_gate_version,
            "speed_multiplier": speed_multiplier,
        }
        limiter = _StartRateLimiter(
            None
            if getattr(provider, "unmetered_local_provider", False)
            else self.settings.dubbing_tts_rpm
        )
        indexed_results: dict[int, list[_ValidatedSegment]] = {}
        first_error: Exception | None = None
        with ThreadPoolExecutor(
            max_workers=self.settings.dubbing_tts_concurrency,
            thread_name_prefix=f"dubbing-{provider.provider_name}",
        ) as executor:
            futures: dict[
                Future[list[_ValidatedSegment]], int
            ] = {
                executor.submit(
                    self._synthesize_and_validate,
                    provider,
                    utterance,
                    analysis,
                    workdir,
                    limiter,
                    speed_multiplier=speed_multiplier,
                ): index
                for index, utterance in enumerate(utterances)
            }
            for future in as_completed(futures):
                index = futures[future]
                try:
                    indexed_results[index] = future.result()
                except Exception as exc:
                    first_error = exc
                    for pending in futures:
                        if pending is not future:
                            pending.cancel()
                    break
        if first_error is not None:
            run_receipt.update(
                {
                    "status": "failed",
                    "ended_at": self._now(),
                    "first_error": (
                        f"{type(first_error).__name__}: {first_error}"
                    ),
                    "completed_utterances": len(indexed_results),
                }
            )
            raise ProviderSynthesisError(
                f"{provider.provider_name} synthesis failed: {first_error}",
                run_receipt,
            ) from first_error
        segments = [
            segment
            for index in range(len(utterances))
            for segment in indexed_results[index]
        ]
        run_receipt.update(
            {
                "status": "succeeded",
                "ended_at": self._now(),
                "segments": len(segments),
                "retry_count": sum(
                    1
                    for _ in {
                        segment.utterance.utterance_id.rsplit("-r1-", 1)[0]
                        for segment in segments
                        if segment.retry_count
                    }
                ),
            }
        )
        return segments, run_receipt

    def _synthesize_and_validate(
        self,
        provider: TTSProvider,
        utterance: DubbingUtterance,
        analysis: SourceAudioAnalysis,
        workdir: Path,
        limiter: _StartRateLimiter,
        *,
        speed_multiplier: float = 1.0,
    ) -> list[_ValidatedSegment]:
        initial = self._one_attempt(
            provider,
            utterance,
            analysis,
            workdir,
            limiter,
            retry_count=0,
            speed_multiplier=speed_multiplier,
        )
        if initial.validation.passed:
            return [initial]
        parts = split_once_at_punctuation(utterance.spoken_text)
        if not parts:
            raise DubbingValidationError(
                f"{utterance.utterance_id} failed local speech validation "
                f"({', '.join(initial.validation.failures)}) and has no "
                "safe punctuation split"
            )
        children = self._split_utterance(utterance, parts)
        retried = [
            self._one_attempt(
                provider,
                child,
                analysis,
                workdir,
                limiter,
                retry_count=1,
                speed_multiplier=speed_multiplier,
            )
            for child in children
        ]
        failed = [
            segment
            for segment in retried
            if not segment.validation.passed
        ]
        if failed:
            replacements: dict[str, _ValidatedSegment] = {}
            still_failed: list[_ValidatedSegment] = []
            for segment in failed:
                child = segment.utterance
                resynthesis = replace(
                    child,
                    utterance_id=f"{child.utterance_id}-r2",
                    input_hash=stable_hash(
                        {
                            "protocol": PROTOCOL,
                            "parent": child.input_hash,
                            "recovery": "same-text-resynthesis",
                            "attempt": 2,
                        }
                    ),
                    retry_count=2,
                )
                recovered = self._one_attempt(
                    provider,
                    resynthesis,
                    analysis,
                    workdir,
                    limiter,
                    retry_count=2,
                    speed_multiplier=speed_multiplier,
                )
                replacements[child.utterance_id] = recovered
                if not recovered.validation.passed:
                    still_failed.append(recovered)
            retried = [
                replacements.get(
                    segment.utterance.utterance_id,
                    segment,
                )
                for segment in retried
            ]
            if still_failed:
                raise DubbingValidationError(
                    f"{utterance.utterance_id} failed after one punctuation "
                    "split and one same-text resynthesis: "
                    + "; ".join(
                        ",".join(segment.validation.failures)
                        for segment in still_failed
                    )
                )
        if normalize_spoken_text(
            "".join(segment.utterance.spoken_text for segment in retried)
        ) != normalize_spoken_text(utterance.spoken_text):
            raise AssertionError("validation retry changed spoken text")
        return retried

    def _one_attempt(
        self,
        provider: TTSProvider,
        utterance: DubbingUtterance,
        analysis: SourceAudioAnalysis,
        workdir: Path,
        limiter: _StartRateLimiter,
        *,
        retry_count: int,
        speed_multiplier: float = 1.0,
    ) -> _ValidatedSegment:
        request = self._request(
            utterance,
            speed_multiplier=speed_multiplier,
        )
        cache_hash = stable_hash(
            {
                "protocol": PROTOCOL,
                "provider": provider.provider_name,
                "model": provider.model_name,
                "synthesis_revision": getattr(
                    provider,
                    "synthesis_revision",
                    "",
                ),
                "voice_id": request.voice_id,
                "local_voice_ref": request.local_voice_ref,
                "local_voice_sha256": self._local_voice_sha256(
                    request.local_voice_ref
                ),
                "spoken_text": request.spoken_text,
                "sound_tags": request.sound_tags,
                "speed": request.speed,
                "pitch": request.pitch,
                "volume": request.volume,
                "emotion": request.emotion,
                "analysis_models": dict(analysis.model_versions),
                "source_audio_sha256": analysis.audio_sha256,
                "utterance_input_hash": utterance.input_hash,
                "quality_gate_version": (
                    self.settings.dubbing_quality_gate_version
                ),
            }
        )
        provider_dir = (
            workdir
            / "dubbing_segments"
            / re.sub(r"[^A-Za-z0-9_.-]+", "-", provider.provider_name)
        )
        provider_dir.mkdir(parents=True, exist_ok=True)
        retry_marker = "-retry-" if retry_count else "-"
        output = provider_dir / (
            f"{utterance.utterance_id}{retry_marker}{cache_hash[:16]}.wav"
        )
        receipt_path = output.with_suffix(".json")
        cached = self._cached_segment(
            receipt_path,
            output,
            cache_hash,
            utterance,
        )
        if cached is not None:
            return cached
        limiter.acquire()
        synthesis = provider.synthesize_request(request, output)
        evidence = self.analyzer.validate_speech(
            synthesis.output,
            utterance.spoken_text,
        )
        validation = self.validator.validate(
            utterance.spoken_text,
            evidence,
        )
        tail_repair: dict[str, Any] = {}
        if set(validation.failures) == {"tail_margin"}:
            before_margin_ms = validation.tail_margin_ms
            requested_ms = max(
                self.settings.dubbing_tail_margin_ms
                - before_margin_ms
                + 40,
                40,
            )
            added_ms = append_silence(
                synthesis.output,
                duration_ms=requested_ms,
            )
            repaired_evidence = self.analyzer.validate_speech(
                synthesis.output,
                utterance.spoken_text,
            )
            validation = self.validator.validate(
                utterance.spoken_text,
                repaired_evidence,
            )
            repaired_duration_ms = wav_duration_ms(synthesis.output)
            tail_repair = {
                "attempted": True,
                "reason": "tail_margin_only",
                "before_margin_ms": before_margin_ms,
                "requested_silence_ms": requested_ms,
                "added_silence_ms": added_ms,
                "after_margin_ms": validation.tail_margin_ms,
                "passed": validation.passed,
            }
            synthesis = replace(
                synthesis,
                duration_ms=repaired_duration_ms,
                receipt={
                    **dict(synthesis.receipt),
                    "tail_validation_repair": tail_repair,
                },
            )
        semantic_failures = {"cer", "protected_terms"}
        if (
            not validation.passed
            and set(validation.failures)
            and set(validation.failures) <= semantic_failures
        ):
            try:
                adjudication = dict(
                    self.speech_equivalence_reviewer.review(
                        utterance.spoken_text,
                        validation.transcript,
                        [
                            str(item.get("text") or "")
                            for item in validation.words
                        ],
                    )
                )
            except Exception as exc:
                raise DubbingValidationError(
                    f"{utterance.utterance_id} MiniMax semantic review "
                    f"could not be completed: {type(exc).__name__}: {exc}"
                ) from exc
            if (
                adjudication.get("equivalent") is True
                and adjudication.get("model_decision") is True
            ):
                validation = replace(
                    validation,
                    passed=True,
                    missing_protected_terms=(),
                    failures=(),
                    model_adjudication=adjudication,
                )
            else:
                validation = replace(
                    validation,
                    model_adjudication=adjudication,
                )
        receipt = {
            "ok": validation.passed,
            "input_hash": cache_hash,
            "protocol": PROTOCOL,
            "provider": provider.provider_name,
            "model": provider.model_name,
            "utterance": utterance.to_dict(),
            "synthesis": dict(synthesis.receipt),
            "duration_ms": synthesis.duration_ms,
            "validation": validation.to_dict(),
            "tail_validation_repair": tail_repair,
            "retry_count": retry_count,
        }
        self._write_json(receipt_path, receipt)
        return _ValidatedSegment(
            utterance=utterance,
            synthesis=synthesis,
            validation=validation,
            retry_count=retry_count,
        )

    def _cached_segment(
        self,
        receipt_path: Path,
        output: Path,
        input_hash: str,
        utterance: DubbingUtterance,
    ) -> _ValidatedSegment | None:
        if not receipt_path.is_file() or not output.is_file():
            return None
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        validation_payload = receipt.get("validation") or {}
        if (
            receipt.get("input_hash") != input_hash
            or not receipt.get("ok")
            or not validation_payload.get("passed")
        ):
            return None
        try:
            cached_duration_ms = wav_duration_ms(output)
        except (OSError, EOFError, wave.Error):
            return None
        receipt_duration_ms = int(receipt.get("duration_ms") or 0)
        if (
            cached_duration_ms <= 0
            or abs(cached_duration_ms - receipt_duration_ms) > 10
        ):
            return None
        validation = SpeechValidation(
            passed=True,
            expected_text=str(validation_payload.get("expected_text") or ""),
            transcript=str(validation_payload.get("transcript") or ""),
            cer=float(validation_payload.get("cer") or 0.0),
            protected_terms=tuple(
                validation_payload.get("protected_terms") or ()
            ),
            missing_protected_terms=tuple(
                validation_payload.get("missing_protected_terms") or ()
            ),
            last_character_aligned=bool(
                validation_payload.get("last_character_aligned")
            ),
            tail_margin_ms=int(
                validation_payload.get("tail_margin_ms") or 0
            ),
            failures=tuple(validation_payload.get("failures") or ()),
            words=tuple(validation_payload.get("words") or ()),
            model_adjudication=dict(
                validation_payload.get("model_adjudication") or {}
            ),
        )
        synthesis_payload = receipt.get("synthesis") or {}
        synthesis = SynthesisResult(
            output=output,
            duration_ms=cached_duration_ms,
            provider=str(receipt.get("provider") or ""),
            model=str(receipt.get("model") or ""),
            receipt={**synthesis_payload, "cache_hit": True},
        )
        return _ValidatedSegment(
            utterance=utterance,
            synthesis=synthesis,
            validation=validation,
            retry_count=int(receipt.get("retry_count") or 0),
        )

    @staticmethod
    def _local_voice_sha256(value: str) -> str:
        path = Path(value)
        if not value or not path.is_file():
            return ""
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    @staticmethod
    def _file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def _request(
        self,
        utterance: DubbingUtterance,
        *,
        speed_multiplier: float = 1.0,
    ) -> SynthesisRequest:
        emotion = (utterance.emotion or "neutral").strip().casefold()
        emotion_speed = {
            "happy": 1.03,
            "angry": 1.03,
            "fearful": 1.02,
            "afraid": 1.02,
            "sad": 0.97,
        }.get(emotion, 1.0)
        emotion_pitch = {
            "happy": 1,
            "surprised": 2,
            "fearful": 1,
            "afraid": 1,
            "sad": -1,
        }.get(emotion, 0)
        emotion_volume = {
            "angry": 1.05,
            "sad": 0.95,
            "fearful": 0.97,
            "afraid": 0.97,
        }.get(emotion, 1.0)
        speed = self.settings.minimax_tts_speed * min(
            max(utterance.speech_rate, 0.9),
            1.1,
        ) * emotion_speed * max(speed_multiplier, 1.0)
        pitch = self.settings.minimax_tts_pitch + round(
            min(max(utterance.relative_pitch, -1.0), 1.0) * 2
        ) + emotion_pitch
        volume = self.settings.minimax_tts_volume * (
            0.9 + min(max(utterance.energy, 0.0), 1.0) * 0.2
        ) * emotion_volume
        return SynthesisRequest(
            utterance_id=utterance.utterance_id,
            spoken_text=utterance.spoken_text,
            voice_id=utterance.cloud_voice_id,
            local_voice_ref=utterance.local_voice_ref,
            speed=min(max(speed, 0.8), MAX_TTS_SPEED),
            pitch=min(max(pitch, -12), 12),
            volume=volume,
            emotion=emotion,
            sound_tags=utterance.sound_tags,
        )

    def _timing_speed_multiplier(
        self,
        utterances: Sequence[DubbingUtterance],
        durations: Sequence[int],
        *,
        video_duration_ms: int,
        current_speed_multiplier: float = 1.0,
    ) -> float:
        """Derive a faster TTS pass from measured audio, not text heuristics."""

        base_speeds = [
            self._request(
                utterance,
                speed_multiplier=current_speed_multiplier,
            ).speed
            for utterance in utterances
        ]

        def schedulable(multiplier: float) -> bool:
            predicted = [
                max(
                    1,
                    round(
                        duration
                        * base_speed
                        / min(base_speed * multiplier, MAX_TTS_SPEED)
                    ),
                )
                for duration, base_speed in zip(
                    durations,
                    base_speeds,
                    strict=True,
                )
            ]
            try:
                self.scheduler.schedule(
                    utterances,
                    predicted,
                    video_duration_ms=video_duration_ms,
                )
            except DubbingTimingError:
                return False
            return True

        maximum = max(
            MAX_TTS_SPEED / max(speed, 0.01) for speed in base_speeds
        )
        if not schedulable(maximum):
            raise DubbingTimingError(
                "measured speech cannot fit the timeline at the provider's "
                f"maximum natural speed {MAX_TTS_SPEED}"
            )
        low = 1.0
        high = maximum
        for _ in range(24):
            candidate = (low + high) / 2
            if schedulable(candidate):
                high = candidate
            else:
                low = candidate
        return min(high * 1.03, maximum)

    @staticmethod
    def _timing_speed_plan_hash(
        script: DubbingScript,
        provider: TTSProvider,
    ) -> str:
        return stable_hash(
            {
                "protocol": PROTOCOL,
                "quality_gate_version": script.quality_gate_version,
                "provider": provider.provider_name,
                "model": provider.model_name,
                "synthesis_revision": getattr(
                    provider,
                    "synthesis_revision",
                    "",
                ),
                "utterances": [
                    {
                        "id": item.utterance_id,
                        "input_hash": item.input_hash,
                        "spoken_text": item.spoken_text,
                    }
                    for item in script.utterances
                ],
            }
        )

    def _load_timing_speed_plan(
        self,
        workdir: Path,
        script: DubbingScript,
        provider: TTSProvider,
    ) -> float | None:
        path = workdir / "timing_speed_plan.json"
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            multiplier = float(payload.get("speed_multiplier") or 0.0)
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            return None
        if (
            payload.get("ok") is not True
            or payload.get("input_hash")
            != self._timing_speed_plan_hash(script, provider)
            or not 1.0 < multiplier <= MAX_TTS_SPEED / 0.5
        ):
            return None
        return multiplier

    def _write_timing_speed_plan(
        self,
        workdir: Path,
        script: DubbingScript,
        provider: TTSProvider,
        multiplier: float,
    ) -> None:
        self._write_json(
            workdir / "timing_speed_plan.json",
            {
                "ok": True,
                "protocol": "measured-timeline-speed-v1",
                "input_hash": self._timing_speed_plan_hash(
                    script,
                    provider,
                ),
                "provider": provider.provider_name,
                "model": provider.model_name,
                "speed_multiplier": multiplier,
                "decision": "measured_audio_timeline_recalibration",
            },
        )

    @staticmethod
    def _split_utterance(
        utterance: DubbingUtterance,
        parts: Sequence[str],
    ) -> tuple[DubbingUtterance, ...]:
        total_chars = max(sum(len(part) for part in parts), 1)
        subtitle_parts = split_once_at_punctuation(
            utterance.subtitle_text
        )
        if len(subtitle_parts) != len(parts):
            boundaries = [0]
            consumed = 0
            for part in parts[:-1]:
                consumed += len(part)
                boundaries.append(
                    round(
                        len(utterance.subtitle_text)
                        * consumed
                        / total_chars
                    )
                )
            boundaries.append(len(utterance.subtitle_text))
            subtitle_parts = tuple(
                utterance.subtitle_text[
                    boundaries[index] : boundaries[index + 1]
                ]
                for index in range(len(parts))
            )
        duration = utterance.original_end_ms - utterance.original_start_ms
        cursor = utterance.original_start_ms
        children: list[DubbingUtterance] = []
        for index, (part, subtitle_part) in enumerate(
            zip(parts, subtitle_parts, strict=True),
            start=1,
        ):
            if index == len(parts):
                end_ms = utterance.original_end_ms
            else:
                end_ms = cursor + round(duration * len(part) / total_chars)
            payload = {
                "protocol": PROTOCOL,
                "parent": utterance.input_hash,
                "part": index,
                "text": part,
                "subtitle_text": subtitle_part,
                "start_ms": cursor,
                "end_ms": end_ms,
                "voice_id": utterance.cloud_voice_id,
                "local_voice_ref": utterance.local_voice_ref,
            }
            children.append(
                replace(
                    utterance,
                    utterance_id=f"{utterance.utterance_id}-r1-{index}",
                    spoken_text=part,
                    subtitle_text=subtitle_part,
                    original_start_ms=cursor,
                    original_end_ms=end_ms,
                    elastic_start_ms=cursor,
                    elastic_end_ms=end_ms,
                    sound_tags=utterance.sound_tags if index == 1 else (),
                    input_hash=stable_hash(payload),
                    retry_count=1,
                )
            )
            cursor = end_ms
        return tuple(children)

    @staticmethod
    def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".part")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)

    @staticmethod
    def _update_manifest(
        workdir: Path,
        receipt: Mapping[str, Any],
    ) -> None:
        path = workdir / "krillinai_manifest.json"
        if path.is_file():
            manifest = json.loads(path.read_text(encoding="utf-8"))
        else:
            manifest = {"workdir": str(workdir), "outputs": {}, "stages": {}}
        artifacts = receipt["artifacts"]
        manifest.setdefault("outputs", {}).update(
            {
                "tts_audio": artifacts["tts_audio"],
                "video_with_tts": artifacts["video_with_tts"],
                "dubbing_subtitle": artifacts["dubbing_subtitle"],
                "dubbing_script": artifacts["dubbing_script"],
                "dubbing_validation": artifacts["dubbing_validation"],
                "dubbing_run_receipt": str(
                    workdir / "dubbing_run_receipt.json"
                ),
            }
        )
        manifest.setdefault("provider", {})["tts"] = (
            f"{receipt['provider']}/{receipt['model']}"
        )
        manifest.setdefault("stages", {})["tts"] = {
            "ok": True,
            "updated": DubbingPipelineV2._now(),
            "protocol": PROTOCOL,
            "provider": receipt["provider"],
            "segment_count": receipt["segment_count"],
            "speech_cropped": False,
        }
        DubbingPipelineV2._write_json(path, manifest)

    @staticmethod
    def _report(
        callback: DubbingStageCallback | None,
        stage: str,
        status: str,
        **payload: Any,
    ) -> None:
        if callback:
            callback(stage, status, payload)

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()
