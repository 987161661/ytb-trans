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


def _active_validation_protocol() -> str:
    """Honor the historical facade's runtime policy override."""

    facade = sys.modules.get(f"{__package__}.voxcpm")
    return str(
        getattr(facade, "VOXCPM_VALIDATION_PROTOCOL", VOXCPM_VALIDATION_PROTOCOL)
    )


class VoxCPMReferenceAnalysisMixin:
    def _speaker_analysis(
        self,
        source_speech_path: Path,
        workdir: Path,
    ) -> SourceAudioAnalysis | None:
        """Return cached or fresh diarization turns; None when unavailable.

        Speaker recognition is best-effort: any failure (service offline,
        unknown speaker labels, cache corruption) falls back to the previous
        reference behaviour instead of failing the dubbing run.
        """

        cache_path = workdir / "source_speaker_diarization.json"
        source_sha256 = _sha256(source_speech_path)
        if cache_path.is_file():
            try:
                cached = json.loads(
                    cache_path.read_text(encoding="utf-8")
                )
                if cached.get("audio_sha256") == source_sha256:
                    return SourceAudioAnalysis.from_dict(cached)
            except (OSError, TypeError, ValueError):
                pass
        diarize = getattr(self.analyzer, "diarize", None)
        if diarize is None:
            return None
        try:
            analysis = diarize(source_speech_path)
        except Exception:
            return None
        try:
            payload = analysis.to_dict() if hasattr(analysis, "to_dict") else None
            if payload is not None:
                cache_path.write_text(
                    json.dumps(
                        {**payload, "audio_sha256": source_sha256},
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
        except (OSError, TypeError, ValueError):
            pass
        return analysis

    @staticmethod
    def _speaker_for_span(
        analysis: SourceAudioAnalysis | None,
        start_ms: int,
        end_ms: int,
    ) -> str:
        """Pick the speaker whose diarization turn overlaps the span most."""

        if analysis is None:
            return ""
        best_id = ""
        best_overlap = 0
        for turn in analysis.turns:
            overlap = min(end_ms, turn.end_ms) - max(
                start_ms,
                turn.start_ms,
            )
            if overlap > best_overlap:
                best_overlap = overlap
                best_id = turn.speaker_id
        return best_id

    def _extract_reference(
        self,
        source: Path,
        output: Path,
        start_ms: int,
        end_ms: int,
        input_hash: str,
    ) -> bool:
        receipt = output.with_suffix(".reference.json")
        if _valid_cached_file(output, receipt, input_hash):
            return True
        ffmpeg = getattr(self.assembler, "ffmpeg", None)
        if not ffmpeg:
            raise FileNotFoundError("ffmpeg is required for VoxCPM references")
        temporary = output.with_suffix(".part.wav")
        result = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-ss",
                f"{start_ms / 1000:.3f}",
                "-i",
                str(source),
                "-t",
                f"{max(end_ms - start_ms, 1) / 1000:.3f}",
                "-ac",
                "1",
                "-ar",
                "48000",
                "-c:a",
                "pcm_s16le",
                str(temporary),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode:
            raise RuntimeError(
                f"VoxCPM reference extraction failed: {result.stderr[-1000:]}"
            )
        temporary.replace(output)
        _write_json(
            receipt,
            {
                "ok": True,
                "input_hash": input_hash,
                "output_sha256": _sha256(output),
            },
        )
        return False

class VoxCPMValidationMixin:
    def _fast_validate_initial_segments(
        self,
        sentences: Sequence[ReferenceSentence],
        audio_paths: Sequence[Path],
        workdir: Path,
    ) -> tuple[dict[int, SpeechValidation], dict[str, object]]:
        started = time.monotonic()
        accepted: dict[int, SpeechValidation] = {}
        errors: list[dict[str, object]] = []
        transcribe = getattr(self.analyzer, "transcribe", None)
        if not callable(transcribe):
            return accepted, {
                "asr_calls": 0,
                "cache_hits": 0,
                "accepted_segments": 0,
                "fallback_segments": len(sentences),
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "errors": [],
            }
        validation_dir = workdir / "voxcpm_fast_validation"
        validation_dir.mkdir(parents=True, exist_ok=True)
        asr_calls = 0
        cache_hits = 0
        for index, (sentence, audio_path) in enumerate(
            zip(sentences, audio_paths, strict=True)
        ):
            try:
                integrity = _pcm16_mono_integrity(audio_path)
            except (OSError, ValueError, wave.Error) as exc:
                errors.append(
                    {
                        "sentence_id": sentence.sentence_id,
                        "error": f"unsupported_audio: {exc}",
                    }
                )
                continue
            audio_sha256 = _sha256(audio_path)
            input_hash = stable_hash(
                {
                    "protocol": VOXCPM_FAST_VALIDATION_PROTOCOL,
                    "max_cer": self.validator.max_cer,
                    "tail_margin_ms": self.validator.tail_margin_ms,
                    "max_long_silence_ms": (
                        self.validator.max_long_silence_ms
                    ),
                    "analysis_models": self.settings.dubbing_analysis_models,
                    "sentence_id": sentence.sentence_id,
                    "expected_text": sentence.spoken_text,
                    "audio_sha256": audio_sha256,
                }
            )
            receipt_path = validation_dir / f"{sentence.sentence_id}.json"
            evidence: Mapping[str, object] | None = None
            if receipt_path.is_file():
                try:
                    cached = json.loads(
                        receipt_path.read_text(encoding="utf-8")
                    )
                    if (
                        cached.get("ok") is True
                        and cached.get("input_hash") == input_hash
                        and isinstance(cached.get("evidence"), dict)
                    ):
                        evidence = cached["evidence"]
                        cache_hits += 1
                except (OSError, json.JSONDecodeError):
                    pass
            if evidence is None:
                try:
                    evidence = dict(
                        transcribe(audio_path, language="zh")
                    )
                    asr_calls += 1
                    integrity.pop("sample_rate", None)
                    evidence = {**evidence, **integrity}
                    _write_json(
                        receipt_path,
                        {
                            "ok": True,
                            "protocol": VOXCPM_FAST_VALIDATION_PROTOCOL,
                            "input_hash": input_hash,
                            "audio_sha256": audio_sha256,
                            "evidence": dict(evidence),
                        },
                    )
                except Exception as exc:
                    errors.append(
                        {
                            "sentence_id": sentence.sentence_id,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    continue
            validation = self.validator.validate(
                sentence.spoken_text, evidence
            )
            validation = self._adjudicate_validation(
                sentence.spoken_text,
                validation,
                allow_semantic_review=False,
            )
            if validation.passed:
                accepted[index] = validation

        return accepted, {
            "asr_calls": asr_calls,
            "cache_hits": cache_hits,
            "accepted_segments": len(accepted),
            "fallback_segments": len(sentences) - len(accepted),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "errors": errors,
        }

    def _validate(
        self,
        audio: Path,
        expected_text: str,
        path: Path,
        input_hash: str,
    ) -> tuple[SpeechValidation, bool]:
        validation_hash = stable_hash(
            {
                "protocol": _active_validation_protocol(),
                "synthesis_input_hash": input_hash,
                "max_cer": self.validator.max_cer,
                "tail_margin_ms": self.validator.tail_margin_ms,
                "max_long_silence_ms": (
                    self.validator.max_long_silence_ms
                ),
            }
        )
        validation: SpeechValidation | None = None
        if path.is_file():
            try:
                cached = json.loads(path.read_text(encoding="utf-8"))
                if (
                    cached.get("input_hash") == validation_hash
                    and cached.get("audio_sha256") == _sha256(audio)
                ):
                    cached_validation = _speech_validation(
                        cached["validation"]
                    )
                    cached_failures = set(cached_validation.failures)
                    if (
                        cached_validation.passed
                        or not cached_failures
                        or not cached_failures
                        <= {"cer", "protected_terms"}
                    ):
                        return cached_validation, True
                    validation = cached_validation
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                pass
        if validation is None:
            evidence = self.analyzer.validate_speech(audio, expected_text)
            validation = self.validator.validate(expected_text, evidence)
        validation = self._adjudicate_validation(
            expected_text, validation
        )
        _write_json(
            path,
            {
                "ok": validation.passed,
                "input_hash": validation_hash,
                "audio_sha256": _sha256(audio),
                "validation": validation.to_dict(),
            },
        )
        return validation, False

    def _normalize_validated_edges(
        self,
        audio: Path,
        validation: SpeechValidation,
        validation_path: Path,
    ) -> tuple[SpeechValidation, dict[str, int]]:
        """Trim only alignment-proven edge silence and preserve cache evidence."""

        leading_ms = (
            int(validation.words[0].get("start_ms") or 0)
            if validation.words
            else 0
        )
        repair = trim_validated_edge_silence(
            audio,
            leading_silence_ms=leading_ms,
            trailing_silence_ms=validation.tail_margin_ms,
            keep_leading_ms=80,
            keep_trailing_ms=max(self.validator.tail_margin_ms, 120),
        )
        removed_leading_ms = repair["removed_leading_ms"]
        removed_trailing_ms = repair["removed_trailing_ms"]
        repair["removed_total_ms"] = (
            removed_leading_ms + removed_trailing_ms
        )
        if not repair["removed_total_ms"]:
            return validation, repair
        shifted_words = tuple(
            {
                **word,
                "start_ms": max(
                    int(word.get("start_ms") or 0) - removed_leading_ms,
                    0,
                ),
                "end_ms": max(
                    int(word.get("end_ms") or 0) - removed_leading_ms,
                    0,
                ),
            }
            for word in validation.words
        )
        normalized = replace(
            validation,
            tail_margin_ms=max(
                validation.tail_margin_ms - removed_trailing_ms,
                0,
            ),
            words=shifted_words,
        )
        cached: dict[str, object] = {}
        if validation_path.is_file():
            try:
                cached = json.loads(
                    validation_path.read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError):
                cached = {}
        _write_json(
            validation_path,
            {
                **cached,
                "ok": normalized.passed,
                "audio_sha256": _sha256(audio),
                "validation": normalized.to_dict(),
                "edge_silence_repair": repair,
            },
        )
        return normalized, repair

    def _adjudicate_validation(
        self,
        expected_text: str,
        validation: SpeechValidation,
        *,
        allow_semantic_review: bool = True,
    ) -> SpeechValidation:
        failures = set(validation.failures)
        phonetic_cer = _phonetic_cer(
            expected_text,
            validation.transcript,
        )
        unresolved_protected = tuple(
            term
            for term in validation.missing_protected_terms
            if not _protected_term_equivalent(
                term,
                validation.transcript,
            )
        )
        if (
            not validation.passed
            and failures
            and failures <= {"cer", "protected_terms", "last_character"}
            and phonetic_cer <= self.settings.dubbing_asr_max_cer
            and not unresolved_protected
        ):
            validation = SpeechValidation(
                passed=True,
                expected_text=validation.expected_text,
                transcript=validation.transcript,
                cer=validation.cer,
                protected_terms=validation.protected_terms,
                missing_protected_terms=(),
                last_character_aligned=True,
                tail_margin_ms=validation.tail_margin_ms,
                failures=(),
                words=validation.words,
                model_adjudication={
                    "phonetic_equivalent": True,
                    "phonetic_cer": phonetic_cer,
                    "scope": sorted(failures),
                    "resolved_homophone_terms": list(
                        validation.missing_protected_terms
                    ),
                    "ascii_alphanumeric_identity_required": True,
                },
            )
        elif (
            allow_semantic_review
            and not validation.passed
            and failures
            and failures <= {"cer", "protected_terms"}
        ):
            adjudication = dict(
                self.speech_equivalence_reviewer.review(
                    expected_text,
                    validation.transcript,
                    [
                        str(item.get("text") or "")
                        for item in validation.words
                    ],
                )
            )
            if (
                adjudication.get("equivalent") is True
                and adjudication.get("model_decision") is True
            ):
                validation = SpeechValidation(
                    passed=True,
                    expected_text=validation.expected_text,
                    transcript=validation.transcript,
                    cer=validation.cer,
                    protected_terms=validation.protected_terms,
                    missing_protected_terms=(),
                    last_character_aligned=validation.last_character_aligned,
                    tail_margin_ms=validation.tail_margin_ms,
                    failures=(),
                    words=validation.words,
                    model_adjudication=adjudication,
                )
            else:
                validation = SpeechValidation(
                    passed=False,
                    expected_text=validation.expected_text,
                    transcript=validation.transcript,
                    cer=validation.cer,
                    protected_terms=validation.protected_terms,
                    missing_protected_terms=validation.missing_protected_terms,
                    last_character_aligned=validation.last_character_aligned,
                    tail_margin_ms=validation.tail_margin_ms,
                    failures=validation.failures,
                    words=validation.words,
                    model_adjudication=adjudication,
                )
        return validation

class VoxCPMRuntimeMixin:
    @staticmethod
    def _cached_run(
        receipt_path: Path,
        run_hash: str,
        workdir: Path,
        *,
        voice_only: bool = False,
    ) -> dict[str, object] | None:
        if not receipt_path.is_file():
            return None
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        required = [
            workdir / "voxcpm_sentence_plan.json",
            workdir / "voxcpm_validation.json",
            workdir / "dubbing_subtitle.srt",
            workdir / "tts_final_audio.wav",
        ]
        if not voice_only:
            required.append(workdir / "video_with_tts.mp4")
        if (
            receipt.get("ok") is True
            and receipt.get("protocol") == VOXCPM_REFERENCE_PROTOCOL
            and receipt.get("run_input_hash") == run_hash
            and (
                not (workdir / "semantic_speech_plan.json").is_file()
                or receipt.get("semantic_speech_plan_sha256")
                == _sha256(workdir / "semantic_speech_plan.json")
            )
            and all(path.is_file() for path in required)
        ):
            return {**receipt, "cached": True}
        return None

    @staticmethod
    def _report(callback, stage: str, status: str, **payload) -> None:
        if callback:
            callback(stage, status, payload)
