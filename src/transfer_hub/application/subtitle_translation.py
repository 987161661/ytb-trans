from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from ..adapters.krillinai import SourceCaptionUnavailableError
from ..adapters.minimax import FAST_SUBTITLE_PLANNER_MODEL
from ..config import Settings
from ..core.errors import SourceNotLocalizableError
from ..dubbing.analysis import LocalAudioAnalysisClient
from ..dubbing.subtitles import (
    format_srt,
    is_non_substantive_dialogue,
    is_non_speech_caption,
    parse_srt,
    srt_from_transcription,
    subtitle_overlap_count,
)
from ..models import utc_now
from ..subtitle_compare import (
    resegment_empty_translations,
    write_comparison_markdown,
    write_translated_srt,
)
from ..subtitle_translation import (
    PARALLEL_SEMANTIC_MAX_BATCH_CUES,
    PARALLEL_SEMANTIC_PROTOCOL,
    adjacent_translation_overlap_violations,
    build_deterministic_semantic_plan,
    validate_global_plan,
    write_json_atomic,
)


FULL_CONTEXT_SUBTITLE_PROTOCOL = PARALLEL_SEMANTIC_PROTOCOL
SUBTITLE_POLICY = "native-source-language-minimax-required"


class SubtitleTranslationApplication:
    """Own source-caption recovery and cache-safe semantic translation."""

    def __init__(
        self,
        *,
        settings: Settings,
        store: Any,
        krillin: Any,
        minimax: Any,
        require_approved: Callable[[dict[str, Any]], None],
        audio_analysis_client: Callable[..., Any] = LocalAudioAnalysisClient,
    ) -> None:
        self.settings = settings
        self.store = store
        self.krillin = krillin
        self.minimax = minimax
        self._require_approved = require_approved
        self.audio_analysis_client = audio_analysis_client

    def _transcribe_source_english_audio(
        self,
        source_url: str,
        subtitle_dir: Path,
        *,
        source_language: str = "en",
    ) -> tuple[Path, str]:
        """Create a native-language transcript when YouTube has no captions."""

        language_base = (
            source_language.strip().casefold().replace("_", "-").split("-", 1)[0]
            or "auto"
        )
        language_names = {
            "ar": "Arabic",
            "de": "German",
            "en": "English",
            "es": "Spanish",
            "fr": "French",
            "hi": "Hindi",
            "id": "Indonesian",
            "it": "Italian",
            "ja": "Japanese",
            "ko": "Korean",
            "nl": "Dutch",
            "pl": "Polish",
            "pt": "Portuguese",
            "ru": "Russian",
            "sv": "Swedish",
            "th": "Thai",
            "tr": "Turkish",
            "uk": "Ukrainian",
            "vi": "Vietnamese",
            "zh": "Chinese",
        }
        asr_language = language_names.get(language_base, source_language or "auto")
        protocol = "source-language-asr-v2"
        localization_dir = subtitle_dir.parent / "localization"
        localization_dir.mkdir(parents=True, exist_ok=True)
        subtitle_dir.mkdir(parents=True, exist_ok=True)
        origin_video = self.krillin.ensure_origin_video(
            source_url,
            localization_dir,
        )
        audio_path = localization_dir / "source_audio_for_asr.wav"
        subtitle_path = subtitle_dir / f"source_audio_asr.{language_base}.srt"
        receipt_path = subtitle_dir / "source_audio_asr_receipt.json"
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise FileNotFoundError("ffmpeg is required for source audio ASR")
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
                    "source audio extraction for ASR failed: "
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
                and cached.get("source_language_requested") == source_language
                and cached_cues
                and subtitle_overlap_count(cached_cues) == 0
            ):
                return subtitle_path, f"local_qwen3_asr_{language_base}"

        started = time.monotonic()
        client = self.audio_analysis_client(
            self.settings.dubbing_analysis_url,
            timeout_seconds=self.settings.dubbing_analysis_timeout_seconds,
        )
        try:
            transcription = dict(
                client.transcribe(audio_path, language=asr_language)
            )
        except Exception as exc:
            response = getattr(exc, "response", None)
            detail = ""
            if response is not None:
                try:
                    body = response.json()
                except (TypeError, ValueError):
                    body = {}
                detail = str(
                    body.get("detail") if isinstance(body, dict) else ""
                )
            if (
                getattr(response, "status_code", None) == 400
                and "empty transcript" in detail.casefold()
            ):
                raise SourceNotLocalizableError(
                    "source has no YouTube captions and local ASR "
                    "found no dialogue",
                    reason_code="no_dialogue",
                ) from exc
            raise
        transcript = str(transcription.get("transcript") or "").strip()
        words = transcription.get("words") or []
        if not isinstance(words, list):
            raise ValueError("local source ASR returned invalid word timestamps")
        rendered = srt_from_transcription(transcript, words)
        cues = parse_srt(rendered)
        visible = re.sub(r"\s+", "", "".join(cue.text for cue in cues))
        latin_count = len(re.findall(r"[A-Za-z]", visible))
        if not visible:
            raise ValueError("local ASR did not produce a useful source transcript")
        subtitle_path.write_text(rendered, encoding="utf-8")
        receipt = {
            "protocol": protocol,
            "input_audio_sha256": audio_sha256,
            "provider": "local-qwen3-asr-1.7b",
            "fallback_from": "youtube_caption_track",
            "source_language_requested": source_language,
            "asr_language_requested": asr_language,
            "source_language_detected": str(
                transcription.get("language") or ""
            ),
            "model_versions": {
                str(key): str(value)
                for key, value in (
                    transcription.get("model_versions") or {}
                ).items()
            },
            "transcript_sha256": hashlib.sha256(
                transcript.encode("utf-8")
            ).hexdigest(),
            "transcript_char_count": len(visible),
            "latin_char_ratio": round(latin_count / len(visible), 4),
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
        return subtitle_path, f"local_qwen3_asr_{language_base}"

    def translate_subtitles_once(
        self,
        candidate_id: str,
        *,
        reference_language: str | None = None,
    ) -> dict[str, Any]:
        return self._translate_subtitles_once(
            candidate_id,
            reference_language=reference_language,
        )

    def _translate_subtitles_once(
        self,
        candidate_id: str,
        *,
        reference_language: str | None = None,
    ) -> dict[str, Any]:
        candidate = self.store.get_candidate(candidate_id)
        self._require_approved(candidate)
        workdir = self.settings.work_dir / candidate_id / "subtitle-comparison"
        workdir.mkdir(parents=True, exist_ok=True)
        started = utc_now()
        reference_language = (
            reference_language
            or str(
                (
                    candidate.get("metadata", {}).get(
                        "native_localization", {}
                    )
                    or {}
                ).get("subtitle_language")
                or ""
            )
            or "zh-Hans,zh-CN,zh-TW,zh"
        )
        try:
            english_path, english_caption_source = (
                self.krillin.download_english_subtitle(
                    candidate["source_url"],
                    workdir,
                    stem="english_official",
                )
            )
        except SourceCaptionUnavailableError as exc:
            english_path, english_caption_source = (
                self._transcribe_source_english_audio(
                    candidate["source_url"],
                    workdir,
                    source_language=exc.source_language or "auto",
                )
            )
        except FileNotFoundError:
            english_path, english_caption_source = (
                self._transcribe_source_english_audio(
                    candidate["source_url"],
                    workdir,
                )
            )
        raw_english_path = english_path
        english_path = self.krillin.prepare_in_media_source_subtitle(
            candidate["source_url"],
            workdir,
            english_path,
        )
        official_zh_path = (
            self.settings.work_dir
            / candidate_id
            / "localization"
            / "official_chinese.zh.srt"
        )
        if not official_zh_path.exists():
            try:
                official_zh_path = self.krillin.download_official_subtitle(
                    candidate["source_url"],
                    reference_language,
                    workdir,
                    stem="chinese_official",
                )
            except (FileNotFoundError, RuntimeError):
                official_zh_path = None
        english_cues = parse_srt(
            english_path.read_text(encoding="utf-8-sig")
        )
        excluded_source_cues = [
            cue for cue in english_cues if is_non_speech_caption(cue.text)
        ]
        if excluded_source_cues:
            english_cues = [
                cue
                for cue in english_cues
                if not is_non_speech_caption(cue.text)
            ]
            spoken_source_path = workdir / "english_spoken_in_media.en.srt"
            spoken_source_path.write_text(
                format_srt(english_cues, preserve_indices=True),
                encoding="utf-8",
            )
            english_path = spoken_source_path
        if is_non_substantive_dialogue(english_cues):
            raise SourceNotLocalizableError(
                "source captions contain only one short interjection among "
                "non-speech events",
                reason_code="non_substantive_dialogue",
            )
        official_cues = (
            parse_srt(
                official_zh_path.read_text(encoding="utf-8-sig")
            )
            if official_zh_path is not None
            else []
        )
        if not english_cues:
            raise SourceNotLocalizableError(
                "source captions contain no dialogue after non-speech "
                "annotations were removed",
                reason_code="non_speech_captions_only",
            )
        prompt_cues = [
            {
                "id": cue.index,
                "start_ms": cue.start_ms,
                "end_ms": cue.end_ms,
                "duration_ms": cue.end_ms - cue.start_ms,
                "text": cue.text,
            }
            for cue in english_cues
        ]
        expected_ids = [int(cue["id"]) for cue in prompt_cues]
        english_sha256 = hashlib.sha256(english_path.read_bytes()).hexdigest()
        official_chinese_sha256 = (
            hashlib.sha256(official_zh_path.read_bytes()).hexdigest()
            if official_zh_path is not None
            else None
        )
        target_locale = self.settings.target_language
        input_hash = self._hash(
            {
                "source_url": candidate["source_url"],
                "english_sha256": english_sha256,
                "official_chinese_sha256": official_chinese_sha256,
                "reference_language": reference_language,
                "target_locale": target_locale,
                "model": self.settings.minimax_model,
                "subtitle_policy": SUBTITLE_POLICY,
                "protocol": FULL_CONTEXT_SUBTITLE_PROTOCOL,
                "translation_strategy": "parallel-semantic",
                "translation_max_parallel": (
                    self.settings.subtitle_translation_max_parallel
                ),
            }
        )
        receipt_path = workdir / "translation_receipt.json"
        translated_srt = workdir / "minimax_full_context_zh.srt"
        comparison = workdir / "official_vs_minimax.md"
        cached = self._cached_subtitle_receipt(
            receipt_path,
            translated_srt,
            english_cues,
            english_sha256,
            official_chinese_sha256,
            target_locale,
            input_hash,
        )
        if cached is not None:
            source_protocol = cached.get("protocol")
            cached = {
                **cached,
                "protocol": FULL_CONTEXT_SUBTITLE_PROTOCOL,
                "cache_source_protocol": source_protocol,
                "english_sha256": english_sha256,
                "english_caption_source": english_caption_source,
                "excluded_source_cue_count": len(excluded_source_cues),
                "excluded_source_cues": [
                    {
                        "id": cue.index,
                        "text": cue.text,
                        "reason": "non_speech_event",
                    }
                    for cue in excluded_source_cues
                ],
                "generated": True,
                "source": (
                    "minimax_full_context_from_english_official_comparison"
                    if official_zh_path is not None
                    else "minimax_full_context_from_english"
                ),
                "reference_language": (
                    reference_language if official_zh_path is not None else None
                ),
                "official_chinese_sha256": official_chinese_sha256,
                "target_locale": target_locale,
                "translation_strategy": "parallel-semantic",
                "translation_max_parallel": (
                    self.settings.subtitle_translation_max_parallel
                ),
                "input_hash": input_hash,
                "cache_hit": True,
                "generation_calls_this_run": 0,
            }
            receipt_path.write_text(
                json.dumps(cached, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            self.store.save_artifact(
                candidate_id, "english_official_subtitle", raw_english_path
            )
            if english_path != raw_english_path:
                self.store.save_artifact(
                    candidate_id, "english_in_media_subtitle", english_path
                )
            self.store.save_artifact(
                candidate_id, "minimax_contextual_subtitle", translated_srt
            )
            if official_zh_path is not None:
                self.store.save_artifact(
                    candidate_id,
                    "official_chinese_reference_subtitle",
                    official_zh_path,
                    {
                        "language": reference_language,
                        "sha256": official_chinese_sha256,
                        "usage": "comparison_only",
                    },
                )
            if comparison.exists():
                self.store.save_artifact(
                    candidate_id, "subtitle_comparison", comparison
                )
            self.store.add_receipt(
                candidate_id,
                "subtitle_compare",
                "succeeded",
                input_hash,
                cached,
                started,
            )
            return cached
        try:
            translations, workflow = (
                self._translate_subtitles_in_parallel_semantic_batches(
                    prompt_cues,
                    target_locale=target_locale,
                    workdir=workdir,
                    input_hash=input_hash,
                )
            )
            workflow = {
                **workflow,
                "strategy": "parallel-semantic",
                "translation_engine_id": "parallel-semantic",
                "translation_engine_version": PARALLEL_SEMANTIC_PROTOCOL,
                "generation_calls_measured": True,
            }
            translations, resegmented_ids = resegment_empty_translations(
                english_cues, translations
            )
            translated_srt = write_translated_srt(
                english_cues,
                translations,
                translated_srt,
            )
            translated_srt_sha256 = hashlib.sha256(
                translated_srt.read_bytes()
            ).hexdigest()
            comparison_path = None
            if official_cues:
                comparison_path = write_comparison_markdown(
                    english_cues,
                    official_cues,
                    translations,
                    comparison,
                    title=candidate["title"],
                )
            receipt = {
                "ok": True,
                "model": self.settings.minimax_model,
                "region": self.settings.minimax_region,
                "protocol": FULL_CONTEXT_SUBTITLE_PROTOCOL,
                "subtitle_policy": SUBTITLE_POLICY,
                "strategy": workflow["strategy"],
                "requested_strategy": "parallel-semantic",
                "translation_max_parallel": (
                    self.settings.subtitle_translation_max_parallel
                ),
                "translation_engine_id": workflow.get(
                    "translation_engine_id"
                ),
                "translation_engine_version": workflow.get(
                    "translation_engine_version"
                ),
                "translation_segments": workflow.get(
                    "translation_segments", []
                ),
                "generation_calls": workflow["generation_calls"],
                "generation_calls_this_run": workflow[
                    "generation_calls_this_run"
                ],
                "generation_calls_measured": workflow.get(
                    "generation_calls_measured", True
                ),
                "global_plan": workflow["global_plan"],
                "global_plan_cache_hit": workflow[
                    "global_plan_cache_hit"
                ],
                "plan_elapsed_seconds": workflow.get(
                    "plan_elapsed_seconds"
                ),
                "planner_fallback_reason": workflow.get(
                    "planner_fallback_reason"
                ),
                "batch_count": workflow["batch_count"],
                "batch_cache_hits": workflow["batch_cache_hits"],
                "batch_receipts": workflow["batch_receipts"],
                "boundary_repair_count": workflow.get(
                    "boundary_repair_count", 0
                ),
                "boundary_repair_cache_hits": workflow.get(
                    "boundary_repair_cache_hits", 0
                ),
                "boundary_repair_receipts": workflow.get(
                    "boundary_repair_receipts", []
                ),
                "fallback_batch_count": workflow[
                    "fallback_batch_count"
                ],
                "fallback_part_cache_hits": workflow[
                    "fallback_part_cache_hits"
                ],
                "fallback_part_receipts": workflow[
                    "fallback_part_receipts"
                ],
                "fallback_reason": workflow["fallback_reason"],
                "cache_hit": False,
                "cue_count": len(english_cues),
                "english_sha256": english_sha256,
                "english_caption_source": english_caption_source,
                "excluded_source_cue_count": len(excluded_source_cues),
                "excluded_source_cues": [
                    {
                        "id": cue.index,
                        "text": cue.text,
                        "reason": "non_speech_event",
                    }
                    for cue in excluded_source_cues
                ],
                "generated": True,
                "source": (
                    "minimax_full_context_from_english_official_comparison"
                    if official_zh_path is not None
                    else "minimax_full_context_from_english"
                ),
                "reference_language": (
                    reference_language if official_zh_path is not None else None
                ),
                "official_chinese_sha256": official_chinese_sha256,
                "target_locale": target_locale,
                "input_hash": input_hash,
                "resegmented_ids": resegmented_ids,
                "english_subtitle": str(english_path),
                "official_chinese_subtitle": (
                    str(official_zh_path) if official_zh_path else None
                ),
                "raw_completion": None,
                "translated_subtitle": str(translated_srt),
                "translated_srt_sha256": translated_srt_sha256,
                "comparison": (
                    str(comparison_path) if comparison_path else None
                ),
            }
            receipt_path.write_text(
                json.dumps(receipt, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            self.store.save_artifact(
                candidate_id,
                "english_official_subtitle",
                raw_english_path,
            )
            if english_path != raw_english_path:
                self.store.save_artifact(
                    candidate_id,
                    "english_in_media_subtitle",
                    english_path,
                    {
                        "excluded_source_cue_count": len(
                            excluded_source_cues
                        ),
                        "exclusion_policy": "explicit_non_speech_events",
                    },
                )
            self.store.save_artifact(
                candidate_id, "minimax_contextual_subtitle", translated_srt
            )
            if official_zh_path is not None:
                self.store.save_artifact(
                    candidate_id,
                    "official_chinese_reference_subtitle",
                    official_zh_path,
                    {
                        "language": reference_language,
                        "sha256": official_chinese_sha256,
                        "usage": "comparison_only",
                    },
                )
            if comparison_path is not None:
                self.store.save_artifact(
                    candidate_id, "subtitle_comparison", comparison_path
                )
            self.store.add_receipt(
                candidate_id,
                "subtitle_compare",
                "succeeded",
                input_hash,
                receipt,
                started,
            )
            return receipt
        except Exception as exc:
            raw_content = self.minimax.last_completion_content
            raw_path = None
            if raw_content:
                raw_path = (
                    workdir
                    / "semantic_batches"
                    / "last_failed_completion.txt"
                )
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                raw_path.write_text(raw_content, encoding="utf-8")
            self.store.add_receipt(
                candidate_id,
                "subtitle_compare",
                "failed",
                input_hash,
                {
                    "error": str(exc),
                    "raw_completion": str(raw_path) if raw_path else "",
                },
                started,
            )
            raise

    def _translate_subtitles_in_parallel_semantic_batches(
        self,
        prompt_cues: list[dict[str, Any]],
        *,
        target_locale: str,
        workdir: Path,
        input_hash: str,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Run the quality-first fast-plan/M3-parallel translation path."""

        expected_ids = [int(cue["id"]) for cue in prompt_cues]
        batch_dir = workdir / "parallel_semantic"
        batch_dir.mkdir(parents=True, exist_ok=True)
        plan_path = batch_dir / "global_plan.json"
        global_plan = None
        plan_cache_hit = False
        plan_generation_calls = 0
        plan_elapsed_seconds = 0.0
        planner_fallback_reason = None
        if plan_path.is_file():
            try:
                stored = json.loads(plan_path.read_text(encoding="utf-8"))
                if (
                    stored.get("ok") is True
                    and stored.get("protocol") == PARALLEL_SEMANTIC_PROTOCOL
                    and stored.get("planner_model")
                    == FAST_SUBTITLE_PLANNER_MODEL
                    and stored.get("input_hash") == input_hash
                ):
                    global_plan = validate_global_plan(
                        stored.get("plan"),
                        expected_ids,
                        require_semantic_sentences=True,
                    )
                    plan_cache_hit = True
                    plan_generation_calls = int(
                        stored.get("generation_calls") or 0
                    )
                    plan_elapsed_seconds = float(
                        stored.get("elapsed_seconds") or 0.0
                    )
                    planner_fallback_reason = stored.get(
                        "planner_fallback_reason"
                    )
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                global_plan = None

        generation_calls_this_run = 0
        if global_plan is None:
            plan_started = time.monotonic()
            try:
                global_plan = self.minimax.plan_subtitle_translation_fast(
                    prompt_cues,
                    target_locale=target_locale,
                )
            except Exception as exc:
                planner_fallback_reason = f"{type(exc).__name__}: {exc}"
                global_plan = build_deterministic_semantic_plan(
                    prompt_cues,
                    summary=(
                        "Translate the complete source transcript faithfully; "
                        "preserve its argument, examples, and chronology."
                    ),
                    terminology=[],
                    speaker_tone="Natural explanatory spoken narration.",
                    style_rules=[
                        "Use concise natural Simplified Chinese.",
                        "Preserve meaning and do not add unsupported claims.",
                        "Keep terminology consistent across this batch.",
                    ],
                    max_section_cues=(
                        PARALLEL_SEMANTIC_MAX_BATCH_CUES
                    ),
                )
            plan_elapsed_seconds = round(
                time.monotonic() - plan_started,
                3,
            )
            global_plan = validate_global_plan(
                global_plan,
                expected_ids,
                require_semantic_sentences=True,
            )
            plan_generation_calls = int(
                self.minimax.last_translation_generation_calls
            )
            generation_calls_this_run += plan_generation_calls
            write_json_atomic(
                plan_path,
                {
                    "ok": True,
                    "protocol": PARALLEL_SEMANTIC_PROTOCOL,
                    "planner_model": FAST_SUBTITLE_PLANNER_MODEL,
                    "translation_model": self.settings.minimax_model,
                    "input_hash": input_hash,
                    "cue_count": len(expected_ids),
                    "generation_calls": plan_generation_calls,
                    "elapsed_seconds": plan_elapsed_seconds,
                    "planner_fallback_reason": planner_fallback_reason,
                    "plan": global_plan,
                },
            )

        translations, batch_metadata = (
            self.minimax.translate_semantic_batches_parallel(
                prompt_cues,
                global_plan=global_plan,
                target_locale=target_locale,
                max_parallel=(
                    self.settings.subtitle_translation_max_parallel
                ),
                receipt_dir=batch_dir,
            )
        )
        batch_calls_this_run = sum(
            int(item.get("generation_calls") or 0)
            for item in batch_metadata
        )
        generation_calls_this_run += batch_calls_this_run
        generation_calls_total = plan_generation_calls + sum(
            int(
                item.get("generation_calls_total")
                or item.get("generation_calls")
                or 0
            )
            for item in batch_metadata
        )
        core_batches = [
            item
            for item in batch_metadata
            if item.get("kind") != "boundary_repair"
        ]
        boundary_repairs = [
            item
            for item in batch_metadata
            if item.get("kind") == "boundary_repair"
        ]
        return translations, {
            "global_plan": str(plan_path),
            "global_plan_cache_hit": plan_cache_hit,
            "planner_fallback_reason": planner_fallback_reason,
            "plan_elapsed_seconds": plan_elapsed_seconds,
            "batch_count": len(core_batches),
            "batch_cache_hits": sum(
                1 for item in core_batches if item.get("cache_hit")
            ),
            "batch_receipts": [
                str(item.get("receipt") or "") for item in core_batches
            ],
            "boundary_repair_count": len(boundary_repairs),
            "boundary_repair_cache_hits": sum(
                1 for item in boundary_repairs if item.get("cache_hit")
            ),
            "boundary_repair_receipts": [
                str(item.get("receipt") or "")
                for item in boundary_repairs
            ],
            "translation_segments": batch_metadata,
            "fallback_batch_count": 0,
            "fallback_part_cache_hits": 0,
            "fallback_part_receipts": [],
            "fallback_reason": None,
            "generation_calls": generation_calls_total,
            "generation_calls_this_run": generation_calls_this_run,
        }

    def _cached_subtitle_receipt(
        self,
        receipt_path: Path,
        translated_srt: Path,
        english_cues: list[Any],
        english_sha256: str,
        official_chinese_sha256: str | None,
        target_locale: str,
        input_hash: str,
    ) -> dict[str, Any] | None:
        if not receipt_path.exists() or not translated_srt.exists():
            return None
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            translated_cues = parse_srt(
                translated_srt.read_text(encoding="utf-8-sig")
            )
        except (json.JSONDecodeError, OSError, ValueError):
            return None
        if not receipt.get("ok") or receipt.get("model") != self.settings.minimax_model:
            return None
        if receipt.get("protocol") != FULL_CONTEXT_SUBTITLE_PROTOCOL:
            return None
        stored_hash = receipt.get("english_sha256")
        if stored_hash != english_sha256:
            return None
        translated_srt_sha256 = hashlib.sha256(
            translated_srt.read_bytes()
        ).hexdigest()
        if (
            receipt.get("official_chinese_sha256")
            != official_chinese_sha256
            or receipt.get("target_locale") != target_locale
            or receipt.get("generated") is not True
            or receipt.get("input_hash") != input_hash
            or receipt.get("subtitle_policy") != SUBTITLE_POLICY
            or receipt.get("translated_srt_sha256")
            != translated_srt_sha256
        ):
            return None
        if len(translated_cues) != len(english_cues):
            return None
        if adjacent_translation_overlap_violations(
            [
                {"id": cue.index, "text": cue.text}
                for cue in english_cues
            ],
            [
                {"id": cue.index, "text": cue.text}
                for cue in translated_cues
            ],
        ):
            return None
        for source, translated in zip(english_cues, translated_cues, strict=True):
            if (
                source.index != translated.index
                or source.start_ms != translated.start_ms
                or source.end_ms != translated.end_ms
                or not translated.text.strip()
            ):
                return None
        return receipt

    @staticmethod
    def _hash(payload: Any) -> str:
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
