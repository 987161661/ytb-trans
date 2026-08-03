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

def build_continuous_performance_units(
    sentences: Sequence[ReferenceSentence],
    speaker_ids: Sequence[str],
    *,
    target_ms: int = VOXCPM_PERFORMANCE_TARGET_MS,
    max_ms: int = VOXCPM_PERFORMANCE_MAX_MS,
    max_characters: int = VOXCPM_PERFORMANCE_MAX_CHARACTERS,
    max_units: int = VOXCPM_PERFORMANCE_MAX_UNITS,
    max_gap_ms: int = 1_200,
) -> tuple[list[ReferenceSentence], list[str], list[tuple[str, ...]]]:
    """Compile subtitle sentences into stable, continuous TTS performances.

    Subtitle/semantic units remain the ownership source, but TTS must not start
    a fresh acoustic performance for every short sentence.  Adjacent units from
    the same diarized speaker are therefore synthesized in one 12-24 second
    block.  This is preventive voice consistency: no generated segment is
    accepted and then retried merely because its timbre differs.
    """

    if len(sentences) != len(speaker_ids):
        raise ValueError("performance units require one speaker id per sentence")
    if (
        target_ms < 1
        or max_ms < target_ms
        or max_characters < 1
        or max_units < 1
        or max_gap_ms < 0
    ):
        raise ValueError("performance unit limits are invalid")
    if not sentences:
        return [], [], []

    performances: list[ReferenceSentence] = []
    performance_speakers: list[str] = []
    members: list[tuple[str, ...]] = []
    index = 0
    while index < len(sentences):
        first = sentences[index]
        speaker_id = str(speaker_ids[index] or "").strip()
        buffer = first
        member_ids = [first.sentence_id]
        consumed = 1
        while index + consumed < len(sentences):
            following = sentences[index + consumed]
            following_speaker = str(
                speaker_ids[index + consumed] or ""
            ).strip()
            gap_ms = following.start_ms - buffer.end_ms
            combined_duration_ms = following.end_ms - buffer.start_ms
            combined_characters = len(
                buffer.spoken_text + following.spoken_text
            )
            reached_natural_target = (
                buffer.end_ms - buffer.start_ms >= target_ms
                and is_sentence_final(buffer.spoken_text)
            )
            if (
                following_speaker != speaker_id
                or _SOURCE_TURN_START.search(following.source_text) is not None
                or gap_ms > max_gap_ms
                or consumed >= max_units
                or combined_duration_ms > max_ms
                or combined_characters > max_characters
                or reached_natural_target
            ):
                break
            next_source = following.source_text.strip()
            source_text = buffer.source_text.strip()
            if next_source:
                source_text = f"{source_text} {next_source}".strip()
            buffer = ReferenceSentence(
                sentence_id=first.sentence_id,
                semantic_sentence_id=first.semantic_sentence_id,
                continues_previous=first.continues_previous,
                cue_ids=tuple(
                    dict.fromkeys(buffer.cue_ids + following.cue_ids)
                ),
                start_ms=first.start_ms,
                end_ms=following.end_ms,
                source_text=source_text,
                display_text=buffer.display_text + following.display_text,
                spoken_text=buffer.spoken_text + following.spoken_text,
            )
            member_ids.append(following.sentence_id)
            consumed += 1
        performances.append(buffer)
        performance_speakers.append(speaker_id)
        members.append(tuple(member_ids))
        index += consumed
    return performances, performance_speakers, members

def reconcile_spoken_semantic_units(
    sentences: Sequence[ReferenceSentence],
    *,
    max_merge_units: int = VOXCPM_SPOKEN_MERGE_MAX_UNITS,
    max_characters: int = VOXCPM_SPOKEN_MERGE_MAX_CHARACTERS,
    max_timeline_ms: int = VOXCPM_SPOKEN_MERGE_MAX_TIMELINE_MS,
    max_continuation_gap_ms: int = 1_200,
) -> list[ReferenceSentence]:
    """Rebuild TTS units after the pronunciation planner has finalized text.

    Pronunciation planning may add a genuine sentence ending, so the earlier
    continuation flags are stale. Conversely, a model capacity boundary may
    leave a word or clause unfinished. Up to three adjacent fragments are
    therefore synthesized atomically. Longer continuations receive an explicit
    comma as a non-final prosody hint while retaining separate subtitle text.
    """

    if max_merge_units < 1 or max_characters < 1 or max_timeline_ms < 1:
        raise ValueError("spoken semantic merge limits must be positive")
    if not sentences:
        return []

    merged: list[ReferenceSentence] = []
    index = 0
    while index < len(sentences):
        buffer = sentences[index]
        consumed = 1
        while index + consumed < len(sentences):
            following = sentences[index + consumed]
            gap_ms = following.start_ms - buffer.end_ms
            combined_spoken = buffer.spoken_text + following.spoken_text
            combined_timeline_ms = following.end_ms - buffer.start_ms
            if (
                is_sentence_final(buffer.spoken_text)
                or gap_ms > max_continuation_gap_ms
                or consumed >= max_merge_units
                or len(combined_spoken) > max_characters
                or combined_timeline_ms > max_timeline_ms
            ):
                break
            next_source = following.source_text.strip()
            source_text = buffer.source_text.strip()
            if next_source and next_source not in source_text:
                source_text = f"{source_text} {next_source}".strip()
            buffer = ReferenceSentence(
                sentence_id=buffer.sentence_id,
                semantic_sentence_id=buffer.semantic_sentence_id,
                continues_previous=buffer.continues_previous,
                cue_ids=tuple(dict.fromkeys(buffer.cue_ids + following.cue_ids)),
                start_ms=buffer.start_ms,
                end_ms=following.end_ms,
                source_text=source_text,
                display_text=buffer.display_text + following.display_text,
                spoken_text=combined_spoken,
            )
            consumed += 1
        merged.append(buffer)
        index += consumed

    reconciled: list[ReferenceSentence] = []
    for index, sentence in enumerate(merged):
        continues_previous = False
        if index:
            previous = reconciled[-1]
            continues_previous = (
                not is_sentence_final(previous.spoken_text)
                and sentence.start_ms - previous.end_ms
                <= max_continuation_gap_ms
            )
            if continues_previous and not re.search(
                r"[，、；：,;:]\s*$", previous.spoken_text
            ):
                reconciled[-1] = replace(
                    previous,
                    spoken_text=previous.spoken_text.rstrip() + "，",
                )
        reconciled.append(
            replace(sentence, continues_previous=continues_previous)
        )
    return reconciled

def validate_assembled_semantic_continuity(
    sentences: Sequence[ReferenceSentence],
    scheduled: Sequence[ScheduledUtterance],
    assembly: Mapping[str, object],
    *,
    max_gap_ms: int = VOXCPM_MAX_ASSEMBLED_CONTINUATION_GAP_MS,
) -> list[dict[str, object]]:
    """Validate continuation against normalized audio actually put on disk."""

    if not any(sentence.continues_previous for sentence in sentences[1:]):
        return []
    placements = assembly.get("placements")
    if not isinstance(placements, list) or len(placements) != len(sentences):
        raise ValueError("assembled continuity placements have different lengths")
    if len(scheduled) != len(sentences):
        raise ValueError("assembled continuity schedule has different lengths")
    violations: list[dict[str, object]] = []
    for index in range(1, len(sentences)):
        sentence = sentences[index]
        current = scheduled[index]
        if not sentence.continues_previous:
            continue
        previous_placement = placements[index - 1]
        current_placement = placements[index]
        if not isinstance(previous_placement, Mapping) or not isinstance(
            current_placement, Mapping
        ):
            raise ValueError("assembled continuity placement is invalid")
        if not current.utterance.continues_previous:
            violations.append(
                {
                    "left": sentences[index - 1].sentence_id,
                    "right": sentence.sentence_id,
                    "reason": "scheduler_reset_semantic_continuation",
                }
            )
            continue
        audio_end_ms = int(previous_placement.get("audible_end_ms") or 0)
        audio_start_ms = int(current_placement.get("audible_start_ms") or 0)
        gap_ms = max(audio_start_ms - audio_end_ms, 0)
        if gap_ms > max_gap_ms:
            violations.append(
                {
                    "left": sentences[index - 1].sentence_id,
                    "right": sentence.sentence_id,
                    "reason": "assembled_audio_gap",
                    "gap_ms": gap_ms,
                    "allowed_ms": max_gap_ms,
                }
            )
    return violations

def build_reference_sentences(
    source_cues: Sequence[SubtitleCue],
    master_cues: Sequence[SubtitleCue],
    *,
    semantic_sentences: Sequence[Mapping[str, object]] | None = None,
    max_sentence_ms: int = 12_000,
    max_chars: int = 100,
    max_join_gap_ms: int = 1_500,
) -> tuple[list[ReferenceSentence], dict[int, str]]:
    source_by_id = {cue.index: cue for cue in source_cues}
    master_by_id = {cue.index: cue for cue in master_cues}
    if set(source_by_id) != set(master_by_id):
        missing = sorted(set(master_by_id) - set(source_by_id))
        extra = sorted(set(source_by_id) - set(master_by_id))
        raise ValueError(
            "VoxCPM source/master cue IDs differ "
            f"(missing_source={missing}, extra_source={extra})"
        )
    if semantic_sentences is not None:
        return _build_semantically_planned_reference_sentences(
            source_by_id,
            master_by_id,
            semantic_sentences,
            max_sentence_ms=max_sentence_ms,
            max_chars=max_chars,
            max_join_gap_ms=max_join_gap_ms,
        )
    ordered = sorted(master_cues, key=lambda cue: (cue.start_ms, cue.index))
    sentences: list[ReferenceSentence] = []
    excluded: dict[int, str] = {}
    pending: list[tuple[SubtitleCue, SubtitleCue]] = []

    def flush() -> None:
        if not pending:
            return
        source_text = " ".join(
            re.sub(r"\s+", " ", source.text).strip()
            for source, _master in pending
        )
        display_text = "".join(master.text for _source, master in pending)
        sentences.append(
            ReferenceSentence(
                sentence_id=f"sentence-{len(sentences) + 1:04d}",
                semantic_sentence_id=(
                    f"semantic-sentence-{len(sentences) + 1:04d}"
                ),
                continues_previous=False,
                cue_ids=tuple(master.index for _source, master in pending),
                start_ms=pending[0][1].start_ms,
                end_ms=pending[-1][1].end_ms,
                source_text=source_text,
                display_text=display_text,
                spoken_text=display_text,
            )
        )
        pending.clear()

    for position, master in enumerate(ordered):
        source = source_by_id[master.index]
        if (
            is_non_speech_caption(master.text)
            or is_non_speech_caption(source.text)
        ):
            flush()
            excluded[master.index] = "non_speech_event"
            continue
        if _CREDIT_ANNOTATION.fullmatch(master.text) or (
            _CREDIT_ANNOTATION.fullmatch(source.text)
        ):
            flush()
            excluded[master.index] = "non_dialogue_credit"
            continue
        if is_display_only_annotation(master.text) or is_display_only_annotation(
            source.text
        ):
            flush()
            excluded[master.index] = "non_speech_event"
            continue
        if pending and _SOURCE_TURN_START.search(source.text):
            flush()
        if pending:
            pending_start = pending[0][1].start_ms
            pending_chars = sum(
                len(item.text) for _source, item in pending
            )
            gap_ms = master.start_ms - pending[-1][1].end_ms
            if (
                master.end_ms - pending_start > max_sentence_ms
                or pending_chars + len(master.text) > max_chars
                or gap_ms > max_join_gap_ms
            ):
                flush()
        pending.append((source, master))
        following = ordered[position + 1] if position + 1 < len(ordered) else None
        next_gap_ms = (
            following.start_ms - master.end_ms
            if following is not None
            else max_join_gap_ms + 1
        )
        if (
            _SENTENCE_END.search(master.text)
            or _SENTENCE_END.search(source.text)
            or next_gap_ms > max_join_gap_ms
        ):
            flush()
    flush()
    if not sentences:
        raise ValueError("VoxCPM sentence plan contains no spoken sentences")
    return sentences, excluded

def exclude_display_only_reference_sentences(
    sentences: Sequence[ReferenceSentence],
) -> tuple[list[ReferenceSentence], list[str]]:
    """Remove semantic units that contain only a visual sound annotation.

    A mixed cue such as ``开启。[机构运转声]`` can be split by the semantic
    planner into one spoken unit and one display-only unit.  Cue-level filtering
    happens before that split, so the semantic result needs the same guard.
    """

    kept: list[ReferenceSentence] = []
    excluded_ids: list[str] = []
    for sentence in sentences:
        if is_display_only_annotation(sentence.display_text):
            excluded_ids.append(sentence.sentence_id)
        else:
            kept.append(sentence)
    return kept, excluded_ids

def _build_semantically_planned_reference_sentences(
    source_by_id: Mapping[int, SubtitleCue],
    master_by_id: Mapping[int, SubtitleCue],
    semantic_sentences: Sequence[Mapping[str, object]],
    *,
    max_sentence_ms: int,
    max_chars: int,
    max_join_gap_ms: int,
) -> tuple[list[ReferenceSentence], dict[int, str]]:
    ordered_ids = [
        cue.index
        for cue in sorted(
            master_by_id.values(),
            key=lambda cue: (cue.start_ms, cue.index),
        )
    ]
    position_by_id = {
        cue_id: position for position, cue_id in enumerate(ordered_ids)
    }
    cursor = 0
    ranges: list[tuple[int, int]] = []
    for item in semantic_sentences:
        try:
            start_id = int(item["start_id"])
            end_id = int(item["end_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "VoxCPM semantic sentence map contains invalid cue ids"
            ) from exc
        if start_id not in position_by_id or end_id not in position_by_id:
            raise ValueError(
                "VoxCPM semantic sentence map references unknown cue ids"
            )
        start = position_by_id[start_id]
        end = position_by_id[end_id]
        if start != cursor or end < start:
            raise ValueError(
                "VoxCPM semantic sentence map is not contiguous"
            )
        ranges.append((start, end))
        cursor = end + 1
    if not ranges or cursor != len(ordered_ids):
        raise ValueError(
            "VoxCPM semantic sentence map omitted source cue ids"
        )

    sentences: list[ReferenceSentence] = []
    excluded: dict[int, str] = {}
    for semantic_index, (start, end) in enumerate(ranges, start=1):
        semantic_id = f"semantic-sentence-{semantic_index:04d}"
        pending: list[tuple[SubtitleCue, SubtitleCue]] = []
        chunk_continues_previous = False

        def flush() -> None:
            nonlocal chunk_continues_previous
            if not pending:
                return
            source_text = " ".join(
                re.sub(r"\s+", " ", source.text).strip()
                for source, _master in pending
            )
            display_text = "".join(
                master.text for _source, master in pending
            )
            sentences.append(
                ReferenceSentence(
                    sentence_id=f"sentence-{len(sentences) + 1:04d}",
                    semantic_sentence_id=semantic_id,
                    continues_previous=chunk_continues_previous,
                    cue_ids=tuple(
                        master.index for _source, master in pending
                    ),
                    start_ms=pending[0][1].start_ms,
                    end_ms=pending[-1][1].end_ms,
                    source_text=source_text,
                    display_text=display_text,
                    spoken_text=display_text,
                )
            )
            pending.clear()
            chunk_continues_previous = False

        for cue_id in ordered_ids[start : end + 1]:
            source = source_by_id[cue_id]
            master = master_by_id[cue_id]
            if (
                is_non_speech_caption(master.text)
                or is_non_speech_caption(source.text)
            ):
                flush()
                excluded[cue_id] = "non_speech_event"
                continue
            if _CREDIT_ANNOTATION.fullmatch(master.text) or (
                _CREDIT_ANNOTATION.fullmatch(source.text)
            ):
                flush()
                excluded[cue_id] = "non_dialogue_credit"
                continue
            if is_display_only_annotation(
                master.text
            ) or is_display_only_annotation(source.text):
                flush()
                excluded[cue_id] = "non_speech_event"
                continue
            if pending and _SOURCE_TURN_START.search(source.text):
                flush()
            if pending:
                pending_start = pending[0][1].start_ms
                pending_chars = sum(
                    len(item.text) for _source, item in pending
                )
                gap_ms = master.start_ms - pending[-1][1].end_ms
                hard_split = (
                    master.end_ms - pending_start > max_sentence_ms
                    or pending_chars + len(master.text) > max_chars
                )
                discontinuity = gap_ms > max_join_gap_ms
                if hard_split or discontinuity:
                    flush()
                    chunk_continues_previous = hard_split and not discontinuity
            pending.append((source, master))
        flush()
    if not sentences:
        raise ValueError("VoxCPM sentence plan contains no spoken sentences")
    return sentences, excluded

def validate_semantic_continuity(
    sentences: Sequence[ReferenceSentence],
    scheduled: Sequence[ScheduledUtterance],
    *,
    max_continuation_gap_ms: int = 350,
) -> list[dict[str, object]]:
    if len(sentences) != len(scheduled):
        raise ValueError("semantic continuity inputs have different lengths")
    violations: list[dict[str, object]] = []
    for current_sentence, previous, current in zip(
        sentences[1:],
        scheduled,
        scheduled[1:],
    ):
        if (
            not current_sentence.continues_previous
            or not current.utterance.continues_previous
        ):
            continue
        gap_ms = max(current.start_ms - previous.end_ms, 0)
        if gap_ms > max_continuation_gap_ms:
            violations.append(
                {
                    "left": previous.utterance.utterance_id,
                    "right": current.utterance.utterance_id,
                    "gap_ms": gap_ms,
                }
            )
    return violations

def validate_timeline_alignment(
    sentences: Sequence[ReferenceSentence],
    scheduled: Sequence[ScheduledUtterance],
    *,
    max_semantic_head_advance_ms: int = 350,
    max_segment_advance_ms: int = 5_000,
) -> list[dict[str, object]]:
    if len(sentences) != len(scheduled):
        raise ValueError("timeline alignment inputs have different lengths")
    violations: list[dict[str, object]] = []
    for sentence, item in zip(sentences, scheduled, strict=True):
        advance_ms = max(sentence.start_ms - item.start_ms, 0)
        allowed_ms = (
            max_segment_advance_ms
            if sentence.continues_previous
            else max_semantic_head_advance_ms
        )
        if advance_ms > allowed_ms:
            violations.append(
                {
                    "sentence_id": sentence.sentence_id,
                    "semantic_sentence_id": sentence.semantic_sentence_id,
                    "advance_ms": advance_ms,
                    "allowed_ms": allowed_ms,
                    "continues_previous": sentence.continues_previous,
                }
            )
    return violations

def validate_acoustic_semantic_continuity(
    sentences: Sequence[ReferenceSentence],
    scheduled: Sequence[ScheduledUtterance],
    validations: Sequence[SpeechValidation],
    *,
    max_acoustic_gap_ms: int = 1_500,
) -> list[dict[str, object]]:
    if not (
        len(sentences) == len(scheduled) == len(validations)
    ):
        raise ValueError(
            "acoustic continuity inputs have different lengths"
        )
    violations: list[dict[str, object]] = []
    for index in range(1, len(sentences)):
        sentence = sentences[index]
        previous = scheduled[index - 1]
        current = scheduled[index]
        if (
            not sentence.continues_previous
            or not current.utterance.continues_previous
        ):
            continue
        previous_validation = validations[index - 1]
        current_validation = validations[index]
        leading_ms = (
            int(current_validation.words[0].get("start_ms") or 0)
            if current_validation.words
            else 0
        )
        placement_gap_ms = max(current.start_ms - previous.end_ms, 0)
        acoustic_gap_ms = (
            placement_gap_ms
            + round(
                previous_validation.tail_margin_ms
                / max(previous.tempo, 0.0001)
            )
            + round(leading_ms / max(current.tempo, 0.0001))
        )
        if acoustic_gap_ms > max_acoustic_gap_ms:
            violations.append(
                {
                    "left": sentences[index - 1].sentence_id,
                    "right": sentence.sentence_id,
                    "acoustic_gap_ms": acoustic_gap_ms,
                    "placement_gap_ms": placement_gap_ms,
                }
            )
    return violations

def continuation_gap_limits_from_validations(
    sentences: Sequence[ReferenceSentence],
    validations: Sequence[SpeechValidation],
    *,
    max_acoustic_gap_ms: int = 1_500,
    minimum_tempo: float = 1.0,
) -> list[int]:
    if len(sentences) != len(validations):
        raise ValueError(
            "continuation gap budget inputs have different lengths"
        )
    if not 0 < minimum_tempo <= 1.0:
        raise ValueError("minimum_tempo must be in (0, 1]")
    limits = [0]
    for index in range(1, len(validations)):
        if not sentences[index].continues_previous:
            limits.append(0)
            continue
        leading_ms = (
            int(validations[index].words[0].get("start_ms") or 0)
            if validations[index].words
            else 0
        )
        limits.append(
            max(
                max_acoustic_gap_ms
                - round(
                    int(validations[index - 1].tail_margin_ms)
                    / minimum_tempo
                )
                - round(leading_ms / minimum_tempo),
                0,
            )
        )
    return limits

def clip_semantic_sentence_map(
    semantic_sentences: Sequence[Mapping[str, object]],
    all_cue_ids: Sequence[int],
    eligible_cue_ids: Sequence[int],
) -> list[dict[str, int]]:
    position_by_id = {
        cue_id: position for position, cue_id in enumerate(all_cue_ids)
    }
    eligible = set(eligible_cue_ids)
    clipped: list[dict[str, int]] = []
    for item in semantic_sentences:
        try:
            start = position_by_id[int(item["start_id"])]
            end = position_by_id[int(item["end_id"])]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "semantic sentence map contains unknown cue ids"
            ) from exc
        kept = [
            cue_id
            for cue_id in all_cue_ids[start : end + 1]
            if cue_id in eligible
        ]
        if kept:
            clipped.append(
                {"start_id": kept[0], "end_id": kept[-1]}
            )
    return clipped

def exclude_cues_outside_media(
    source_cues: Sequence[SubtitleCue],
    master_cues: Sequence[SubtitleCue],
    *,
    media_duration_ms: int,
    tolerance_ms: int = 100,
) -> tuple[list[SubtitleCue], list[SubtitleCue], dict[int, str]]:
    source_by_id = {cue.index: cue for cue in source_cues}
    master_by_id = {cue.index: cue for cue in master_cues}
    if set(source_by_id) != set(master_by_id):
        raise ValueError("source/master cue IDs differ before media clipping")
    limit_ms = media_duration_ms + tolerance_ms
    excluded = {
        cue_id: "outside_media_duration"
        for cue_id in source_by_id
        if max(
            source_by_id[cue_id].end_ms,
            master_by_id[cue_id].end_ms,
        )
        > limit_ms
    }
    return (
        [
            cue
            for cue in source_cues
            if cue.index not in excluded
        ],
        [
            cue
            for cue in master_cues
            if cue.index not in excluded
        ],
        excluded,
    )

def exclude_incomplete_trailing_fragment(
    source_cues: Sequence[SubtitleCue],
    master_cues: Sequence[SubtitleCue],
    *,
    media_duration_ms: int,
    max_duration_ms: int = 500,
    min_preceding_gap_ms: int = 3_000,
    media_end_proximity_ms: int = 1_000,
) -> tuple[list[SubtitleCue], list[SubtitleCue], dict[int, str]]:
    """Drop a detached, unfinished auto-caption fragment at media end.

    YouTube auto captions occasionally leave one sub-second source word and
    its one-character translation after a long silence at the exact end of the
    file (for example ``you`` / ``你``).  Synthesizing that fragment creates a
    meaningless final utterance.  The conservative guard applies only to the
    final aligned cue, requires a long preceding gap, and never removes text
    carrying sentence-final punctuation.
    """

    source_by_id = {cue.index: cue for cue in source_cues}
    master_by_id = {cue.index: cue for cue in master_cues}
    if set(source_by_id) != set(master_by_id):
        raise ValueError("source/master cue IDs differ before tail filtering")
    if not source_cues:
        return list(source_cues), list(master_cues), {}
    ordered_ids = [
        cue.index
        for cue in sorted(
            master_cues,
            key=lambda cue: (cue.start_ms, cue.index),
        )
    ]
    if len(ordered_ids) < 2:
        return list(source_cues), list(master_cues), {}
    final_id = ordered_ids[-1]
    previous_id = ordered_ids[-2]
    source_final = source_by_id[final_id]
    master_final = master_by_id[final_id]
    previous_end_ms = max(
        source_by_id[previous_id].end_ms,
        master_by_id[previous_id].end_ms,
    )
    duration_ms = max(
        source_final.end_ms - source_final.start_ms,
        master_final.end_ms - master_final.start_ms,
    )
    source_words = re.findall(r"\w+", source_final.text, re.UNICODE)
    target_characters = re.sub(r"[\W_]", "", master_final.text, flags=re.UNICODE)
    detached_unfinished_tail = bool(
        duration_ms <= max_duration_ms
        and source_final.start_ms - previous_end_ms
        >= min_preceding_gap_ms
        and abs(media_duration_ms - master_final.end_ms)
        <= media_end_proximity_ms
        and len(source_words) <= 2
        and len(target_characters) <= 2
        and not is_sentence_final(source_final.text)
        and not is_sentence_final(master_final.text)
    )
    if not detached_unfinished_tail:
        return list(source_cues), list(master_cues), {}
    return (
        [cue for cue in source_cues if cue.index != final_id],
        [cue for cue in master_cues if cue.index != final_id],
        {final_id: "incomplete_trailing_fragment"},
    )

def choose_reference_indices(
    *,
    durations_ms: Sequence[int],
    rms_levels: Sequence[float],
    min_reference_ms: int,
    min_rms: float,
) -> list[int]:
    if len(durations_ms) != len(rms_levels) or not durations_ms:
        raise ValueError("reference evidence arrays must be non-empty and equal")
    eligible = [
        index
        for index, (duration, rms) in enumerate(
            zip(durations_ms, rms_levels, strict=True)
        )
        if duration >= min_reference_ms and rms >= min_rms
    ]
    if not eligible:
        eligible = [
            max(
                range(len(durations_ms)),
                key=lambda index: (
                    rms_levels[index],
                    durations_ms[index],
                    -index,
                ),
            )
        ]
    selected: list[int] = []
    for index in range(len(durations_ms)):
        if index in eligible:
            selected.append(index)
            continue
        selected.append(
            min(
                eligible,
                key=lambda candidate: (
                    abs(candidate - index),
                    -rms_levels[candidate],
                    candidate,
                ),
            )
        )
    return selected

def replace_low_quality_references_same_speaker(
    *,
    durations_ms: Sequence[int],
    rms_levels: Sequence[float],
    speaker_ids: Sequence[str],
    selected: list[int],
    min_reference_ms: int,
    reference_rms_threshold: float,
) -> int:
    """Freeze one measured reference anchor for every diarized speaker.

    Prefer references that pass the configured absolute RMS threshold.  When
    the whole source is quieter than that threshold, derive a relative floor
    from the loudest usable sample instead of declaring every reference bad.
    Every sentence from the same speaker then shares one anchor, preventing
    sentence-by-sentence reference changes from drifting the generated timbre.
    """

    if not (
        len(durations_ms)
        == len(rms_levels)
        == len(speaker_ids)
        == len(selected)
    ):
        raise ValueError("reference replacement inputs must have equal length")
    replacement_count = 0
    for speaker_id in dict.fromkeys(speaker_ids):
        if not speaker_id:
            continue
        speaker_indices = [
            index
            for index, value in enumerate(speaker_ids)
            if value == speaker_id
        ]
        usable = [
            index
            for index in speaker_indices
            if durations_ms[index] >= min_reference_ms
        ]
        if not usable:
            continue
        candidates = [
            index
            for index in usable
            if rms_levels[index] >= reference_rms_threshold
        ]
        if not candidates:
            peak_rms = max(rms_levels[index] for index in usable)
            relative_floor = peak_rms * 0.90
            candidates = [
                index
                for index in usable
                if rms_levels[index] >= relative_floor
            ]
        anchor = max(
            candidates,
            key=lambda index: (
                min(durations_ms[index], 8_000),
                rms_levels[index],
                -index,
            ),
        )
        for index in speaker_indices:
            if selected[index] != anchor:
                selected[index] = anchor
                replacement_count += 1
    return replacement_count

def inherit_adjacent_speaker_ids(
    speaker_ids: Sequence[str],
) -> tuple[list[str], int]:
    """Fill only unambiguous diarization gaps from adjacent speech.

    A missing edge item inherits its sole neighbour.  A middle item inherits
    only when the nearest speakers on both sides agree.  Ambiguous multi-
    speaker gaps intentionally remain empty for the quality gate to reject.
    """

    resolved = [str(value or "").strip() for value in speaker_ids]
    fallback_count = 0
    for index, value in enumerate(tuple(resolved)):
        if value:
            continue
        left = next(
            (resolved[pos] for pos in range(index - 1, -1, -1) if resolved[pos]),
            "",
        )
        right = next(
            (
                resolved[pos]
                for pos in range(index + 1, len(resolved))
                if resolved[pos]
            ),
            "",
        )
        if left and (not right or left == right):
            inherited = left
        elif right and not left:
            inherited = right
        else:
            inherited = ""
        if inherited:
            resolved[index] = inherited
            fallback_count += 1
    return resolved, fallback_count
