from __future__ import annotations

from collections.abc import Iterable, Sequence

from .contracts import (
    PROTOCOL,
    SOURCE_CONTENT_PLAN_VERSION,
    DubbingUtterance,
    SourceAudioAnalysis,
    SourceAudioDisposition,
    SourceContentPlan,
    stable_hash,
)


def build_source_content_plan(
    analysis: SourceAudioAnalysis,
    utterances: Sequence[DubbingUtterance],
    *,
    video_duration_ms: int,
) -> SourceContentPlan:
    """Give every analyzed vocal interval an explicit localization action."""

    vocal_intervals = _merge_intervals(
        (
            max(0, turn.start_ms),
            min(video_duration_ms, turn.end_ms),
        )
        for turn in analysis.turns
    )
    translated_intervals = _merge_intervals(
        (
            max(0, utterance.original_start_ms),
            min(video_duration_ms, utterance.original_end_ms),
        )
        for utterance in utterances
    )
    dispositions: list[SourceAudioDisposition] = []
    for vocal_start, vocal_end in vocal_intervals:
        boundaries = {vocal_start, vocal_end}
        for translated_start, translated_end in translated_intervals:
            if translated_end <= vocal_start or translated_start >= vocal_end:
                continue
            boundaries.add(max(vocal_start, translated_start))
            boundaries.add(min(vocal_end, translated_end))
        ordered = sorted(boundaries)
        for start_ms, end_ms in zip(ordered, ordered[1:]):
            if end_ms <= start_ms:
                continue
            translated = any(
                start_ms >= translated_start and end_ms <= translated_end
                for translated_start, translated_end in translated_intervals
            )
            action = "translate" if translated else "preserve"
            evidence = (
                "localized_utterance_coverage"
                if translated
                else "analyzed_vocal_without_localized_text"
            )
            _append_disposition(
                dispositions,
                SourceAudioDisposition(
                    action=action,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    evidence=evidence,
                    confidence=1.0,
                ),
            )
    preserved_duration_ms = sum(
        item.duration_ms for item in dispositions if item.action == "preserve"
    )
    translated_duration_ms = sum(
        item.duration_ms for item in dispositions if item.action == "translate"
    )
    payload = {
        "protocol": PROTOCOL,
        "version": SOURCE_CONTENT_PLAN_VERSION,
        "source_audio_sha256": analysis.audio_sha256,
        "video_duration_ms": video_duration_ms,
        "vocal_intervals": vocal_intervals,
        "translated_intervals": translated_intervals,
    }
    return SourceContentPlan(
        protocol=PROTOCOL,
        version=SOURCE_CONTENT_PLAN_VERSION,
        source_audio_sha256=analysis.audio_sha256,
        input_hash=stable_hash(payload),
        dispositions=tuple(dispositions),
        preserved_duration_ms=preserved_duration_ms,
        translated_duration_ms=translated_duration_ms,
        unassigned_vocal_duration_ms=0,
    )


def _merge_intervals(
    intervals: Iterable[tuple[int, int]],
) -> list[tuple[int, int]]:
    ordered = sorted(
        (int(start), int(end))
        for start, end in intervals
        if int(end) > int(start)
    )
    merged: list[tuple[int, int]] = []
    for start, end in ordered:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
            continue
        previous_start, previous_end = merged[-1]
        merged[-1] = (previous_start, max(previous_end, end))
    return merged


def _append_disposition(
    dispositions: list[SourceAudioDisposition],
    item: SourceAudioDisposition,
) -> None:
    if (
        dispositions
        and dispositions[-1].action == item.action
        and dispositions[-1].evidence == item.evidence
        and dispositions[-1].end_ms == item.start_ms
    ):
        previous = dispositions[-1]
        dispositions[-1] = SourceAudioDisposition(
            action=previous.action,
            start_ms=previous.start_ms,
            end_ms=item.end_ms,
            evidence=previous.evidence,
            confidence=min(previous.confidence, item.confidence),
        )
        return
    dispositions.append(item)
