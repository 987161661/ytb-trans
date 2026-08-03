from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from typing import Mapping, Sequence

from .contracts import (
    CueReconciliation,
    ScheduledUtterance,
    SourceAudioAnalysis,
    SpeechValidation,
    SubtitleCue,
)


_NON_SPEECH_EVENT = re.compile(
    r"(?:\bmusic\b|\bapplause\b|\blaughter\b|音乐|掌声|笑声)",
    re.IGNORECASE,
)
_ENCLOSED_ANNOTATION = re.compile(
    r"^\s*(?:"
    r"\([^()\r\n]+\)|（[^（）\r\n]+）|"
    r"\[[^\[\]\r\n]+\]|【[^【】\r\n]+】"
    r")\s*$"
)
_ENCLOSED_ANNOTATION_SEQUENCE = re.compile(
    r"^\s*(?:(?:"
    r"\([^()\r\n]+\)|（[^（）\r\n]+）|"
    r"\[[^\[\]\r\n]+\]|【[^【】\r\n]+】"
    r")\s*)+$"
)
_INLINE_ENCLOSED_ANNOTATION = re.compile(
    r"(?:\([^()\r\n]+\)|（[^（）\r\n]+）|"
    r"\[[^\[\]\r\n]+\]|【[^【】\r\n]+】)"
)
_SLASH_WRAPPED_ANNOTATION = re.compile(r"^\s*//[^\r\n]+//\s*$")
_DISPLAY_SPEAKER_LABEL = re.compile(
    r"^\s*[\w\u3400-\u9fff·]{1,12}[：:]\s*(?=[“\"‘'])"
)
_CAPTION_SPEAKER_PREFIX = re.compile(r"^\s*(?:(?:>{2,}|＞{2,})\s*)+")


def is_non_speech_caption(text: str) -> bool:
    """Return whether a whole source cue is an explicit non-dialogue event.

    YouTube captions commonly prefix a new speaker with ``>>`` even when the
    following cue is only an event annotation (for example ``>> [music]``).
    The prefix is display syntax, not part of the annotation.  Normalize that
    syntax before applying the deliberately narrow event taxonomy so ordinary
    bracketed speech remains translatable.
    """

    normalized = _CAPTION_SPEAKER_PREFIX.sub("", text).strip()
    annotation = re.fullmatch(
        r"(?:\[|【)\s*(?P<label>[^\]】\r\n]+?)\s*(?:\]|】)",
        normalized,
    )
    return bool(
        annotation
        and _NON_SPEECH_EVENT.search(annotation.group("label"))
    )


def is_display_only_annotation(
    text: str,
    *,
    include_slash_wrapped: bool = True,
) -> bool:
    """Return whether the complete cue is annotation syntax, not dialogue.

    The pronunciation contract already declares fully enclosed annotations
    display-only.  Classifying them before TTS prevents the model from being
    required to return both an empty reading and a non-empty reading.
    """

    normalized = _CAPTION_SPEAKER_PREFIX.sub("", text).strip()
    return bool(
        _ENCLOSED_ANNOTATION_SEQUENCE.fullmatch(normalized)
        or (
            include_slash_wrapped
            and _SLASH_WRAPPED_ANNOTATION.fullmatch(normalized)
        )
    )


def strip_inline_display_annotations(text: str) -> str:
    """Remove bracketed display cues from otherwise spoken subtitle text."""

    stripped = _INLINE_ENCLOSED_ANNOTATION.sub("", str(text))
    stripped = re.sub(r"[ \t]+", " ", stripped).strip()
    return re.sub(r"\s+([，。！？；：,.!?;:])", r"\1", stripped)


def is_non_substantive_dialogue(
    cues: Sequence[SubtitleCue],
    *,
    max_lexical_characters: int = 12,
) -> bool:
    """Detect a lone short interjection surrounded by display-only events."""

    dialogue = [
        cue
        for cue in cues
        if not is_non_speech_caption(cue.text)
        and not is_display_only_annotation(cue.text)
    ]
    display_only_count = len(cues) - len(dialogue)
    if len(dialogue) != 1 or display_only_count < 1:
        return False
    audible = strip_inline_display_annotations(dialogue[0].text)
    lexical = re.findall(r"[^\W_]", audible, flags=re.UNICODE)
    return len(lexical) <= max_lexical_characters


def parse_srt(content: str) -> list[SubtitleCue]:
    blocks = re.split(r"\r?\n\s*\r?\n", content.strip())
    cues: list[SubtitleCue] = []
    timestamp = re.compile(
        r"(?P<start>\d{1,2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*"
        r"(?P<end>\d{1,2}:\d{2}:\d{2}[,.]\d{3})"
    )
    for fallback_index, block in enumerate(blocks, start=1):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if len(lines) < 2:
            continue
        match_index = next(
            (
                index
                for index, line in enumerate(lines)
                if timestamp.search(line)
            ),
            None,
        )
        if match_index is None:
            continue
        match = timestamp.search(lines[match_index])
        assert match is not None
        text = " ".join(lines[match_index + 1 :]).strip()
        text = re.sub(r"<[^>]+>", "", text)
        if not text:
            continue
        try:
            cue_index = int(lines[0]) if match_index else fallback_index
        except ValueError:
            cue_index = fallback_index
        start_ms = timestamp_ms(match.group("start"))
        end_ms = timestamp_ms(match.group("end"))
        if end_ms <= start_ms:
            continue
        cues.append(SubtitleCue(cue_index, start_ms, end_ms, text))
    return sorted(cues, key=lambda cue: (cue.start_ms, cue.index))


def normalize_srt_layout(content: str, *, gap_ms: int = 10) -> str:
    """Reflow rolling captions into readable, non-overlapping subtitle cues."""

    cues = parse_srt(content)
    stream: list[tuple[str, int, int]] = []
    for position, cue in enumerate(cues):
        text = re.sub(r"\s+", " ", cue.text.strip())
        if not text:
            continue
        interval_end = cue.end_ms
        if position + 1 < len(cues):
            next_start = cues[position + 1].start_ms
            if next_start > cue.start_ms:
                interval_end = min(interval_end, next_start)
        interval_end = max(interval_end, cue.start_ms + 1)
        duration = interval_end - cue.start_ms
        for offset, character in enumerate(text):
            start_ms = cue.start_ms + duration * offset // len(text)
            end_ms = cue.start_ms + duration * (offset + 1) // len(text)
            stream.append((character, start_ms, max(end_ms, start_ms + 1)))

    ranges: list[tuple[int, int]] = []
    sentence_start = 0
    stream_text = "".join(item[0] for item in stream)
    event_spans = {
        (match.start(), match.end())
        for match in re.finditer(
            r"(?:\[|【)\s*(?:音乐|music|掌声|applause|笑声|laughter)"
            r"\s*(?:\]|】)",
            stream_text,
            re.IGNORECASE,
        )
    }
    event_starts = {start: end for start, end in event_spans}
    position = 0
    while position < len(stream):
        event_end = event_starts.get(position)
        if event_end is not None:
            if sentence_start < position:
                ranges.extend(
                    _split_subtitle_range(stream, sentence_start, position)
                )
            ranges.append((position, event_end))
            sentence_start = event_end
            position = event_end
            continue
        character = stream[position][0]
        if character in "。！？!?；;":
            ranges.extend(
                _split_subtitle_range(stream, sentence_start, position + 1)
            )
            sentence_start = position + 1
        position += 1
    if sentence_start < len(stream):
        ranges.extend(_split_subtitle_range(stream, sentence_start, len(stream)))

    normalized: list[SubtitleCue] = []
    prepared: list[tuple[int, int, str]] = []
    for start, end in ranges:
        while start < end and stream[start][0].isspace():
            start += 1
        while end > start and stream[end - 1][0].isspace():
            end -= 1
        if start >= end:
            continue
        prepared.append(
            (
                stream[start][1],
                stream[end - 1][2],
                "".join(item[0] for item in stream[start:end]),
            )
        )
    for position, (start_ms, original_end, text) in enumerate(prepared):
        end_ms = original_end
        if position + 1 < len(prepared):
            next_start = prepared[position + 1][0]
            safe_gap = min(max(gap_ms, 0), max(next_start - start_ms - 1, 0))
            end_ms = min(end_ms, next_start - safe_gap)
        if end_ms <= start_ms:
            end_ms = start_ms + 1
        normalized.append(
            SubtitleCue(
                index=len(normalized) + 1,
                start_ms=start_ms,
                end_ms=end_ms,
                text=text,
            )
        )
    return format_srt(normalized)


def reconcile_spoken_cues(
    cues: Sequence[SubtitleCue],
    analysis: SourceAudioAnalysis,
    *,
    video_duration_ms: int,
    max_speaker_gap_ms: int,
) -> tuple[list[SubtitleCue], list[CueReconciliation]]:
    """Remove audited non-speech/tail artifacts from the TTS text contract."""

    spoken: list[SubtitleCue] = []
    audit: list[CueReconciliation] = []
    cross_cue_non_speech = _cross_cue_non_speech_ids(cues)
    for cue in cues:
        mode = ""
        nearby_speech = any(
            turn.end_ms >= cue.start_ms - max_speaker_gap_ms
            and turn.start_ms <= min(cue.end_ms, video_duration_ms)
            for turn in analysis.turns
        )
        if (
            cue.index in cross_cue_non_speech
            or is_non_speech_caption(cue.text)
        ):
            mode = "non_speech_event"
        elif (
            _ENCLOSED_ANNOTATION.fullmatch(cue.text.strip())
            and not nearby_speech
        ):
            mode = "no_local_speech_annotation"
        else:
            available_tail_ms = max(video_duration_ms - cue.start_ms, 0)
            if (
                cue.end_ms > video_duration_ms
                and available_tail_ms < 500
                and not nearby_speech
            ):
                mode = "orphan_tail_caption"
        if not mode:
            stripped_text = _DISPLAY_SPEAKER_LABEL.sub("", cue.text)
            if stripped_text != cue.text:
                speech_start_ms = min(
                    (
                        turn.start_ms
                        for turn in analysis.turns
                        if cue.start_ms < turn.start_ms < cue.end_ms
                    ),
                    default=cue.start_ms,
                )
                audit.append(
                    CueReconciliation(
                        cue_id=cue.index,
                        display_start_ms=cue.start_ms,
                        display_end_ms=cue.end_ms,
                        ownership_start_ms=speech_start_ms,
                        ownership_end_ms=min(cue.end_ms, video_duration_ms),
                        mode="display_only_speaker_label",
                        speaker_coverage_ms={},
                        confidence=1.0,
                    )
                )
                cue = replace(
                    cue,
                    start_ms=speech_start_ms,
                    text=stripped_text,
                )
            spoken.append(cue)
            continue
        audit.append(
            CueReconciliation(
                cue_id=cue.index,
                display_start_ms=cue.start_ms,
                display_end_ms=cue.end_ms,
                ownership_start_ms=cue.start_ms,
                ownership_end_ms=min(cue.end_ms, video_duration_ms),
                mode=mode,
                speaker_coverage_ms={},
                confidence=1.0,
            )
        )
    return spoken, audit


def _cross_cue_non_speech_ids(
    cues: Sequence[SubtitleCue],
) -> set[int]:
    excluded: set[int] = set()
    pending: list[int] = []
    closing = ""
    for cue in cues:
        text = cue.text.strip()
        if not pending:
            if text.startswith("[") and "]" not in text:
                pending = [cue.index]
                closing = "]"
            elif text.startswith("【") and "】" not in text:
                pending = [cue.index]
                closing = "】"
            continue
        pending.append(cue.index)
        if closing in text:
            excluded.update(pending)
            pending = []
            closing = ""
    return excluded


def _split_subtitle_range(
    stream: Sequence[tuple[str, int, int]],
    start: int,
    end: int,
    *,
    max_chars: int = 28,
) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    cursor = start
    connectors = (
        "或者",
        "因为",
        "但是",
        "所以",
        "以及",
        "并且",
        "而且",
        "然后",
    )
    while cursor < end:
        while cursor < end and stream[cursor][0].isspace():
            cursor += 1
        if cursor >= end:
            break
        visible = 0
        hard_end = cursor
        while hard_end < end and visible < max_chars:
            if not stream[hard_end][0].isspace():
                visible += 1
            hard_end += 1
        if hard_end >= end:
            ranges.append((cursor, end))
            break
        text = "".join(item[0] for item in stream[cursor:hard_end])
        candidates = [
            position + 1
            for position in range(cursor, hard_end)
            if stream[position][0] in "，、：,:"
            and _visible_length(stream, cursor, position + 1) >= 6
        ]
        for connector in connectors:
            relative = text.rfind(connector)
            if relative > 0:
                candidate = cursor + relative
                if _visible_length(stream, cursor, candidate) >= 6:
                    candidates.append(candidate)
        if candidates:
            cut = max(candidates)
        else:
            cut = hard_end
            remaining = _visible_length(stream, hard_end, end)
            if 0 < remaining < 8:
                move_back = 8 - remaining
                while cut > cursor and move_back:
                    cut -= 1
                    if not stream[cut][0].isspace():
                        move_back -= 1
        ranges.append((cursor, cut))
        cursor = cut
    return ranges


def _visible_length(
    stream: Sequence[tuple[str, int, int]], start: int, end: int
) -> int:
    return sum(not item[0].isspace() for item in stream[start:end])


def subtitle_overlap_count(cues: Sequence[SubtitleCue]) -> int:
    ordered = sorted(cues, key=lambda cue: (cue.start_ms, cue.index))
    return sum(
        current.end_ms > following.start_ms
        for current, following in zip(ordered, ordered[1:], strict=False)
    )


def format_srt(
    cues: Sequence[SubtitleCue],
    *,
    preserve_indices: bool = False,
) -> str:
    blocks = [
        (
            f"{cue.index if preserve_indices else index}\n"
            f"{format_timestamp(cue.start_ms)} --> {format_timestamp(cue.end_ms)}\n"
            f"{cue.text}"
        )
        for index, cue in enumerate(cues, start=1)
    ]
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def srt_from_transcription(
    transcript: str,
    words: Sequence[Mapping[str, object]],
) -> str:
    """Build readable SRT from ASR tokens without inventing a timeline."""

    if not transcript.strip():
        raise ValueError("ASR transcript is empty")
    timed: list[SubtitleCue] = []
    for item in words:
        text = str(item.get("text") or item.get("word") or "").strip()
        if not text:
            continue
        try:
            start_ms = int(item.get("start_ms"))
            end_ms = int(item.get("end_ms"))
        except (TypeError, ValueError):
            continue
        if start_ms < 0 or end_ms <= start_ms:
            continue
        timed.append(
            SubtitleCue(
                index=len(timed) + 1,
                start_ms=start_ms,
                end_ms=end_ms,
                text=text,
            )
        )
    if not timed:
        raise ValueError("ASR returned no valid timestamp evidence")
    timed.sort(key=lambda cue: (cue.start_ms, cue.end_ms, cue.index))
    for current, following in zip(timed, timed[1:], strict=False):
        if following.start_ms < current.start_ms:
            raise ValueError("ASR timestamp evidence is not monotonic")
    rendered = normalize_srt_layout(format_srt(timed))
    cues = parse_srt(rendered)
    if not cues:
        raise ValueError("ASR timestamp evidence produced no subtitle cues")
    if subtitle_overlap_count(cues):
        raise ValueError("ASR subtitle layout contains overlapping cues")
    return rendered


def timestamp_ms(value: str) -> int:
    hours, minutes, seconds = re.split(r":", value)
    whole, millis = re.split(r"[,.]", seconds)
    return (
        int(hours) * 3_600_000
        + int(minutes) * 60_000
        + int(whole) * 1000
        + int(millis)
    )


def write_aligned_srt(
    path: Path,
    scheduled: Sequence[ScheduledUtterance],
    validations: Sequence[SpeechValidation],
) -> None:
    if len(scheduled) != len(validations):
        raise ValueError("subtitle generation requires one validation per segment")
    cues: list[tuple[int, int, str]] = []
    for item, validation in zip(scheduled, validations, strict=True):
        words = validation.words
        first_start = int(words[0].get("start_ms") or 0) if words else 0
        last_end = (
            int(words[-1].get("end_ms") or 0)
            if words
            else item.end_ms - item.start_ms
        )
        start_ms = item.start_ms + max(first_start, 0)
        end_ms = item.start_ms + max(last_end, first_start + 1)
        end_ms = min(end_ms, item.end_ms)
        chunks = _rolling_text_chunks(item.utterance.subtitle_text)
        audible_ms = max(end_ms - start_ms, len(chunks))
        weights = [
            max(_spoken_character_count(text), 1)
            for text in chunks
        ]
        total_weight = sum(weights)
        consumed = 0
        for text, weight in zip(chunks, weights, strict=True):
            chunk_start = start_ms + round(
                audible_ms * consumed / total_weight
            )
            consumed += weight
            chunk_end = start_ms + round(
                audible_ms * consumed / total_weight
            )
            cues.append(
                (
                    chunk_start,
                    min(max(chunk_end, chunk_start + 1), end_ms),
                    text,
                )
            )
    cues.sort(key=lambda value: (value[0], value[1]))
    blocks = [
        f"{index}\n{format_timestamp(start)} --> {format_timestamp(end)}\n{text}"
        for index, (start, end, text) in enumerate(cues, start=1)
    ]
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def _rolling_text_chunks(text: str, *, max_chars: int = 28) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    remaining = text
    safe = "，。！？；：,.!?;:"
    while len(remaining) > max_chars:
        window = remaining[:max_chars]
        candidates = [
            index + 1
            for index, character in enumerate(window)
            if character in safe and index + 1 >= max_chars // 2
        ]
        boundary = candidates[-1] if candidates else max_chars
        chunks.append(remaining[:boundary])
        remaining = remaining[boundary:]
    if remaining:
        chunks.append(remaining)
    return chunks


def _spoken_character_count(text: str) -> int:
    return sum(character.isalnum() for character in text)


def format_timestamp(value_ms: int) -> str:
    hours, remainder = divmod(max(value_ms, 0), 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"
