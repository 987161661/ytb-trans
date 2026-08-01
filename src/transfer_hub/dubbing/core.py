from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from .contracts import (
    PROTOCOL,
    QUALITY_GATE_VERSION,
    SEMANTIC_SEGMENTATION_VERSION,
    CueReconciliation,
    DubbingScript,
    DubbingUtterance,
    ScheduledUtterance,
    SourceAudioAnalysis,
    SourceTurn,
    SpeechValidation,
    SubtitleCue,
    normalize_spoken_text,
    stable_hash,
)


class DubbingTimingError(RuntimeError):
    pass


class DubbingScriptBuilder:
    """Build the single, character-conserving contract used by every provider."""

    _PUNCTUATED_FRAGMENT = re.compile(
        r".*?[，、。！？；：,.!?;:](?:[”’」』）)]*)|.+$",
        re.DOTALL,
    )
    _SENTENCE_END = re.compile(r"[。！？!?](?:[”’」』）)]*)\s*$")
    _SAFE_TTS_BOUNDARY = re.compile(
        r"[，、。！？；：,.!?;:](?:[”’」』）)]*)\s*$"
    )
    _NON_SPEECH_ANNOTATION = re.compile(
        r"^\s*(?:\[[^\]]+\]|【[^】]+】|\([^)]*\)|（[^）]*）)\s*$"
    )
    _INLINE_NON_SPEECH_ANNOTATION = re.compile(
        r"\[[^\]]+\]|【[^】]+】"
    )

    def __init__(
        self,
        *,
        min_utterance_ms: int = 4_000,
        max_chars: int = 80,
        max_utterance_ms: int = 12_000,
        max_join_gap_ms: int = 800,
        max_speaker_gap_ms: int = 3_000,
        max_boundary_intrusion_ms: int = 200,
        max_subtitle_boundary_drift_ms: int = 750,
        dominant_speaker_ratio: float = 0.60,
    ) -> None:
        self.min_utterance_ms = min(
            max(min_utterance_ms, 1),
            max_utterance_ms,
        )
        self.max_chars = max_chars
        self.max_utterance_ms = max_utterance_ms
        self.max_join_gap_ms = max_join_gap_ms
        self.max_speaker_gap_ms = max(max_speaker_gap_ms, 0)
        self.max_boundary_intrusion_ms = min(
            max(int(max_boundary_intrusion_ms), 0),
            200,
        )
        self.max_subtitle_boundary_drift_ms = max(
            int(max_subtitle_boundary_drift_ms),
            0,
        )
        self.dominant_speaker_ratio = min(
            max(float(dominant_speaker_ratio), 0.60),
            1.0,
        )

    def build(
        self,
        cues: Sequence[SubtitleCue],
        analysis: SourceAudioAnalysis,
        voice_cast: Mapping[str, Mapping[str, str]],
    ) -> DubbingScript:
        if analysis.speaker_limit_saturated:
            raise ValueError(
                "Sortformer speaker limit is saturated; manual review is required"
            )
        speaker_ids = {turn.speaker_id for turn in analysis.turns if turn.speaker_id}
        if len(speaker_ids) > analysis.speaker_limit:
            raise ValueError(
                f"speaker count {len(speaker_ids)} exceeds speaker limit "
                f"{analysis.speaker_limit}"
            )
        ordered_cues = sorted(cues, key=lambda cue: (cue.start_ms, cue.index))
        if not ordered_cues:
            raise ValueError("dubbing script requires at least one subtitle cue")

        prepared: list[
            tuple[SubtitleCue, SubtitleCue, list[SourceTurn], bool, bool]
        ] = []
        for position, cue in enumerate(ordered_cues):
            ownership_end_ms = cue.end_ms
            if position + 1 < len(ordered_cues):
                next_start_ms = ordered_cues[position + 1].start_ms
                if cue.start_ms < next_start_ms < cue.end_ms:
                    ownership_end_ms = next_start_ms
            ownership_cue = replace(
                cue,
                end_ms=max(ownership_end_ms, cue.start_ms + 1),
            )
            cue_turns = self._turns_for_cue(
                ownership_cue,
                analysis.turns,
            )
            cue_turns, boundary_aligned = (
                self._align_speaker_changes_to_subtitle_boundary(
                    ownership_cue,
                    cue_turns,
                    analysis.turns,
                )
            )
            used_nearest = False
            if not cue_turns:
                nearest = self._nearest_turn_for_cue(
                    ownership_cue,
                    analysis.turns,
                )
                if nearest is None:
                    raise ValueError(
                        f"subtitle cue {cue.index} has no local speaker turn"
                    )
                cue_turns = [nearest]
                used_nearest = True
            prepared.append(
                (
                    cue,
                    ownership_cue,
                    cue_turns,
                    used_nearest,
                    boundary_aligned,
                )
            )

        fragments: list[tuple[SubtitleCue, str, SourceTurn]] = []
        reconciliations: list[CueReconciliation] = []
        previous_speaker_id = ""
        for position, (
            cue,
            ownership_cue,
            cue_turns,
            used_nearest,
            boundary_aligned,
        ) in enumerate(prepared):
            coverage = self._speaker_coverage(cue_turns)
            selected_speaker_id = ""
            confidence = 1.0
            if used_nearest:
                resolved_turns = cue_turns
                mode = "nearest_turn"
                selected_speaker_id = cue_turns[0].speaker_id
                confidence = 0.5
            elif len(coverage) == 1:
                selected_speaker_id = cue_turns[0].speaker_id
                resolved_turns = [
                    self._aggregate_speaker_turn(
                        ownership_cue,
                        cue_turns,
                        selected_speaker_id,
                    )
                ]
                mode = (
                    "subtitle_boundary_alignment"
                    if boundary_aligned
                    else (
                        "rolling_overlap_trim"
                        if ownership_cue.end_ms < cue.end_ms
                        else "direct"
                    )
                )
            elif self._minor_speaker_coverage_ms(coverage) <= (
                self.max_boundary_intrusion_ms
            ):
                (
                    resolved_turn,
                    mode,
                    confidence,
                ) = self._reconcile_single_speaker(
                    ownership_cue,
                    cue_turns,
                    coverage,
                    previous_speaker_id=previous_speaker_id,
                    next_speaker_id="",
                )
                resolved_turns = [resolved_turn]
                selected_speaker_id = resolved_turn.speaker_id
            elif len(self._punctuated_fragments(cue.text)) >= len(cue_turns):
                resolved_turns = cue_turns
                mode = "punctuation_split"
            else:
                next_speaker_id = ""
                if position + 1 < len(prepared):
                    next_speaker_id = self._leading_speaker(
                        prepared[position + 1][2]
                    )
                (
                    resolved_turn,
                    mode,
                    confidence,
                ) = self._reconcile_single_speaker(
                    ownership_cue,
                    cue_turns,
                    coverage,
                    previous_speaker_id=previous_speaker_id,
                    next_speaker_id=next_speaker_id,
                )
                resolved_turns = [resolved_turn]
                selected_speaker_id = resolved_turn.speaker_id
            parts = self._split_for_turns(cue.text, resolved_turns)
            if len(parts) != len(resolved_turns):
                raise AssertionError("speaker-aware split produced an invalid part count")
            fragments.extend(
                (cue, text, turn)
                for text, turn in zip(parts, resolved_turns, strict=True)
            )
            reconciliations.append(
                CueReconciliation(
                    cue_id=cue.index,
                    display_start_ms=cue.start_ms,
                    display_end_ms=cue.end_ms,
                    ownership_start_ms=ownership_cue.start_ms,
                    ownership_end_ms=ownership_cue.end_ms,
                    mode=mode,
                    speaker_coverage_ms=coverage,
                    selected_speaker_id=selected_speaker_id,
                    confidence=round(confidence, 6),
                )
            )
            previous_speaker_id = resolved_turns[-1].speaker_id
        bounded_fragments = [
            (cue, sentence_text, sentence_turn)
            for cue, text, turn in fragments
            for bounded_text, bounded_turn in self._bound_fragment(
                text,
                turn,
            )
            for sentence_text, sentence_turn in self._split_sentence_fragments(
                bounded_text,
                bounded_turn,
            )
        ]

        utterances: list[DubbingUtterance] = []
        for cue, text, turn in bounded_fragments:
            assignment = voice_cast.get(turn.speaker_id)
            if not assignment:
                raise ValueError(
                    f"speaker {turn.speaker_id!r} has no substitute voice assignment"
                )
            item = self._make_utterance(
                len(utterances) + 1,
                cue,
                text,
                turn,
                assignment,
            )
            if utterances and self._can_join(utterances[-1], item):
                utterances[-1] = self._join(utterances[-1], item)
            elif utterances and self._unsafe_cross_cue_continuation(
                utterances[-1],
                item,
            ):
                if self._can_break_at_aligned_cue_boundary(
                    utterances[-1],
                    item,
                ):
                    utterances.append(item)
                else:
                    raise ValueError(
                        "semantic continuation cannot satisfy the utterance "
                        "limits at a safe semantic boundary"
                    )
            else:
                utterances.append(item)

        source_text = "".join(cue.text for cue in ordered_cues)
        output_text = "".join(item.spoken_text for item in utterances)
        if normalize_spoken_text(output_text) != normalize_spoken_text(source_text):
            raise ValueError("dubbing script violated exact character conservation")
        return DubbingScript(
            protocol=PROTOCOL,
            quality_gate_version=QUALITY_GATE_VERSION,
            semantic_segmentation_version=SEMANTIC_SEGMENTATION_VERSION,
            source_text_sha256=hashlib.sha256(
                normalize_spoken_text(source_text).encode("utf-8")
            ).hexdigest(),
            source_cue_count=len(ordered_cues),
            speaker_limit=analysis.speaker_limit,
            utterances=tuple(utterances),
            cue_reconciliations=tuple(reconciliations),
        )

    def coalesce_short_orphans(
        self,
        script: DubbingScript,
    ) -> DubbingScript:
        """Re-join micro utterances after the spoken-text plan is finalized."""
        utterances: list[DubbingUtterance] = []
        for item in script.utterances:
            if (
                utterances
                and self._is_short_orphan(item)
                and self._can_join(utterances[-1], item)
            ):
                utterances[-1] = self._join(utterances[-1], item)
            else:
                utterances.append(item)
        return replace(script, utterances=tuple(utterances))

    def _bound_fragment(
        self,
        text: str,
        turn: SourceTurn,
    ) -> list[tuple[str, SourceTurn]]:
        if (
            len(text) <= self.max_chars
            and turn.duration_ms <= self.max_utterance_ms
        ):
            return [(text, turn)]
        pieces = [
            match.group(0)
            for match in self._PUNCTUATED_FRAGMENT.finditer(text)
            if match.group(0)
        ]
        if len(pieces) < 2 or "".join(pieces) != text:
            pieces = self._hard_bound_pieces(text, turn)
        total_chars = max(len(text), 1)
        duration_ms = turn.duration_ms
        groups: list[tuple[str, int, int]] = []
        group = ""
        group_start_chars = 0
        consumed_chars = 0
        for piece in pieces:
            candidate = group + piece
            candidate_end_chars = consumed_chars + len(piece)
            candidate_start_ms = turn.start_ms + round(
                duration_ms * group_start_chars / total_chars
            )
            candidate_end_ms = turn.start_ms + round(
                duration_ms * candidate_end_chars / total_chars
            )
            exceeds = (
                len(candidate) > self.max_chars
                or candidate_end_ms - candidate_start_ms
                > self.max_utterance_ms
            )
            if exceeds and group:
                groups.append(
                    (group, group_start_chars, consumed_chars)
                )
                group = piece
                group_start_chars = consumed_chars
                candidate_start_ms = turn.start_ms + round(
                    duration_ms * group_start_chars / total_chars
                )
                candidate_end_ms = turn.start_ms + round(
                    duration_ms * candidate_end_chars / total_chars
                )
            else:
                group = candidate
            if (
                len(group) > self.max_chars
                or candidate_end_ms - candidate_start_ms
                > self.max_utterance_ms
            ):
                raise ValueError(
                    "a punctuation-delimited utterance exceeds the "
                    "80-character/12-second limit"
                )
            consumed_chars = candidate_end_chars
        if group:
            groups.append((group, group_start_chars, consumed_chars))
        if "".join(value for value, _, _ in groups) != text:
            raise AssertionError("bounded utterance split changed text")
        bounded: list[tuple[str, SourceTurn]] = []
        for value, start_chars, end_chars in groups:
            start_ms = turn.start_ms + round(
                duration_ms * start_chars / total_chars
            )
            end_ms = turn.start_ms + round(
                duration_ms * end_chars / total_chars
            )
            bounded.append(
                (
                    value,
                    replace(
                        turn,
                        start_ms=start_ms,
                        end_ms=max(end_ms, start_ms + 1),
                        events=tuple(
                            event
                            for event in turn.events
                            if event.start_ms < end_ms
                            and event.end_ms > start_ms
                        ),
                    ),
                )
            )
        return bounded

    def _hard_bound_pieces(
        self,
        text: str,
        turn: SourceTurn,
    ) -> list[str]:
        """Conservatively split an over-limit fragment without punctuation."""
        total_chars = len(text)
        if total_chars == 0:
            return []
        duration_ms = turn.duration_ms
        pieces: list[str] = []
        start_chars = 0
        while start_chars < total_chars:
            end_chars = min(start_chars + self.max_chars, total_chars)
            while end_chars > start_chars:
                start_ms = round(duration_ms * start_chars / total_chars)
                end_ms = round(duration_ms * end_chars / total_chars)
                if end_ms - start_ms <= self.max_utterance_ms:
                    break
                end_chars -= 1
            if end_chars == start_chars:
                raise ValueError(
                    "utterance cannot satisfy the character/time limits "
                    "without changing its text"
                )
            if end_chars < total_chars:
                end_chars = self._safe_hard_boundary(
                    text,
                    start_chars,
                    end_chars,
                )
            pieces.append(text[start_chars:end_chars])
            start_chars = end_chars
        if "".join(pieces) != text:
            raise AssertionError("hard-bounded utterance split changed text")
        return pieces

    def _split_sentence_fragments(
        self,
        text: str,
        turn: SourceTurn,
    ) -> list[tuple[str, SourceTurn]]:
        """Expose sentence endings before cross-cue joins choose TTS boundaries."""
        coarse: list[str] = []
        cursor = 0
        for match in self._INLINE_NON_SPEECH_ANNOTATION.finditer(text):
            if match.start() > cursor:
                coarse.append(text[cursor : match.start()])
            coarse.append(match.group(0))
            cursor = match.end()
        if cursor < len(text):
            coarse.append(text[cursor:])
        if not coarse:
            coarse = [text]
        pieces: list[str] = []
        for value in coarse:
            if self._NON_SPEECH_ANNOTATION.fullmatch(value):
                pieces.append(value)
                continue
            pieces.extend(
                match.group(0)
                for match in self._PUNCTUATED_FRAGMENT.finditer(value)
                if match.group(0)
            )
        if len(pieces) < 2 or "".join(pieces) != text:
            return [(text, turn)]
        total_chars = max(len(text), 1)
        duration_ms = turn.duration_ms
        fragments: list[tuple[str, SourceTurn]] = []
        consumed_chars = 0
        for piece in pieces:
            start_chars = consumed_chars
            consumed_chars += len(piece)
            start_ms = turn.start_ms + round(
                duration_ms * start_chars / total_chars
            )
            end_ms = turn.start_ms + round(
                duration_ms * consumed_chars / total_chars
            )
            fragments.append(
                (
                    piece,
                    replace(
                        turn,
                        start_ms=start_ms,
                        end_ms=max(end_ms, start_ms + 1),
                        events=tuple(
                            event
                            for event in turn.events
                            if event.start_ms < end_ms
                            and event.end_ms > start_ms
                        ),
                    ),
                )
            )
        return fragments

    def _safe_hard_boundary(
        self,
        text: str,
        start_chars: int,
        proposed_end_chars: int,
    ) -> int:
        for boundary in range(proposed_end_chars, start_chars, -1):
            left = text[boundary - 1]
            right = text[boundary]
            if (
                left.isspace()
                or right.isspace()
                or self._SAFE_TTS_BOUNDARY.search(text[start_chars:boundary])
                or left == right
                or self._character_group(left) != self._character_group(right)
            ):
                return boundary
        raise ValueError(
            "utterance exceeds its character/time limit without a safe "
            "semantic boundary; refusing a possible word-internal split"
        )

    @staticmethod
    def _character_group(value: str) -> str:
        if "\u4e00" <= value <= "\u9fff":
            return "han"
        if value.isalpha():
            return "alpha"
        if value.isdigit():
            return "digit"
        return "other"

    @staticmethod
    def _turns_for_cue(
        cue: SubtitleCue, turns: Sequence[SourceTurn]
    ) -> list[SourceTurn]:
        clipped = sorted(
            (
                replace(
                    turn,
                    start_ms=max(cue.start_ms, turn.start_ms),
                    end_ms=min(cue.end_ms, turn.end_ms),
                )
                for turn in turns
                if turn.end_ms > cue.start_ms and turn.start_ms < cue.end_ms
            ),
            key=lambda turn: (turn.start_ms, turn.end_ms, turn.speaker_id),
        )
        selected: list[SourceTurn] = []
        for turn in clipped:
            if turn.end_ms <= turn.start_ms:
                continue
            if (
                selected
                and selected[-1].speaker_id == turn.speaker_id
                and turn.start_ms <= selected[-1].end_ms
            ):
                previous = selected[-1]
                previous_weight = max(previous.duration_ms, 1)
                current_weight = max(turn.duration_ms, 1)
                weight = previous_weight + current_weight
                selected[-1] = replace(
                    previous,
                    end_ms=max(previous.end_ms, turn.end_ms),
                    overlap=previous.overlap or turn.overlap,
                    speech_rate=(
                        previous.speech_rate * previous_weight
                        + turn.speech_rate * current_weight
                    )
                    / weight,
                    pause_ms=max(previous.pause_ms, turn.pause_ms),
                    energy=(
                        previous.energy * previous_weight
                        + turn.energy * current_weight
                    )
                    / weight,
                    relative_pitch=(
                        previous.relative_pitch * previous_weight
                        + turn.relative_pitch * current_weight
                    )
                    / weight,
                    emotion=(
                        turn.emotion
                        if current_weight > previous_weight
                        else previous.emotion
                    ),
                    events=previous.events + turn.events,
                )
            else:
                selected.append(turn)
        return selected

    def _align_speaker_changes_to_subtitle_boundary(
        self,
        cue: SubtitleCue,
        cue_turns: Sequence[SourceTurn],
        source_turns: Sequence[SourceTurn],
    ) -> tuple[list[SourceTurn], bool]:
        """Snap small diarization/subtitle boundary drift to the cue edge.

        A speaker turn which only clips the edge of a subtitle cue, but
        continues on the far side of that cue boundary, belongs to the
        adjacent subtitle cue. Keeping the clipped sliver would falsely turn
        one subtitle block into multi-speaker dialogue.
        """
        aligned = list(cue_turns)
        changed = False
        if len(aligned) < 2 or self.max_subtitle_boundary_drift_ms <= 0:
            return aligned, changed

        leading = aligned[0]
        if (
            leading.speaker_id != aligned[1].speaker_id
            and leading.duration_ms <= self.max_subtitle_boundary_drift_ms
            and any(
                turn.speaker_id == leading.speaker_id
                and turn.start_ms < cue.start_ms
                and turn.end_ms == leading.end_ms
                for turn in source_turns
            )
        ):
            aligned.pop(0)
            changed = True

        if len(aligned) >= 2:
            trailing = aligned[-1]
            if (
                trailing.speaker_id != aligned[-2].speaker_id
                and trailing.duration_ms
                <= self.max_subtitle_boundary_drift_ms
                and any(
                    turn.speaker_id == trailing.speaker_id
                    and turn.start_ms == trailing.start_ms
                    and turn.end_ms > cue.end_ms
                    for turn in source_turns
                )
            ):
                aligned.pop()
                changed = True

        return aligned, changed

    @staticmethod
    def _speaker_coverage(
        turns: Sequence[SourceTurn],
    ) -> dict[str, int]:
        coverage: dict[str, int] = defaultdict(int)
        for turn in turns:
            coverage[turn.speaker_id] += turn.duration_ms
        return dict(sorted(coverage.items()))

    @staticmethod
    def _minor_speaker_coverage_ms(
        coverage: Mapping[str, int],
    ) -> int:
        if len(coverage) <= 1:
            return 0
        values = tuple(coverage.values())
        return sum(values) - max(values)

    @staticmethod
    def _leading_speaker(turns: Sequence[SourceTurn]) -> str:
        if not turns:
            return ""
        return min(
            turns,
            key=lambda turn: (
                turn.start_ms,
                -turn.duration_ms,
                turn.speaker_id,
            ),
        ).speaker_id

    def _reconcile_single_speaker(
        self,
        cue: SubtitleCue,
        turns: Sequence[SourceTurn],
        coverage: Mapping[str, int],
        *,
        previous_speaker_id: str,
        next_speaker_id: str,
    ) -> tuple[SourceTurn, str, float]:
        speaker_sequence = tuple(turn.speaker_id for turn in turns)
        ranked = sorted(
            coverage.items(),
            key=lambda item: (-item[1], item[0]),
        )
        total_ms = max(sum(value for _, value in ranked), 1)
        dominant_speaker_id, dominant_ms = ranked[0]
        dominant_ratio = dominant_ms / total_ms
        intrusion_ms = total_ms - dominant_ms
        repeated_speaker = len(set(speaker_sequence)) < len(speaker_sequence)
        micro_turn_limit_ms = self.max_boundary_intrusion_ms
        micro_turn_total_limit_ms = micro_turn_limit_ms * 2
        repeated_micro_turn_jitter = (
            repeated_speaker
            and intrusion_ms <= micro_turn_total_limit_ms
            and all(
                turn.duration_ms <= micro_turn_limit_ms
                for turn in turns
                if turn.speaker_id != dominant_speaker_id
            )
        )
        if repeated_speaker and not repeated_micro_turn_jitter:
            raise ValueError(
                "repeated speaker interjection remains ambiguous after "
                "automatic cue reconciliation"
            )
        if intrusion_ms <= self.max_boundary_intrusion_ms:
            return (
                self._aggregate_speaker_turn(
                    cue,
                    turns,
                    dominant_speaker_id,
                ),
                "boundary_intrusion",
                dominant_ratio,
            )
        if dominant_ratio >= self.dominant_speaker_ratio:
            return (
                self._aggregate_speaker_turn(
                    cue,
                    turns,
                    dominant_speaker_id,
                ),
                "dominant_overlap",
                dominant_ratio,
            )
        leading_speaker_id = self._leading_speaker(turns)
        previous_coverage = coverage.get(previous_speaker_id, 0)
        if (
            previous_speaker_id
            and previous_speaker_id == leading_speaker_id
            and next_speaker_id
            and next_speaker_id != previous_speaker_id
            and previous_coverage / total_ms >= 0.40
        ):
            return (
                self._aggregate_speaker_turn(
                    cue,
                    turns,
                    previous_speaker_id,
                ),
                "boundary_continuity",
                previous_coverage / total_ms,
            )
        raise ValueError(
            "speaker change cannot be represented at a punctuation boundary "
            "and remains ambiguous after automatic cue reconciliation"
        )

    @staticmethod
    def _aggregate_speaker_turn(
        cue: SubtitleCue,
        turns: Sequence[SourceTurn],
        speaker_id: str,
    ) -> SourceTurn:
        selected = [
            turn for turn in turns if turn.speaker_id == speaker_id
        ]
        if not selected:
            raise AssertionError(
                f"reconciliation selected missing speaker {speaker_id!r}"
            )
        weights = [max(turn.duration_ms, 1) for turn in selected]
        total = sum(weights)
        emotion_turn = max(
            zip(selected, weights, strict=True),
            key=lambda item: item[1],
        )[0]
        return SourceTurn(
            speaker_id=speaker_id,
            start_ms=cue.start_ms,
            end_ms=cue.end_ms,
            overlap=any(turn.overlap for turn in selected),
            speech_rate=sum(
                turn.speech_rate * weight
                for turn, weight in zip(selected, weights, strict=True)
            )
            / total,
            pause_ms=max(turn.pause_ms for turn in selected),
            energy=sum(
                turn.energy * weight
                for turn, weight in zip(selected, weights, strict=True)
            )
            / total,
            relative_pitch=sum(
                turn.relative_pitch * weight
                for turn, weight in zip(selected, weights, strict=True)
            )
            / total,
            emotion=emotion_turn.emotion,
            events=tuple(
                event
                for turn in selected
                for event in turn.events
                if event.start_ms < cue.end_ms
                and event.end_ms > cue.start_ms
            ),
        )

    def _nearest_turn_for_cue(
        self,
        cue: SubtitleCue,
        turns: Sequence[SourceTurn],
    ) -> SourceTurn | None:
        candidates: list[tuple[int, SourceTurn]] = []
        for turn in turns:
            if turn.end_ms <= cue.start_ms:
                gap_ms = cue.start_ms - turn.end_ms
            elif turn.start_ms >= cue.end_ms:
                gap_ms = turn.start_ms - cue.end_ms
            else:
                gap_ms = 0
            if gap_ms <= self.max_speaker_gap_ms:
                candidates.append((gap_ms, turn))
        if not candidates:
            return None
        candidates.sort(
            key=lambda item: (
                item[0],
                abs(
                    (item[1].start_ms + item[1].end_ms)
                    - (cue.start_ms + cue.end_ms)
                ),
                item[1].start_ms,
                item[1].speaker_id,
            )
        )
        best_gap = candidates[0][0]
        tied_speakers = {
            turn.speaker_id
            for gap, turn in candidates
            if gap == best_gap
        }
        if len(tied_speakers) > 1:
            raise ValueError(
                f"subtitle cue {cue.index} is equally close to multiple speakers"
            )
        return replace(
            candidates[0][1],
            start_ms=cue.start_ms,
            end_ms=cue.end_ms,
            overlap=False,
            events=(),
        )

    def _split_for_turns(
        self, text: str, turns: Sequence[SourceTurn]
    ) -> list[str]:
        if len(turns) == 1:
            return [text]
        fragments = self._punctuated_fragments(text)
        if len(fragments) < len(turns):
            raise ValueError(
                "speaker change cannot be represented at a punctuation boundary "
                "without changing subtitle characters"
            )
        if len(fragments) == len(turns):
            return fragments
        result = self._allocate_punctuation_fragments(fragments, turns)
        if "".join(result) != text:
            raise AssertionError("punctuation split changed subtitle text")
        return result

    @staticmethod
    def _allocate_punctuation_fragments(
        fragments: Sequence[str],
        turns: Sequence[SourceTurn],
    ) -> list[str]:
        """Partition ordered fragments without ever starving a speaker turn."""
        fragment_count = len(fragments)
        turn_count = len(turns)
        if fragment_count < turn_count:
            raise ValueError(
                "speaker change cannot be represented at a punctuation boundary"
            )

        cumulative_chars = [0]
        for fragment in fragments:
            cumulative_chars.append(cumulative_chars[-1] + len(fragment))
        cumulative_duration = [0]
        for turn in turns:
            cumulative_duration.append(
                cumulative_duration[-1] + max(turn.duration_ms, 1)
            )
        total_chars = max(cumulative_chars[-1], 1)
        total_duration = max(cumulative_duration[-1], 1)

        states: dict[tuple[int, int], tuple[float, tuple[int, ...]]] = {
            (0, 0): (0.0, ())
        }
        for group_count in range(1, turn_count):
            for fragment_end in range(
                group_count,
                fragment_count - (turn_count - group_count) + 1,
            ):
                best: tuple[float, tuple[int, ...]] | None = None
                boundary_cost = abs(
                    cumulative_chars[fragment_end] / total_chars
                    - cumulative_duration[group_count] / total_duration
                )
                for previous_end in range(group_count - 1, fragment_end):
                    previous = states.get(
                        (group_count - 1, previous_end)
                    )
                    if previous is None:
                        continue
                    candidate = (
                        previous[0] + boundary_cost,
                        previous[1] + (fragment_end,),
                    )
                    if best is None or candidate < best:
                        best = candidate
                if best is not None:
                    states[(group_count, fragment_end)] = best

        if turn_count == 1:
            boundaries: tuple[int, ...] = ()
        else:
            candidates = [
                value
                for (groups, _), value in states.items()
                if groups == turn_count - 1
            ]
            if not candidates:
                raise ValueError(
                    "speaker change cannot be represented at a punctuation "
                    "boundary"
                )
            boundaries = min(candidates)[1]
        offsets = (0, *boundaries, fragment_count)
        return [
            "".join(fragments[offsets[index] : offsets[index + 1]])
            for index in range(turn_count)
        ]

    def _punctuated_fragments(self, text: str) -> list[str]:
        return [
            match.group(0)
            for match in self._PUNCTUATED_FRAGMENT.finditer(text)
            if match.group(0)
        ]

    @staticmethod
    def _make_utterance(
        index: int,
        cue: SubtitleCue,
        text: str,
        turn: SourceTurn,
        assignment: Mapping[str, str],
    ) -> DubbingUtterance:
        start_ms = max(cue.start_ms, turn.start_ms)
        end_ms = min(cue.end_ms, turn.end_ms)
        if end_ms <= start_ms:
            start_ms, end_ms = cue.start_ms, cue.end_ms
        sound_tags = tuple(
            event.event_type
            for event in turn.events
            if event.contains_english
        )
        payload = {
            "protocol": PROTOCOL,
            "cue_ids": [cue.index],
            "speaker_id": turn.speaker_id,
            "spoken_text": text,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "prosody": {
                "speech_rate": turn.speech_rate,
                "energy": turn.energy,
                "relative_pitch": turn.relative_pitch,
                "emotion": turn.emotion,
                "pause_ms": turn.pause_ms,
            },
            "voice": dict(assignment),
            "quality_gate_version": QUALITY_GATE_VERSION,
        }
        return DubbingUtterance(
            utterance_id=f"utt-{index:05d}",
            cue_ids=(cue.index,),
            speaker_id=turn.speaker_id,
            role=str(assignment["role"]),
            spoken_text=text,
            subtitle_text=text,
            original_start_ms=start_ms,
            original_end_ms=end_ms,
            elastic_start_ms=start_ms,
            elastic_end_ms=end_ms,
            emotion=turn.emotion,
            speech_rate=turn.speech_rate,
            energy=turn.energy,
            relative_pitch=turn.relative_pitch,
            pause_ms=turn.pause_ms,
            cloud_voice_id=str(assignment["cloud_voice_id"]),
            local_voice_ref=str(assignment["local_voice_ref"]),
            sound_tags=sound_tags,
            source_overlap=turn.overlap,
            input_hash=stable_hash(payload),
        )

    def _can_join(
        self, previous: DubbingUtterance, current: DubbingUtterance
    ) -> bool:
        return (
            previous.speaker_id == current.speaker_id
            and previous.source_overlap == current.source_overlap
            and not self._NON_SPEECH_ANNOTATION.fullmatch(
                previous.spoken_text
            )
            and not self._NON_SPEECH_ANNOTATION.fullmatch(
                current.spoken_text
            )
            and (
                not self._SAFE_TTS_BOUNDARY.search(previous.spoken_text)
                or self._SAFE_TTS_BOUNDARY.search(current.spoken_text)
                or self._is_short_orphan(current)
            )
            and (
                not self._SENTENCE_END.search(previous.spoken_text)
                or (
                    previous.original_end_ms - previous.original_start_ms
                    < self.min_utterance_ms
                    and self._SENTENCE_END.search(current.spoken_text)
                )
                or self._is_short_orphan(current)
            )
            and current.original_start_ms - previous.original_end_ms
            <= (
                self.max_join_gap_ms
                if self._SAFE_TTS_BOUNDARY.search(previous.spoken_text)
                else self.max_speaker_gap_ms + self.max_boundary_intrusion_ms
            )
            and current.original_end_ms - previous.original_start_ms
            <= self.max_utterance_ms
            and len(previous.spoken_text) + len(current.spoken_text)
            <= self.max_chars
        )

    def _is_short_orphan(self, utterance: DubbingUtterance) -> bool:
        return (
            utterance.original_end_ms - utterance.original_start_ms <= 500
            and len(normalize_spoken_text(utterance.spoken_text)) <= 8
        )

    def _unsafe_cross_cue_continuation(
        self,
        previous: DubbingUtterance,
        current: DubbingUtterance,
    ) -> bool:
        return (
            previous.cue_ids[-1] != current.cue_ids[0]
            and previous.speaker_id == current.speaker_id
            and previous.source_overlap == current.source_overlap
            and not self._NON_SPEECH_ANNOTATION.fullmatch(
                previous.spoken_text
            )
            and not self._NON_SPEECH_ANNOTATION.fullmatch(
                current.spoken_text
            )
            and not self._SAFE_TTS_BOUNDARY.search(previous.spoken_text)
        )

    def _can_break_at_aligned_cue_boundary(
        self,
        previous: DubbingUtterance,
        current: DubbingUtterance,
    ) -> bool:
        combined_over_limit = (
            current.original_end_ms - previous.original_start_ms
            > self.max_utterance_ms
            or len(previous.spoken_text) + len(current.spoken_text)
            > self.max_chars
        )
        return (
            combined_over_limit
            and len(previous.cue_ids) >= 2
            and previous.original_end_ms - previous.original_start_ms
            >= self.min_utterance_ms
            and current.original_start_ms - previous.original_end_ms
            <= self.max_speaker_gap_ms + self.max_boundary_intrusion_ms
        )

    @staticmethod
    def _join(
        previous: DubbingUtterance, current: DubbingUtterance
    ) -> DubbingUtterance:
        text = previous.spoken_text + current.spoken_text
        cue_ids = previous.cue_ids + tuple(
            cue_id
            for cue_id in current.cue_ids
            if cue_id not in previous.cue_ids
        )
        payload = {
            "protocol": PROTOCOL,
            "cue_ids": list(cue_ids),
            "speaker_id": previous.speaker_id,
            "spoken_text": text,
            "start_ms": previous.original_start_ms,
            "end_ms": current.original_end_ms,
            "voice_id": previous.cloud_voice_id,
            "local_voice_ref": previous.local_voice_ref,
            "quality_gate_version": QUALITY_GATE_VERSION,
        }
        previous_weight = max(
            previous.original_end_ms - previous.original_start_ms,
            1,
        )
        current_weight = max(
            current.original_end_ms - current.original_start_ms,
            1,
        )
        weight_total = previous_weight + current_weight
        return replace(
            previous,
            cue_ids=cue_ids,
            spoken_text=text,
            subtitle_text=previous.subtitle_text + current.subtitle_text,
            original_end_ms=current.original_end_ms,
            elastic_end_ms=current.elastic_end_ms,
            speech_rate=(
                previous.speech_rate * previous_weight
                + current.speech_rate * current_weight
            )
            / weight_total,
            energy=(
                previous.energy * previous_weight + current.energy * current_weight
            )
            / weight_total,
            relative_pitch=(
                previous.relative_pitch * previous_weight
                + current.relative_pitch * current_weight
            )
            / weight_total,
            pause_ms=max(previous.pause_ms, current.pause_ms),
            sound_tags=previous.sound_tags + current.sound_tags,
            input_hash=stable_hash(payload),
        )


class VoiceCaster:
    """Assign non-biometric substitute voices and persist only creator voice IDs."""

    def __init__(
        self,
        *,
        cloud_voice_pool: Sequence[str],
        local_voice_refs: Sequence[str],
        registry_path: Path,
    ) -> None:
        if len(cloud_voice_pool) < 4 or len(local_voice_refs) < 4:
            raise ValueError("voice casting requires four cloud and local voices")
        if len(cloud_voice_pool) != len(local_voice_refs):
            raise ValueError(
                "cloud voices and synthetic local references must be "
                "one-to-one acoustic pairs"
            )
        self.cloud_voice_pool = tuple(cloud_voice_pool)
        self.local_voice_refs = tuple(local_voice_refs)
        self.local_voice_by_cloud = dict(
            zip(self.cloud_voice_pool, self.local_voice_refs, strict=True)
        )
        self.registry_path = registry_path

    def cast(
        self, turns: Sequence[SourceTurn], *, creator_id: str
    ) -> dict[str, dict[str, str]]:
        durations: dict[str, int] = defaultdict(int)
        pitch_weighted: dict[str, float] = defaultdict(float)
        energy_weighted: dict[str, float] = defaultdict(float)
        first_seen: dict[str, int] = {}
        for turn in turns:
            durations[turn.speaker_id] += turn.duration_ms
            pitch_weighted[turn.speaker_id] += (
                turn.relative_pitch * turn.duration_ms
            )
            energy_weighted[turn.speaker_id] += (
                turn.energy * turn.duration_ms
            )
            first_seen[turn.speaker_id] = min(
                first_seen.get(turn.speaker_id, turn.start_ms),
                turn.start_ms,
            )
        if not durations:
            raise ValueError("voice casting requires at least one speaker turn")
        if len(durations) > 4:
            raise ValueError("voice casting supports at most four speakers")
        host = max(durations, key=lambda key: (durations[key], -first_seen[key]))
        registry = self._load_registry()
        saved = str(registry["creators"].get(creator_id) or "")
        if saved in self.cloud_voice_pool:
            host_voice = saved
        else:
            mean_pitch = pitch_weighted[host] / max(durations[host], 1)
            mean_energy = energy_weighted[host] / max(durations[host], 1)
            pitch_bucket = "high" if mean_pitch >= 0.15 else "low"
            energy_bucket = "strong" if mean_energy >= 0.6 else "soft"
            host_candidates = self._range_candidates(
                self.cloud_voice_pool,
                mean_pitch,
            )
            digest = hashlib.sha256(
                f"{creator_id}:{pitch_bucket}:{energy_bucket}".encode("utf-8")
            ).digest()
            host_voice = host_candidates[
                int.from_bytes(digest[:2], "big") % len(host_candidates)
            ]
            registry["creators"][creator_id] = host_voice
            self._write_registry(registry)

        ordered_guests = sorted(
            (speaker for speaker in durations if speaker != host),
            key=lambda speaker: (first_seen[speaker], speaker),
        )
        available_cloud = [
            voice for voice in self.cloud_voice_pool if voice != host_voice
        ]
        cast: dict[str, dict[str, str]] = {
            host: {
                "role": "host",
                "cloud_voice_id": host_voice,
                "local_voice_ref": self.local_voice_by_cloud[host_voice],
            }
        }
        for index, speaker in enumerate(ordered_guests, start=1):
            mean_pitch = pitch_weighted[speaker] / max(
                durations[speaker],
                1,
            )
            mean_energy = energy_weighted[speaker] / max(
                durations[speaker],
                1,
            )
            candidates = self._range_candidates(
                available_cloud,
                mean_pitch,
            )
            acoustic_key = (
                f"{speaker}:{'high' if mean_pitch >= 0.15 else 'low'}:"
                f"{'strong' if mean_energy >= 0.6 else 'soft'}"
            )
            digest = hashlib.sha256(acoustic_key.encode("utf-8")).digest()
            selected_voice = candidates[
                int.from_bytes(digest[:2], "big") % len(candidates)
            ]
            available_cloud.remove(selected_voice)
            cast[speaker] = {
                "role": f"guest_{index}",
                "cloud_voice_id": selected_voice,
                "local_voice_ref": self.local_voice_by_cloud[selected_voice],
            }
        return cast

    @staticmethod
    def _range_candidates(
        voices: Sequence[str],
        relative_pitch: float,
    ) -> tuple[str, ...]:
        high_markers = ("female", "woman", "girl", "女", "shaonv", "yujie")
        low_markers = ("male", "man", "boy", "男")
        markers = high_markers if relative_pitch >= 0.15 else low_markers
        matched = tuple(
            voice
            for voice in voices
            if any(marker in voice.casefold() for marker in markers)
        )
        return matched or tuple(voices)

    def _load_registry(self) -> dict[str, Any]:
        if not self.registry_path.is_file():
            return {"protocol": PROTOCOL, "creators": {}}
        try:
            payload = json.loads(self.registry_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"protocol": PROTOCOL, "creators": {}}
        creators = payload.get("creators")
        if not isinstance(creators, dict):
            creators = {}
        return {"protocol": PROTOCOL, "creators": creators}

    def _write_registry(self, payload: Mapping[str, Any]) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.registry_path.with_suffix(
            self.registry_path.suffix + ".part"
        )
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.registry_path)


class DubbingScheduler:
    """Place complete speech without cropping across same-speaker visual cuts."""

    def __init__(
        self,
        *,
        max_drift_ms: int = 3000,
        tempo_min: float = 0.97,
        tempo_max: float = 1.03,
        max_continuation_gap_ms: int = 350,
        max_head_advance_ms: int = 5_000,
    ) -> None:
        if not 0 < tempo_min <= 1.0 <= tempo_max:
            raise ValueError("tempo range must contain 1.0")
        self.max_drift_ms = max_drift_ms
        self.tempo_min = tempo_min
        self.tempo_max = tempo_max
        self.max_continuation_gap_ms = max(
            int(max_continuation_gap_ms),
            0,
        )
        # Must stay aligned with validate_timeline_alignment's
        # max_segment_advance_ms so a fully-compressed continuation can never
        # be rejected for moving too far ahead of the original subtitle.
        self.max_head_advance_ms = max(int(max_head_advance_ms), 0)

    def schedule(
        self,
        utterances: Sequence[DubbingUtterance],
        audio_durations_ms: Sequence[int],
        *,
        video_duration_ms: int,
        continuation_gap_limits_ms: Sequence[int] | None = None,
    ) -> list[ScheduledUtterance]:
        if len(utterances) != len(audio_durations_ms):
            raise ValueError("every utterance must have one measured audio duration")
        if (
            continuation_gap_limits_ms is not None
            and len(continuation_gap_limits_ms) != len(utterances)
        ):
            raise ValueError(
                "every utterance must have one continuation gap limit"
            )
        scheduled: list[ScheduledUtterance] = []
        for index, (utterance, duration_ms) in enumerate(
            zip(utterances, audio_durations_ms, strict=True)
        ):
            if duration_ms <= 0:
                raise ValueError(f"{utterance.utterance_id} has empty audio")
            start_ms = utterance.original_start_ms
            if scheduled:
                previous = scheduled[-1]
                same_speaker_continuation = (
                    previous.utterance.speaker_id == utterance.speaker_id
                    and utterance.continues_previous
                )
                original_overlap = (
                    utterance.original_start_ms
                    < previous.utterance.original_end_ms
                )
                overlap_allowed = (
                    original_overlap
                    and utterance.source_overlap
                    and previous.utterance.source_overlap
                )
                if same_speaker_continuation:
                    continuation_gap_ms = self.max_continuation_gap_ms
                    if continuation_gap_limits_ms is not None:
                        continuation_gap_ms = max(
                            int(continuation_gap_limits_ms[index]),
                            0,
                        )
                    start_ms = max(
                        previous.end_ms,
                        utterance.original_start_ms
                        - self.max_head_advance_ms,
                        min(
                            utterance.original_start_ms,
                            previous.end_ms + continuation_gap_ms,
                        ),
                    )
                elif previous.end_ms > start_ms and not overlap_allowed:
                    if previous.utterance.speaker_id != utterance.speaker_id:
                        raise DubbingTimingError(
                            f"{previous.utterance.utterance_id} crosses a "
                            "different-speaker boundary"
                        )
                    start_ms = previous.end_ms
            next_utterance = (
                utterances[index + 1]
                if index + 1 < len(utterances)
                else None
            )
            hard_end_ms = min(
                video_duration_ms,
                utterance.original_end_ms + self.max_drift_ms,
            )
            limit_reason = "maximum drift or video end"
            if (
                next_utterance is not None
                and next_utterance.speaker_id != utterance.speaker_id
            ):
                source_overlap_allowed = (
                    utterance.source_overlap
                    and next_utterance.source_overlap
                    and next_utterance.original_start_ms
                    < utterance.original_end_ms
                )
                if source_overlap_allowed:
                    hard_end_ms = min(
                        hard_end_ms,
                        utterance.original_end_ms,
                        next_utterance.original_end_ms,
                    )
                    limit_reason = "source overlap window"
                else:
                    hard_end_ms = min(
                        hard_end_ms,
                        next_utterance.original_start_ms,
                    )
                    limit_reason = "different-speaker boundary"
            available_ms = hard_end_ms - start_ms
            tempo = 1.0
            adjusted_duration_ms = int(duration_ms)
            if (
                utterance.continues_previous
                and self.tempo_min < 1.0
                and start_ms < utterance.original_start_ms
                and adjusted_duration_ms < available_ms
            ):
                slowed_duration_ms = min(
                    # Rounding up can make duration / slowed_duration dip
                    # fractionally below the configured minimum tempo, which
                    # the track assembler correctly rejects.  Positive
                    # durations allow integer truncation to provide floor.
                    int(duration_ms / self.tempo_min),
                    available_ms,
                )
                if slowed_duration_ms > adjusted_duration_ms:
                    adjusted_duration_ms = slowed_duration_ms
                    tempo = duration_ms / slowed_duration_ms
            if adjusted_duration_ms > available_ms:
                required_tempo = (
                    adjusted_duration_ms / available_ms
                    if available_ms > 0
                    else float("inf")
                )
                if required_tempo <= self.tempo_max:
                    tempo = max(required_tempo, 1.0)
                    adjusted_duration_ms = min(
                        round(duration_ms / tempo),
                        available_ms,
                    )
                elif start_ms > utterance.original_start_ms:
                    recovered = self._recover_same_speaker_drift(
                        scheduled,
                        utterances,
                        audio_durations_ms,
                        current_index=index,
                        video_duration_ms=video_duration_ms,
                    )
                    if recovered is not None:
                        scheduled = recovered
                        continue
                elif limit_reason == "source overlap window":
                    raise DubbingTimingError(
                        f"{utterance.utterance_id} exceeds the source overlap window"
                    )
                elif limit_reason == "different-speaker boundary":
                    raise DubbingTimingError(
                        f"{utterance.utterance_id} crosses a "
                        "different-speaker boundary"
                    )
                elif hard_end_ms >= video_duration_ms:
                    raise DubbingTimingError(
                        f"{utterance.utterance_id} crosses the video end"
                    )
                else:
                    raise DubbingTimingError(
                        f"{utterance.utterance_id} exceeds maximum drift "
                        f"{self.max_drift_ms}ms"
                    )
            end_ms = start_ms + adjusted_duration_ms
            drift_ms = max(0, end_ms - utterance.original_end_ms)
            if drift_ms > self.max_drift_ms:
                raise DubbingTimingError(
                    f"{utterance.utterance_id} exceeds maximum drift "
                    f"{self.max_drift_ms}ms"
                )
            if end_ms > video_duration_ms:
                raise DubbingTimingError(
                    f"{utterance.utterance_id} crosses the video end"
                )
            scheduled.append(
                ScheduledUtterance(
                    utterance=utterance,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    drift_ms=drift_ms,
                    tempo=tempo,
                )
            )
        return scheduled

    def _recover_same_speaker_drift(
        self,
        scheduled: list[ScheduledUtterance],
        utterances: Sequence[DubbingUtterance],
        audio_durations_ms: Sequence[int],
        *,
        current_index: int,
        video_duration_ms: int,
    ) -> list[ScheduledUtterance] | None:
        """Reclaim accumulated drift without changing or dropping spoken text."""

        speaker_id = utterances[current_index].speaker_id
        earliest = current_index
        while (
            earliest > 0
            and utterances[earliest - 1].speaker_id == speaker_id
        ):
            earliest -= 1
        for block_start in range(current_index - 1, earliest - 1, -1):
            prefix = scheduled[:block_start]
            block_utterances = utterances[block_start : current_index + 1]
            block_durations = audio_durations_ms[
                block_start : current_index + 1
            ]
            at_max = self._schedule_uniform_tempo_block(
                prefix,
                block_utterances,
                block_durations,
                global_start=block_start,
                all_utterances=utterances,
                video_duration_ms=video_duration_ms,
                tempo=self.tempo_max,
            )
            if at_max is None:
                continue
            low = 1.0
            high = self.tempo_max
            best = at_max
            for _ in range(24):
                candidate = (low + high) / 2
                result = self._schedule_uniform_tempo_block(
                    prefix,
                    block_utterances,
                    block_durations,
                    global_start=block_start,
                    all_utterances=utterances,
                    video_duration_ms=video_duration_ms,
                    tempo=candidate,
                )
                if result is None:
                    low = candidate
                else:
                    high = candidate
                    best = result
            return prefix + best
        return None

    def _schedule_uniform_tempo_block(
        self,
        prefix: Sequence[ScheduledUtterance],
        block_utterances: Sequence[DubbingUtterance],
        block_durations: Sequence[int],
        *,
        global_start: int,
        all_utterances: Sequence[DubbingUtterance],
        video_duration_ms: int,
        tempo: float,
    ) -> list[ScheduledUtterance] | None:
        result: list[ScheduledUtterance] = []
        previous = prefix[-1] if prefix else None
        for offset, (utterance, duration_ms) in enumerate(
            zip(block_utterances, block_durations, strict=True)
        ):
            start_ms = utterance.original_start_ms
            if previous is not None and previous.end_ms > start_ms:
                original_overlap = (
                    utterance.original_start_ms
                    < previous.utterance.original_end_ms
                )
                overlap_allowed = (
                    original_overlap
                    and utterance.source_overlap
                    and previous.utterance.source_overlap
                )
                if not overlap_allowed:
                    if previous.utterance.speaker_id != utterance.speaker_id:
                        return None
                    start_ms = previous.end_ms
            hard_end_ms = min(
                video_duration_ms,
                utterance.original_end_ms + self.max_drift_ms,
            )
            global_index = global_start + offset
            next_utterance = (
                all_utterances[global_index + 1]
                if global_index + 1 < len(all_utterances)
                else None
            )
            if (
                next_utterance is not None
                and next_utterance.speaker_id != utterance.speaker_id
            ):
                source_overlap_allowed = (
                    utterance.source_overlap
                    and next_utterance.source_overlap
                    and next_utterance.original_start_ms
                    < utterance.original_end_ms
                )
                if source_overlap_allowed:
                    hard_end_ms = min(
                        hard_end_ms,
                        utterance.original_end_ms,
                        next_utterance.original_end_ms,
                    )
                else:
                    hard_end_ms = min(
                        hard_end_ms,
                        next_utterance.original_start_ms,
                    )
            adjusted_duration_ms = round(duration_ms / tempo)
            end_ms = start_ms + adjusted_duration_ms
            if end_ms > hard_end_ms or end_ms > video_duration_ms:
                return None
            item = ScheduledUtterance(
                utterance=utterance,
                start_ms=start_ms,
                end_ms=end_ms,
                drift_ms=max(0, end_ms - utterance.original_end_ms),
                tempo=tempo,
            )
            result.append(item)
            previous = item
        return result


class SpeechValidator:
    """Validate semantic coverage and the audible tail using local ASR/alignment."""

    _PROTECTED = re.compile(
        r"[A-Za-z]+(?:[-_.][A-Za-z0-9]+)*|\d+(?:[.:/-]\d+)*(?:%)?"
    )
    _QUOTED_PROTECTED = re.compile(
        r"[“「『《](?P<term>[^”」』》\r\n]{2,32})[”」』》]"
    )

    def __init__(
        self,
        *,
        max_cer: float = 0.02,
        tail_margin_ms: int = 80,
        max_long_silence_ms: int = 1500,
    ) -> None:
        self.max_cer = max_cer
        self.tail_margin_ms = tail_margin_ms
        self.max_long_silence_ms = max_long_silence_ms

    def validate(
        self, expected_text: str, evidence: Mapping[str, Any]
    ) -> SpeechValidation:
        transcript = str(evidence.get("transcript") or "")
        expected = self._recognition_text(expected_text)
        actual = self._recognition_text(transcript)
        cer = self._cer(expected, actual)
        protected = tuple(
            dict.fromkeys(
                (
                    *self._PROTECTED.findall(expected_text),
                    *(
                        match.group("term").strip()
                        for match in self._QUOTED_PROTECTED.finditer(
                            expected_text
                        )
                        if re.fullmatch(
                            r"[\u3400-\u9fff·]{2,32}",
                            match.group("term").strip(),
                        )
                    ),
                )
            )
        )
        actual_folded = unicase(transcript)
        missing = tuple(
            item for item in protected if unicase(item) not in actual_folded
        )
        words = tuple(
            item
            for item in evidence.get("words") or ()
            if isinstance(item, Mapping)
        )
        aligned_words = tuple(
            (item, self._recognition_text(str(item.get("text") or "")))
            for item in words
        )
        audible_words = tuple(
            (item, normalized)
            for item, normalized in aligned_words
            if normalized
        )
        last_expected = expected[-1:] if expected else ""
        last_word_text = (
            audible_words[-1][1]
            if audible_words
            else ""
        )
        last_aligned = bool(last_expected and last_expected in last_word_text)
        audio_duration_ms = int(evidence.get("audio_duration_ms") or 0)
        last_end_ms = (
            int(audible_words[-1][0].get("end_ms") or 0)
            if audible_words
            else 0
        )
        tail_margin = max(audio_duration_ms - last_end_ms, 0)
        failures: list[str] = []
        if cer > self.max_cer:
            failures.append("cer")
        if missing:
            failures.append("protected_terms")
        if not last_aligned:
            failures.append("last_character")
        if tail_margin < self.tail_margin_ms:
            failures.append("tail_margin")
        if bool(evidence.get("clipped", False)):
            failures.append("clipping")
        if int(evidence.get("long_silence_ms") or 0) > self.max_long_silence_ms:
            failures.append("long_silence")
        if audio_duration_ms <= 0:
            failures.append("empty_audio")
        return SpeechValidation(
            passed=not failures,
            expected_text=expected_text,
            transcript=transcript,
            cer=cer,
            protected_terms=protected,
            missing_protected_terms=missing,
            last_character_aligned=last_aligned,
            tail_margin_ms=tail_margin,
            failures=tuple(failures),
            words=words,
        )

    @staticmethod
    def _recognition_text(value: str) -> str:
        normalized = normalize_spoken_text(value).casefold()
        return "".join(character for character in normalized if character.isalnum())

    @classmethod
    def _cer(cls, expected: str, actual: str) -> float:
        if not expected:
            return 0.0 if not actual else 1.0
        previous = list(range(len(actual) + 1))
        for row, expected_char in enumerate(expected, start=1):
            current = [row]
            for column, actual_char in enumerate(actual, start=1):
                current.append(
                    min(
                        current[column - 1] + 1,
                        previous[column] + 1,
                        previous[column - 1]
                        + (expected_char != actual_char),
                    )
                )
            previous = current
        return previous[-1] / len(expected)


def unicase(value: str) -> str:
    return normalize_spoken_text(value).casefold()


def split_once_at_punctuation(text: str) -> tuple[str, ...]:
    """Split once for a bounded validation retry without changing characters."""

    fragments = [
        match.group(0)
        for match in DubbingScriptBuilder._PUNCTUATED_FRAGMENT.finditer(text)
        if match.group(0)
    ]
    if len(fragments) < 2 or "".join(fragments) != text:
        return ()
    midpoint = len(text) / 2
    consumed = 0
    split_index = 1
    for index, fragment in enumerate(fragments[:-1], start=1):
        consumed += len(fragment)
        split_index = index
        if consumed >= midpoint:
            break
    return ("".join(fragments[:split_index]), "".join(fragments[split_index:]))
