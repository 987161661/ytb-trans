from __future__ import annotations

import re
from dataclasses import replace
from typing import Any, Mapping, Sequence

from .contracts import (
    DubbingUtterance,
    ScheduledUtterance,
    SpeechValidation,
    normalize_spoken_text,
)


class DubbingTimingError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        retryable: bool = True,
        details: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = bool(retryable)
        self.details = dict(details or {})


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
        max_continuation_repair_ms: int = 3_000,
        media_end_guard_ms: int = 0,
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
        # A continuation may move only as much farther forward as is required
        # to close a proven acoustic gap.  This bounded repair prevents the
        # former 5s floor from making an otherwise valid timeline impossible
        # without allowing an unbounded drift across the video.
        self.max_continuation_repair_ms = max(
            int(max_continuation_repair_ms),
            0,
        )
        self.media_end_guard_ms = max(int(media_end_guard_ms), 0)

    @property
    def max_continuation_head_advance_ms(self) -> int:
        return self.max_head_advance_ms + self.max_continuation_repair_ms

    def _continuation_start_ms(
        self,
        previous: ScheduledUtterance,
        utterance: DubbingUtterance,
        *,
        continuation_gap_ms: int,
    ) -> int:
        gap_budget_ms = max(int(continuation_gap_ms), 0)
        original_start_ms = utterance.original_start_ms
        latest_continuous_start_ms = min(
            original_start_ms,
            previous.end_ms + gap_budget_ms,
        )
        earliest_safe_start_ms = (
            original_start_ms - self.max_continuation_head_advance_ms
        )
        start_ms = max(
            previous.end_ms,
            earliest_safe_start_ms,
            latest_continuous_start_ms,
        )
        placement_gap_ms = max(start_ms - previous.end_ms, 0)
        if placement_gap_ms > gap_budget_ms:
            required_advance_ms = max(
                original_start_ms
                - (previous.end_ms + gap_budget_ms),
                0,
            )
            raise DubbingTimingError(
                f"{utterance.utterance_id} has unsatisfiable continuation "
                "timing constraints",
                retryable=False,
                details={
                    "reason": "timeline_constraints_unsatisfiable",
                    "left": previous.utterance.utterance_id,
                    "right": utterance.utterance_id,
                    "placement_gap_ms": placement_gap_ms,
                    "gap_budget_ms": gap_budget_ms,
                    "required_head_advance_ms": required_advance_ms,
                    "allowed_head_advance_ms": (
                        self.max_continuation_head_advance_ms
                    ),
                },
            )
        return start_ms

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
        video_duration_ms = max(
            int(video_duration_ms) - self.media_end_guard_ms,
            1,
        )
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
                    try:
                        start_ms = self._continuation_start_ms(
                            previous,
                            utterance,
                            continuation_gap_ms=continuation_gap_ms,
                        )
                    except DubbingTimingError as exc:
                        if (
                            exc.details.get("reason")
                            != "timeline_constraints_unsatisfiable"
                        ):
                            raise
                        # A long provider-bounded semantic sentence can be
                        # split into several short Chinese clips. Keeping every
                        # split acoustically adjacent may otherwise accumulate
                        # tens of seconds of head advance. Reset continuity at
                        # the audited advance ceiling instead of drifting the
                        # remainder of the video ever farther ahead.
                        start_ms = max(
                            previous.end_ms,
                            utterance.original_start_ms
                            - self.max_continuation_head_advance_ms,
                        )
                        utterance = replace(
                            utterance,
                            continues_previous=False,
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
            if adjusted_duration_ms > available_ms and next_utterance is None:
                terminal_tempo = self.tempo_max
                terminal_duration_ms = round(duration_ms / terminal_tempo)
                latest_start_ms = video_duration_ms - terminal_duration_ms
                previous_end_ms = scheduled[-1].end_ms if scheduled else 0
                earliest_start_ms = max(
                    utterance.original_start_ms
                    - self.max_continuation_head_advance_ms,
                    previous_end_ms,
                )
                if earliest_start_ms <= latest_start_ms < start_ms:
                    start_ms = latest_start_ms
                    adjusted_duration_ms = terminal_duration_ms
                    tempo = terminal_tempo
                    available_ms = hard_end_ms - start_ms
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
                        continuation_gap_limits_ms=(
                            continuation_gap_limits_ms
                        ),
                        allow_tail_compaction=(
                            hard_end_ms >= video_duration_ms
                        ),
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
        continuation_gap_limits_ms: Sequence[int] | None = None,
        allow_tail_compaction: bool = False,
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
                continuation_gap_limits_ms=(
                    continuation_gap_limits_ms
                ),
                compact_same_speaker_gaps=(
                    allow_tail_compaction
                    and current_index == len(utterances) - 1
                ),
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
                    continuation_gap_limits_ms=(
                        continuation_gap_limits_ms
                    ),
                    compact_same_speaker_gaps=(
                        allow_tail_compaction
                        and current_index == len(utterances) - 1
                    ),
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
        continuation_gap_limits_ms: Sequence[int] | None = None,
        compact_same_speaker_gaps: bool = False,
    ) -> list[ScheduledUtterance] | None:
        result: list[ScheduledUtterance] = []
        previous = prefix[-1] if prefix else None
        for offset, (utterance, duration_ms) in enumerate(
            zip(block_utterances, block_durations, strict=True)
        ):
            start_ms = utterance.original_start_ms
            global_index = global_start + offset
            same_speaker_continuation = (
                previous is not None
                and previous.utterance.speaker_id == utterance.speaker_id
                and utterance.continues_previous
            )
            if same_speaker_continuation:
                continuation_gap_ms = self.max_continuation_gap_ms
                if continuation_gap_limits_ms is not None:
                    continuation_gap_ms = max(
                        int(continuation_gap_limits_ms[global_index]),
                        0,
                    )
                try:
                    start_ms = self._continuation_start_ms(
                        previous,
                        utterance,
                        continuation_gap_ms=continuation_gap_ms,
                    )
                except DubbingTimingError:
                    return None
            elif (
                compact_same_speaker_gaps
                and previous is not None
                and previous.utterance.speaker_id == utterance.speaker_id
                and previous.end_ms < start_ms
            ):
                # Recovery-only packing retains a short sentence pause while
                # reclaiming otherwise unusable gaps near the media tail.
                start_ms = max(
                    min(start_ms, previous.end_ms + 200),
                    utterance.original_start_ms
                    - self.max_continuation_head_advance_ms,
                )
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
            if end_ms > video_duration_ms and next_utterance is None:
                latest_start_ms = video_duration_ms - adjusted_duration_ms
                previous_end_ms = previous.end_ms if previous is not None else 0
                earliest_start_ms = max(
                    utterance.original_start_ms
                    - self.max_continuation_head_advance_ms,
                    previous_end_ms,
                )
                if earliest_start_ms <= latest_start_ms < start_ms:
                    start_ms = latest_start_ms
                    end_ms = video_duration_ms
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
