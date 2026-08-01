from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence
from urllib.parse import urlparse

import httpx
from pypinyin import Style, lazy_pinyin

from ..config import Settings
from .analysis import LocalAudioAnalysisClient
from .contracts import (
    DubbingScript,
    DubbingUtterance,
    PROTOCOL,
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
)
from .spoken_text import (
    IdentitySpokenTextPlanner,
    RejectingSpeechEquivalenceReviewer,
    SpeechEquivalenceReviewer,
    SpokenTextPlanner,
)
from .subtitles import is_non_speech_caption, parse_srt, write_aligned_srt
from .track import TrackAssembler
from .wav import append_silence


VOXCPM_REFERENCE_PROTOCOL = "voxcpm-reference-aligned-v2"
VOXCPM_GENERATION_POLICY = "model-semantic-units-v5-atomic"
VOXCPM_VALIDATION_PROTOCOL = "voxcpm-speech-validation-v8-model-units"
VOXCPM_MEDIA_BOUNDARY_POLICY = "exclude-cues-ending-after-media-v1"
_SENTENCE_END = re.compile(r"[。！？!?]\s*$")
_SOURCE_TURN_START = re.compile(r"^\s*>>")
_CREDIT_ANNOTATION = re.compile(
    r"^\s*[\(\[（【].*(?:"
    r"字幕|caption|subtitle|翻译|校时|制作|translat|timed\s+by"
    r").*[\)\]）】]\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ReferenceSentence:
    sentence_id: str
    semantic_sentence_id: str
    continues_previous: bool
    cue_ids: tuple[int, ...]
    start_ms: int
    end_ms: int
    source_text: str
    display_text: str
    spoken_text: str

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.sentence_id,
            "semantic_sentence_id": self.semantic_sentence_id,
            "continues_previous": self.continues_previous,
            "cue_ids": list(self.cue_ids),
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "source_text": self.source_text,
            "display_text": self.display_text,
            "spoken_text": self.spoken_text,
        }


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
        if not current_sentence.continues_previous:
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
        if not sentence.continues_previous:
            continue
        previous = scheduled[index - 1]
        current = scheduled[index]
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
    """Repoint low-quality references at a same-speaker high-quality sample.

    A reference whose RMS (or duration) is below the quality threshold is not
    merely rejected: it is replaced with the best available sample from the
    *same* diarized speaker, preserving timbre while restoring audio quality.
    When the speaker is unknown or has no alternative sample the previous
    selection is kept unchanged.  Returns the number of repointed references.
    """

    if not (
        len(durations_ms)
        == len(rms_levels)
        == len(speaker_ids)
        == len(selected)
    ):
        raise ValueError("reference replacement inputs must have equal length")
    replacement_count = 0
    for index in range(len(selected)):
        if (
            rms_levels[index] >= reference_rms_threshold
            and durations_ms[index] >= min_reference_ms
        ):
            continue
        speaker_id = speaker_ids[index]
        if not speaker_id:
            continue
        candidates = [
            candidate
            for candidate in range(len(selected))
            if candidate != index
            and speaker_ids[candidate] == speaker_id
            and rms_levels[candidate] >= reference_rms_threshold
            and durations_ms[candidate] >= min_reference_ms
        ]
        if not candidates:
            candidates = [
                candidate
                for candidate in range(len(selected))
                if candidate != index
                and speaker_ids[candidate] == speaker_id
            ]
        if not candidates:
            continue
        best = max(
            candidates,
            key=lambda candidate: (
                rms_levels[candidate],
                -abs(candidate - index),
            ),
        )
        if selected[index] != best:
            selected[index] = best
            replacement_count += 1
    return replacement_count


class VoxCPMServiceClient:
    """Loopback-only client for the lazy, resident native VoxCPM service."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings
        parsed = urlparse(settings.voxcpm_base_url)
        if parsed.scheme != "http" or parsed.hostname not in {
            "127.0.0.1",
            "localhost",
            "::1",
        }:
            raise ValueError("VoxCPM service must use a loopback HTTP URL")
        self.base_url = settings.voxcpm_base_url.rstrip("/")
        self.client = client or httpx.Client(
            base_url=self.base_url,
            timeout=settings.voxcpm_request_timeout_seconds,
            trust_env=False,
        )

    def health(self) -> dict[str, object]:
        response = self.client.get("/health")
        response.raise_for_status()
        body = response.json()
        if body.get("protocol") != VOXCPM_REFERENCE_PROTOCOL:
            raise RuntimeError("unexpected VoxCPM service protocol")
        return dict(body)

    def ensure_running(self) -> dict[str, object]:
        try:
            return self.health()
        except (httpx.HTTPError, RuntimeError):
            self._start_server()
        deadline = time.monotonic() + self.settings.voxcpm_startup_timeout_seconds
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            try:
                return self.health()
            except (httpx.HTTPError, RuntimeError) as exc:
                last_error = exc
                time.sleep(0.25)
        raise RuntimeError(
            f"VoxCPM service did not become healthy: {last_error}"
        )

    def synthesize(
        self,
        *,
        input_hash: str,
        target_text: str,
        prompt_text: str,
        reference_path: Path,
        output_path: Path,
        target_duration_ms: int,
        use_prompt_cache: bool = True,
    ) -> dict[str, object]:
        self.ensure_running()
        payload = {
            "input_hash": input_hash,
            "target_text": target_text,
            "prompt_text": prompt_text,
            "reference_path": str(reference_path.resolve()),
            "output_path": str(output_path.resolve()),
            "target_duration_ms": target_duration_ms,
            "cfg_value": self.settings.voxcpm_cfg_value,
            "inference_timesteps": (
                self.settings.voxcpm_inference_timesteps
            ),
            "use_prompt_cache": use_prompt_cache,
        }
        response = self.client.post("/v1/synthesis-jobs", json=payload)
        response.raise_for_status()
        job = response.json()
        job_id = str(job.get("job_id") or "")
        if not job_id:
            raise RuntimeError("VoxCPM service omitted synthesis job id")
        while True:
            status = str(job.get("status") or "")
            if status == "succeeded":
                receipt = job.get("receipt")
                if not isinstance(receipt, dict) or not receipt.get("ok"):
                    raise RuntimeError(
                        "VoxCPM synthesis job omitted a successful receipt"
                    )
                return dict(receipt)
            if status == "failed":
                raise RuntimeError(
                    "VoxCPM synthesis job failed: "
                    f"{job.get('error') or 'unknown error'}"
                )
            if status not in {"queued", "running"}:
                raise RuntimeError(
                    f"VoxCPM synthesis job has invalid status: {status!r}"
                )
            time.sleep(1.0)
            response = self.client.get(f"/v1/synthesis-jobs/{job_id}")
            response.raise_for_status()
            job = response.json()

    def _start_server(self) -> None:
        python = self.settings.voxcpm_python
        script = self.settings.voxcpm_server_script
        model_dir = self.settings.voxcpm_model_dir
        for required in (python, script, model_dir):
            if not required.exists():
                raise FileNotFoundError(f"VoxCPM runtime is missing: {required}")
        parsed = urlparse(self.base_url)
        environment = os.environ.copy()
        environment["VOXCPM_MODEL_DIR"] = str(model_dir)
        environment["VOXCPM_ALLOWED_ROOT"] = str(self.settings.root)
        creationflags = (
            subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        )
        subprocess.Popen(
            [
                str(python),
                "-m",
                "uvicorn",
                f"{script.stem}:app",
                "--app-dir",
                str(script.parent),
                "--host",
                parsed.hostname or "127.0.0.1",
                "--port",
                str(parsed.port or 8090),
            ],
            cwd=self.settings.root,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )


class VoxCPMReferencePipeline:
    """Direct source-sentence reference cloning without speaker inference."""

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
        )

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
        excluded = {**excluded, **media_excluded}
        pronunciation_script = DubbingScript(
            protocol=PROTOCOL,
            quality_gate_version=QUALITY_GATE_VERSION,
            semantic_segmentation_version=SEMANTIC_SEGMENTATION_VERSION,
            source_text_sha256=_sha256(master_path),
            source_cue_count=len(master),
            speaker_limit=1,
            utterances=tuple(
                DubbingUtterance(
                    utterance_id=sentence.sentence_id,
                    cue_ids=sentence.cue_ids,
                    speaker_id="voxcpm-reference-channel",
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
                        }
                    ),
                )
                for sentence in sentences
            ),
        )
        planned_script = self.spoken_text_planner.plan(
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
        run_hash = stable_hash(
            {
                "protocol": VOXCPM_REFERENCE_PROTOCOL,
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
        speaker_analysis: SourceAudioAnalysis | None = None
        speaker_ids: list[str] = []
        speaker_replacement_count = 0
        if self.settings.voxcpm_speaker_reference_fallback:
            speaker_analysis = self._speaker_analysis(
                source_speech_path,
                workdir,
            )
        if speaker_analysis is not None:
            speaker_ids = [
                self._speaker_for_span(
                    speaker_analysis,
                    sentence.start_ms,
                    sentence.end_ms,
                )
                for sentence in sentences
            ]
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
            "excluded_cues": {
                str(key): value for key, value in excluded.items()
            },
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
        results: list[SynthesisResult] = []
        validations: list[SpeechValidation] = []
        synthesis_cache_hits = 0
        prompt_cache_hits = 0
        validation_cache_hits = 0
        for index, sentence in enumerate(sentences):
            output = segment_dir / f"{sentence.sentence_id}.wav"
            final_validation: SpeechValidation | None = None
            final_receipt: dict[str, object] = {}
            accepted = False
            accepted_duration_ms = 0
            timing_rejections: list[dict[str, object]] = []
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
                    "use_prompt_cache": reference_index != index,
                }
                for attempt in range(1, 3):
                    synthesis_hash = stable_hash(
                        {**input_base, "attempt": attempt}
                    )
                    final_receipt = self.client.synthesize(
                        input_hash=synthesis_hash,
                        target_text=sentence.spoken_text,
                        prompt_text=reference_sentence.source_text,
                        reference_path=reference_paths[reference_index],
                        output_path=output,
                        target_duration_ms=max(
                            sentence.end_ms - sentence.start_ms,
                            1,
                        ),
                        use_prompt_cache=reference_index != index,
                    )
                    synthesis_cache_hits += int(
                        bool(final_receipt.get("cache_hit"))
                    )
                    prompt_cache_hits += int(
                        bool(final_receipt.get("prompt_cache_hit"))
                    )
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
                            timing_rejections.append(
                                {
                                    "reference_sentence_id": (
                                        reference_sentence.sentence_id
                                    ),
                                    "attempt": attempt,
                                    "duration_ms": candidate_duration_ms,
                                    "error": str(exc),
                                }
                            )
                            final_receipt = {
                                **final_receipt,
                                "timeline_fit": False,
                                "timeline_error": str(exc),
                                "timeline_prefix_count": index + 1,
                            }
                            _write_json(
                                output.with_suffix(".json"),
                                final_receipt,
                            )
                            continue
                        actual_reference_index = reference_index
                        quality_fallback_attempts = reference_rank
                        accepted_duration_ms = candidate_duration_ms
                        accepted = True
                        final_receipt = {
                            **final_receipt,
                            "timeline_fit": True,
                            "timeline_prefix_count": index + 1,
                        }
                        _write_json(
                            output.with_suffix(".json"),
                            final_receipt,
                        )
                        break
                if accepted:
                    break
            assert final_validation is not None
            if not accepted and timing_rejections:
                raise DubbingTimingError(
                    f"{sentence.sentence_id} remained unschedulable after "
                    f"{len(timing_rejections)} bounded synthesis candidates: "
                    f"{timing_rejections[-1]['error']}"
                )
            if not accepted:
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
        voice_path = workdir / "tts_final_audio.wav"
        assembly = self.assembler.assemble_voice_track(
            scheduled,
            results,
            voice_path,
            video_duration_ms=video_duration_ms,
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
        validation_payload = {
            "ok": True,
            "protocol": VOXCPM_REFERENCE_PROTOCOL,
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

    def _validate(
        self,
        audio: Path,
        expected_text: str,
        path: Path,
        input_hash: str,
    ) -> tuple[SpeechValidation, bool]:
        validation_hash = stable_hash(
            {
                "protocol": VOXCPM_VALIDATION_PROTOCOL,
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
            not validation.passed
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


def _speech_validation(payload: dict[str, object]) -> SpeechValidation:
    return SpeechValidation(
        passed=bool(payload.get("passed")),
        expected_text=str(payload.get("expected_text") or ""),
        transcript=str(payload.get("transcript") or ""),
        cer=float(payload.get("cer") or 0),
        protected_terms=tuple(payload.get("protected_terms") or ()),
        missing_protected_terms=tuple(
            payload.get("missing_protected_terms") or ()
        ),
        last_character_aligned=bool(
            payload.get("last_character_aligned")
        ),
        tail_margin_ms=int(payload.get("tail_margin_ms") or 0),
        failures=tuple(payload.get("failures") or ()),
        words=tuple(payload.get("words") or ()),
        model_adjudication=dict(payload.get("model_adjudication") or {}),
    )


def _valid_cached_file(
    output: Path, receipt: Path, input_hash: str
) -> bool:
    if not output.is_file() or not receipt.is_file():
        return False
    try:
        payload = json.loads(receipt.read_text(encoding="utf-8"))
        return (
            payload.get("ok") is True
            and payload.get("input_hash") == input_hash
            and payload.get("output_sha256") == _sha256(output)
        )
    except (OSError, json.JSONDecodeError):
        return False


def _wav_metrics(path: Path) -> tuple[int, float]:
    with wave.open(str(path), "rb") as source:
        frames = source.readframes(source.getnframes())
        duration_ms = round(
            source.getnframes() * 1000 / source.getframerate()
        )
        width = source.getsampwidth()
    if width != 2 or not frames:
        return duration_ms, 0.0
    import array
    import math

    samples = array.array("h")
    samples.frombytes(frames)
    rms = math.sqrt(
        sum(int(value) * int(value) for value in samples)
        / max(len(samples), 1)
    )
    return duration_ms, rms


def _sha256(path: Path | None) -> str:
    if path is None:
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _phonetic_cer(expected: str, actual: str) -> float:
    return SpeechValidator._cer(
        " ".join(_phonetic_tokens(expected)),
        " ".join(_phonetic_tokens(actual)),
    )


def _phonetic_tokens(value: str) -> tuple[str, ...]:
    return tuple(
        lazy_pinyin(
            value,
            style=Style.TONE3,
            neutral_tone_with_five=True,
            errors=lambda item: [
                character.casefold()
                for character in item
                if character.isalnum()
            ],
        )
    )


def _phonetic_contains(term: str, transcript: str) -> bool:
    expected = _phonetic_tokens(term)
    actual = _phonetic_tokens(transcript)
    if not expected or len(expected) > len(actual):
        return False
    return any(
        actual[start : start + len(expected)] == expected
        for start in range(len(actual) - len(expected) + 1)
    )


def _protected_term_equivalent(term: str, transcript: str) -> bool:
    if re.fullmatch(r"[\u3400-\u9fff·]{1,32}", term):
        return _phonetic_contains(term, transcript)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._+/\-]{0,31}", term):
        return False
    expected = "".join(
        character.casefold() for character in term if character.isalnum()
    )
    actual = "".join(
        character.casefold()
        for character in transcript
        if character.isalnum()
    )
    return len(expected) >= 2 and expected in actual
