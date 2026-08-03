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

def _pcm16_mono_integrity(path: Path) -> dict[str, object]:
    with wave.open(str(path), "rb") as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise ValueError("windowed validation requires mono PCM16 WAV")
        sample_rate = source.getframerate()
        frames = source.readframes(source.getnframes())
        frame_count = source.getnframes()
    if sample_rate <= 0:
        raise ValueError("WAV sample rate must be positive")
    samples = array("h")
    samples.frombytes(frames)
    if sys.byteorder != "little":
        samples.byteswap()
    duration_ms = round(frame_count * 1000 / sample_rate)
    analysis_frame_size = max(round(sample_rate * 0.02), 1)
    silence_threshold_squared = (0.003 * 32768) ** 2
    longest_silent_frames = 0
    current_silent_frames = 0
    for start in range(0, len(samples), analysis_frame_size):
        frame = samples[start : start + analysis_frame_size]
        mean_square = sum(int(value) ** 2 for value in frame) / max(
            len(frame), 1
        )
        if mean_square < silence_threshold_squared:
            current_silent_frames += 1
            longest_silent_frames = max(
                longest_silent_frames, current_silent_frames
            )
        else:
            current_silent_frames = 0
    near_peak_count = sum(abs(value) >= 32734 for value in samples)
    clipped = bool(
        samples
        and near_peak_count >= 16
        and near_peak_count / len(samples) >= 0.0005
    )
    return {
        "sample_rate": sample_rate,
        "audio_duration_ms": duration_ms,
        "long_silence_ms": longest_silent_frames * 20,
        "clipped": clipped,
    }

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
    for attempt in range(8):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.05 * (attempt + 1))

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
