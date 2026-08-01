from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, runtime_checkable


PROTOCOL = "speaker-aware-elastic-dubbing-v2"
QUALITY_GATE_VERSION = "speech-integrity-gate-v3.0"
SEMANTIC_SEGMENTATION_VERSION = "semantic-segmentation-v9-model-boundaries"
SOURCE_CONTENT_PLAN_VERSION = "source-content-plan-v1"


def normalize_spoken_text(value: str) -> str:
    """Normalize only presentation differences; never remove spoken characters."""

    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", value or ""))


@dataclass(frozen=True)
class SubtitleCue:
    index: int
    start_ms: int
    end_ms: int
    text: str


@dataclass(frozen=True)
class SourceEvent:
    event_type: str
    start_ms: int
    end_ms: int
    contains_english: bool = False
    confidence: float = 0.0


@dataclass(frozen=True)
class SourceAudioDisposition:
    action: str
    start_ms: int
    end_ms: int
    evidence: str
    confidence: float = 1.0

    @property
    def duration_ms(self) -> int:
        return max(self.end_ms - self.start_ms, 0)


@dataclass(frozen=True)
class SourceContentPlan:
    protocol: str
    version: str
    source_audio_sha256: str
    input_hash: str
    dispositions: tuple[SourceAudioDisposition, ...]
    preserved_duration_ms: int
    translated_duration_ms: int
    unassigned_vocal_duration_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SourceTurn:
    speaker_id: str
    start_ms: int
    end_ms: int
    overlap: bool = False
    speech_rate: float = 1.0
    pause_ms: int = 0
    energy: float = 0.5
    relative_pitch: float = 0.0
    emotion: str = "neutral"
    events: tuple[SourceEvent, ...] = ()

    @property
    def duration_ms(self) -> int:
        return max(self.end_ms - self.start_ms, 0)


@dataclass(frozen=True)
class SourceAudioAnalysis:
    model_versions: Mapping[str, str]
    turns: tuple[SourceTurn, ...]
    speaker_limit: int = 4
    speaker_limit_saturated: bool = False
    events: tuple[SourceEvent, ...] = ()
    audio_sha256: str = ""

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SourceAudioAnalysis:
        def event_from(item: Mapping[str, Any]) -> SourceEvent:
            return SourceEvent(
                event_type=str(item.get("event_type") or item.get("type") or "unknown"),
                start_ms=int(item.get("start_ms") or 0),
                end_ms=int(item.get("end_ms") or 0),
                contains_english=bool(item.get("contains_english", False)),
                confidence=float(item.get("confidence") or 0.0),
            )

        turns = []
        for item in payload.get("turns") or []:
            if not isinstance(item, Mapping):
                continue
            turns.append(
                SourceTurn(
                    speaker_id=str(item.get("speaker_id") or item.get("speaker") or ""),
                    start_ms=int(item.get("start_ms") or 0),
                    end_ms=int(item.get("end_ms") or 0),
                    overlap=bool(item.get("overlap", False)),
                    speech_rate=float(item.get("speech_rate") or 1.0),
                    pause_ms=int(item.get("pause_ms") or 0),
                    energy=float(item.get("energy") or 0.5),
                    relative_pitch=float(item.get("relative_pitch") or 0.0),
                    emotion=str(item.get("emotion") or "neutral"),
                    events=tuple(
                        event_from(event)
                        for event in item.get("events") or []
                        if isinstance(event, Mapping)
                    ),
                )
            )
        return cls(
            model_versions={
                str(key): str(value)
                for key, value in (payload.get("model_versions") or {}).items()
            },
            turns=tuple(turns),
            speaker_limit=int(payload.get("speaker_limit") or 4),
            speaker_limit_saturated=bool(
                payload.get("speaker_limit_saturated", False)
            ),
            events=tuple(
                event_from(event)
                for event in payload.get("events") or []
                if isinstance(event, Mapping)
            ),
            audio_sha256=str(payload.get("audio_sha256") or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DubbingUtterance:
    utterance_id: str
    cue_ids: tuple[int, ...]
    speaker_id: str
    role: str
    spoken_text: str
    subtitle_text: str
    original_start_ms: int
    original_end_ms: int
    elastic_start_ms: int
    elastic_end_ms: int
    emotion: str
    speech_rate: float
    energy: float
    relative_pitch: float
    pause_ms: int
    cloud_voice_id: str
    local_voice_ref: str
    sound_tags: tuple[str, ...] = ()
    source_overlap: bool = False
    continues_previous: bool = False
    input_hash: str = ""
    status: str = "planned"
    retry_count: int = 0
    validation: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CueReconciliation:
    cue_id: int
    display_start_ms: int
    display_end_ms: int
    ownership_start_ms: int
    ownership_end_ms: int
    mode: str
    speaker_coverage_ms: Mapping[str, int]
    selected_speaker_id: str = ""
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DubbingScript:
    protocol: str
    quality_gate_version: str
    semantic_segmentation_version: str
    source_text_sha256: str
    source_cue_count: int
    speaker_limit: int
    utterances: tuple[DubbingUtterance, ...]
    cue_reconciliations: tuple[CueReconciliation, ...] = ()

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> DubbingScript:
        utterances: list[DubbingUtterance] = []
        for item in payload.get("utterances") or []:
            if not isinstance(item, Mapping):
                continue
            values = dict(item)
            values["cue_ids"] = tuple(values.get("cue_ids") or ())
            values["sound_tags"] = tuple(values.get("sound_tags") or ())
            values["validation"] = dict(values.get("validation") or {})
            utterances.append(DubbingUtterance(**values))
        reconciliations = tuple(
            CueReconciliation(
                cue_id=int(item.get("cue_id") or 0),
                display_start_ms=int(item.get("display_start_ms") or 0),
                display_end_ms=int(item.get("display_end_ms") or 0),
                ownership_start_ms=int(item.get("ownership_start_ms") or 0),
                ownership_end_ms=int(item.get("ownership_end_ms") or 0),
                mode=str(item.get("mode") or ""),
                speaker_coverage_ms={
                    str(key): int(value)
                    for key, value in (
                        item.get("speaker_coverage_ms") or {}
                    ).items()
                },
                selected_speaker_id=str(
                    item.get("selected_speaker_id") or ""
                ),
                confidence=float(item.get("confidence") or 0.0),
            )
            for item in payload.get("cue_reconciliations") or ()
            if isinstance(item, Mapping)
        )
        return cls(
            protocol=str(payload.get("protocol") or ""),
            quality_gate_version=str(
                payload.get("quality_gate_version") or ""
            ),
            semantic_segmentation_version=str(
                payload.get("semantic_segmentation_version") or ""
            ),
            source_text_sha256=str(payload.get("source_text_sha256") or ""),
            source_cue_count=int(payload.get("source_cue_count") or 0),
            speaker_limit=int(payload.get("speaker_limit") or 0),
            utterances=tuple(utterances),
            cue_reconciliations=reconciliations,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write(self, path: Path) -> None:
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


@dataclass(frozen=True)
class ScheduledUtterance:
    utterance: DubbingUtterance
    start_ms: int
    end_ms: int
    drift_ms: int
    tempo: float = 1.0


@dataclass(frozen=True)
class SynthesisRequest:
    utterance_id: str
    spoken_text: str
    voice_id: str
    speed: float
    pitch: int
    volume: float
    emotion: str
    sound_tags: tuple[str, ...] = ()
    local_voice_ref: str = ""


@dataclass(frozen=True)
class SynthesisResult:
    output: Path
    duration_ms: int
    provider: str
    model: str
    receipt: Mapping[str, Any]


@dataclass(frozen=True)
class SpeechValidation:
    passed: bool
    expected_text: str
    transcript: str
    cer: float
    protected_terms: tuple[str, ...]
    missing_protected_terms: tuple[str, ...]
    last_character_aligned: bool
    tail_margin_ms: int
    failures: tuple[str, ...]
    words: tuple[Mapping[str, Any], ...]
    model_adjudication: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@runtime_checkable
class TTSProvider(Protocol):
    provider_name: str
    model_name: str

    def preflight(self, voice_ids: tuple[str, ...]) -> Mapping[str, Any]:
        ...

    def synthesize_request(
        self, request: SynthesisRequest, output: Path
    ) -> SynthesisResult:
        ...


def stable_hash(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
