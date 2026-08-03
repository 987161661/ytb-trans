from __future__ import annotations

import re
from dataclasses import dataclass

VOXCPM_REFERENCE_PROTOCOL = "voxcpm-reference-aligned-v3-continuous-performance"

VOXCPM_SERVICE_GENERATION_POLICY = "continuous-speaker-anchor-v3"

VOXCPM_EXECUTION_STRATEGY = "continuous-performance-blocks-first-pass-v2"

VOXCPM_GENERATION_POLICY = "speaker-anchor-continuous-blocks-v7"

VOXCPM_VALIDATION_PROTOCOL = "voxcpm-speech-validation-v8-model-units"

VOXCPM_FAST_VALIDATION_PROTOCOL = "voxcpm-asr-first-validation-v2"

VOXCPM_MEDIA_BOUNDARY_POLICY = "exclude-cues-ending-after-media-v1"

VOXCPM_TIMELINE_POLICY = "continuous-performance-assembly-v4"

VOXCPM_PERFORMANCE_PLAN_PROTOCOL = "speaker-anchored-performance-blocks-v1"

VOXCPM_MEDIA_END_GUARD_MS = 40

VOXCPM_SPOKEN_MERGE_MAX_UNITS = 3

VOXCPM_SPOKEN_MERGE_MAX_CHARACTERS = 216

VOXCPM_SPOKEN_MERGE_MAX_TIMELINE_MS = 40_000

VOXCPM_PERFORMANCE_TARGET_MS = 12_000

VOXCPM_PERFORMANCE_MAX_MS = 24_000

VOXCPM_PERFORMANCE_MAX_CHARACTERS = 240

VOXCPM_PERFORMANCE_MAX_UNITS = 6

VOXCPM_MAX_ASSEMBLED_CONTINUATION_GAP_MS = 350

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
