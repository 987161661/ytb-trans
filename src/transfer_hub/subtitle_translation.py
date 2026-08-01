from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence


SEMANTIC_BATCH_SUBTITLE_PROTOCOL = (
    "semantic-batched-m3-master-script-v8-semantic-sentence-aware"
)
MAX_BATCH_CUES = 48
FALLBACK_MAX_BATCH_CUES = 32
OVERLAP_CONTEXT_CUES = 3
MAX_SEMANTIC_SENTENCE_CUES = 12
PARALLEL_SEMANTIC_PROTOCOL = (
    "parallel-semantic-m3-v3-32cue-recoverable"
)
PARALLEL_SEMANTIC_MAX_BATCH_CUES = 32


def build_deterministic_semantic_plan(
    cues: Sequence[dict[str, Any]],
    *,
    summary: str,
    terminology: Sequence[dict[str, Any]],
    speaker_tone: str,
    style_rules: Sequence[str],
    adjudicated_sentence_starts: set[int] | None = None,
    max_section_cues: int = MAX_BATCH_CUES,
) -> dict[str, Any]:
    """Build bounded semantic ranges from reliable local boundaries.

    Terminal punctuation is deterministic.  A compact planner may add starts
    where source captions omit punctuation; code still owns complete coverage
    and the hard sentence/section size limits.
    """

    ordered = [dict(cue) for cue in cues]
    if not ordered:
        raise ValueError("subtitle cues are empty")
    if not 1 <= max_section_cues <= MAX_BATCH_CUES:
        raise ValueError(
            f"max_section_cues must be between 1 and {MAX_BATCH_CUES}"
        )
    cue_ids = [int(cue["id"]) for cue in ordered]
    if cue_ids != sorted(set(cue_ids)):
        raise ValueError("subtitle cue ids must be unique and ordered")
    known_ids = set(cue_ids)
    added_starts = {
        int(cue_id) for cue_id in (adjudicated_sentence_starts or set())
    }
    if not added_starts.issubset(known_ids):
        raise ValueError("adjudicated sentence start is not a source cue id")
    added_starts.discard(cue_ids[0])

    terminal = re.compile(r'[.!?。！？]["”’\')\]]*\s*$')
    sentence_starts = {cue_ids[0], *added_starts}
    for previous, current in zip(ordered, ordered[1:]):
        if terminal.search(str(previous.get("text") or "").strip()):
            sentence_starts.add(int(current["id"]))

    semantic_sentences: list[dict[str, int]] = []
    start_position = 0
    for position in range(1, len(ordered)):
        cue_id = cue_ids[position]
        if (
            cue_id in sentence_starts
            or position - start_position >= MAX_SEMANTIC_SENTENCE_CUES
        ):
            semantic_sentences.append(
                {
                    "start_id": cue_ids[start_position],
                    "end_id": cue_ids[position - 1],
                }
            )
            start_position = position
    semantic_sentences.append(
        {
            "start_id": cue_ids[start_position],
            "end_id": cue_ids[-1],
        }
    )

    positions = {cue_id: index for index, cue_id in enumerate(cue_ids)}
    semantic_sections: list[dict[str, Any]] = []
    section_start = 0
    section_end = -1
    for sentence in semantic_sentences:
        proposed_end = positions[int(sentence["end_id"])]
        if proposed_end - section_start + 1 > max_section_cues:
            semantic_sections.append(
                {
                    "start_id": cue_ids[section_start],
                    "end_id": cue_ids[section_end],
                    "summary": summary,
                }
            )
            section_start = positions[int(sentence["start_id"])]
        section_end = proposed_end
    semantic_sections.append(
        {
            "start_id": cue_ids[section_start],
            "end_id": cue_ids[section_end],
            "summary": summary,
        }
    )

    return validate_global_plan(
        {
            "summary": summary,
            "terminology": [dict(item) for item in terminology],
            "speaker_tone": speaker_tone,
            "style_rules": list(style_rules),
            "semantic_sections": semantic_sections,
            "semantic_sentences": semantic_sentences,
        },
        cue_ids,
        require_semantic_sentences=True,
    )


def adjacent_translation_overlap_violations(
    source_cues: Sequence[dict[str, Any]],
    translations: Sequence[dict[str, Any]],
    *,
    min_overlap_chars: int = 4,
) -> list[dict[str, Any]]:
    """Find target-only duplicated text across adjacent rolling cues."""

    def normalized(value: Any) -> str:
        return "".join(
            character.casefold()
            for character in str(value or "")
            if character.isalnum()
        )

    def suffix_prefix_overlap(left: str, right: str) -> int:
        limit = min(len(left), len(right))
        for size in range(limit, min_overlap_chars - 1, -1):
            if left[-size:] == right[:size]:
                return size
        return 0

    def has_connector_split_repetition(left: Any, right: Any) -> bool:
        connectors = {"and", "or", "but", "so", "well", "uh", "um"}
        left_words = re.findall(r"[a-z0-9]+", str(left or "").casefold())
        right_words = re.findall(r"[a-z0-9]+", str(right or "").casefold())
        while left_words and left_words[-1] in connectors:
            left_words.pop()
        while right_words and right_words[0] in connectors:
            right_words.pop(0)
        return bool(
            left_words
            and right_words
            and left_words[-1] == right_words[0]
        )

    if len(source_cues) != len(translations):
        raise ValueError("translation overlap validation requires aligned cues")
    violations = []
    for source_left, source_right, target_left, target_right in zip(
        source_cues,
        source_cues[1:],
        translations,
        translations[1:],
    ):
        source_overlap = suffix_prefix_overlap(
            normalized(source_left.get("text")),
            normalized(source_right.get("text")),
        )
        target_overlap = suffix_prefix_overlap(
            normalized(target_left.get("text")),
            normalized(target_right.get("text")),
        )
        source_repeats_across_connector = has_connector_split_repetition(
            source_left.get("text"),
            source_right.get("text"),
        )
        if (
            target_overlap
            and not source_overlap
            and not source_repeats_across_connector
        ):
            violations.append(
                {
                    "left_id": int(target_left["id"]),
                    "right_id": int(target_right["id"]),
                    "overlap_chars": target_overlap,
                }
            )
    return violations


def validate_global_plan(
    value: dict[str, Any],
    cue_ids: Sequence[int],
    *,
    require_semantic_sentences: bool = False,
) -> dict[str, Any]:
    required_root = {
        "summary",
        "terminology",
        "speaker_tone",
        "style_rules",
        "semantic_sections",
    }
    allowed_root = required_root | {"semantic_sentences"}
    if (
        not isinstance(value, dict)
        or not required_root.issubset(value)
        or not set(value).issubset(allowed_root)
        or (
            require_semantic_sentences
            and "semantic_sentences" not in value
        )
    ):
        raise ValueError("subtitle global plan has an invalid root schema")
    normalized_ids = [int(cue_id) for cue_id in cue_ids]
    if not normalized_ids or len(set(normalized_ids)) != len(normalized_ids):
        raise ValueError("subtitle global plan requires unique source cue ids")
    summary = _required_text(value["summary"], "summary")
    speaker_tone = _required_text(value["speaker_tone"], "speaker_tone")

    terminology = value["terminology"]
    if not isinstance(terminology, list):
        raise ValueError("subtitle global plan terminology must be an array")
    normalized_terms = []
    for item in terminology:
        if not isinstance(item, dict) or set(item) != {"source", "target"}:
            raise ValueError("subtitle global plan has an invalid terminology item")
        normalized_terms.append(
            {
                "source": _required_text(item["source"], "term source"),
                "target": _required_text(item["target"], "term target"),
            }
        )

    style_rules = value["style_rules"]
    if not isinstance(style_rules, list) or not style_rules:
        raise ValueError("subtitle global plan style_rules must be a non-empty array")
    normalized_rules = [
        _required_text(item, "style rule") for item in style_rules
    ]

    sections = value["semantic_sections"]
    if not isinstance(sections, list) or not sections:
        raise ValueError(
            "subtitle global plan semantic_sections must be a non-empty array"
        )
    position_by_id = {
        cue_id: position for position, cue_id in enumerate(normalized_ids)
    }
    cursor = 0
    normalized_sections = []
    for item in sections:
        if (
            not isinstance(item, dict)
            or set(item) != {"start_id", "end_id", "summary"}
        ):
            raise ValueError(
                "subtitle global plan has an invalid semantic section"
            )
        start_id = _coerce_cue_id(item["start_id"])
        end_id = _coerce_cue_id(item["end_id"])
        if (
            start_id is None
            or end_id is None
            or start_id not in position_by_id
            or end_id not in position_by_id
        ):
            raise ValueError(
                "subtitle global plan section ids are not source cue ids"
            )
        start_position = position_by_id[start_id]
        end_position = position_by_id[end_id]
        if start_position != cursor or end_position < start_position:
            raise ValueError(
                "subtitle global plan sections do not cover cues contiguously"
            )
        section_count = end_position - start_position + 1
        if section_count > MAX_BATCH_CUES:
            raise ValueError(
                "subtitle global plan section exceeds the semantic batch limit"
            )
        normalized_sections.append(
            {
                "start_id": start_id,
                "end_id": end_id,
                "summary": _required_text(item["summary"], "section summary"),
            }
        )
        cursor = end_position + 1
    if cursor != len(normalized_ids):
        raise ValueError("subtitle global plan omitted trailing cue ids")

    normalized = {
        "summary": summary,
        "terminology": normalized_terms,
        "speaker_tone": speaker_tone,
        "style_rules": normalized_rules,
        "semantic_sections": normalized_sections,
    }
    if "semantic_sentences" in value:
        normalized["semantic_sentences"] = _normalize_semantic_sentences(
            value["semantic_sentences"],
            normalized_ids,
        )
    return normalized


def _normalize_semantic_sentences(
    value: Any,
    cue_ids: Sequence[int],
) -> list[dict[str, int]]:
    if not isinstance(value, list) or not value:
        raise ValueError(
            "subtitle global plan semantic_sentences must be a non-empty array"
        )
    position_by_id = {
        cue_id: position for position, cue_id in enumerate(cue_ids)
    }
    cursor = 0
    normalized: list[dict[str, int]] = []
    for item in value:
        if (
            not isinstance(item, dict)
            or set(item) != {"start_id", "end_id"}
        ):
            raise ValueError(
                "subtitle global plan has an invalid semantic sentence"
            )
        start_id = _coerce_cue_id(item["start_id"])
        end_id = _coerce_cue_id(item["end_id"])
        if (
            start_id is None
            or end_id is None
            or start_id not in position_by_id
            or end_id not in position_by_id
        ):
            raise ValueError(
                "subtitle global plan sentence ids are not source cue ids"
            )
        start_position = position_by_id[start_id]
        end_position = position_by_id[end_id]
        if start_position != cursor or end_position < start_position:
            raise ValueError(
                "subtitle global plan sentences do not cover cues contiguously"
            )
        if end_position - start_position + 1 > MAX_SEMANTIC_SENTENCE_CUES:
            raise ValueError(
                "subtitle global plan semantic sentence is implausibly coarse"
            )
        normalized.append({"start_id": start_id, "end_id": end_id})
        cursor = end_position + 1
    if cursor != len(cue_ids):
        raise ValueError(
            "subtitle global plan semantic sentences omitted trailing cue ids"
        )
    return normalized


def build_semantic_batches(
    cues: Sequence[dict[str, Any]],
    global_plan: dict[str, Any],
    *,
    max_batch_cues: int = MAX_BATCH_CUES,
    overlap_cues: int = OVERLAP_CONTEXT_CUES,
) -> list[dict[str, Any]]:
    if max_batch_cues < 1:
        raise ValueError("max_batch_cues must be positive")
    if overlap_cues < 0:
        raise ValueError("overlap_cues cannot be negative")
    ordered = [dict(cue) for cue in cues]
    cue_ids = [int(cue["id"]) for cue in ordered]
    plan = validate_global_plan(global_plan, cue_ids)
    position_by_id = {
        cue_id: position for position, cue_id in enumerate(cue_ids)
    }

    section_ranges = [
        (
            position_by_id[int(section["start_id"])],
            position_by_id[int(section["end_id"])],
        )
        for section in plan["semantic_sections"]
    ]
    core_ranges: list[tuple[int, int]] = []
    batch_start = section_ranges[0][0]
    batch_end = section_ranges[0][1]
    for section_start, section_end in section_ranges[1:]:
        proposed_count = section_end - batch_start + 1
        if proposed_count > max_batch_cues:
            core_ranges.append((batch_start, batch_end))
            batch_start = section_start
        batch_end = section_end
    core_ranges.append((batch_start, batch_end))

    batches = []
    for index, (core_start, core_end) in enumerate(core_ranges, start=1):
        before_start = max(0, core_start - overlap_cues)
        after_end = min(len(ordered), core_end + 1 + overlap_cues)
        batches.append(
            {
                "index": index,
                "core_cues": ordered[core_start : core_end + 1],
                "context_before": ordered[before_start:core_start],
                "context_after": ordered[core_end + 1 : after_end],
            }
        )
    return batches


def split_failed_batch_at_cue_boundaries(
    cues: Sequence[dict[str, Any]],
    *,
    max_batch_cues: int = FALLBACK_MAX_BATCH_CUES,
) -> list[list[dict[str, Any]]]:
    """Split only a failed primary batch, preferring sentence-ending cues."""
    if max_batch_cues < 2:
        raise ValueError("fallback max_batch_cues must be at least two")
    remaining = [dict(cue) for cue in cues]
    parts: list[list[dict[str, Any]]] = []
    sentence_end = re.compile(r'[.!?。！？]["”’\')\]]*\s*$')
    while len(remaining) > max_batch_cues:
        minimum = max(1, max_batch_cues // 2)
        split_at = max_batch_cues
        for position in range(max_batch_cues, minimum - 1, -1):
            if sentence_end.search(str(remaining[position - 1].get("text", ""))):
                split_at = position
                break
        parts.append(remaining[:split_at])
        remaining = remaining[split_at:]
    if remaining:
        parts.append(remaining)
    return parts


def is_truncated_translation_response(
    content: str,
    expected_ids: Sequence[int],
) -> bool:
    cleaned = content.strip()
    expected = [int(cue_id) for cue_id in expected_ids]
    if not cleaned or not expected:
        return False
    try:
        json.loads(cleaned)
    except json.JSONDecodeError:
        matches = re.findall(r'"id"\s*:\s*(\d+)', cleaned)
        last_returned_id = int(matches[-1]) if matches else None
        structurally_unclosed = not (
            cleaned.endswith("}") and "]" in cleaned[-4:]
        )
        return (
            structurally_unclosed
            and last_returned_id is not None
            and last_returned_id != expected[-1]
        )
    return False


def validate_translation_repairs(
    repairs: list[dict[str, Any]],
    expected_ids: Sequence[int],
    *,
    max_repair_chars: int = 200,
) -> list[dict[str, Any]]:
    """Validate a sparse repair patch returned by a rework generation.

    Rework asks the model to fix only the entries that failed the quality
    gate, so repairs must be a sparse, unique, non-empty patch over the
    expected cue ids.
    """

    if not isinstance(repairs, list):
        raise ValueError("translation repairs must be an array")
    expected = {int(cue_id) for cue_id in expected_ids}
    seen: set[int] = set()
    normalized: list[dict[str, Any]] = []
    for item in repairs:
        if not isinstance(item, dict) or set(item) != {"id", "text"}:
            raise ValueError(
                "every translation repair must contain exactly id and text"
            )
        repair_id = item["id"]
        text = item["text"]
        if (
            isinstance(repair_id, bool)
            or not isinstance(repair_id, int)
            or repair_id not in expected
        ):
            raise ValueError(
                "translation repair id is not an expected cue id"
            )
        if repair_id in seen:
            raise ValueError("translation repair id appears more than once")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("translation repair text must be non-empty")
        if len(text) > max_repair_chars:
            raise ValueError(
                "translation repair text exceeds the size limit"
            )
        seen.add(repair_id)
        normalized.append({"id": repair_id, "text": text.strip()})
    return normalized


def _required_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"subtitle global plan {field} must be non-empty text")
    return value.strip()


def _coerce_cue_id(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and re.fullmatch(r"(?:0|[1-9]\d*)", value.strip()):
        return int(value)
    return None


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)
