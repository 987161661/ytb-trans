from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

from .contracts import SubtitleCue, stable_hash


CHINESE_MASTER_SCRIPT_PROTOCOL = "chinese-master-script-v2-semantic-map"
LEGACY_CHINESE_MASTER_SCRIPT_PROTOCOL = "chinese-master-script-v1"


def write_chinese_master_script(
    cues: Sequence[SubtitleCue],
    path: Path,
    *,
    semantic_sentences: Sequence[Mapping[str, object]] | None = None,
) -> dict[str, object]:
    ordered = sorted(cues, key=lambda cue: (cue.start_ms, cue.index))
    if not ordered:
        raise ValueError("Chinese master script requires at least one cue")
    cue_payload = [_cue_payload(cue) for cue in ordered]
    sentence_payload = _normalize_semantic_sentences(
        semantic_sentences,
        [cue.index for cue in ordered],
    )
    payload: dict[str, object] = {
        "ok": True,
        "protocol": CHINESE_MASTER_SCRIPT_PROTOCOL,
        "semantic_rewrite_allowed": False,
        "cue_count": len(cue_payload),
        "content_hash": stable_hash(
            {
                "cues": cue_payload,
                "semantic_sentences": sentence_payload,
            }
        ),
        "cues": cue_payload,
        "semantic_sentences": sentence_payload,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    return payload


def load_chinese_master_script(path: Path) -> list[SubtitleCue]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read Chinese master script: {exc}") from exc
    if (
        payload.get("ok") is not True
        or payload.get("protocol")
        not in {
            CHINESE_MASTER_SCRIPT_PROTOCOL,
            LEGACY_CHINESE_MASTER_SCRIPT_PROTOCOL,
        }
        or payload.get("semantic_rewrite_allowed") is not False
    ):
        raise ValueError("invalid Chinese master script contract")
    raw_cues = payload.get("cues")
    if not isinstance(raw_cues, list) or not raw_cues:
        raise ValueError("Chinese master script contains no cues")
    expected_hash = (
        stable_hash(raw_cues)
        if payload.get("protocol") == LEGACY_CHINESE_MASTER_SCRIPT_PROTOCOL
        else stable_hash(
            {
                "cues": raw_cues,
                "semantic_sentences": payload.get("semantic_sentences"),
            }
        )
    )
    if payload.get("content_hash") != expected_hash:
        raise ValueError("Chinese master script content hash mismatch")
    if int(payload.get("cue_count") or 0) != len(raw_cues):
        raise ValueError("Chinese master script cue count mismatch")
    cues: list[SubtitleCue] = []
    for item in raw_cues:
        if not isinstance(item, dict):
            raise ValueError("Chinese master script cue is not an object")
        cue = SubtitleCue(
            index=int(item.get("id") or 0),
            start_ms=int(item.get("start_ms") or 0),
            end_ms=int(item.get("end_ms") or 0),
            text=str(item.get("text") or ""),
        )
        if cue.index <= 0 or cue.end_ms <= cue.start_ms or not cue.text:
            raise ValueError("Chinese master script contains an invalid cue")
        cues.append(cue)
    if cues != sorted(cues, key=lambda cue: (cue.start_ms, cue.index)):
        raise ValueError("Chinese master script cues are out of order")
    return cues


def load_chinese_master_semantic_sentences(
    path: Path,
) -> list[dict[str, int]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cues = load_chinese_master_script(path)
    if payload.get("protocol") == LEGACY_CHINESE_MASTER_SCRIPT_PROTOCOL:
        return [
            {"start_id": cue.index, "end_id": cue.index}
            for cue in cues
        ]
    return _normalize_semantic_sentences(
        payload.get("semantic_sentences"),
        [cue.index for cue in cues],
    )


def _cue_payload(cue: SubtitleCue) -> dict[str, object]:
    return {
        "id": cue.index,
        "start_ms": cue.start_ms,
        "end_ms": cue.end_ms,
        "text": cue.text,
    }


def _normalize_semantic_sentences(
    value: Sequence[Mapping[str, object]] | object | None,
    cue_ids: Sequence[int],
) -> list[dict[str, int]]:
    if value is None:
        return [
            {"start_id": cue_id, "end_id": cue_id}
            for cue_id in cue_ids
        ]
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError("Chinese master semantic sentence map is invalid")
    position_by_id = {
        cue_id: position for position, cue_id in enumerate(cue_ids)
    }
    cursor = 0
    normalized: list[dict[str, int]] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise ValueError("Chinese master semantic sentence is invalid")
        try:
            start_id = int(item["start_id"])
            end_id = int(item["end_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "Chinese master semantic sentence ids are invalid"
            ) from exc
        if start_id not in position_by_id or end_id not in position_by_id:
            raise ValueError(
                "Chinese master semantic sentence references an unknown cue"
            )
        start = position_by_id[start_id]
        end = position_by_id[end_id]
        if start != cursor or end < start:
            raise ValueError(
                "Chinese master semantic sentence map is not contiguous"
            )
        normalized.append({"start_id": start_id, "end_id": end_id})
        cursor = end + 1
    if not normalized or cursor != len(cue_ids):
        raise ValueError(
            "Chinese master semantic sentence map omitted cue ids"
        )
    return normalized
