from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .config import Settings
from .storage import Store


MEDIA_ARTIFACTS: dict[str, tuple[str, ...]] = {
    "cover": ("cover", "cover_generated"),
    "background_audio": ("background_audio",),
    "removed_speech": ("removed_speech",),
    "tts_audio": ("tts_audio",),
    "mixed_video": ("dubbed_video",),
    "final_video": ("final_video",),
}


def pipeline_stage_detail(
    store: Store,
    settings: Settings,
    candidate_id: str,
    stage: str,
) -> dict[str, Any]:
    candidate = store.get_candidate(candidate_id)
    artifacts = store.artifacts(candidate_id)
    root = _candidate_root(settings, candidate_id)
    metadata = candidate.get("metadata") or {}
    base: dict[str, Any] = {
        "candidate_id": candidate_id,
        "stage": stage,
        "source": {
            "title": str(candidate.get("title") or ""),
            "creator": str(candidate.get("creator_name") or ""),
            "views": int(candidate.get("views") or 0),
            "published_at": str(candidate.get("published_at") or ""),
            "thumbnail_url": str(candidate.get("thumbnail_url") or ""),
            "source_url": str(candidate.get("source_url") or ""),
            "duration_seconds": int(candidate.get("duration_seconds") or 0),
        },
    }

    if stage in {"acquire", "screen", "approval"}:
        base["kind"] = "source"
        prediction = store.latest_prediction(candidate_id)
        base["prediction"] = prediction or {}
        base["authorization"] = {
            "license_status": str(candidate.get("license_status") or ""),
            "authorized": bool(candidate.get("authorization_ref")),
        }
        return base

    if stage == "subtitle":
        subtitle_path = _first_file(
            root,
            artifacts,
            ("target_subtitle", "minimax_contextual_subtitle", "bilingual_subtitle"),
            (
                root / "localization" / "target_language_srt.srt",
                root / "subtitle-comparison" / "minimax_full_context_zh.srt",
            ),
        )
        cues = _read_srt(subtitle_path) if subtitle_path else []
        partial_cues, partial_progress = _partial_subtitle_evidence(root)
        if not cues and partial_cues:
            cues = partial_cues
        progress = (
            {
                "translated_cues": len(cues),
                "total_cues": len(cues),
                "completed_batches": partial_progress.get("total_batches", 0),
                "total_batches": partial_progress.get("total_batches", 0),
                "latest_receipt": partial_progress.get("latest_receipt", ""),
                "updated_at": partial_progress.get("updated_at", ""),
            }
            if subtitle_path and cues
            else partial_progress
        )
        base.update(
            {
                "kind": "subtitles",
                "completed": bool(subtitle_path and cues),
                "cue_count": len(cues),
                "cues": cues,
                "progress": progress,
            }
        )
        return base

    if stage == "dubbing":
        evidence = _dubbing_evidence(root, candidate_id)
        segments = evidence["segments"]
        full_audio = _media_url(candidate_id, "tts_audio") if _media_file(
            root, artifacts, "tts_audio"
        ) else ""
        base.update(
            {
                "kind": "dubbing",
                "completed": bool(full_audio),
                "full_audio_url": full_audio,
                "segments": segments,
                "progress": evidence["progress"],
                "phase": evidence["phase"],
                "phase_label": evidence["phase_label"],
            }
        )
        return base

    if stage in {"separation", "mix"}:
        asset_keys = (
            ("background_audio", "保留背景音"),
            ("removed_speech", "分离人声"),
            ("tts_audio", "中文配音总轨"),
            ("mixed_video", "混音预览"),
        )
        media = [
            {
                "key": key,
                "label": label,
                "type": "video" if key == "mixed_video" else "audio",
                "url": _media_url(candidate_id, key),
            }
            for key, label in asset_keys
            if _media_file(root, artifacts, key)
        ]
        base.update({"kind": "media", "media": media, "completed": bool(media)})
        return base

    if stage == "render":
        media: list[dict[str, str]] = []
        if _media_file(root, artifacts, "final_video"):
            media.append(
                {
                    "key": "final_video",
                    "label": "当前成片",
                    "type": "video",
                    "url": _media_url(candidate_id, "final_video"),
                }
            )
        elif _render_preview_file(root):
            media.append(
                {
                    "key": "render_preview",
                    "label": "渲染中的最新预览",
                    "type": "video",
                    "url": _media_url(candidate_id, "render_preview"),
                }
            )
        base.update({"kind": "media", "media": media, "completed": bool(media)})
        return base

    if stage == "preprocess":
        intelligence = metadata.get("intelligence") or _read_json(
            _safe_file(root, root / "intelligence.json")
        )
        base.update(
            {
                "kind": "title",
                "original_title": str(candidate.get("title") or ""),
                "chinese_title": str((intelligence or {}).get("chinese_title") or ""),
                "selection_reason": str(
                    (intelligence or {}).get("selection_reason") or ""
                ),
                "tags": list((intelligence or {}).get("tags") or []),
            }
        )
        return base

    if stage == "cover":
        available = bool(_media_file(root, artifacts, "cover"))
        base.update(
            {
                "kind": "cover",
                "completed": available,
                "image_url": _media_url(candidate_id, "cover") if available else "",
                "cover_text": str((metadata.get("intelligence") or {}).get("cover_text") or ""),
            }
        )
        return base

    if stage == "description":
        path = _artifact_file(root, artifacts, "description")
        text = _read_text(path, limit=40_000) if path else ""
        base.update({"kind": "description", "completed": bool(text), "text": text})
        return base

    base["kind"] = "summary"
    base["publication"] = {
        "bvid": str(metadata.get("bilibili_bvid") or ""),
        "published_at": str(metadata.get("bilibili_published_at") or ""),
    }
    return base


def pipeline_media_path(
    store: Store,
    settings: Settings,
    candidate_id: str,
    asset: str,
) -> Path:
    store.get_candidate(candidate_id)
    root = _candidate_root(settings, candidate_id)
    artifacts = store.artifacts(candidate_id)
    if asset == "render_preview":
        path = _render_preview_file(root)
    else:
        path = _media_file(root, artifacts, asset)
    if path is None:
        raise KeyError(f"pipeline media not found: {asset}")
    return path


def pipeline_segment_path(
    store: Store,
    settings: Settings,
    candidate_id: str,
    chunk: int,
) -> Path:
    store.get_candidate(candidate_id)
    root = _candidate_root(settings, candidate_id)
    path = _segment_audio_files(root).get(int(chunk))
    if path is None:
        raise KeyError(f"dubbing segment not found: {chunk}")
    return path


def _candidate_root(settings: Settings, candidate_id: str) -> Path:
    root = (settings.work_dir / candidate_id).resolve()
    work_root = settings.work_dir.resolve()
    if not root.is_relative_to(work_root):
        raise ValueError("invalid candidate work path")
    return root


def _media_url(candidate_id: str, asset: str) -> str:
    return (
        f"/pipeline/candidates/{quote(candidate_id, safe='')}/media/"
        f"{quote(asset, safe='')}"
    )


def _artifact_file(root: Path, artifacts: dict[str, str], key: str) -> Path | None:
    raw = artifacts.get(key)
    return _safe_file(root, Path(raw)) if raw else None


def _media_file(
    root: Path, artifacts: dict[str, str], asset: str
) -> Path | None:
    for artifact_key in MEDIA_ARTIFACTS.get(asset, ()):
        path = _artifact_file(root, artifacts, artifact_key)
        if path:
            return path
    if asset == "mixed_video":
        return _safe_file(root, root / "localization" / "video_with_tts.mp4")
    if asset == "final_video":
        return _safe_file(root, root / "localization" / "horizontal_dubbed.mp4")
    return None


def _safe_file(root: Path, path: Path | None) -> Path | None:
    if path is None:
        return None
    try:
        resolved = path.resolve()
    except OSError:
        return None
    return resolved if resolved.is_relative_to(root) and resolved.is_file() else None


def _first_file(
    root: Path,
    artifacts: dict[str, str],
    keys: tuple[str, ...],
    fallbacks: tuple[Path, ...],
) -> Path | None:
    for key in keys:
        path = _artifact_file(root, artifacts, key)
        if path:
            return path
    for fallback in fallbacks:
        path = _safe_file(root, fallback)
        if path:
            return path
    return None


def _read_text(path: Path | None, *, limit: int) -> str:
    if path is None:
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="replace")[:limit]
    except OSError:
        return ""


def _read_json(path: Path | None) -> dict[str, Any]:
    text = _read_text(path, limit=2_000_000)
    if not text:
        return {}
    try:
        value = json.loads(text)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _read_srt(path: Path) -> list[dict[str, Any]]:
    text = _read_text(path, limit=4_000_000).replace("\r\n", "\n")
    cues: list[dict[str, Any]] = []
    for block in re.split(r"\n{2,}", text.strip()):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if len(lines) < 3 or "-->" not in lines[1]:
            continue
        start, end = (part.strip() for part in lines[1].split("-->", 1))
        cues.append(
            {
                "index": int(lines[0]) if lines[0].isdigit() else len(cues) + 1,
                "start": start,
                "end": end,
                "text": " ".join(lines[2:]),
            }
        )
    return cues


def _subtitle_progress(root: Path, cue_count: int) -> dict[str, Any]:
    receipts = [
        path
        for pattern in ("*translation*.json", "*subtitle*.json")
        for path in root.glob(f"**/{pattern}")
        if path.is_file()
    ]
    latest = max(receipts, key=lambda path: path.stat().st_mtime, default=None)
    return {
        "translated_cues": cue_count,
        "latest_receipt": latest.name if latest else "",
        "updated_at": (
            datetime_from_timestamp(latest.stat().st_mtime) if latest else ""
        ),
    }


def _partial_subtitle_evidence(
    root: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    comparison = root / "subtitle-comparison"
    batch_dir = comparison / "parallel_semantic"
    plan = _read_json(_safe_file(root, batch_dir / "global_plan.json"))
    total_cues = int(plan.get("cue_count") or 0)
    total_batches = len(plan.get("plan", {}).get("semantic_sections") or [])
    source_path = _safe_file(root, comparison / "english_in_media.en.srt") or _safe_file(
        root, comparison / "english_official.en.srt"
    )
    source_by_id = {
        int(cue["index"]): cue for cue in _read_srt(source_path)
    } if source_path else {}
    translated: dict[int, str] = {}
    completed_batches = 0
    latest = None
    for receipt_path in sorted(batch_dir.glob("batch-*.json")):
        receipt = _read_json(_safe_file(root, receipt_path))
        expected_ids = receipt.get("expected_ids") or []
        translations = receipt.get("translations") or []
        if receipt.get("ok") is not True or len(expected_ids) != len(translations):
            continue
        batch_values: dict[int, str] = {}
        for item in translations:
            if not isinstance(item, dict):
                batch_values = {}
                break
            try:
                cue_id = int(item.get("id"))
            except (TypeError, ValueError):
                batch_values = {}
                break
            text = str(item.get("text") or "").strip()
            if not text or cue_id not in source_by_id:
                batch_values = {}
                break
            batch_values[cue_id] = text
        if set(batch_values) != {int(value) for value in expected_ids}:
            continue
        translated.update(batch_values)
        completed_batches += 1
        if latest is None or receipt_path.stat().st_mtime > latest.stat().st_mtime:
            latest = receipt_path
    cues = [
        {**source_by_id[cue_id], "text": translated[cue_id]}
        for cue_id in sorted(translated)
    ]
    return cues, {
        "translated_cues": len(cues),
        "total_cues": total_cues,
        "completed_batches": completed_batches,
        "total_batches": total_batches,
        "latest_receipt": latest.name if latest else "",
        "updated_at": datetime_from_timestamp(latest.stat().st_mtime) if latest else "",
    }


def _dubbing_evidence(root: Path, candidate_id: str) -> dict[str, Any]:
    localization = root / "localization"
    sentence_plan = _read_json(
        _safe_file(root, localization / "voxcpm_sentence_plan.json")
    )
    performance = _read_json(
        _safe_file(root, localization / "dubbing_performance_progress.json")
    )
    semantic_progress = _read_json(
        _safe_file(root, localization / "semantic_speech_plan.progress.json")
    )
    audio_by_chunk = _segment_audio_files(root)
    sentences = sentence_plan.get("sentences") or []
    rows: list[dict[str, Any]] = []
    for position, raw in enumerate(sentences, start=1):
        if not isinstance(raw, dict):
            continue
        sentence_id = str(raw.get("id") or f"sentence-{position:04d}")
        match = re.search(r"(\d+)$", sentence_id)
        chunk = int(match.group(1)) if match else position
        audio = audio_by_chunk.get(chunk)
        validation = _read_json(
            _safe_file(
                root,
                localization
                / "voxcpm_validation_segments"
                / f"{sentence_id}.json",
            )
        )
        validated = bool(validation.get("ok") is True)
        rows.append(
            {
                "chunk": chunk,
                "sentence_id": sentence_id,
                "start_ms": int(raw.get("start_ms") or 0),
                "end_ms": int(raw.get("end_ms") or 0),
                "text": str(
                    raw.get("display_text")
                    or raw.get("subtitle_text")
                    or raw.get("spoken_text")
                    or ""
                ),
                "spoken_text": str(raw.get("spoken_text") or ""),
                "status": (
                    "validated" if validated else "completed" if audio else "waiting"
                ),
                "validated": validated,
                "audio_filename": audio.name if audio else "",
                "audio_url": (
                    f"/pipeline/candidates/{quote(candidate_id, safe='')}/segments/{chunk}"
                    if audio
                    else ""
                ),
            }
        )
    completed = sum(bool(item["audio_url"]) for item in rows)
    validated = sum(bool(item["validated"]) for item in rows)
    if not (localization / "semantic_speech_plan.json").is_file():
        completed_tokens = int(semantic_progress.get("completed_token_count") or 0)
        total_tokens = int(semantic_progress.get("total_token_count") or 0)
        phase, label = "semantic_planning", (
            f"正在生成配音语义断句计划 · {completed_tokens}/{total_tokens} 字"
            if total_tokens
            else "正在生成配音语义断句计划"
        )
    elif not (localization / "spoken_text_plan.json").is_file():
        phase, label = "pronunciation_planning", "正在生成逐段口播读法"
    elif not sentence_plan:
        phase, label = "reference_preparation", "正在提取并筛选原声参考音"
    elif completed < len(rows):
        phase, label = "synthesizing", "正在由 VoxCPM 并行生成分段录音"
    elif validated < len(rows):
        phase, label = "validating", "正在逐段校验发音与时间轴"
    else:
        phase, label = "assembling", "分段录音已通过校验，正在拼接总轨"
    if performance.get("status") == "failed":
        phase, label = "failed", "配音分段校验失败"
    updated_candidates = [
        path
        for path in (
            localization / "semantic_speech_plan.json",
            localization / "spoken_text_plan.json",
            localization / "voxcpm_sentence_plan.json",
            localization / "dubbing_performance_progress.json",
            *audio_by_chunk.values(),
        )
        if path.is_file()
    ]
    latest = max(
        updated_candidates,
        key=lambda path: path.stat().st_mtime,
        default=None,
    )
    return {
        "segments": rows,
        "phase": phase,
        "phase_label": label,
        "progress": {
            "completed": completed,
            "validated": validated,
            "total": len(rows),
            "status": str(performance.get("status") or phase),
            "planned_tokens": int(semantic_progress.get("completed_token_count") or 0),
            "total_tokens": int(semantic_progress.get("total_token_count") or 0),
            "updated_at": datetime_from_timestamp(latest.stat().st_mtime) if latest else "",
        },
    }


def _segment_audio_files(root: Path) -> dict[int, Path]:
    found: dict[int, Path] = {}
    directory = root / "localization" / "voxcpm_segments"
    if not directory.is_dir():
        return found
    for path in directory.glob("sentence-*.wav"):
        if ".raw.wav" in path.name or ".rewrite" in path.name:
            continue
        match = re.match(r"^sentence-(\d{4})\.wav$", path.name)
        safe = _safe_file(root, path)
        if match and safe:
            found[int(match.group(1))] = safe
    return found


def _render_preview_file(root: Path) -> Path | None:
    candidates = [
        path
        for path in (root / "localization").glob("render_probe*.mp4")
        if _safe_file(root, path)
    ]
    return max(candidates, key=lambda path: path.stat().st_mtime, default=None)


def datetime_from_timestamp(value: float) -> str:
    from datetime import datetime

    return datetime.fromtimestamp(value).astimezone().isoformat()
