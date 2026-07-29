from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import Settings
from .storage import Store


STAGES = (
    ("acquire", "自动获取", ("youtube.radar", "radar.scan", "discovery.followed", "discovery.topic")),
    ("screen", "预测筛选", ("dedupe.all",)),
    ("preprocess", "标题制作", ("candidate.preprocess",)),
    ("cover", "封面生成", ()),
    ("description", "简介与转载声明", ()),
    ("approval", "自动门禁", ()),
    ("subtitle", "中文字幕", ("candidate.subtitle_compare",)),
    ("separation", "音轨分离", ("candidate.audio_separate",)),
    ("dubbing", "中文配音", ("candidate.localize",)),
    ("mix", "音轨混音", ()),
    ("render", "成片渲染", ()),
    ("quality", "成片质检", ()),
    ("publish", "B站发布", ()),
    ("feedback", "下一轮搜索选题", ("production.campaign",)),
)

ARTIFACT_STAGE = {
    "cover": "cover",
    "description": "description",
    "intelligence": "preprocess",
    "source_subtitle": "preprocess",
    "english_official_subtitle": "subtitle",
    "minimax_contextual_subtitle": "subtitle",
    "subtitle_comparison": "subtitle",
    "target_subtitle": "subtitle",
    "bilingual_subtitle": "subtitle",
    "background_audio": "separation",
    "removed_speech": "separation",
    "audio_separation_receipt": "separation",
    "tts_audio": "dubbing",
    "tts_receipt": "dubbing",
    "tts_chunk_plan": "dubbing",
    "dubbed_video": "mix",
    "final_video": "render",
}

RECEIPT_STAGE = {
    "agent_preprocess": "preprocess",
    "cover_reference": "cover",
    "cover_prompt_localization": "cover",
    "cover_generation": "cover",
    "description_generation": "description",
    "approval_gate": "approval",
    "subtitle_compare": "subtitle",
    "audio_separate": "separation",
    "localize": "render",
    "quality_gate": "quality",
    "publish": "publish",
}

FAILURE_WORDS = ("failed", "dead", "error", "blocked")
MANUAL_STAGE = {
    "dedupe": "screen",
    "semantic_enrichment": "preprocess",
    "title_generation": "preprocess",
    "cover_generation": "cover",
    "description_generation": "description",
    "approval_gate": "approval",
    "subtitle_full_context": "subtitle",
    "audio_separation": "separation",
    "dubbing": "dubbing",
    "mix": "mix",
    "render": "render",
    "dubbing_mix_render": "dubbing",
    "quality_gate": "quality",
    "publish": "publish",
    "round_discovery": "feedback",
    "round_selection": "feedback",
}
STAGE_PHASE = {
    "acquire": 1,
    "screen": 2,
    "approval": 3,
    "subtitle": 4,
    "separation": 4,
    "dubbing": 5,
    "mix": 6,
    "render": 7,
    "preprocess": 8,
    "cover": 9,
    "description": 9,
    "quality": 10,
    "publish": 11,
    "feedback": 12,
}
PROJECT_COLORS = (
    "#4d9fff",
    "#ff6577",
    "#a879ff",
    "#24c8a5",
    "#f2a84b",
    "#e968c4",
    "#4fc3e8",
    "#91be55",
)


def pipeline_snapshot(
    store: Store,
    settings: Settings,
    readiness: dict[str, Any],
) -> dict[str, Any]:
    jobs = store.list_jobs(limit=200)
    receipts = store.list_stage_receipts(limit=300)
    candidates = store.list_candidates()
    readiness_by_name = {
        item["name"]: item for item in readiness.get("checks", [])
    }
    evidence: dict[str, list[dict[str, Any]]] = {
        key: [] for key, _, _ in STAGES
    }
    events: list[dict[str, Any]] = []

    focus_runs: list[dict[str, Any]] = []
    failed_runs: list[dict[str, Any]] = []
    manual_events = _latest_manual_run_events(settings)
    for manual_event in manual_events:
        evidence[manual_event["stage"]].append(manual_event)
        events.append(manual_event)
    if manual_events:
        manual_run = {
            "events": manual_events,
            "at": max(str(event["at"]) for event in manual_events),
            "run_id": str(manual_events[0].get("run_id") or ""),
            "trace_id": str(manual_events[0].get("trace_id") or ""),
            "candidate_id": str(manual_events[0].get("candidate_id") or ""),
        }
        if any(event["status"] == "running" for event in manual_events):
            focus_runs.append(manual_run)
        else:
            failed_runs.append(manual_run)

    for job in jobs:
        internal_stage_events = (
            _production_stage_events(store, settings, job)
            if job["kind"] == "candidate.production"
            else []
        )
        if internal_stage_events:
            for event in internal_stage_events:
                evidence[event["stage"]].append(event)
                events.append(event)
            run = {
                "events": internal_stage_events,
                "at": max(str(event["at"]) for event in internal_stage_events),
                "run_id": job["id"],
                "trace_id": job["id"][:12],
                "candidate_id": str(
                    (job.get("payload") or {}).get("candidate_id") or ""
                ),
            }
            if job["status"] == "running":
                focus_runs.append(run)
            elif job["status"] in {"dead", "cancelled", "failed"}:
                failed_runs.append(run)
            continue
        stage = _stage_for_job(job["kind"])
        if not stage:
            continue
        event = {
            "id": f"job:{job['id']}",
            "stage": stage,
            "status": job["status"],
            "source": "task",
            "label": job["kind"],
            "at": job["updated_at"],
            "duration_ms": _duration_ms(job["created_at"], job["updated_at"]),
            "attempt": job["attempts"],
            "max_attempts": job["max_attempts"],
            "trace_id": job["id"],
            "error": _safe_error(job.get("last_error")),
        }
        evidence[stage].append(event)
        events.append(event)

    if not focus_runs and failed_runs:
        focus_runs.append(max(failed_runs, key=lambda item: item["at"]))

    for receipt in receipts:
        stage = RECEIPT_STAGE.get(receipt["stage"])
        if not stage:
            continue
        payload = receipt.get("payload") or {}
        event = {
            "id": f"receipt:{receipt['id']}",
            "stage": stage,
            "status": receipt["status"],
            "source": "receipt",
            "label": receipt["stage"],
            "at": receipt["finished_at"],
            "duration_ms": _duration_ms(
                receipt["started_at"], receipt["finished_at"]
            ),
            "candidate_id": receipt["candidate_id"],
            "trace_id": receipt["input_hash"][:12],
            "error": _safe_error(payload.get("error")),
        }
        evidence[stage].append(event)
        events.append(event)
    artifact_counts = {key: 0 for key, _, _ in STAGES}
    published = 0
    outcomes = 0
    for candidate in candidates:
        artifacts = store.artifacts(candidate["id"])
        seen_stages = {ARTIFACT_STAGE[kind] for kind in artifacts if kind in ARTIFACT_STAGE}
        for stage in seen_stages:
            artifact_counts[stage] += 1
        if candidate["state"] == "published":
            published += 1
        if store.has_outcome(candidate["id"]):
            outcomes += 1

    dependencies = {
        "acquire": ("youtube_api", "tool_yt-dlp"),
        "screen": ("minimax_m3",),
        "preprocess": ("minimax_m3", "tool_yt-dlp"),
        "cover": ("minimax_m3", "cover_generation"),
        "description": ("minimax_m3",),
        "approval": (),
        "subtitle": ("minimax_m3", "krillinai", "tool_yt-dlp", "tool_ffmpeg"),
        "separation": ("audio_separator", "tool_ffmpeg"),
        "dubbing": ("minimax_tts",),
        "mix": ("tool_ffmpeg",),
        "render": ("krillinai", "tool_ffmpeg"),
        "quality": ("tool_ffmpeg",),
        "publish": ("social_auto_upload", "bilibili_account"),
        "feedback": ("bilibili_account", "task_storage"),
    }
    counts = {
        "acquire": len(candidates),
        "screen": sum(store.latest_prediction(c["id"]) is not None for c in candidates),
        "preprocess": artifact_counts["preprocess"],
        "cover": artifact_counts["cover"],
        "description": artifact_counts["description"],
        "approval": sum(
            candidate["state"] in {"approved", "published"}
            for candidate in candidates
        ),
        "subtitle": artifact_counts["subtitle"],
        "separation": artifact_counts["separation"],
        "dubbing": artifact_counts["dubbing"],
        "mix": artifact_counts["mix"],
        "render": artifact_counts["render"],
        "quality": artifact_counts["quality"],
        "publish": published,
        "feedback": outcomes,
    }
    stage_rows = []
    for order, (key, label, _) in enumerate(STAGES, start=1):
        recent = sorted(evidence[key], key=lambda item: item["at"], reverse=True)
        latest = recent[0] if recent else None
        failed = latest if latest and _is_failure(latest["status"]) else None
        running = latest if latest and latest["status"] == "running" else None
        blockers = [
            readiness_by_name[name]
            for name in dependencies[key]
            if name in readiness_by_name
            and readiness_by_name[name]["status"] == "blocked"
        ]
        if failed:
            status = "failed"
        elif running:
            status = "running"
        elif blockers:
            status = "blocked"
        elif latest and latest["status"] == "succeeded":
            status = "succeeded"
        elif counts[key] > 0:
            status = "succeeded"
        else:
            status = "ready"
        stage_rows.append(
            {
                "key": key,
                "order": order,
                "label": label,
                "status": status,
                "count": counts[key],
                "trace_count": len(recent),
                "latest_at": latest and latest["at"],
                "last_duration_ms": latest and latest["duration_ms"],
                "last_trace_id": latest and latest["trace_id"],
                "last_error": latest and latest.get("error", ""),
                "active_detail": running and running.get("detail"),
                "active_candidate_id": running and running.get("candidate_id"),
                "blockers": [
                    {
                        "name": item["name"],
                        "detail": item["detail"],
                        "remediation": item["remediation"],
                    }
                    for item in blockers
                ],
            }
        )

    focus_runs = _latest_run_per_candidate(focus_runs)
    focus_run = max(focus_runs, key=lambda item: item["at"]) if focus_runs else None
    candidate_by_id = {str(item["id"]): item for item in candidates}
    focus_candidate = (
        candidate_by_id.get(str(focus_run.get("candidate_id") or ""))
        if focus_run
        else None
    )
    focus_title = (
        str((focus_candidate or {}).get("title") or "")
        if focus_run
        else None
    )
    project_rows: list[dict[str, Any]] = []
    if focus_runs:
        project_colors = _allocate_project_colors(
            str(run.get("candidate_id") or "") for run in focus_runs
        )
        project_rows = _scope_stage_rows_to_runs(
            stage_rows,
            focus_runs,
            candidate_by_id,
            project_colors,
        )

    events.sort(key=lambda item: item["at"], reverse=True)
    all_events = events[:100]
    focus_events = (
        sorted(
            focus_run.get("events", []),
            key=lambda item: item["at"],
            reverse=True,
        )[:100]
        if focus_run
        else all_events
    )
    first_failure = next(
        (
            {
                "stage": row["key"],
                "stage_label": row["label"],
                "status": row["status"],
                "error": (
                    row.get("last_error", "")
                    or (row["blockers"][0]["detail"] if row["blockers"] else "")
                ),
                "remediation": (
                    row["blockers"][0]["remediation"] if row["blockers"] else
                    "Open the matching task receipt and retry only this stage."
                ),
                "trace_id": row["last_trace_id"],
            }
            for row in stage_rows
            if row["status"] in {"failed", "blocked"}
        ),
        None,
    )
    active_rows = [row for row in stage_rows if row["status"] == "running"]
    active = active_rows[0] if active_rows else None
    return {
        "version": "pipeline-monitor-v2",
        "generated_at": datetime.now().astimezone().isoformat(),
        "overall": (
            "failed"
            if any(row["status"] == "failed" for row in stage_rows)
            else "blocked"
            if first_failure
            else "running"
            if active
            else "ready"
        ),
        "active_stage": active and active["key"],
        "active_stages": [row["key"] for row in active_rows],
        "active_detail": active and active.get("active_detail"),
        "active_candidate_id": active and active.get("active_candidate_id"),
        "view_mode": (
            "multi_run"
            if len(project_rows) > 1
            else "current_run"
            if focus_run
            else "aggregate"
        ),
        "focus_title": focus_title,
        "focus_run_id": focus_run and focus_run.get("run_id"),
        "focus_trace_id": focus_run and focus_run["trace_id"],
        "focus_candidate_id": focus_run and focus_run["candidate_id"],
        "focus_trace_ids": [run["trace_id"] for run in focus_runs],
        "projects": project_rows,
        "first_failure": first_failure,
        "stages": stage_rows,
        "events": focus_events,
        "all_events": all_events,
    }


def _scope_stage_rows_to_focus(
    stage_rows: list[dict[str, Any]],
    focus_run: dict[str, Any],
) -> None:
    """Project aggregate evidence onto one active production execution."""
    focus_by_stage = {
        str(event["stage"]): event for event in focus_run.get("events", [])
    }
    reached_phase = max(
        (STAGE_PHASE.get(stage, 0) for stage in focus_by_stage),
        default=0,
    )
    for row in stage_rows:
        historical_status = str(row["status"])
        row["historical_status"] = historical_status
        event = focus_by_stage.get(str(row["key"]))
        if event:
            status = str(event.get("status") or "")
            row["status"] = (
                "failed"
                if _is_failure(status)
                else "running"
                if status == "running"
                else "succeeded"
                if status == "succeeded"
                else "waiting"
            )
            row["latest_at"] = event.get("at")
            row["last_duration_ms"] = event.get("duration_ms")
            row["last_trace_id"] = event.get("trace_id")
            row["last_error"] = event.get("error", "")
            row["active_detail"] = (
                event.get("detail") if row["status"] == "running" else None
            )
            row["active_candidate_id"] = (
                event.get("candidate_id") if row["status"] == "running" else None
            )
            continue
        phase = STAGE_PHASE.get(str(row["key"]), 0)
        row["status"] = (
            "reused"
            if phase < reached_phase and historical_status == "succeeded"
            else "waiting"
        )
        row["active_detail"] = None
        row["active_candidate_id"] = None
        row["last_error"] = ""


def _allocate_project_colors(candidate_ids: Any) -> dict[str, str]:
    """Assign visually distinct, deterministic palette colors to active projects."""
    assigned: dict[str, str] = {}
    used: set[str] = set()
    for candidate_id in sorted({value for value in candidate_ids if value}):
        seed = int(hashlib.sha256(candidate_id.encode("utf-8")).hexdigest()[:8], 16)
        for offset in range(len(PROJECT_COLORS)):
            color = PROJECT_COLORS[(seed + offset) % len(PROJECT_COLORS)]
            if color not in used:
                break
        assigned[candidate_id] = color
        used.add(color)
    return assigned


def _latest_run_per_candidate(
    runs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for run in runs:
        candidate_id = str(run.get("candidate_id") or "")
        key = candidate_id or str(run.get("trace_id") or "")
        current = latest.get(key)
        if current is None or str(run.get("at") or "") > str(current.get("at") or ""):
            latest[key] = run
    return list(latest.values())


def _scope_stage_rows_to_runs(
    stage_rows: list[dict[str, Any]],
    runs: list[dict[str, Any]],
    candidate_by_id: dict[str, dict[str, Any]],
    colors: dict[str, str],
) -> list[dict[str, Any]]:
    projects: list[dict[str, Any]] = []
    projections: dict[str, list[dict[str, Any]]] = {
        str(row["key"]): [] for row in stage_rows
    }
    for run in sorted(runs, key=lambda item: str(item.get("at") or "")):
        candidate_id = str(run.get("candidate_id") or "")
        candidate = candidate_by_id.get(candidate_id) or {}
        project = {
            "candidate_id": candidate_id,
            "title": str(candidate.get("title") or f"候选 {candidate_id[:8]}"),
            "color": colors.get(candidate_id, PROJECT_COLORS[0]),
            "run_id": str(run.get("run_id") or ""),
            "trace_id": str(run.get("trace_id") or ""),
        }
        projects.append(project)
        focus_by_stage = {
            str(event["stage"]): event for event in run.get("events", [])
        }
        reached_phase = max(
            (STAGE_PHASE.get(stage, 0) for stage in focus_by_stage),
            default=0,
        )
        for row in stage_rows:
            key = str(row["key"])
            event = focus_by_stage.get(key)
            if event:
                raw_status = str(event.get("status") or "")
                status = (
                    "failed"
                    if _is_failure(raw_status)
                    else "running"
                    if raw_status == "running"
                    else "succeeded"
                    if raw_status == "succeeded"
                    else "waiting"
                )
            else:
                status = (
                    "reused"
                    if STAGE_PHASE.get(key, 0) < reached_phase
                    else "waiting"
                )
            projections[key].append(
                {
                    **project,
                    "status": status,
                    "at": event and event.get("at"),
                    "detail": event and event.get("detail"),
                    "duration_ms": event and event.get("duration_ms"),
                }
            )

    for row in stage_rows:
        key = str(row["key"])
        stage_projects = projections[key]
        row["historical_status"] = str(row["status"])
        row["projects"] = stage_projects
        statuses = {str(item["status"]) for item in stage_projects}
        row["status"] = (
            "failed"
            if "failed" in statuses
            else "running"
            if "running" in statuses
            else "succeeded"
            if statuses and statuses <= {"succeeded", "reused"}
            else "waiting"
        )
        running = next(
            (
                item
                for item in reversed(stage_projects)
                if item["status"] == "running"
            ),
            None,
        )
        latest = max(
            (item for item in stage_projects if item.get("at")),
            key=lambda item: str(item["at"]),
            default=None,
        )
        row["active_detail"] = running and running.get("detail")
        row["active_candidate_id"] = running and running.get("candidate_id")
        if latest:
            row["latest_at"] = latest.get("at")
            row["last_duration_ms"] = latest.get("duration_ms")
            row["last_trace_id"] = latest.get("trace_id")
    return projects


def _stage_for_job(kind: str) -> str | None:
    for key, _, kinds in STAGES:
        if kind in kinds:
            return key
    return None


def _production_stage_events(
    store: Store, settings: Settings, job: dict[str, Any]
) -> list[dict[str, Any]]:
    candidate_id = str((job.get("payload") or {}).get("candidate_id") or "")
    latest_by_stage: dict[str, dict[str, Any]] = {}
    for index, raw in enumerate(store.job_events(job["id"])):
        if not raw["event"].startswith("stage_"):
            continue
        payload = raw.get("payload") or {}
        stage_name = str(payload.get("stage") or "")
        monitor_stages = _monitor_stages(stage_name, str(payload.get("status") or ""))
        if not monitor_stages:
            continue
        status = str(payload.get("status") or raw["event"][6:])
        for monitor_stage in monitor_stages:
            latest_by_stage[monitor_stage] = {
                "id": f"job-stage:{job['id']}:{index}:{monitor_stage}",
                "stage": monitor_stage,
                "status": status,
                "source": "task_stage",
                "label": _manual_stage_label(
                    monitor_stage if stage_name == "dubbing_mix_render" else stage_name
                ),
                "at": raw["created_at"],
                "duration_ms": None,
                "candidate_id": str(payload.get("candidate_id") or candidate_id),
                "run_id": job["id"],
                "trace_id": job["id"][:12],
                "error": _safe_error(payload.get("error")),
                "detail": _manual_stage_detail(
                    monitor_stage if stage_name == "dubbing_mix_render" else stage_name,
                    settings.work_dir / candidate_id / "localization",
                ),
            }
    return list(latest_by_stage.values())


def _latest_manual_run_events(settings: Settings) -> list[dict[str, Any]]:
    receipts = sorted(
        settings.work_dir.glob("*/localization/manual_localization_run.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for receipt_path in receipts:
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        status = str(receipt.get("status") or "").casefold()
        if status not in {"running", "failed"}:
            continue
        candidate_id = str(receipt.get("candidate_id") or receipt_path.parents[1].name)
        rows = receipt.get("stages")
        recorded_rows = [
            row
            for row in (rows if isinstance(rows, list) else [])
            if isinstance(row, dict) and row.get("stage")
        ]
        active_recorded = any(
            str(row.get("status") or "") in {"running", "failed"}
            for row in recorded_rows
        )
        if active_recorded:
            active_rows = [
                (
                    str(row.get("stage") or ""),
                    str(
                        row.get("finished_at")
                        or row.get("started_at")
                        or receipt.get("started_at")
                        or ""
                    ),
                    str(row.get("status") or "waiting"),
                    (
                        row.get("error")
                        if isinstance(row.get("error"), dict)
                        else {"error": row.get("error")} if row.get("error") else {}
                    ),
                )
                for row in recorded_rows
            ]
        else:
            stage_name, stage_started_at = _manual_active_stage(receipt)
            error = (
                receipt.get("error")
                if isinstance(receipt.get("error"), dict)
                else {}
            )
            active_rows = [
                *[
                    (
                        str(row.get("stage") or ""),
                        str(
                            row.get("finished_at")
                            or row.get("started_at")
                            or receipt.get("started_at")
                            or ""
                        ),
                        str(row.get("status") or "succeeded"),
                        {},
                    )
                    for row in recorded_rows
                ],
                (stage_name, stage_started_at, status, error),
            ]
        events: list[dict[str, Any]] = []
        for index, (stage_name, at, stage_status, error) in enumerate(active_rows):
            monitor_stages = _monitor_stages(stage_name, stage_status)
            if not monitor_stages:
                continue
            for monitor_stage in monitor_stages:
                detail_stage = (
                    monitor_stage
                    if stage_name == "dubbing_mix_render"
                    else stage_name
                )
                events.append(
                    {
                        "id": (
                            f"manual:{receipt.get('run_id') or receipt_path.stat().st_mtime_ns}"
                            f":{index}:{monitor_stage}"
                        ),
                        "stage": monitor_stage,
                        "status": stage_status,
                        "source": "manual_run",
                        "label": _manual_stage_label(detail_stage),
                        "at": at,
                        "duration_ms": _duration_ms(
                            at, datetime.now().astimezone().isoformat()
                        ),
                        "candidate_id": candidate_id,
                        "run_id": str(receipt.get("run_id") or ""),
                        "trace_id": str(receipt.get("run_id") or "")[:12],
                        "error": _safe_error(error.get("error")),
                        "detail": _manual_stage_detail(
                            detail_stage, receipt_path.parent
                        ),
                    }
                )
        return events
    return []


def _monitor_stages(stage: str, status: str) -> tuple[str, ...]:
    """Project the old composite localization receipt without inventing progress."""
    if stage == "dubbing_mix_render":
        return (
            ("dubbing", "mix", "render")
            if status == "succeeded"
            else ("dubbing",)
        )
    mapped = MANUAL_STAGE.get(stage)
    return (mapped,) if mapped else ()


def _manual_active_stage(receipt: dict[str, Any]) -> tuple[str, str]:
    stages = receipt.get("stages")
    rows = stages if isinstance(stages, list) else []
    failed = next(
        (
            row
            for row in reversed(rows)
            if isinstance(row, dict) and row.get("status") == "failed"
        ),
        None,
    )
    if failed:
        return str(failed.get("stage") or ""), str(
            failed.get("finished_at") or receipt.get("started_at") or ""
        )
    succeeded = [
        row
        for row in rows
        if isinstance(row, dict) and row.get("status") == "succeeded"
    ]
    if not succeeded:
        return "dedupe", str(receipt.get("started_at") or "")
    completed = {str(row.get("stage") or "") for row in succeeded}
    if "quality_gate" in completed:
        next_stage = "publish"
    elif "render" in completed or "dubbing_mix_render" in completed:
        next_stage = "quality_gate"
    elif "mix" in completed:
        next_stage = "render"
    elif "dubbing" in completed:
        next_stage = "mix"
    elif completed & {"subtitle_full_context", "audio_separation"}:
        next_stage = (
            "dubbing"
            if {"subtitle_full_context", "audio_separation"} <= completed
            else "subtitle_full_context"
            if "subtitle_full_context" not in completed
            else "audio_separation"
        )
    elif "approval_gate" in completed:
        next_stage = "subtitle_full_context"
    elif completed & {"cover_generation", "description_generation"}:
        next_stage = (
            "approval_gate"
            if {"cover_generation", "description_generation"} <= completed
            else "cover_generation"
            if "cover_generation" not in completed
            else "description_generation"
        )
    elif "semantic_enrichment" in completed:
        next_stage = "cover_generation"
    elif "dedupe" in completed:
        next_stage = "semantic_enrichment"
    else:
        next_stage = "dedupe"
    latest = succeeded[-1]
    return next_stage, str(
        latest.get("finished_at") or receipt.get("started_at") or ""
    )


def _manual_stage_label(stage: str) -> str:
    return {
        "dedupe": "B站去重验证",
        "semantic_enrichment": "MiniMax 候选内容分析",
        "cover_generation": "封面重绘与生成",
        "description_generation": "简介与转载声明",
        "approval_gate": "无人值守自动门禁",
        "subtitle_full_context": "MiniMax 全文字幕翻译",
        "audio_separation": "BS-RoFormer 音轨分离",
        "dubbing": "中文配音合成",
        "mix": "背景音与中文配音混合",
        "render": "字幕与视频成片渲染",
        "dubbing_mix_render": "旧版配音、混音与渲染",
        "quality_gate": "成片完整性质检",
        "publish": "B站发布",
    }.get(stage, stage)


def _manual_stage_detail(stage: str, localization_dir: Path) -> str:
    if stage == "dedupe":
        return "正在核验UP主与候选视频是否已在B站存在"
    if stage == "semantic_enrichment":
        return "正在下载完整原字幕并生成中文标题、简介与标签"
    if stage == "cover_generation":
        return "正在理解原封面并生成中文封面"
    if stage == "description_generation":
        return "正在生成中文简介与转载来源声明"
    if stage == "approval_gate":
        return "正在核验授权、去重结果与预制作产物"
    if stage == "subtitle_full_context":
        return "正在进行一次全文流式翻译"
    if stage == "audio_separation":
        partials = list(localization_dir.glob("origin_video*.part"))
        partial_bytes = sum(path.stat().st_size for path in partials)
        if partials:
            return f"正在下载原视频 · {_file_size(partial_bytes)}"
        if (localization_dir / "origin_video.mp4").is_file():
            output_dir = localization_dir / "audio_separation"
            if list(output_dir.glob("*.wav")):
                return "正在写出人声与背景音轨"
            return "正在分离人声与背景音"
        return "正在准备原视频"
    if stage in {"dubbing", "dubbing_mix_render"}:
        segment_dirs = (
            localization_dir / "minimax_tts_segments",
            localization_dir / "index_tts2_segments",
        )
        segment_count = sum(
            len(list(directory.glob("*.receipt.json")))
            for directory in segment_dirs
            if directory.is_dir()
        )
        if segment_count:
            return f"正在分段生成中文配音 · 已完成 {segment_count} 段"
        return "正在按字幕语义段落生成中文语音"
    if stage == "mix":
        return "正在保留背景声并混入中文配音音轨"
    if stage == "render":
        return "正在烧录中文字幕并封装最终成片"
    if stage == "quality_gate":
        return "正在检查视频、封面、简介、字幕与音轨完整性"
    if stage == "publish":
        return "正在提交B站并等待发布回执"
    return "正在处理"


def _file_size(value: int) -> str:
    size = float(max(0, value))
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            precision = 0 if unit in {"B", "KB"} else 1
            return f"{size:.{precision}f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def _is_failure(status: str) -> bool:
    normalized = str(status).casefold()
    return any(word in normalized for word in FAILURE_WORDS)


def _safe_error(value: Any) -> str:
    if not value:
        return ""
    safe = str(value).replace("\r", " ").replace("\n", " ")
    safe = re.sub(
        r"(?i)(access_key|access_token|refresh_token|api[_-]?key)"
        r"=([^&\s]+)",
        r"\1=<redacted>",
        safe,
    )
    safe = re.sub(r"(?i)Bearer\s+[A-Za-z0-9._~+/=-]+", "Bearer <redacted>", safe)
    return safe[:500]


def _duration_ms(start: str, end: str) -> int | None:
    try:
        return max(
            0,
            round(
                (
                    datetime.fromisoformat(end.replace("Z", "+00:00"))
                    - datetime.fromisoformat(start.replace("Z", "+00:00"))
                ).total_seconds()
                * 1000
            ),
        )
    except (TypeError, ValueError):
        return None
