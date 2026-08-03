from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import Settings
from .runtime.resources import PRIMARY_GPU_RESOURCE
from .storage import Store


STAGES = (
    ("acquire", "自动获取", ("youtube.radar", "radar.scan", "discovery.followed", "discovery.topic")),
    ("screen", "预测筛选", ("dedupe.all",)),
    (
        "preprocess",
        "标题制作",
        ("candidate.preprocess", "candidate.production.stage.intelligence"),
    ),
    ("cover", "封面生成", ("candidate.production.stage.cover",)),
    (
        "description",
        "简介与原作声明",
        ("candidate.production.stage.description",),
    ),
    (
        "approval",
        "自动门禁",
        (
            "candidate.production.stage.approval",
            "candidate.production.stage.final_approval",
        ),
    ),
    ("subtitle", "中文字幕", ("candidate.subtitle_compare",)),
    ("separation", "音轨分离", ("candidate.audio_separate",)),
    (
        "dubbing",
        "中文配音",
        ("candidate.localize", "candidate.production.stage.localization"),
    ),
    ("mix", "音轨混音", ()),
    ("render", "成片渲染", ()),
    ("quality", "成片质检", ("candidate.production.stage.quality",)),
    ("publish", "B站发布", ("candidate.production.stage.publish",)),
    (
        "feedback",
        "下一轮搜索选题",
        ("production.campaign", "production.campaign.selection"),
    ),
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
    production_faults = store.list_production_faults(limit=100)
    active_candidate_jobs = [
        job
        for job in jobs
        if str(job.get("kind") or "").startswith("candidate.production")
        and job.get("status") in {"queued", "running"}
        and (job.get("payload") or {}).get("candidate_id")
    ]
    active_candidate_ids = {
        str((job.get("payload") or {}).get("candidate_id") or "")
        for job in active_candidate_jobs
    }
    resource_leases = store.list_resource_leases()
    gpu_memory_in_use_gib = sum(
        int(lease.get("units") or 1)
        for lease in resource_leases
        if lease.get("resource") == PRIMARY_GPU_RESOURCE
    )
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
            active_candidate_ids.add(str(manual_run.get("candidate_id") or ""))
        else:
            failed_runs.append(manual_run)

    for job in jobs:
        internal_stage_events = (
            _production_stage_events(store, settings, job)
            if str(job["kind"]).startswith("candidate.production")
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
            "candidate_id": str(
                (job.get("payload") or {}).get("candidate_id") or ""
            ),
            "run_id": str(job["id"]),
            "trace_id": job["id"],
            "error": _safe_error(job.get("last_error")),
        }
        evidence[stage].append(event)
        events.append(event)

    if not focus_runs and not active_candidate_ids and failed_runs:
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

    for candidate_id in sorted(active_candidate_ids):
        candidate_jobs = [
            job
            for job in active_candidate_jobs
            if str((job.get("payload") or {}).get("candidate_id") or "")
            == candidate_id
        ]
        candidate_job_ids = {
            str(job.get("id") or "")
            for job in jobs
            if str(job.get("kind") or "").startswith("candidate.production")
            and str((job.get("payload") or {}).get("candidate_id") or "")
            == candidate_id
        }
        candidate_events = [
            event
            for event in events
            if str(event.get("candidate_id") or "") == candidate_id
            and str(event.get("run_id") or "") in candidate_job_ids
        ]
        latest_job = max(
            candidate_jobs,
            key=lambda item: str(item.get("updated_at") or ""),
            default=None,
        )
        if candidate_events or latest_job:
            focus_runs.append(
                {
                    "events": candidate_events,
                    "at": max(
                        [str(event.get("at") or "") for event in candidate_events]
                        + [str((latest_job or {}).get("updated_at") or "")]
                    ),
                    "run_id": _candidate_run_id(candidate_jobs),
                    "trace_id": _candidate_run_id(candidate_jobs)[:12],
                    "candidate_id": candidate_id,
                }
            )
    artifact_counts = {key: 0 for key, _, _ in STAGES}
    inventory = store.candidate_evidence_inventory()
    artifact_kinds_by_candidate = inventory["artifact_kinds_by_candidate"]
    published = 0
    for candidate in candidates:
        artifact_kinds = artifact_kinds_by_candidate.get(candidate["id"], set())
        seen_stages = {
            ARTIFACT_STAGE[kind]
            for kind in artifact_kinds
            if kind in ARTIFACT_STAGE
        }
        for stage in seen_stages:
            artifact_counts[stage] += 1
        if candidate["state"] == "published":
            published += 1

    dependencies = {
        "acquire": ("youtube_api", "tool_yt-dlp"),
        "screen": ("minimax_m3",),
        "preprocess": ("minimax_m3", "tool_yt-dlp"),
        "cover": ("minimax_m3", "cover_generation"),
        "description": ("minimax_m3",),
        "approval": (),
        "subtitle": ("minimax_m3", "krillinai", "tool_yt-dlp", "tool_ffmpeg"),
        "separation": ("audio_separator", "tool_ffmpeg"),
        "dubbing": ("voxcpm", "dubbing_analysis_v2"),
        "mix": ("tool_ffmpeg",),
        "render": ("krillinai", "tool_ffmpeg"),
        "quality": ("tool_ffmpeg",),
        "publish": ("social_auto_upload", "bilibili_account"),
        "feedback": ("bilibili_account", "task_storage"),
    }
    counts = {
        "acquire": len(candidates),
        "screen": len(inventory["prediction_candidate_ids"]),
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
        "feedback": len(inventory["outcome_candidate_ids"]),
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
    video_queue = _video_queue_rows(
        active_candidate_jobs,
        active_candidate_ids,
        candidates,
        events,
    )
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
        "version": "pipeline-monitor-v3",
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
        "parallelism": {
            "worker_concurrency": settings.worker_concurrency,
            "campaign_wip": settings.production_campaign_wip,
            "prepared_buffer_target": max(
                0, settings.production_campaign_wip - 1
            ),
            "active_candidate_jobs": len(
                {
                    str(job.get("payload", {}).get("candidate_id") or "")
                    for job in jobs
                    if str(job["kind"]).startswith("candidate.production")
                    and job["status"] in {"queued", "running"}
                    and job.get("payload", {}).get("candidate_id")
                }
            ),
            "gpu_memory_budget_gib": settings.gpu_memory_budget_gib,
            "gpu_memory_in_use_gib": gpu_memory_in_use_gib,
            "gpu_memory_available_gib": max(
                0, settings.gpu_memory_budget_gib - gpu_memory_in_use_gib
            ),
            "gpu_stage_budgets_gib": {
                "audio_separation": settings.gpu_audio_separation_gib,
                "dubbing_render": settings.gpu_dubbing_render_gib,
                "dubbing_resident": settings.gpu_dubbing_resident_gib,
                "cover_generation": settings.gpu_cover_generation_gib,
            },
            "resource_leases": resource_leases,
        },
        "projects": project_rows,
        "video_queue": video_queue,
        "fault_library": [
            {
                "id": fault["id"],
                "candidate_id": fault["candidate_id"],
                "campaign_id": fault["campaign_id"],
                "campaign_round": fault["campaign_round"],
                "failed_stage": fault["failed_stage"],
                "error": _safe_error(fault["error"]),
                "status": fault["status"],
                "created_at": fault["created_at"],
                "updated_at": fault["updated_at"],
                "artifact_count": len(
                    (fault.get("snapshot") or {}).get("artifacts") or []
                ),
            }
            for fault in production_faults
        ],
        "first_failure": first_failure,
        "stages": stage_rows,
        "events": focus_events,
        "all_events": all_events,
    }


def _candidate_run_id(jobs: list[dict[str, Any]]) -> str:
    for job in jobs:
        dag_job_id = str((job.get("payload") or {}).get("dag_job_id") or "")
        if dag_job_id:
            return dag_job_id
    root = next(
        (
            job
            for job in jobs
            if job.get("kind")
            in {"candidate.production", "candidate.production.dag"}
        ),
        None,
    )
    if root:
        return str(root.get("id") or "")
    latest = max(
        jobs,
        key=lambda item: str(item.get("updated_at") or ""),
        default=None,
    )
    return str((latest or {}).get("id") or "")


def _job_monitor_stage(job: dict[str, Any]) -> str:
    stage = _stage_for_job(str(job.get("kind") or ""))
    if stage:
        return stage
    stage_id = str((job.get("payload") or {}).get("stage_id") or "")
    return {
        "approval": "approval",
        "localization": "dubbing",
        "intelligence": "preprocess",
        "cover": "cover",
        "description": "description",
        "final_approval": "approval",
        "quality": "quality",
        "publish": "publish",
    }.get(stage_id, "approval")


def _video_queue_rows(
    active_jobs: list[dict[str, Any]],
    candidate_ids: set[str],
    candidates: list[dict[str, Any]],
    events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    candidate_by_id = {str(item["id"]): item for item in candidates}
    colors = _allocate_project_colors(candidate_ids)
    labels = {key: label for key, label, _ in STAGES}
    rows: list[dict[str, Any]] = []
    now = datetime.now().astimezone().isoformat()
    for candidate_id in sorted(value for value in candidate_ids if value):
        candidate = candidate_by_id.get(candidate_id) or {}
        jobs = [
            job
            for job in active_jobs
            if str((job.get("payload") or {}).get("candidate_id") or "")
            == candidate_id
        ]
        candidate_events = [
            event
            for event in events
            if str(event.get("candidate_id") or "") == candidate_id
        ]
        current_event = next(
            (
                event
                for event in candidate_events
                if str(event.get("status") or "") == "running"
            ),
            next(
                (
                    event
                    for event in candidate_events
                    if str(event.get("status") or "")
                    in {"blocked", "failed", "dead"}
                ),
                None,
            ),
        )
        if current_event:
            current_stage = str(current_event.get("stage") or "approval")
        else:
            current_job = min(
                jobs,
                key=lambda item: (
                    {"running": 0, "blocked": 1, "queued": 2}.get(
                        str(item.get("status") or ""), 3
                    ),
                    -int(item.get("priority") or 0),
                    str(item.get("created_at") or ""),
                ),
                default=None,
            )
            current_stage = _job_monitor_stage(current_job or {})
        statuses = {str(job.get("status") or "") for job in jobs}
        status = (
            "running"
            if "running" in statuses
            else "blocked"
            if "blocked" in statuses
            else "queued"
        )
        timestamps = [
            str(job.get("updated_at") or "") for job in jobs if job.get("updated_at")
        ] + [
            str(event.get("at") or "")
            for event in candidate_events
            if event.get("at")
        ]
        starts = [
            str(job.get("created_at") or "") for job in jobs if job.get("created_at")
        ] or [
            str(event.get("at") or "")
            for event in candidate_events
            if event.get("at")
        ]
        updated_at = max(timestamps, default="")
        started_at = min(starts, default=updated_at)
        rows.append(
            {
                "candidate_id": candidate_id,
                "run_id": _candidate_run_id(jobs),
                "title": str(candidate.get("title") or f"候选 {candidate_id[:8]}"),
                "creator": str(candidate.get("creator_name") or ""),
                "thumbnail_url": str(candidate.get("thumbnail_url") or ""),
                "views": int(candidate.get("views") or 0),
                "color": colors.get(candidate_id, PROJECT_COLORS[0]),
                "status": status,
                "current_stage": current_stage,
                "current_stage_label": labels.get(current_stage, current_stage),
                "progress": min(100, round(STAGE_PHASE.get(current_stage, 0) / 12 * 100)),
                "started_at": started_at,
                "updated_at": updated_at,
                "elapsed_ms": _duration_ms(started_at, now),
            }
        )
    status_order = {"running": 0, "blocked": 1, "queued": 2}
    rows.sort(key=lambda item: str(item.get("updated_at") or ""), reverse=True)
    rows.sort(key=lambda item: status_order.get(str(item["status"]), 3))
    return rows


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
    merged: dict[str, dict[str, Any]] = {}
    for run in runs:
        candidate_id = str(run.get("candidate_id") or "")
        key = candidate_id or str(run.get("trace_id") or "")
        current = merged.get(key)
        if current is None:
            merged[key] = {**run, "events": list(run.get("events", []))}
            continue
        events = [*current.get("events", []), *run.get("events", [])]
        latest_by_stage: dict[str, dict[str, Any]] = {}
        for event in events:
            stage = str(event.get("stage") or "")
            previous = latest_by_stage.get(stage)
            if previous is None or str(event.get("at") or "") > str(
                previous.get("at") or ""
            ):
                latest_by_stage[stage] = event
        if str(run.get("at") or "") > str(current.get("at") or ""):
            current.update(
                {
                    "at": run.get("at"),
                    "run_id": run.get("run_id"),
                    "trace_id": run.get("trace_id"),
                }
            )
        current["events"] = list(latest_by_stage.values())
    return list(merged.values())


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
        "description_generation": "简介与原作声明",
        "approval_gate": "无人值守自动门禁",
        "subtitle_full_context": "MiniMax 并行语义字幕翻译",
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
        return "正在生成中文简介与原作来源声明"
    if stage == "approval_gate":
        return "正在核验授权、去重结果与预制作产物"
    if stage == "subtitle_full_context":
        batch_dir = localization_dir.parent / "subtitle-comparison" / "parallel_semantic"
        plan = _read_json_file(batch_dir / "global_plan.json")
        total = len((plan.get("plan") or {}).get("semantic_sections") or [])
        completed = len(list(batch_dir.glob("batch-*.json")))
        if total:
            return f"正在并行翻译语义批次 · {completed}/{total} 批已落盘"
        return "正在生成全文语义计划"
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
        segment_dirs = (localization_dir / "voxcpm_segments",)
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


def _read_json_file(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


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
