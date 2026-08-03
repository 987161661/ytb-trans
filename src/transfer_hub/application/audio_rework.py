from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..tasks import TaskQueue


AUDIO_REWORK_JOB_KIND = "candidate.production.audio_rework"
AUDIO_REWORK_BATCH_JOB_KIND = "candidate.production.audio_rework.batch"


class AudioReworkBatchDeferred(RuntimeError):
    def __init__(self, summary: dict[str, Any], *, retry_after_seconds: int) -> None:
        super().__init__("audio rework batch is waiting for queue capacity")
        self.summary = summary
        self.retry_after_seconds = max(int(retry_after_seconds), 1)


class AudioReworkBatchScheduler:
    """Keep at most the configured number of audio rework videos active."""

    def __init__(
        self,
        queue: TaskQueue,
        *,
        queue_limit: int = 8,
        tick_seconds: int = 5,
    ) -> None:
        self.queue = queue
        self.queue_limit = max(1, min(100, int(queue_limit)))
        self.tick_seconds = max(1, min(60, int(tick_seconds)))

    def run(self, manifest_path: str | Path) -> dict[str, Any]:
        manifest = Path(manifest_path).resolve()
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        candidates = payload.get("candidates") or []
        if not isinstance(candidates, list) or not candidates:
            raise ValueError("audio rework manifest contains no candidates")

        jobs: list[dict[str, Any]] = []
        waiting: list[str] = []
        for item in candidates:
            if not isinstance(item, dict):
                raise ValueError("audio rework manifest candidate is invalid")
            candidate_id = str(item.get("candidate_id") or "").strip()
            if not candidate_id:
                raise ValueError("audio rework manifest candidate id is missing")
            job = self.queue.enqueue_production_slot(
                AUDIO_REWORK_JOB_KIND,
                {
                    "candidate_id": candidate_id,
                    "original_candidate_state": str(
                        item.get("candidate_state") or ""
                    ),
                    "migration_manifest": str(manifest),
                    "old_protocols": dict(item.get("old_protocols") or {}),
                    "target_protocols": dict(
                        payload.get("target_protocols") or {}
                    ),
                },
                idempotency_key=(
                    "continuous-voice-audio-rework:v1:"
                    f"{payload['target_protocols']['dubbing']}:{candidate_id}"
                ),
                queue_limit=self.queue_limit,
                priority=91,
                max_attempts=3,
            )
            if job is None:
                waiting.append(candidate_id)
            else:
                jobs.append(job)

        statuses: dict[str, int] = {}
        for job in jobs:
            status = str(job.get("status") or "unknown")
            statuses[status] = statuses.get(status, 0) + 1
        incomplete = any(
            str(job.get("status") or "")
            not in {"succeeded", "dead", "cancelled"}
            for job in jobs
        )
        summary = {
            "ok": not waiting and not incomplete,
            "manifest": str(manifest),
            "candidate_count": len(candidates),
            "materialized_job_count": len(jobs),
            "waiting_candidate_ids": waiting,
            "job_statuses": statuses,
            "queue_limit": self.queue_limit,
        }
        if waiting or incomplete:
            raise AudioReworkBatchDeferred(
                summary,
                retry_after_seconds=self.tick_seconds,
            )
        return summary
