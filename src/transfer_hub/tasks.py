from __future__ import annotations

import hashlib
import json
import socket
import threading
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from .radar import HotTopicRadar
from .service import TransferService
from .storage import Store


class TaskQueue:
    def __init__(self, store: Store):
        self.store = store

    def enqueue(
        self,
        kind: str,
        payload: dict[str, Any],
        *,
        idempotency_key: str | None = None,
        priority: int = 0,
        max_attempts: int = 3,
        available_at: str | None = None,
    ) -> dict[str, Any]:
        canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        key = idempotency_key or hashlib.sha256(
            f"{kind}:{canonical}".encode("utf-8")
        ).hexdigest()
        return self.store.enqueue_job(
            job_id=str(uuid.uuid4()),
            kind=kind,
            payload=payload,
            idempotency_key=key,
            priority=priority,
            max_attempts=max_attempts,
            available_at=available_at,
        )


class TaskExecutor:
    def __init__(self, service: TransferService, radar: HotTopicRadar):
        self.service = service
        self.radar = radar

    def execute(self, job: dict[str, Any]) -> dict[str, Any]:
        payload, kind = job["payload"], job["kind"]
        if kind == "radar.scan":
            return self.radar.scan(
                list(payload.get("topics") or []), int(payload.get("limit") or 100)
            )
        if kind == "discovery.followed":
            return self.service.discover_followed()
        if kind == "discovery.topic":
            return self.service.discover_topic(str(payload["topic"]))
        if kind == "youtube.radar":
            return self.service.youtube_video_radar(
                list(payload.get("categories") or []),
                include_followed=bool(payload.get("include_followed", True)),
                dedupe=bool(payload.get("dedupe", True)),
            )
        if kind == "dedupe.all":
            return self.service.dedupe_all()
        if kind == "selection.batch":
            return self.service.create_topic_selection_batch(
                seed=str(payload.get("seed") or "") or None
            )
        if kind == "candidate.preprocess":
            return self.service.agent_preprocess(
                str(payload["candidate_id"]),
                require_dedupe=bool(payload.get("require_dedupe", True)),
            )
        if kind == "candidate.localize":
            return self.service.localize(
                str(payload["candidate_id"]),
                dry_run=not bool(payload.get("execute", True)),
            )
        if kind == "production.campaign":
            campaign_id = str(payload["campaign_id"])

            def record_campaign_stage(
                stage: str, status: str, stage_payload: dict[str, Any]
            ) -> None:
                safe_payload = {"campaign_id": campaign_id}
                for key in ("round", "candidate_id", "source_id"):
                    if key in stage_payload:
                        safe_payload[key] = stage_payload[key]
                error = stage_payload.get("error")
                if error:
                    safe_payload["error"] = str(error)[-3000:]
                self.service.store.add_job_stage_event(
                    job["id"], stage, status, safe_payload
                )

            return self.service.run_production_campaign(
                campaign_id,
                target_count=int(payload.get("target_count") or 10),
                stage_callback=record_campaign_stage,
            )
        if kind == "candidate.production":
            candidate_id = str(payload["candidate_id"])

            def record_stage(
                stage: str, status: str, stage_payload: dict[str, Any]
            ) -> None:
                safe_payload = {"candidate_id": candidate_id}
                error = stage_payload.get("error")
                if error:
                    safe_payload["error"] = str(error)[-3000:]
                self.service.store.add_job_stage_event(
                    job["id"], stage, status, safe_payload
                )

            result = self.service.run_production(
                candidate_id,
                execute_publish=payload.get("execute_publish"),
                stage_callback=record_stage,
            )
            if result.get("published"):
                TaskQueue(self.service.store).enqueue(
                    "discovery.followed",
                    {"after_candidate_id": candidate_id},
                    idempotency_key=f"post-publish-discovery:v1:{candidate_id}",
                    priority=15,
                    max_attempts=3,
                )
            return result
        if kind == "candidate.subtitle_compare":
            return self.service.translate_subtitles_once(
                str(payload["candidate_id"])
            )
        if kind == "candidate.audio_separate":
            return self.service.separate_audio(str(payload["candidate_id"]))
        if kind == "monitor.once":
            return self.service.monitor_once()
        raise ValueError(f"unsupported job kind: {kind}")


class Worker:
    def __init__(
        self,
        store: Store,
        executor: TaskExecutor,
        worker_id: str | None = None,
        lease_seconds: int = 900,
    ):
        self.store = store
        self.executor = executor
        self.worker_id = worker_id or f"{socket.gethostname()}-{uuid.uuid4().hex[:8]}"
        self.lease_seconds = max(1, lease_seconds)

    def _heartbeat(
        self, job_id: str, stop: threading.Event, lease_lost: threading.Event
    ) -> None:
        interval = max(0.1, min(self.lease_seconds / 3, 30.0))
        while not stop.wait(interval):
            now = datetime.now(timezone.utc)
            try:
                renewed = self.store.renew_job_lease(
                    job_id,
                    self.worker_id,
                    now.isoformat(),
                    (now + timedelta(seconds=self.lease_seconds)).isoformat(),
                )
            except Exception:
                lease_lost.set()
                return
            if not renewed:
                lease_lost.set()
                return

    def run_once(self) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        job = self.store.claim_job(
            self.worker_id,
            now.isoformat(),
            (now + timedelta(seconds=self.lease_seconds)).isoformat(),
        )
        if not job:
            return {"claimed": False, "worker_id": self.worker_id}
        heartbeat_stop = threading.Event()
        lease_lost = threading.Event()
        heartbeat = threading.Thread(
            target=self._heartbeat,
            args=(job["id"], heartbeat_stop, lease_lost),
            name=f"job-heartbeat-{job['id'][:8]}",
            daemon=True,
        )
        heartbeat.start()
        try:
            result = self.executor.execute(job)
            completed = self.store.complete_job(
                job["id"], result, worker_id=self.worker_id
            )
            return {"claimed": True, "job": completed}
        except Exception as exc:
            retryable = not isinstance(exc, (KeyError, ValueError, PermissionError))
            requested_delay = getattr(exc, "retry_after_seconds", None)
            if isinstance(requested_delay, (int, float)) and requested_delay > 0:
                delay = min(max(int(requested_delay), 1), 6 * 60 * 60)
                deferred = self.store.defer_job(
                    job["id"],
                    f"{type(exc).__name__}: {exc}",
                    delay_seconds=delay,
                    worker_id=self.worker_id,
                )
                return {"claimed": True, "job": deferred}
            else:
                delay = min(30 * (2 ** max(job["attempts"] - 1, 0)), 900)
            failed = self.store.fail_job(
                job["id"],
                f"{type(exc).__name__}: {exc}",
                retryable=retryable,
                delay_seconds=delay,
                worker_id=self.worker_id,
            )
            return {"claimed": True, "job": failed}
        finally:
            heartbeat_stop.set()
            heartbeat.join(timeout=max(1.0, min(self.lease_seconds, 5.0)))
