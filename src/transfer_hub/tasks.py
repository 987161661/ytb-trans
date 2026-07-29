from __future__ import annotations

import hashlib
import json
import socket
import threading
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping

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
    def __init__(
        self,
        service: TransferService,
        radar: HotTopicRadar,
        handlers: Mapping[
            str, Callable[[dict[str, Any]], dict[str, Any]]
        ] | None = None,
    ):
        self.service = service
        self.radar = radar
        self._handlers: dict[
            str, Callable[[dict[str, Any]], dict[str, Any]]
        ] = {
            "radar.scan": self._radar_scan,
            "discovery.followed": self._discover_followed,
            "discovery.topic": self._discover_topic,
            "youtube.radar": self._youtube_radar,
            "dedupe.all": self._dedupe_all,
            "selection.batch": self._selection_batch,
            "candidate.preprocess": self._candidate_preprocess,
            "candidate.localize": self._candidate_localize,
            "production.campaign": self._production_campaign,
            "candidate.production": self._candidate_production,
            "candidate.subtitle_compare": self._subtitle_compare,
            "candidate.audio_separate": self._audio_separate,
            "monitor.once": self._monitor_once,
        }
        for kind, handler in (handlers or {}).items():
            if kind in self._handlers:
                raise ValueError(f"job handler already registered: {kind}")
            self._handlers[kind] = handler

    @property
    def registered_kinds(self) -> tuple[str, ...]:
        return tuple(sorted(self._handlers))

    def execute(self, job: dict[str, Any]) -> dict[str, Any]:
        kind = str(job["kind"])
        handler = self._handlers.get(kind)
        if handler is None:
            raise ValueError(f"unsupported job kind: {kind}")
        return handler(job)

    def _radar_scan(self, job: dict[str, Any]) -> dict[str, Any]:
        payload = job["payload"]
        return self.radar.scan(
            list(payload.get("topics") or []), int(payload.get("limit") or 100)
        )

    def _discover_followed(self, _job: dict[str, Any]) -> dict[str, Any]:
        return self.service.discover_followed()

    def _discover_topic(self, job: dict[str, Any]) -> dict[str, Any]:
        return self.service.discover_topic(str(job["payload"]["topic"]))

    def _youtube_radar(self, job: dict[str, Any]) -> dict[str, Any]:
        payload = job["payload"]
        return self.service.youtube_video_radar(
            list(payload.get("categories") or []),
            include_followed=bool(payload.get("include_followed", True)),
            dedupe=bool(payload.get("dedupe", True)),
        )

    def _dedupe_all(self, _job: dict[str, Any]) -> dict[str, Any]:
        return self.service.dedupe_all()

    def _selection_batch(self, job: dict[str, Any]) -> dict[str, Any]:
        payload = job["payload"]
        return self.service.create_topic_selection_batch(
            seed=str(payload.get("seed") or "") or None
        )

    def _candidate_preprocess(self, job: dict[str, Any]) -> dict[str, Any]:
        payload = job["payload"]
        return self.service.agent_preprocess(
            str(payload["candidate_id"]),
            require_dedupe=bool(payload.get("require_dedupe", True)),
        )

    def _candidate_localize(self, job: dict[str, Any]) -> dict[str, Any]:
        payload = job["payload"]
        engine_id = str(payload.get("engine_id") or "").strip()
        if bool(payload.get("execute", True)):
            return self.service.localize_with_engine(
                str(payload["candidate_id"]),
                engine_id=engine_id or None,
                profile=str(payload.get("profile") or "").strip() or None,
                job_id=str(job["id"]),
            )
        return self.service.localize(
            str(payload["candidate_id"]),
            dry_run=not bool(payload.get("execute", True)),
        )

    def _production_campaign(self, job: dict[str, Any]) -> dict[str, Any]:
        payload = job["payload"]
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

    def _candidate_production(self, job: dict[str, Any]) -> dict[str, Any]:
        payload = job["payload"]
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

    def _subtitle_compare(self, job: dict[str, Any]) -> dict[str, Any]:
        return self.service.translate_subtitles_once(
            str(job["payload"]["candidate_id"])
        )

    def _audio_separate(self, job: dict[str, Any]) -> dict[str, Any]:
        return self.service.separate_audio(str(job["payload"]["candidate_id"]))

    def _monitor_once(self, _job: dict[str, Any]) -> dict[str, Any]:
        return self.service.monitor_once()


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
