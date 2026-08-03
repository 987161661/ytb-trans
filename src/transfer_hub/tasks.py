from __future__ import annotations

import hashlib
import json
import socket
import threading
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping, Sequence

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
        depends_on: Sequence[str] = (),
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
            depends_on=tuple(dict.fromkeys(depends_on)),
        )

    def enqueue_production_slot(
        self,
        kind: str,
        payload: dict[str, Any],
        *,
        queue_limit: int,
        idempotency_key: str,
        priority: int = 0,
        max_attempts: int = 3,
        replace_selection_job_id: str = "",
    ) -> dict[str, Any] | None:
        return self.store.enqueue_job_with_production_limit(
            job_id=str(uuid.uuid4()),
            kind=kind,
            payload=payload,
            idempotency_key=idempotency_key,
            queue_limit=queue_limit,
            priority=priority,
            max_attempts=max_attempts,
            replace_selection_job_id=replace_selection_job_id,
        )


class TaskExecutor:
    """Dispatch durable jobs through an injected handler catalog."""

    def __init__(
        self,
        handlers: Mapping[str, Callable[[dict[str, Any]], dict[str, Any]]],
    ) -> None:
        self._handlers = dict(handlers)
        if any(not kind.strip() for kind in self._handlers):
            raise ValueError("job kind must not be empty")
        if any(not callable(handler) for handler in self._handlers.values()):
            raise TypeError("every job handler must be callable")

    @property
    def registered_kinds(self) -> tuple[str, ...]:
        return tuple(sorted(self._handlers))

    def execute(self, job: dict[str, Any]) -> dict[str, Any]:
        kind = str(job["kind"])
        handler = self._handlers.get(kind)
        if handler is None:
            raise ValueError(f"unsupported job kind: {kind}")
        return handler(job)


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


class WorkerPool:
    """Run a bounded set of independent durable queue consumers."""

    def __init__(
        self,
        worker_factory: Callable[[str], Worker],
        *,
        concurrency: int,
        poll_seconds: float = 2.0,
        pool_id: str | None = None,
    ) -> None:
        self._worker_factory = worker_factory
        self.concurrency = max(1, min(8, int(concurrency)))
        self.poll_seconds = max(0.2, min(float(poll_seconds), 30.0))
        self.pool_id = pool_id or (
            f"{socket.gethostname()}-pool-{uuid.uuid4().hex[:6]}"
        )
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self.worker_ids = tuple(
            f"{self.pool_id}-{slot + 1}" for slot in range(self.concurrency)
        )

    def start(self) -> None:
        if any(thread.is_alive() for thread in self._threads):
            return
        self._stop.clear()
        self._threads = [
            threading.Thread(
                target=self._run,
                args=(worker_id,),
                name=f"transfer-hub-worker-{slot + 1}",
                daemon=True,
            )
            for slot, worker_id in enumerate(self.worker_ids)
        ]
        for thread in self._threads:
            thread.start()

    def stop(self, *, timeout: float = 5.0) -> None:
        self._stop.set()
        deadline = datetime.now(timezone.utc).timestamp() + max(0.0, timeout)
        for thread in self._threads:
            remaining = max(
                0.0, deadline - datetime.now(timezone.utc).timestamp()
            )
            thread.join(timeout=remaining)
        self._threads = []

    def _run(self, worker_id: str) -> None:
        runner = self._worker_factory(worker_id)
        while not self._stop.is_set():
            try:
                result = runner.run_once()
                if not result.get("claimed"):
                    self._stop.wait(self.poll_seconds)
            except Exception:
                self._stop.wait(min(self.poll_seconds, 2.0))
