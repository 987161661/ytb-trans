from __future__ import annotations

from typing import Any, Sequence


FAULT_RETRY_BATCH_JOB_KIND = "production.fault.retry.batch"


class ProductionFaultBatchDeferred(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        retry_after_seconds: int,
        summary: dict[str, Any],
    ) -> None:
        super().__init__(message)
        self.retry_after_seconds = max(int(retry_after_seconds), 1)
        self.summary = summary


class ProductionFaultRecoveryScheduler:
    """Durably restore a fault batch without exceeding the global WIP cap."""

    def __init__(
        self,
        store: Any,
        *,
        queue_limit: int = 8,
        tick_seconds: int = 5,
    ) -> None:
        self.store = store
        self.queue_limit = max(1, int(queue_limit))
        self.tick_seconds = max(1, int(tick_seconds))

    def run(self, fault_ids: Sequence[str]) -> dict[str, Any]:
        requested = list(dict.fromkeys(str(value) for value in fault_ids if value))
        if not requested:
            raise ValueError("production fault recovery requires fault_ids")
        known = {
            str(item["id"]): item
            for item in self.store.list_production_faults(limit=500)
        }
        missing = [fault_id for fault_id in requested if fault_id not in known]
        if missing:
            raise KeyError(f"production faults not found: {missing}")
        restored: list[str] = []
        waiting: list[str] = []
        already_recovered: list[str] = []
        for fault_id in requested:
            status = str(known[fault_id].get("status") or "")
            if status != "open":
                already_recovered.append(fault_id)
                continue
            try:
                self.store.retry_production_fault(
                    fault_id,
                    queue_limit=self.queue_limit,
                )
            except ValueError as exc:
                if "global production queue is full" not in str(exc):
                    raise
                waiting.append(fault_id)
                continue
            restored.append(fault_id)
        summary = {
            "ok": not waiting,
            "requested_count": len(requested),
            "restored_fault_ids": restored,
            "already_recovered_fault_ids": already_recovered,
            "waiting_fault_ids": waiting,
            "queue_limit": self.queue_limit,
        }
        if waiting:
            raise ProductionFaultBatchDeferred(
                "production fault recovery is waiting for queue capacity",
                retry_after_seconds=self.tick_seconds,
                summary=summary,
            )
        return summary
