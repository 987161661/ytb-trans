from __future__ import annotations

import pytest

from transfer_hub.application.fault_recovery import (
    ProductionFaultBatchDeferred,
    ProductionFaultRecoveryScheduler,
)


class _FaultStore:
    def __init__(self, *, capacity: int) -> None:
        self.capacity = capacity
        self.active = 0
        self.faults = {
            f"fault-{index}": {"id": f"fault-{index}", "status": "open"}
            for index in range(1, 4)
        }

    def list_production_faults(self, *, limit: int):
        assert limit >= len(self.faults)
        return list(self.faults.values())

    def retry_production_fault(self, fault_id: str, *, queue_limit: int):
        if self.active >= min(self.capacity, queue_limit):
            raise ValueError(
                f"global production queue is full: {self.active}/{queue_limit}"
            )
        self.active += 1
        self.faults[fault_id]["status"] = "retrying"
        return {"fault_id": fault_id, "status": "retrying"}


def test_fault_batch_waits_durably_and_refills_without_exceeding_limit() -> None:
    store = _FaultStore(capacity=2)
    scheduler = ProductionFaultRecoveryScheduler(
        store,
        queue_limit=2,
        tick_seconds=7,
    )

    with pytest.raises(ProductionFaultBatchDeferred) as deferred:
        scheduler.run(["fault-1", "fault-2", "fault-3"])

    assert store.active == 2
    assert deferred.value.retry_after_seconds == 7
    assert deferred.value.summary["waiting_fault_ids"] == ["fault-3"]

    store.active -= 1
    result = scheduler.run(["fault-1", "fault-2", "fault-3"])

    assert result["ok"] is True
    assert result["restored_fault_ids"] == ["fault-3"]
    assert store.active == 2
