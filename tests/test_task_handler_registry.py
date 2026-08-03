from __future__ import annotations

import pytest

from transfer_hub.tasks import TaskExecutor


def test_task_executor_dispatches_registered_handler_without_central_branch() -> None:
    executor = TaskExecutor(
        {"example.custom": lambda job: {"job_id": job["id"]}},
    )

    assert "example.custom" in executor.registered_kinds
    assert executor.execute(
        {"id": "job-1", "kind": "example.custom", "payload": {}}
    ) == {"job_id": "job-1"}


def test_task_executor_rejects_unknown_kind() -> None:
    executor = TaskExecutor({})

    with pytest.raises(ValueError, match="unsupported job kind"):
        executor.execute({"id": "job-1", "kind": "not.registered", "payload": {}})


def test_task_executor_rejects_non_callable_handlers() -> None:
    with pytest.raises(TypeError, match="callable"):
        TaskExecutor({"broken": object()})
