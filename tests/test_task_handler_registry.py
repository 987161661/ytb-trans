from __future__ import annotations

import pytest

from transfer_hub.tasks import TaskExecutor


def test_task_executor_dispatches_registered_handler_without_central_branch() -> None:
    executor = TaskExecutor(
        service=object(),
        radar=object(),
        handlers={"example.custom": lambda job: {"job_id": job["id"]}},
    )

    assert "example.custom" in executor.registered_kinds
    assert executor.execute(
        {"id": "job-1", "kind": "example.custom", "payload": {}}
    ) == {"job_id": "job-1"}


def test_task_executor_rejects_unknown_kind() -> None:
    executor = TaskExecutor(service=object(), radar=object())

    with pytest.raises(ValueError, match="unsupported job kind"):
        executor.execute({"id": "job-1", "kind": "not.registered", "payload": {}})


def test_candidate_localization_uses_engine_application_for_execution() -> None:
    calls: list[tuple] = []

    class Service:
        @staticmethod
        def localize_with_engine(candidate_id: str, **kwargs):
            calls.append((candidate_id, kwargs))
            return {"ok": True}

    executor = TaskExecutor(service=Service(), radar=object())

    assert executor.execute(
        {
            "id": "job-1",
            "kind": "candidate.localize",
            "payload": {
                "candidate_id": "candidate-1",
                "execute": True,
                "engine_id": "youdub",
                "profile": "production",
            },
        }
    ) == {"ok": True}
    assert calls == [
        (
            "candidate-1",
            {
                "engine_id": "youdub",
                "profile": "production",
                "job_id": "job-1",
            },
        )
    ]
