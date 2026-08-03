from __future__ import annotations

from transfer_hub.storage import Store
from transfer_hub.tasks import TaskExecutor, TaskQueue, Worker


def test_pause_preserves_production_queue_and_allows_non_production_work(tmp_path) -> None:
    store = Store(tmp_path / "pause.sqlite3")
    store.initialize()
    queue = TaskQueue(store)
    production = queue.enqueue(
        "production.campaign",
        {"campaign_id": "pause-test"},
        priority=100,
    )
    radar = queue.enqueue("radar.scan", {"topics": ["physics"]}, priority=1)
    executor = TaskExecutor(
        {
            "production.campaign": lambda job: {"kind": job["kind"]},
            "radar.scan": lambda job: {"kind": job["kind"]},
        }
    )
    worker = Worker(store, executor, worker_id="pause-worker")

    control = store.set_production_paused(True)
    first = worker.run_once()

    assert control["paused"] is True
    assert first["job"]["id"] == radar["id"]
    assert store.get_job(production["id"])["status"] == "queued"

    store.set_production_paused(False)
    second = worker.run_once()

    assert second["job"]["id"] == production["id"]
    assert store.production_control()["paused"] is False


def test_clear_pauses_and_cancels_only_active_production_jobs(tmp_path) -> None:
    store = Store(tmp_path / "clear.sqlite3")
    store.initialize()
    queue = TaskQueue(store)
    campaign = queue.enqueue(
        "production.campaign", {"campaign_id": "clear-test"}
    )
    stage = queue.enqueue(
        "candidate.production.stage.localization",
        {"candidate_id": "candidate-1", "campaign_id": "clear-test"},
    )
    radar = queue.enqueue("radar.scan", {"topics": ["chemistry"]})

    result = store.clear_production_pipeline()

    assert result["paused"] is True
    assert result["cancelled_count"] == 2
    assert set(result["cancelled_job_ids"]) == {campaign["id"], stage["id"]}
    assert store.get_job(campaign["id"])["status"] == "cancelled"
    assert store.get_job(stage["id"])["status"] == "cancelled"
    assert store.get_job(radar["id"])["status"] == "queued"
    assert store.job_events(stage["id"])[-1]["event"] == "pipeline_cleared"
