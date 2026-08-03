from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from transfer_hub.application.production_campaign import (
    CampaignTickDeferred,
    ProductionCampaignScheduler,
)
from transfer_hub.application.production_dag import (
    CandidateProductionDag,
    DAG_JOB_KIND,
    DAG_PROTOCOL,
    PRODUCTION_STAGES,
    SCHEDULING_POLICY,
)
from transfer_hub.runtime.resources import (
    PRIMARY_GPU_RESOURCE,
    ResourceBusyError,
    ResourceLeaseManager,
)
from transfer_hub.storage import Store
from transfer_hub.tasks import TaskExecutor, TaskQueue, Worker, WorkerPool


def make_store(tmp_path: Path) -> Store:
    store = Store(tmp_path / "parallel.sqlite3")
    store.initialize()
    return store


def test_production_stage_priority_finishes_candidates_before_starting_more() -> None:
    priorities = {stage.stage_id: stage.priority for stage in PRODUCTION_STAGES}

    assert SCHEDULING_POLICY == "finish-line-first-v1"
    assert priorities["publish"] > priorities["quality"]
    assert priorities["quality"] > priorities["final_approval"]
    assert priorities["final_approval"] > priorities["cover"]
    assert priorities["cover"] > priorities["intelligence"]
    assert priorities["intelligence"] > priorities["localization"]


class _CampaignService:
    def __init__(self, store: Store) -> None:
        self.store = store
        self.settings = SimpleNamespace()
        self.selected: list[dict] = []
        self.published_count = 0

    def production_campaign_summary(self, campaign_id, *, target_count):
        return {
            "campaign_id": campaign_id,
            "target_count": target_count,
            "published_count": self.published_count,
            "publications": [],
            "feedback_skipped": True,
        }

    def production_campaign_candidates(self, _campaign_id):
        return list(self.selected)

    def select_production_campaign_candidate(
        self, campaign_id, *, round_number, stage_callback=None
    ):
        candidate = {
            "id": f"candidate-{round_number}",
            "source_id": f"source-{round_number}",
            "creator_name": f"Creator {round_number}",
            "state": "discovered",
            "metadata": {
                "production_campaign": {
                    "id": campaign_id,
                    "round": round_number,
                    "status": "ready_for_production",
                }
            },
        }
        self.selected.append(candidate)
        return candidate


def test_campaign_tick_prefills_one_active_and_four_reserve_candidates(
    tmp_path: Path,
) -> None:
    store = make_store(tmp_path)
    queue = TaskQueue(store)
    parent = queue.enqueue(
        "production.campaign",
        {"campaign_id": "campaign-parallel", "target_count": 10},
    )
    service = _CampaignService(store)
    scheduler = ProductionCampaignScheduler(
        service, queue, wip_limit=5, tick_seconds=1
    )

    with pytest.raises(CampaignTickDeferred) as deferred:
        scheduler.run_tick(parent)

    children = [
        job
        for job in store.list_jobs(limit=20)
        if job["kind"] == DAG_JOB_KIND
    ]
    assert deferred.value.summary["active_count"] == 5
    assert deferred.value.summary["prepared_buffer_target"] == 4
    assert deferred.value.summary["prepared_buffer_count"] == 4
    assert {child["payload"]["candidate_id"] for child in children} == {
        "candidate-1",
        "candidate-2",
        "candidate-3",
        "candidate-4",
        "candidate-5",
    }
    assert all(
        child["payload"]["parent_job_id"] == parent["id"]
        for child in children
    )


def test_campaign_refills_the_reserve_as_soon_as_one_slot_is_free(
    tmp_path: Path,
) -> None:
    store = make_store(tmp_path)
    queue = TaskQueue(store)
    parent = queue.enqueue(
        "production.campaign",
        {"campaign_id": "campaign-refill", "target_count": 10},
    )
    service = _CampaignService(store)
    scheduler = ProductionCampaignScheduler(
        service, queue, wip_limit=5, tick_seconds=1
    )
    with pytest.raises(CampaignTickDeferred):
        scheduler.run_tick(parent)

    claimed = store.claim_job(
        "root-worker",
        "2099-01-01T00:00:00+00:00",
        "2099-01-01T00:10:00+00:00",
    )
    assert claimed and claimed["kind"] == DAG_JOB_KIND
    store.complete_job(claimed["id"], {}, worker_id="root-worker")

    with pytest.raises(CampaignTickDeferred) as deferred:
        scheduler.run_tick(parent)

    roots = [
        job
        for job in store.list_jobs(limit=20)
        if job["kind"] == DAG_JOB_KIND
    ]
    assert len(roots) == 6
    assert deferred.value.summary["active_count"] == 5
    assert deferred.value.summary["dispatched_count"] == 1
    assert deferred.value.summary["prepared_buffer_count"] == 4


def test_campaign_coordinator_deferral_does_not_consume_attempt(
    tmp_path: Path,
) -> None:
    store = make_store(tmp_path)
    queue = TaskQueue(store)
    parent = queue.enqueue(
        "production.campaign",
        {"campaign_id": "campaign-recoverable", "target_count": 2},
        priority=100,
        max_attempts=2,
    )
    scheduler = ProductionCampaignScheduler(
        _CampaignService(store), queue, wip_limit=2, tick_seconds=1
    )
    worker = Worker(
        store,
        TaskExecutor(
            {"production.campaign": lambda job: scheduler.run_tick(job)}
        ),
        worker_id="coordinator",
    )

    result = worker.run_once()

    assert result["job"]["id"] == parent["id"]
    assert result["job"]["status"] == "queued"
    assert result["job"]["attempts"] == 0
    assert any(
        event["event"] == "deferred"
        for event in store.job_events(parent["id"])
    )


def test_job_dependencies_gate_claim_order(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    queue = TaskQueue(store)
    first = queue.enqueue("stage.first", {}, priority=1)
    second = queue.enqueue(
        "stage.second", {}, priority=100, depends_on=[first["id"]]
    )
    executed: list[str] = []
    worker = Worker(
        store,
        TaskExecutor(
            {
                "stage.first": lambda _job: executed.append("first") or {},
                "stage.second": lambda _job: executed.append("second") or {},
            }
        ),
        worker_id="dependency-worker",
    )
    metrics = store.job_metrics()
    assert metrics["queued_ready"] == 1
    assert metrics["queued_waiting_dependencies"] == 1

    worker.run_once()
    assert executed == ["first"]
    assert store.get_job(second["id"])["status"] == "queued"

    worker.run_once()
    assert executed == ["first", "second"]


def test_job_dependencies_reject_cycles(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    queue = TaskQueue(store)
    first = queue.enqueue("stage.first", {"stable": True})
    second = queue.enqueue(
        "stage.second", {}, depends_on=[first["id"]]
    )

    with pytest.raises(ValueError, match="cycle"):
        queue.enqueue(
            "stage.first",
            {"stable": True},
            depends_on=[second["id"]],
        )


def test_retrying_failed_dependency_unblocks_descendants(
    tmp_path: Path,
) -> None:
    store = make_store(tmp_path)
    queue = TaskQueue(store)
    first = queue.enqueue("stage.first", {}, max_attempts=1)
    second = queue.enqueue(
        "stage.second", {}, depends_on=[first["id"]]
    )
    fail = True

    def run_first(_job):
        if fail:
            raise ValueError("invalid stage input")
        return {"ok": True}

    worker = Worker(
        store,
        TaskExecutor(
            {"stage.first": run_first, "stage.second": lambda _job: {}}
        ),
        worker_id="dependency-retry-worker",
    )

    worker.run_once()
    assert store.get_job(first["id"])["status"] == "dead"
    assert worker.run_once()["claimed"] is False
    assert store.get_job(second["id"])["status"] == "blocked"

    fail = False
    store.retry_job(first["id"])
    assert store.get_job(second["id"])["status"] == "queued"
    worker.run_once()
    worker.run_once()
    assert store.get_job(second["id"])["status"] == "succeeded"


def test_candidate_dag_materializes_parallel_cover_and_description(
    tmp_path: Path,
) -> None:
    store = make_store(tmp_path)
    queue = TaskQueue(store)
    root = queue.enqueue(
        DAG_JOB_KIND,
        {
            "candidate_id": "candidate-dag",
            "campaign_id": "campaign-dag",
            "campaign_round": 1,
            "parent_job_id": "campaign-job",
            "execute_publish": True,
            "engine_id": "youtome",
            "profile": "youtome-production",
        },
    )

    result = CandidateProductionDag(queue).dispatch(root)

    stages = result["stage_jobs"]
    assert result["dag_protocol"] == DAG_PROTOCOL
    assert result["engine_id"] == "youtome"
    localization_job = store.get_job(stages["localization"]["id"])
    assert localization_job["payload"]["engine_id"] == "youtome"
    assert localization_job["payload"]["profile"] == "youtome-production"
    assert stages["approval"]["depends_on"] == [root["id"]]
    assert stages["localization"]["depends_on"] == [
        stages["approval"]["id"]
    ]
    assert stages["cover"]["depends_on"] == [
        stages["intelligence"]["id"]
    ]
    assert stages["description"]["depends_on"] == [
        stages["intelligence"]["id"]
    ]
    assert set(stages["final_approval"]["depends_on"]) == {
        stages["cover"]["id"],
        stages["description"]["id"],
    }
    assert stages["publish"]["depends_on"] == [
        stages["quality"]["id"]
    ]


def test_campaign_wip_counts_active_dag_stages_not_only_root_jobs(
    tmp_path: Path,
) -> None:
    store = make_store(tmp_path)
    queue = TaskQueue(store)
    parent = queue.enqueue(
        "production.campaign",
        {"campaign_id": "campaign-stage-wip", "target_count": 2},
    )
    service = _CampaignService(store)
    scheduler = ProductionCampaignScheduler(
        service, queue, wip_limit=1, tick_seconds=1
    )
    with pytest.raises(CampaignTickDeferred):
        scheduler.run_tick(parent)
    root = next(
        job for job in store.list_jobs(limit=20) if job["kind"] == DAG_JOB_KIND
    )
    dag = CandidateProductionDag(queue).dispatch(root)
    store.complete_job(root["id"], dag)

    with pytest.raises(CampaignTickDeferred) as deferred:
        scheduler.run_tick(parent)

    assert deferred.value.summary["active_count"] == 1
    assert deferred.value.summary["dispatched_count"] == 0
    roots = [
        job
        for job in store.list_jobs(limit=50)
        if job["kind"] == DAG_JOB_KIND
    ]
    assert len(roots) == 1


def test_gpu_leases_share_a_weighted_twenty_gib_budget(
    tmp_path: Path,
) -> None:
    store = make_store(tmp_path)
    first = ResourceLeaseManager(store, lease_seconds=30)
    second = ResourceLeaseManager(store, lease_seconds=30)
    third = ResourceLeaseManager(store, lease_seconds=30)

    with first.hold(
        PRIMARY_GPU_RESOURCE, "dubbing", capacity=20, units=12
    ):
        with second.hold(
            PRIMARY_GPU_RESOURCE, "cover", capacity=20, units=8
        ):
            leases = store.list_resource_leases()
            assert sum(lease["units"] for lease in leases) == 20
            assert {lease["owner"] for lease in leases} == {
                "dubbing",
                "cover",
            }
            with pytest.raises(ResourceBusyError) as busy:
                with third.hold(
                    PRIMARY_GPU_RESOURCE,
                    "separator",
                    capacity=20,
                    units=1,
                ):
                    raise AssertionError("over-budget work must not run")
            assert busy.value.requested_units == 1
            assert busy.value.capacity == 20

    with third.hold(
        PRIMARY_GPU_RESOURCE, "separator", capacity=20, units=8
    ):
        assert store.list_resource_leases()[0]["units"] == 8
    assert store.list_resource_leases() == []


def test_dubbing_reservation_returns_capacity_during_validation(
    tmp_path: Path,
) -> None:
    store = make_store(tmp_path)
    first = ResourceLeaseManager(store, lease_seconds=30)
    second = ResourceLeaseManager(store, lease_seconds=30)

    with first.reservation(
        PRIMARY_GPU_RESOURCE,
        "video-a",
        capacity=20,
        active_units=12,
        idle_units=4,
    ) as video_a:
        video_a.acquire_active()
        assert video_a.units == 12
        video_a.release_to_idle()
        assert video_a.units == 4

        with second.reservation(
            PRIMARY_GPU_RESOURCE,
            "video-b",
            capacity=20,
            active_units=12,
            idle_units=4,
        ) as video_b:
            video_b.acquire_active()
            assert video_b.units == 12
            assert sum(
                lease["units"] for lease in store.list_resource_leases()
            ) == 16
            with pytest.raises(ResourceBusyError):
                video_a.acquire_active()
            assert video_a.units == 4
            assert video_b.units == 12

        video_a.acquire_active()
        assert video_a.units == 12

    assert store.list_resource_leases() == []


def test_worker_pool_executes_five_jobs_at_the_same_time(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    queue = TaskQueue(store)
    for index in range(1, 6):
        queue.enqueue("parallel.test", {"index": index})
    rendezvous = threading.Barrier(5)
    release = threading.Event()

    def execute(job):
        rendezvous.wait(timeout=3)
        assert release.wait(timeout=3)
        return {"index": job["payload"]["index"]}

    executor = TaskExecutor({"parallel.test": execute})
    pool = WorkerPool(
        lambda worker_id: Worker(
            store, executor, worker_id=worker_id, lease_seconds=30
        ),
        concurrency=5,
        poll_seconds=0.2,
        pool_id="test-pool",
    )
    pool.start()
    try:
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if len(store.list_jobs(status="running")) == 5:
                break
            time.sleep(0.02)
        assert len(store.list_jobs(status="running")) == 5
        release.set()
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if len(store.list_jobs(status="succeeded")) == 5:
                break
            time.sleep(0.02)
        assert len(store.list_jobs(status="succeeded")) == 5
    finally:
        release.set()
        pool.stop(timeout=3)
