from __future__ import annotations

import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from transfer_hub.plugins.publishing import BilibiliPublisherPlugin
from transfer_hub.plugins.cover import ExistingCoverProducer
from transfer_hub.plugins.intelligence import MiniMaxContentIntelligence
from transfer_hub.plugins.translation import SubtitleTranslatorPlugin
from transfer_hub.storage import Store
from transfer_hub.tasks import TaskExecutor, TaskQueue, Worker
from transfer_hub.application.task_catalog import TransferTaskCatalog
from transfer_hub.application.production_dag import (
    DAG_JOB_KIND,
    STAGE_JOB_PREFIX,
)
from transfer_hub.runtime.registry import PluginRegistry


class _SlowExecutor:
    def __init__(self, delay: float = 1.2):
        self.delay = delay

    def execute(self, job):
        time.sleep(self.delay)
        return {"job_id": job["id"], "ok": True}


class _BlockingExecutor:
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def execute(self, job):
        self.started.set()
        self.release.wait(timeout=5)
        return {"ok": True}


class _ProductionService:
    def __init__(self, store, published=False):
        self.store = store
        self.published = published
        self.legacy_production = self
        self.settings = SimpleNamespace(
            unattended_mode=published,
            publish_enabled=published,
            audio_separator_enabled=False,
        )

    def run_production(
        self,
        candidate_id,
        *,
        execute_publish=None,
        stage_callback=None,
        publisher=None,
        subtitle_translator=None,
        audio_separator=None,
        intelligence_provider=None,
        cover_producer=None,
        resource_manager=None,
        resource_owner="",
    ):
        assert publisher is not None
        assert subtitle_translator is not None
        assert audio_separator is None
        assert intelligence_provider is not None
        assert cover_producer is not None
        stage_callback(
            "subtitle_full_context",
            "started",
            {"candidate_id": candidate_id},
        )
        stage_callback(
            "subtitle_full_context",
            "succeeded",
            {"candidate_id": candidate_id},
        )
        return {"candidate_id": candidate_id, "published": self.published}


class _UnusedRadar:
    pass


def _production_registry():
    plugins = (
        BilibiliPublisherPlugin(
        lambda **_kwargs: {"ok": True},
        readiness=lambda: {"available": True, "session_ready": True},
        execution_enabled=lambda: True,
        ),
        SubtitleTranslatorPlugin(
            lambda candidate_id: {"candidate_id": candidate_id},
            health_check=lambda: {"available": True},
        ),
        MiniMaxContentIntelligence(
            lambda candidate_id: {"candidate_id": candidate_id},
            health_check=lambda: {"available": True},
        ),
        ExistingCoverProducer(
            lambda candidate_id, **_kwargs: {
                "candidate_id": candidate_id,
                "cover": "cover.jpg",
            },
            health_check=lambda: {"available": True},
        ),
    )
    registry = PluginRegistry(
        allowed_plugin_ids={plugin.descriptor.plugin_id for plugin in plugins}
    )
    for plugin in plugins:
        registry.register(plugin)
    return registry


class TaskHardeningTest(unittest.TestCase):
    def make_store(self, directory: str) -> Store:
        store = Store(Path(directory) / "test.sqlite3")
        store.initialize()
        return store

    def test_store_waits_for_transient_database_writer_contention(self) -> None:
        with TemporaryDirectory() as directory:
            store = self.make_store(directory)
            with store.connect() as connection:
                busy_timeout = connection.execute(
                    "PRAGMA busy_timeout"
                ).fetchone()[0]

            self.assertEqual(busy_timeout, 30_000)

    def test_concurrent_claim_is_atomic(self) -> None:
        with TemporaryDirectory() as directory:
            store = self.make_store(directory)
            job = TaskQueue(store).enqueue("monitor.once", {})
            barrier = threading.Barrier(3)
            claimed = []

            def claim(worker_id: str) -> None:
                barrier.wait()
                now = datetime.now(timezone.utc)
                claimed.append(
                    store.claim_job(
                        worker_id,
                        now.isoformat(),
                        (now + timedelta(seconds=30)).isoformat(),
                    )
                )

            threads = [
                threading.Thread(target=claim, args=(f"worker-{index}",))
                for index in range(2)
            ]
            for thread in threads:
                thread.start()
            barrier.wait()
            for thread in threads:
                thread.join()

            winners = [item for item in claimed if item is not None]
            self.assertEqual(len(winners), 1)
            self.assertEqual(winners[0]["id"], job["id"])
            self.assertEqual(store.get_job(job["id"])["attempts"], 1)

    def test_worker_heartbeat_keeps_long_job_owned(self) -> None:
        with TemporaryDirectory() as directory:
            store = self.make_store(directory)
            job = TaskQueue(store).enqueue("monitor.once", {})
            result = Worker(
                store,
                _SlowExecutor(),
                worker_id="slow-worker",
                lease_seconds=1,
            ).run_once()

            self.assertEqual(result["job"]["status"], "succeeded")
            receipt = store.job_receipt(job["id"])
            self.assertGreaterEqual(receipt["summary"]["heartbeats"], 2)
            self.assertTrue(receipt["summary"]["terminal"])

    def test_expired_last_attempt_becomes_dead(self) -> None:
        with TemporaryDirectory() as directory:
            store = self.make_store(directory)
            job = TaskQueue(store).enqueue(
                "monitor.once", {}, max_attempts=1
            )
            claimed_at = datetime.now(timezone.utc)
            store.claim_job(
                "abandoned-worker",
                claimed_at.isoformat(),
                (claimed_at + timedelta(seconds=30)).isoformat(),
            )
            old = claimed_at - timedelta(minutes=1)
            store.renew_job_lease(
                job["id"],
                "abandoned-worker",
                old.isoformat(),
                (old + timedelta(seconds=1)).isoformat(),
            )
            now = datetime.now(timezone.utc)

            self.assertIsNone(
                store.claim_job(
                    "recovery-worker",
                    now.isoformat(),
                    (now + timedelta(seconds=30)).isoformat(),
                )
            )
            recovered = store.get_job(job["id"])
            self.assertEqual(recovered["status"], "dead")
            self.assertEqual(recovered["attempts"], 1)
            self.assertIn(
                "lease_expired_dead",
                [event["event"] for event in store.job_events(job["id"])],
            )

    def test_running_cancel_wins_over_late_completion(self) -> None:
        with TemporaryDirectory() as directory:
            store = self.make_store(directory)
            job = TaskQueue(store).enqueue("monitor.once", {})
            executor = _BlockingExecutor()
            worker = Worker(
                store, executor, worker_id="cancel-worker", lease_seconds=30
            )
            thread = threading.Thread(target=worker.run_once)
            thread.start()
            self.assertTrue(executor.started.wait(timeout=2))

            cancelled = store.cancel_job(job["id"])
            self.assertEqual(cancelled["status"], "cancelled")
            executor.release.set()
            thread.join(timeout=3)

            self.assertEqual(store.get_job(job["id"])["status"], "cancelled")
            events = [event["event"] for event in store.job_events(job["id"])]
            self.assertIn("completion_discarded", events)

    def test_metrics_capture_queue_health(self) -> None:
        with TemporaryDirectory() as directory:
            store = self.make_store(directory)
            TaskQueue(store).enqueue("monitor.once", {}, idempotency_key="ready")
            TaskQueue(store).enqueue(
                "monitor.once", {}, idempotency_key="running"
            )
            now = datetime.now(timezone.utc)
            claimed = store.claim_job(
                "metrics-worker",
                now.isoformat(),
                (now + timedelta(seconds=30)).isoformat(),
            )

            metrics = store.job_metrics(now.isoformat())
            self.assertEqual(metrics["total"], 2)
            self.assertEqual(metrics["by_status"]["running"], 1)
            self.assertEqual(metrics["queued_ready"], 1)
            self.assertEqual(metrics["attempts_total"], 1)
            self.assertEqual(
                store.job_receipt(claimed["id"])["summary"]["attempts_started"],
                1,
            )

    def test_production_executor_persists_internal_stage_events(self) -> None:
        with TemporaryDirectory() as directory:
            store = self.make_store(directory)
            job = TaskQueue(store).enqueue(
                "candidate.production",
                {"candidate_id": "candidate-1", "execute_publish": None},
            )

            service = _ProductionService(store)
            catalog = TransferTaskCatalog(
                service,
                _production_registry(),
            )
            result = TaskExecutor(catalog.handlers()).execute(job)

            self.assertFalse(result["published"])
            stage_events = [
                event
                for event in store.job_events(job["id"])
                if event["event"].startswith("stage_")
            ]
            self.assertEqual(
                [event["event"] for event in stage_events],
                ["stage_running", "stage_succeeded"],
            )
            self.assertEqual(
                stage_events[0]["payload"]["stage"],
                "subtitle_full_context",
            )

    def test_production_dag_handler_materializes_registered_stage_jobs(
        self,
    ) -> None:
        with TemporaryDirectory() as directory:
            store = self.make_store(directory)
            root = TaskQueue(store).enqueue(
                DAG_JOB_KIND,
                {
                    "candidate_id": "candidate-dag",
                    "campaign_id": "campaign-dag",
                    "campaign_round": 1,
                    "parent_job_id": "campaign-job",
                    "execute_publish": True,
                },
            )
            catalog = TransferTaskCatalog(
                _ProductionService(store), _production_registry()
            )

            result = TaskExecutor(catalog.handlers()).execute(root)

            self.assertEqual(len(result["stage_jobs"]), 8)
            self.assertTrue(
                all(
                    job["kind"].startswith(STAGE_JOB_PREFIX)
                    for job in store.list_jobs(limit=20)
                    if job["id"] != root["id"]
                )
            )

    def test_published_production_skips_feedback_and_queues_next_discovery(self) -> None:
        with TemporaryDirectory() as directory:
            store = self.make_store(directory)
            job = TaskQueue(store).enqueue(
                "candidate.production",
                {"candidate_id": "candidate-1", "execute_publish": None},
            )

            service = _ProductionService(store, published=True)
            catalog = TransferTaskCatalog(
                service,
                _production_registry(),
            )
            TaskExecutor(catalog.handlers()).execute(job)

            feedback = [
                item
                for item in store.list_jobs(limit=10)
                if item["kind"] == "monitor.once"
            ]
            discovery = [
                item
                for item in store.list_jobs(limit=10)
                if item["kind"] == "discovery.followed"
            ]
            self.assertEqual(feedback, [])
            self.assertEqual(len(discovery), 1)
            self.assertEqual(
                discovery[0]["payload"]["after_candidate_id"],
                "candidate-1",
            )


if __name__ == "__main__":
    unittest.main()
