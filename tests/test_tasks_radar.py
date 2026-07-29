from __future__ import annotations

import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from transfer_hub.api import app
from transfer_hub.config import Settings
from transfer_hub.models import Candidate
from transfer_hub.radar import HotTopicRadar, TrendRadarAdapter
from transfer_hub.service import TransferService
from transfer_hub.storage import Store
from transfer_hub.tasks import TaskQueue, Worker


class _Executor:
    def __init__(self, result=None, error: Exception | None = None):
        self.result = result or {"ok": True}
        self.error = error

    def execute(self, _job):
        if self.error:
            raise self.error
        return self.result


class _DeferredError(RuntimeError):
    retry_after_seconds = 600


class TaskQueueTest(unittest.TestCase):
    def test_jobs_are_idempotent_claimed_and_completed_with_events(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = Store(Path(temp) / "db.sqlite")
            store.initialize()
            queue = TaskQueue(store)
            first = queue.enqueue("radar.scan", {"topics": ["AI"]})
            second = queue.enqueue("radar.scan", {"topics": ["AI"]})
            self.assertEqual(first["id"], second["id"])

            result = Worker(store, _Executor(), worker_id="test-worker").run_once()

            self.assertEqual(result["job"]["status"], "succeeded")
            self.assertEqual(
                [item["event"] for item in store.job_events(first["id"])],
                ["queued", "started", "succeeded"],
            )

    def test_expired_lease_is_recovered(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = Store(Path(temp) / "db.sqlite")
            store.initialize()
            job = TaskQueue(store).enqueue("dedupe.all", {})
            past = (datetime.now(timezone.utc) - timedelta(minutes=2)).isoformat()
            store.claim_job(
                "lost-worker", datetime.now(timezone.utc).isoformat(), past
            )

            recovered = store.claim_job(
                "new-worker",
                datetime.now(timezone.utc).isoformat(),
                (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
            )

            self.assertEqual(recovered["id"], job["id"])
            self.assertIn(
                "lease_expired",
                [item["event"] for item in store.job_events(job["id"])],
            )

    def test_deterministic_failure_goes_to_dead_letter(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = Store(Path(temp) / "db.sqlite")
            store.initialize()
            job = TaskQueue(store).enqueue("unknown", {}, max_attempts=3)

            result = Worker(
                store, _Executor(error=ValueError("bad contract"))
            ).run_once()

            self.assertEqual(result["job"]["status"], "dead")
            self.assertIn("bad contract", store.get_job(job["id"])["last_error"])

    def test_worker_honors_exception_retry_after(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = Store(Path(temp) / "db.sqlite")
            store.initialize()
            job = TaskQueue(store).enqueue("publish", {}, max_attempts=2)
            before = datetime.now(timezone.utc)

            result = Worker(
                store, _Executor(error=_DeferredError("rate limited"))
            ).run_once()

            self.assertEqual(result["job"]["status"], "queued")
            self.assertEqual(result["job"]["attempts"], 0)
            available = datetime.fromisoformat(result["job"]["available_at"])
            self.assertGreaterEqual(
                (available - before).total_seconds(), 599
            )
            event = store.job_events(job["id"])[-1]
            self.assertEqual(event["event"], "deferred")
            self.assertEqual(event["payload"]["delay_seconds"], 600)

    def test_manual_retry_can_be_scheduled_for_later(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = Store(Path(temp) / "db.sqlite")
            store.initialize()
            job = TaskQueue(store).enqueue("publish", {}, max_attempts=1)
            Worker(
                store, _Executor(error=RuntimeError("failed"))
            ).run_once()
            before = datetime.now(timezone.utc)

            retried = store.retry_job(job["id"], delay_seconds=600)

            self.assertEqual(retried["status"], "queued")
            available = datetime.fromisoformat(retried["available_at"])
            self.assertGreaterEqual(
                (available - before).total_seconds(), 599
            )
            event = store.job_events(job["id"])[-1]
            self.assertEqual(event["event"], "manually_retried")
            self.assertEqual(event["payload"]["delay_seconds"], 600)


class RadarTest(unittest.TestCase):
    def test_trendradar_sqlite_output_is_ranked_and_persisted(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "components/TrendRadar/output/news"
            output.mkdir(parents=True)
            database = output / "2026-07-26.db"
            connection = sqlite3.connect(database)
            connection.execute(
                "CREATE TABLE news(title TEXT,url TEXT,platform TEXT,rank INTEGER)"
            )
            connection.executemany(
                "INSERT INTO news VALUES(?,?,?,?)",
                [
                    ("AI发现新的蛋白质结构", "https://example.com/ai", "知乎", 2),
                    ("今日体育比赛", "https://example.com/sport", "微博", 1),
                ],
            )
            connection.commit()
            connection.close()
            store = Store(root / "hub.sqlite")
            store.initialize()
            radar = HotTopicRadar(
                store,
                TrendRadarAdapter(root, "components/TrendRadar/output/**/*.db"),
            )

            result = radar.scan(["AI", "生物"], limit=10)

            self.assertEqual(result["selected"], 2)
            items = store.list_radar_items()
            self.assertEqual(items[0]["title"], "AI发现新的蛋白质结构")
            self.assertIn("AI", items[0]["topics"])


class PreprocessAgentTest(unittest.TestCase):
    def test_agent_pipeline_records_stages_and_generates_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            service = TransferService(
                Settings(
                    root=root,
                    database=root / "db.sqlite",
                    work_dir=root / "work",
                    model_path=root / "model.json",
                    minimax_enabled=True,
                )
            )
            service.initialize()
            item = Candidate(
                id="agent-candidate",
                source_id="source",
                source_url="https://youtube.com/watch?v=source",
                creator_id="creator",
                creator_name="Science",
                title="A testable science question",
                topic="science",
                published_at=datetime.now(timezone.utc).isoformat(),
            )
            service.ingest(item)
            service.check_candidate_duplicate = lambda _id: {"status": "clear"}
            service.enrich_candidate = lambda _id: {"topic_fit": 90}

            result = service.agent_preprocess(item.id)

            self.assertTrue(result["ok"])
            self.assertEqual(
                [stage["stage"] for stage in result["stages"]],
                ["dedupe", "semantic_enrichment", "artifact_generation"],
            )
            self.assertTrue(Path(service.store.artifacts(item.id)["cover"]).exists())


class DashboardTest(unittest.TestCase):
    def test_dashboard_shell_is_served(self) -> None:
        response = TestClient(app).get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("译界观测台", response.text)


if __name__ == "__main__":
    unittest.main()
