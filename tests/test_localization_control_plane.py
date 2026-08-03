from __future__ import annotations

from fastapi import BackgroundTasks
import pytest

from transfer_hub import api
from transfer_hub.cli import build_parser
from transfer_hub.storage import Store
from transfer_hub.tasks import TaskQueue


def test_cli_localize_accepts_engine_and_profile() -> None:
    args = build_parser().parse_args(
        [
            "localize",
            "candidate-1",
            "--execute",
            "--engine",
            "youdub",
            "--profile",
            "default",
        ]
    )

    assert args.engine == "youdub"
    assert args.profile == "default"


def test_cli_localize_accepts_youtome_engine() -> None:
    args = build_parser().parse_args(
        [
            "localize",
            "candidate-1",
            "--execute",
            "--engine",
            "youtome",
            "--profile",
            "youtome-production",
        ]
    )

    assert args.engine == "youtome"
    assert args.profile == "youtome-production"


def test_cli_exposes_unattended_localization_acceptance() -> None:
    args = build_parser().parse_args(
        [
            "accept-localization-engines",
            "--report",
            "work/acceptance/report.json",
        ]
    )

    assert args.command == "accept-localization-engines"
    assert args.report == "work/acceptance/report.json"


def test_api_localization_job_freezes_engine_and_profile(monkeypatch) -> None:
    class FakeStore:
        @staticmethod
        def get_candidate(candidate_id: str) -> dict:
            return {"id": candidate_id, "source_id": "source-1"}

    class FakeService:
        store = FakeStore()

        class settings:
            localization_default_engine = "youtome"

        @staticmethod
        def localization_default_engine() -> str:
            return "youtome"

    captured: dict = {}

    class FakeQueue:
        @staticmethod
        def enqueue(kind: str, payload: dict, **kwargs) -> dict:
            captured.update(
                {"kind": kind, "payload": payload, "options": kwargs}
            )
            return {"status": "finished"}

    monkeypatch.setattr(api, "service", lambda: FakeService())
    monkeypatch.setattr(api, "task_queue", lambda: FakeQueue())

    result = api.enqueue_localize(
        "candidate-1",
        api.LocalizationJobInput(
            execute=True,
            engine_id="youtome",
            profile="youtome-production",
        ),
        BackgroundTasks(),
    )

    assert result["status"] == "finished"
    assert captured["kind"] == "candidate.localize"
    assert captured["payload"] == {
        "candidate_id": "candidate-1",
        "execute": True,
        "engine_id": "youtome",
        "profile": "youtome-production",
    }
    assert captured["options"]["idempotency_key"].endswith(
        ":youtome:youtome-production"
    )


def test_api_rejects_native_for_new_localization_jobs() -> None:
    with pytest.raises(ValueError):
        api.LocalizationJobInput(engine_id="native")


def test_runtime_engine_control_persists_only_supported_current_engines(
    tmp_path,
) -> None:
    store = Store(tmp_path / "runtime-engine.sqlite3")
    store.initialize()

    assert store.localization_engine_control("youtome") == {
        "engine_id": "youtome",
        "source": "configuration",
        "updated_at": "",
    }

    selected = store.set_localization_default_engine("youdub")

    assert selected["engine_id"] == "youdub"
    assert selected["source"] == "runtime"
    assert store.localization_engine_control("youtome")["engine_id"] == "youdub"
    with pytest.raises(ValueError, match="youtome.*youdub"):
        store.set_localization_default_engine("native")


def test_full_pipeline_start_enqueues_one_high_priority_campaign(
    monkeypatch,
) -> None:
    class FakeStore:
        @staticmethod
        def list_jobs(limit=100):
            assert limit == 500
            return []

    class FakeService:
        store = FakeStore()

    captured: dict = {}

    class FakeQueue:
        @staticmethod
        def enqueue(kind: str, payload: dict, **options) -> dict:
            captured.update(
                {"kind": kind, "payload": payload, "options": options}
            )
            return {
                "id": "campaign-job-1",
                "kind": kind,
                "status": "queued",
            }

    class FakeWorker:
        @staticmethod
        def run_once():
            return {"claimed": True}

    monkeypatch.setattr(api, "service", lambda: FakeService())
    monkeypatch.setattr(api, "task_queue", lambda: FakeQueue())
    monkeypatch.setattr(api, "worker", lambda: FakeWorker())
    background = BackgroundTasks()

    result = api.enqueue_production_campaign(
        api.ProductionCampaignInput(), background
    )

    assert result["status"] == "queued"
    assert result["already_active"] is False
    assert result["campaign_id"].startswith("bilibili-")
    assert captured["kind"] == "production.campaign"
    assert captured["payload"]["target_count"] is None
    assert captured["options"]["priority"] == 100
    assert len(background.tasks) == 1


def test_full_pipeline_start_reuses_active_campaign(monkeypatch) -> None:
    active = {
        "id": "campaign-job-active",
        "kind": "production.campaign",
        "status": "running",
        "payload": {"campaign_id": "existing-campaign"},
    }

    class FakeStore:
        @staticmethod
        def list_jobs(limit=100):
            assert limit == 500
            return [active]

    class FakeService:
        store = FakeStore()

    class UnexpectedQueue:
        @staticmethod
        def enqueue(*_args, **_kwargs):
            raise AssertionError("an active campaign must be reused")

    monkeypatch.setattr(api, "service", lambda: FakeService())
    monkeypatch.setattr(api, "task_queue", lambda: UnexpectedQueue())

    result = api.enqueue_production_campaign(
        api.ProductionCampaignInput(target_count=10), BackgroundTasks()
    )

    assert result["id"] == "campaign-job-active"
    assert result["already_active"] is True


def test_cancelling_campaign_cascades_to_active_candidate_jobs(
    monkeypatch, tmp_path
) -> None:
    store = Store(tmp_path / "cancel.sqlite3")
    store.initialize()
    queue = TaskQueue(store)
    parent = queue.enqueue(
        "production.campaign", {"campaign_id": "campaign-cancel"}
    )
    children = [
        queue.enqueue(
            "candidate.production",
            {
                "candidate_id": f"candidate-{index}",
                "campaign_id": "campaign-cancel",
                "parent_job_id": parent["id"],
            },
        )
        for index in (1, 2)
    ]

    class FakeService:
        pass

    fake = FakeService()
    fake.store = store
    monkeypatch.setattr(api, "service", lambda: fake)

    cancelled = api.cancel_job(parent["id"])

    assert set(cancelled["cancelled_children"]) == {
        child["id"] for child in children
    }
    assert all(
        store.get_job(child["id"])["status"] == "cancelled"
        for child in children
    )
