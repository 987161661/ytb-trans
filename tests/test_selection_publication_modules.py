from __future__ import annotations

from pathlib import Path

import pytest

from transfer_hub.application.publication import PublicationApplication
from transfer_hub.application.topic_selection import TopicSelectionApplication
from transfer_hub.config import Settings
from transfer_hub.models import Candidate, CandidateState, Creator
from transfer_hub.repositories import (
    StoreArtifactReceiptRepository,
    StoreCandidateCreatorRepository,
    StorePublicationAnalyticsRepository,
)
from transfer_hub.selection import SCORING_VERSION
from transfer_hub.storage import Store


class FrozenBatchRepository:
    def __init__(self, batch: dict) -> None:
        self.batch = batch

    def list_batches(self, limit: int = 50) -> list[dict]:
        return [self.batch]


def test_selection_module_reuses_a_frozen_ready_batch_without_model_work(
    tmp_path: Path,
) -> None:
    batch = {
        "id": "batch-1",
        "seed": "frozen-seed",
        "scoring_version": SCORING_VERSION,
        "status": "ready_for_production",
        "selected_candidate_id": "candidate-1",
        "payload": {},
    }

    class Profiles:
        @staticmethod
        def profile() -> dict:
            return {"version": "base-v1"}

    application = TopicSelectionApplication(
        settings=Settings(
            root=tmp_path,
            database=tmp_path / "state.db",
            work_dir=tmp_path / "work",
            model_path=tmp_path / "model.json",
        ),
        candidates=object(),
        batches=FrozenBatchRepository(batch),
        discovery=object(),
        strategy_profiles=Profiles(),
        strategy_provider=object(),
        topic_editor=object(),
        persist_creator_statistics=lambda *_args: None,
        predict_candidate=lambda _candidate_id: None,
        discover_related_topics=lambda *_args, **_kwargs: {},
        check_duplicate=lambda _candidate_id: {},
        auto_follow_selected_creator=lambda *_args, **_kwargs: None,
    )

    assert application.create_batch(
        seed="frozen-seed", resume=True
    ) is batch


def _publication_application(tmp_path: Path, publisher):
    store = Store(tmp_path / "state.db")
    store.initialize()
    candidates = StoreCandidateCreatorRepository(store)
    artifacts = StoreArtifactReceiptRepository(store)
    analytics = StorePublicationAnalyticsRepository(store)
    candidates.record_discovery(
        creator=Creator(
            id="creator-1",
            name="Creator",
            source_url="https://example.test/creator",
        ),
        candidate=Candidate(
            id="candidate-1",
            source_id="source-1",
            source_url="https://example.test/video",
            creator_id="creator-1",
            creator_name="Creator",
            title="Source title",
            topic="science",
            published_at="2026-08-03T00:00:00+00:00",
            metadata={"intelligence": {"chinese_title": "中文标题"}},
        ),
    )
    candidates.transition_candidate("candidate-1", CandidateState.APPROVED)
    for kind, content in (
        ("final_video", b"video"),
        ("cover", b"cover"),
        ("description", "description".encode()),
    ):
        path = tmp_path / f"{kind}.bin"
        path.write_bytes(content)
        artifacts.save_artifact("candidate-1", kind, path)
    settings = Settings(
        root=tmp_path,
        database=tmp_path / "state.db",
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
        publish_enabled=True,
    )
    application = PublicationApplication(
        settings=settings,
        candidates=candidates,
        artifacts=artifacts,
        analytics=analytics,
        publisher=publisher,
        metrics_collector=object(),
        performance_model=object(),
        active_strategy_profile=lambda: {"version": "base-v1"},
    )
    return application, candidates, artifacts


def test_publication_module_records_plan_without_external_side_effect(
    tmp_path: Path,
) -> None:
    class Publisher:
        @staticmethod
        def publish(**kwargs):
            assert kwargs["dry_run"] is True
            return {"ok": True, "command": ["bilibili", "upload"]}

    application, candidates, artifacts = _publication_application(
        tmp_path, Publisher()
    )

    result = application.publish("candidate-1", execute=False)

    assert result["publication_state"] == "prepared"
    assert candidates.candidate("candidate-1")["state"] == "approved"
    receipt = artifacts.latest_stage_result("candidate-1", "publish")
    assert receipt is not None and receipt["status"] == "planned"


def test_publication_module_marks_missing_bvid_as_result_unknown(
    tmp_path: Path,
) -> None:
    class Publisher:
        @staticmethod
        def publish(**kwargs):
            assert kwargs["dry_run"] is False
            return {"ok": True, "stdout": "upload completed"}

    application, candidates, artifacts = _publication_application(
        tmp_path, Publisher()
    )

    with pytest.raises(RuntimeError, match="no valid BV id"):
        application.publish("candidate-1", execute=True)

    assert candidates.candidate("candidate-1")["state"] == "approved"
    receipt = artifacts.latest_stage_result("candidate-1", "publish")
    assert receipt is not None and receipt["status"] == "result_unknown"
