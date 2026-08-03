from __future__ import annotations

from pathlib import Path

from transfer_hub.application.candidate_preparation import (
    CandidatePreparationApplication,
)
from transfer_hub.config import Settings
from transfer_hub.models import Candidate, Creator
from transfer_hub.preprocess import CoverRenderer
from transfer_hub.repositories import (
    StoreArtifactReceiptRepository,
    StoreCandidateCreatorRepository,
)
from transfer_hub.storage import Store


def test_preparation_module_owns_stage_orchestration_and_receipt(
    tmp_path: Path,
) -> None:
    store = Store(tmp_path / "state.db")
    store.initialize()
    candidates = StoreCandidateCreatorRepository(store)
    artifacts = StoreArtifactReceiptRepository(store)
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
            title="A useful video",
            topic="science",
            published_at="2026-08-03T00:00:00+00:00",
        ),
    )
    events: list[tuple[str, str]] = []
    settings = Settings(
        root=tmp_path,
        database=tmp_path / "state.db",
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
    )
    application = CandidatePreparationApplication(
        settings=settings,
        candidates=candidates,
        artifacts=artifacts,
        cover_renderer=CoverRenderer(1280, 720, "TEST", "#00E5FF"),
        dedupe=lambda _candidate_id: {"status": "clear"},
        intelligence=lambda _candidate_id: {"chinese_title": "有用的视频"},
        prepare_artifacts=lambda _candidate_id, **_kwargs: {"cover": "cover.png"},
        prepare_description=lambda _candidate_id, _intro: {"description": "ok"},
    )

    result = application.preprocess(
        "candidate-1",
        stage_callback=lambda stage, status, _payload: events.append(
            (stage, status)
        ),
    )

    assert result["ok"] is True
    assert [item["stage"] for item in result["stages"]] == [
        "dedupe",
        "semantic_enrichment",
        "artifact_generation",
    ]
    assert events == [
        ("dedupe", "started"),
        ("dedupe", "succeeded"),
        ("semantic_enrichment", "started"),
        ("semantic_enrichment", "succeeded"),
    ]
    receipt = artifacts.latest_stage_result(
        "candidate-1", "agent_preprocess", status="succeeded"
    )
    assert receipt is not None
    assert receipt["payload"]["ok"] is True
