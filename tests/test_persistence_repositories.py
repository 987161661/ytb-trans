from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from transfer_hub.core.feedback import StrategyRepository
from transfer_hub.models import Candidate, CandidateState, Creator
from transfer_hub.repositories import (
    ArtifactReceiptRepository,
    CandidateCreatorRepository,
    JobRequest,
    JobResourceRepository,
    PlaybackStrategyRepository,
    StageResult,
    StoreArtifactReceiptRepository,
    StoreCandidateCreatorRepository,
    StoreJobResourceRepository,
    StorePlaybackStrategyRepository,
)
from transfer_hub.storage import Store
from transfer_hub.strategy_control import StrategyProfileManager


def _candidate() -> Candidate:
    return Candidate(
        id="candidate-1",
        source_id="youtube-1",
        source_url="https://example.test/watch?v=1",
        creator_id="creator-1",
        creator_name="Creator One",
        title="A candidate",
        topic="science",
        published_at="2026-01-01T00:00:00+00:00",
    )


def _creator() -> Creator:
    return Creator(
        id="creator-1",
        name="Creator One",
        source_url="https://example.test/creator/1",
    )


def test_store_candidate_and_evidence_repositories_persist_business_results(
    tmp_path: Path,
) -> None:
    store = Store(tmp_path / "state.db")
    store.initialize()
    candidates: CandidateCreatorRepository = StoreCandidateCreatorRepository(store)
    evidence: ArtifactReceiptRepository = StoreArtifactReceiptRepository(store)

    creator = _creator()
    candidates.record_discovery(creator=creator, candidate=_candidate())
    transitioned = candidates.transition_candidate(
        "candidate-1",
        CandidateState.PREPARED,
        metadata={"prepared_by": "test"},
    )
    candidates.transition_candidate("candidate-1", CandidateState.APPROVED)
    metadata_updated = candidates.merge_candidate_metadata(
        "candidate-1", {"intelligence": {"title": "测试标题"}}
    )
    invalidated = candidates.invalidate_approval("candidate-1")
    evidence.record_stage_result(
        StageResult(
            candidate_id="candidate-1",
            stage="prepare",
            status="succeeded",
            input_hash="input-1",
            artifacts={"script": tmp_path / "script.md"},
            receipt={"protocol": "prepare-v1"},
            started_at="2026-01-01T00:00:00+00:00",
        )
    )

    assert candidates.watched_creators() == [creator.to_dict()]
    assert transitioned["state"] == CandidateState.PREPARED.value
    assert transitioned["metadata"]["prepared_by"] == "test"
    assert metadata_updated["metadata"]["intelligence"]["title"] == "测试标题"
    assert invalidated["state"] == CandidateState.PREPARED.value
    assert evidence.artifact_paths("candidate-1")["script"] == str(
        tmp_path / "script.md"
    )
    receipt = evidence.latest_stage_result("candidate-1", "prepare")
    assert receipt is not None
    assert receipt["payload"]["artifacts"]["script"] == str(tmp_path / "script.md")


def test_store_job_resource_repository_owns_work_and_capacity_lifecycle(
    tmp_path: Path,
) -> None:
    store = Store(tmp_path / "state.db")
    store.initialize()
    repository: JobResourceRepository = StoreJobResourceRepository(store)
    now = datetime.now(timezone.utc)

    scheduled = repository.schedule(
        JobRequest(
            job_id="job-1",
            kind="metrics.capture",
            payload={"candidate_id": "candidate-1"},
            idempotency_key="metrics:candidate-1",
            available_at=now.isoformat(),
        )
    )
    claimed = repository.claim_due_work(
        "worker-1",
        now=now.isoformat(),
        lease_until=(now + timedelta(minutes=5)).isoformat(),
    )
    slots = repository.reserve_capacity(
        "gpu.primary",
        "worker-1",
        capacity=2,
        units=2,
        now=now.isoformat(),
        lease_until=(now + timedelta(minutes=5)).isoformat(),
    )

    assert scheduled["status"] == "queued"
    assert claimed is not None and claimed["id"] == "job-1"
    assert slots == (0, 1)
    assert repository.complete_work("job-1", {"captured": True}, worker_id="worker-1")[
        "status"
    ] == "succeeded"
    assert repository.release_capacity("gpu.primary", slots, "worker-1") is True


class InMemoryStrategyRepository:
    """A focused fake proving strategy services need no SQLite dependency."""

    def __init__(self) -> None:
        self.active: dict[str, Any] | None = None
        self.proposals: dict[str, dict[str, Any]] = {}

    def active_strategy_profile(self) -> dict[str, Any] | None:
        return self.active

    def create_strategy_proposal(self, **values: Any) -> dict[str, Any]:
        proposal = {"id": values["proposal_id"], "status": "awaiting_review", **values}
        self.proposals[proposal["id"]] = proposal
        return proposal

    def get_strategy_proposal(self, proposal_id: str) -> dict[str, Any]:
        return self.proposals[proposal_id]

    def activate_strategy_profile(self, **values: Any) -> dict[str, Any]:
        profile = {
            "version": values["version"],
            "parent_version": values["parent_version"],
            "status": "active",
            "profile": values["profile"],
        }
        self.proposals[values["proposal_id"]]["status"] = "applied"
        self.active = profile
        return profile

    def reject_strategy_proposal(
        self, proposal_id: str, *, note: str = ""
    ) -> dict[str, Any]:
        proposal = self.proposals[proposal_id]
        proposal.update(status="rejected", review_note=note)
        return proposal


def test_playback_strategy_store_adapter_and_in_memory_fake_are_substitutable(
    tmp_path: Path,
) -> None:
    store = Store(tmp_path / "state.db")
    store.initialize()
    adapter: PlaybackStrategyRepository = StorePlaybackStrategyRepository(store)
    fake: StrategyRepository = InMemoryStrategyRepository()

    assert isinstance(adapter, PlaybackStrategyRepository)
    assert isinstance(adapter, StrategyRepository)
    manager = StrategyProfileManager(fake)
    proposal = manager.create_proposal(
        analysis_run_id="analysis-1",
        recommendations=[
            {
                "lever": "title_guidance",
                "guidance": "Make the payoff concrete.",
                "confidence": 0.9,
                "evidence_refs": ["case-1"],
            }
        ],
        case_count=1,
        input_hash="evidence-1",
    )

    assert proposal is not None
    approved = manager.approve(proposal["id"])
    assert approved["status"] == "active"
