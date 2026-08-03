"""Business-oriented persistence boundaries over the legacy :class:`Store`.

The application still owns a single SQLite ``Store`` for the moment.  These
repositories make its domain contracts explicit so new application services
can depend on a small capability instead of the whole database API.  They are
deliberately facades: a stage result, for example, persists both its artifact
inventory and its operational receipt as one business action.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, runtime_checkable

from .core.feedback import FeedbackAnalysisRepository, StrategyRepository
from .models import Candidate, CandidateState, Creator, Prediction
from .storage import Store


Record = dict[str, Any]


@runtime_checkable
class CandidateCreatorRepository(Protocol):
    """The discovery watchlist and its candidate intake queue."""

    def record_discovery(self, *, creator: Creator, candidate: Candidate) -> None:
        ...

    def watched_creators(self, *, include_disabled: bool = False) -> list[Record]:
        ...

    def creator(self, creator_id: str) -> Record:
        ...

    def save_creator(self, creator: Creator) -> None:
        ...

    def update_creator(self, creator_id: str, **changes: Any) -> Record:
        ...

    def save_candidate(self, candidate: Candidate) -> None:
        ...

    def save_prediction(self, prediction: Prediction) -> None:
        ...

    def update_candidate(self, candidate_id: str, **changes: Any) -> Record:
        ...

    def candidate(self, candidate_id: str) -> Record:
        ...

    def candidates(self, *, state: CandidateState | str | None = None) -> list[Record]:
        ...

    def transition_candidate(
        self,
        candidate_id: str,
        state: CandidateState | str,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> Record:
        ...

    def merge_candidate_metadata(
        self, candidate_id: str, metadata: Mapping[str, Any]
    ) -> Record:
        ...

    def invalidate_approval(self, candidate_id: str) -> Record:
        ...


class StoreCandidateCreatorRepository:
    """Candidate intake facade backed by the existing SQLite store."""

    def __init__(self, store: Store) -> None:
        self._store = store

    def record_discovery(self, *, creator: Creator, candidate: Candidate) -> None:
        if candidate.creator_id != creator.id:
            raise ValueError("candidate creator_id must match the discovered creator")
        self._store.upsert_creator(creator)
        self._store.upsert_candidate(candidate)

    def watched_creators(self, *, include_disabled: bool = False) -> list[Record]:
        return self._store.list_creators(enabled_only=not include_disabled)

    def creator(self, creator_id: str) -> Record:
        return self._store.get_creator(creator_id)

    def save_creator(self, creator: Creator) -> None:
        self._store.upsert_creator(creator)

    def update_creator(self, creator_id: str, **changes: Any) -> Record:
        return self._store.update_creator(creator_id, **changes)

    def save_candidate(self, candidate: Candidate) -> None:
        self._store.upsert_candidate(candidate)

    def save_prediction(self, prediction: Prediction) -> None:
        self._store.add_prediction(prediction)

    def update_candidate(self, candidate_id: str, **changes: Any) -> Record:
        return self._store.update_candidate(candidate_id, **changes)

    def candidate(self, candidate_id: str) -> Record:
        return self._store.get_candidate(candidate_id)

    def candidates(self, *, state: CandidateState | str | None = None) -> list[Record]:
        value = state.value if isinstance(state, CandidateState) else state
        return self._store.list_candidates(value)

    def transition_candidate(
        self,
        candidate_id: str,
        state: CandidateState | str,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> Record:
        current = self._store.get_candidate(candidate_id)
        next_metadata = dict(current.get("metadata") or {})
        if metadata:
            next_metadata.update(metadata)
        value = state.value if isinstance(state, CandidateState) else str(state)
        return self._store.update_candidate(
            candidate_id,
            state=value,
            metadata=next_metadata,
        )

    def merge_candidate_metadata(
        self, candidate_id: str, metadata: Mapping[str, Any]
    ) -> Record:
        current = self._store.get_candidate(candidate_id)
        next_metadata = dict(current.get("metadata") or {})
        next_metadata.update(metadata)
        return self._store.update_candidate(candidate_id, metadata=next_metadata)

    def invalidate_approval(self, candidate_id: str) -> Record:
        current = self._store.get_candidate(candidate_id)
        if current["state"] != CandidateState.APPROVED.value:
            return current
        return self._store.update_candidate(
            candidate_id, state=CandidateState.PREPARED.value
        )


@dataclass(frozen=True, slots=True)
class StageResult:
    """Durable evidence emitted by one candidate-processing stage."""

    candidate_id: str
    stage: str
    status: str
    input_hash: str
    artifacts: Mapping[str, Path | str]
    receipt: Mapping[str, Any]
    started_at: str


@runtime_checkable
class ArtifactReceiptRepository(Protocol):
    """Evidence produced by candidate-processing stages."""

    def record_stage_result(self, result: StageResult) -> None:
        ...

    def artifact_paths(self, candidate_id: str) -> dict[str, str]:
        ...

    def latest_stage_result(
        self,
        candidate_id: str,
        stage: str,
        *,
        status: str | None = None,
    ) -> Record | None:
        ...

    def save_artifact(
        self,
        candidate_id: str,
        kind: str,
        path: Path | str,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        ...

    def record_receipt(
        self,
        candidate_id: str,
        stage: str,
        status: str,
        input_hash: str,
        receipt: Mapping[str, Any],
        started_at: str,
    ) -> None:
        ...


class StoreArtifactReceiptRepository:
    """Persists output files and the receipt that makes them explainable."""

    def __init__(self, store: Store) -> None:
        self._store = store

    def record_stage_result(self, result: StageResult) -> None:
        artifact_paths = {
            kind: str(path) for kind, path in result.artifacts.items()
        }
        for kind, path in artifact_paths.items():
            self.save_artifact(
                result.candidate_id,
                kind,
                path,
                {"stage": result.stage},
            )
        receipt = dict(result.receipt)
        receipt.setdefault("artifacts", artifact_paths)
        self.record_receipt(
            result.candidate_id,
            result.stage,
            result.status,
            result.input_hash,
            receipt,
            result.started_at,
        )

    def artifact_paths(self, candidate_id: str) -> dict[str, str]:
        return self._store.artifacts(candidate_id)

    def latest_stage_result(
        self,
        candidate_id: str,
        stage: str,
        *,
        status: str | None = None,
    ) -> Record | None:
        return self._store.latest_stage_receipt(candidate_id, stage, status=status)

    def save_artifact(
        self,
        candidate_id: str,
        kind: str,
        path: Path | str,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self._store.save_artifact(
            candidate_id,
            kind,
            Path(path),
            dict(metadata or {}),
        )

    def record_receipt(
        self,
        candidate_id: str,
        stage: str,
        status: str,
        input_hash: str,
        receipt: Mapping[str, Any],
        started_at: str,
    ) -> None:
        self._store.add_receipt(
            candidate_id,
            stage,
            status,
            input_hash,
            dict(receipt),
            started_at,
        )


@dataclass(frozen=True, slots=True)
class JobRequest:
    """A unit of durable work, including its scheduling constraints."""

    job_id: str
    kind: str
    payload: Mapping[str, Any]
    idempotency_key: str
    priority: int = 0
    max_attempts: int = 3
    available_at: str | None = None
    depends_on: tuple[str, ...] = ()


@runtime_checkable
class JobResourceRepository(Protocol):
    """Durable work dispatch and bounded cross-process resource ownership."""

    def schedule(self, request: JobRequest) -> Record:
        ...

    def claim_due_work(
        self, worker_id: str, *, now: str, lease_until: str
    ) -> Record | None:
        ...

    def complete_work(
        self, job_id: str, result: Mapping[str, Any], *, worker_id: str
    ) -> Record:
        ...

    def fail_work(
        self,
        job_id: str,
        error: str,
        *,
        retryable: bool,
        delay_seconds: int,
        worker_id: str,
    ) -> Record:
        ...

    def reserve_capacity(
        self,
        resource: str,
        owner: str,
        *,
        capacity: int,
        units: int,
        now: str,
        lease_until: str,
    ) -> tuple[int, ...] | None:
        ...

    def renew_capacity(
        self,
        resource: str,
        slots: tuple[int, ...],
        owner: str,
        *,
        now: str,
        lease_until: str,
    ) -> bool:
        ...

    def release_capacity(
        self, resource: str, slots: tuple[int, ...], owner: str
    ) -> bool:
        ...


class StoreJobResourceRepository:
    """Queue and resource-leasing facade backed by ``Store``."""

    def __init__(self, store: Store) -> None:
        self._store = store

    def schedule(self, request: JobRequest) -> Record:
        return self._store.enqueue_job(
            job_id=request.job_id,
            kind=request.kind,
            payload=dict(request.payload),
            idempotency_key=request.idempotency_key,
            priority=request.priority,
            max_attempts=request.max_attempts,
            available_at=request.available_at,
            depends_on=tuple(dict.fromkeys(request.depends_on)),
        )

    def claim_due_work(
        self, worker_id: str, *, now: str, lease_until: str
    ) -> Record | None:
        return self._store.claim_job(worker_id, now, lease_until)

    def complete_work(
        self, job_id: str, result: Mapping[str, Any], *, worker_id: str
    ) -> Record:
        return self._store.complete_job(job_id, dict(result), worker_id=worker_id)

    def fail_work(
        self,
        job_id: str,
        error: str,
        *,
        retryable: bool,
        delay_seconds: int,
        worker_id: str,
    ) -> Record:
        return self._store.fail_job(
            job_id,
            error,
            retryable=retryable,
            delay_seconds=delay_seconds,
            worker_id=worker_id,
        )

    def reserve_capacity(
        self,
        resource: str,
        owner: str,
        *,
        capacity: int,
        units: int,
        now: str,
        lease_until: str,
    ) -> tuple[int, ...] | None:
        return self._store.acquire_resource_slots(
            resource,
            owner,
            capacity=capacity,
            units=units,
            now=now,
            lease_until=lease_until,
        )

    def renew_capacity(
        self,
        resource: str,
        slots: tuple[int, ...],
        owner: str,
        *,
        now: str,
        lease_until: str,
    ) -> bool:
        return self._store.renew_resource_slots(
            resource,
            slots,
            owner,
            now=now,
            lease_until=lease_until,
        )

    def release_capacity(
        self, resource: str, slots: tuple[int, ...], owner: str
    ) -> bool:
        return self._store.release_resource_slots(resource, slots, owner)


@runtime_checkable
class SelectionBatchRepository(Protocol):
    """Frozen candidate pools, score caches and duplicate evidence."""

    def list_batches(self, limit: int = 50) -> list[Record]:
        ...

    def create_batch(
        self,
        *,
        batch_id: str,
        seed: str,
        scoring_version: str,
        status: str,
        payload: Mapping[str, Any],
    ) -> Record:
        ...

    def update_batch(
        self,
        batch_id: str,
        *,
        status: str,
        payload: Mapping[str, Any],
        selected_candidate_id: str = "",
    ) -> Record:
        ...

    def score(
        self, candidate_id: str, scoring_version: str
    ) -> Record | None:
        ...

    def scores(
        self,
        *,
        scoring_version: str | None = None,
        pool_status: str | None = None,
    ) -> list[Record]:
        ...

    def save_score(
        self,
        *,
        candidate_id: str,
        scoring_version: str,
        batch_id: str,
        total_score: float,
        pool_status: str,
        payload: Mapping[str, Any],
    ) -> Record:
        ...

    def duplicate_checks(self, candidate_id: str) -> list[Record]:
        ...

    def mark_pool_status(
        self, candidate_id: str, scoring_version: str, pool_status: str
    ) -> None:
        ...


class StoreSelectionBatchRepository:
    """SQLite adapter for the durable 20+10 selection protocol."""

    def __init__(self, store: Store) -> None:
        self._store = store

    def list_batches(self, limit: int = 50) -> list[Record]:
        return self._store.list_selection_batches(limit=limit)

    def create_batch(
        self,
        *,
        batch_id: str,
        seed: str,
        scoring_version: str,
        status: str,
        payload: Mapping[str, Any],
    ) -> Record:
        return self._store.create_selection_batch(
            batch_id=batch_id,
            seed=seed,
            scoring_version=scoring_version,
            status=status,
            payload=dict(payload),
        )

    def update_batch(
        self,
        batch_id: str,
        *,
        status: str,
        payload: Mapping[str, Any],
        selected_candidate_id: str = "",
    ) -> Record:
        return self._store.update_selection_batch(
            batch_id,
            status=status,
            selected_candidate_id=selected_candidate_id,
            payload=dict(payload),
        )

    def score(
        self, candidate_id: str, scoring_version: str
    ) -> Record | None:
        return self._store.get_selection_score(candidate_id, scoring_version)

    def scores(
        self,
        *,
        scoring_version: str | None = None,
        pool_status: str | None = None,
    ) -> list[Record]:
        return self._store.list_selection_scores(
            scoring_version=scoring_version,
            pool_status=pool_status,
        )

    def save_score(
        self,
        *,
        candidate_id: str,
        scoring_version: str,
        batch_id: str,
        total_score: float,
        pool_status: str,
        payload: Mapping[str, Any],
    ) -> Record:
        return self._store.save_selection_score(
            candidate_id=candidate_id,
            scoring_version=scoring_version,
            batch_id=batch_id,
            total_score=total_score,
            pool_status=pool_status,
            payload=dict(payload),
        )

    def duplicate_checks(self, candidate_id: str) -> list[Record]:
        return self._store.list_dedupe_checks("candidate", candidate_id)

    def mark_pool_status(
        self, candidate_id: str, scoring_version: str, pool_status: str
    ) -> None:
        self._store.mark_selection_pool_status(
            candidate_id, scoring_version, pool_status
        )


@runtime_checkable
class DuplicateEvidenceRepository(Protocol):
    """Durable duplicate-screening evidence for creators and candidates."""

    def checks(
        self, entity_type: str | None = None, entity_id: str | None = None
    ) -> list[Record]:
        ...

    def record(self, result: Mapping[str, Any]) -> None:
        ...


class StoreDuplicateEvidenceRepository:
    def __init__(self, store: Store) -> None:
        self._store = store

    def checks(
        self, entity_type: str | None = None, entity_id: str | None = None
    ) -> list[Record]:
        return self._store.list_dedupe_checks(entity_type, entity_id)

    def record(self, result: Mapping[str, Any]) -> None:
        self._store.add_dedupe_check(dict(result))


@runtime_checkable
class PublicationAnalyticsRepository(Protocol):
    """Publication metrics, outcomes and local performance training evidence."""

    def record_metric_snapshot(self, **values: Any) -> Record:
        ...

    def record_creator_metric_snapshot(self, **values: Any) -> Record:
        ...

    def record_outcome(
        self, candidate_id: str, views: int, likes: int, comments: int
    ) -> None:
        ...

    def has_outcome(self, candidate_id: str) -> bool:
        ...

    def prediction_accuracy(self, threshold: float) -> Record:
        ...

    def training_rows(self) -> list[tuple[Record, tuple[int, int, int]]]:
        ...


class StorePublicationAnalyticsRepository:
    """SQLite adapter for publication observation and model feedback."""

    def __init__(self, store: Store) -> None:
        self._store = store

    def record_metric_snapshot(self, **values: Any) -> Record:
        return self._store.record_metric_snapshot(**values)

    def record_creator_metric_snapshot(self, **values: Any) -> Record:
        return self._store.record_creator_metric_snapshot(**values)

    def record_outcome(
        self, candidate_id: str, views: int, likes: int, comments: int
    ) -> None:
        self._store.record_outcome(candidate_id, views, likes, comments)

    def has_outcome(self, candidate_id: str) -> bool:
        return self._store.has_outcome(candidate_id)

    def prediction_accuracy(self, threshold: float) -> Record:
        return self._store.prediction_accuracy(threshold)

    def training_rows(self) -> list[tuple[Record, tuple[int, int, int]]]:
        return self._store.training_rows()


@runtime_checkable
class PlaybackStrategyRepository(
    FeedbackAnalysisRepository,
    StrategyRepository,
    Protocol,
):
    """Playback evidence plus the reviewed strategy lifecycle it informs."""

    def playback_dashboard(self) -> Record:
        ...

    def list_strategy_proposals(self, limit: int = 50) -> list[Record]:
        ...


class StorePlaybackStrategyRepository:
    """Store-backed implementation compatible with feedback and strategy services."""

    def __init__(self, store: Store) -> None:
        self._store = store

    def playback_dashboard(self) -> Record:
        return self._store.playback_dashboard()

    def latest_feedback_analysis(self) -> Record | None:
        return self._store.latest_feedback_analysis()

    def create_feedback_analysis(
        self,
        *,
        run_id: str,
        protocol: str,
        input_hash: str,
        model: str,
        input_payload: dict[str, Any],
    ) -> Record:
        return self._store.create_feedback_analysis(
            run_id=run_id,
            protocol=protocol,
            input_hash=input_hash,
            model=model,
            input_payload=input_payload,
        )

    def complete_feedback_analysis(
        self, run_id: str, *, result: dict[str, Any], model: str
    ) -> Record:
        return self._store.complete_feedback_analysis(
            run_id, result=result, model=model
        )

    def fail_feedback_analysis(self, run_id: str, *, error: str) -> Record:
        return self._store.fail_feedback_analysis(run_id, error=error)

    def active_strategy_profile(self) -> Record | None:
        return self._store.active_strategy_profile()

    def create_strategy_proposal(self, **values: Any) -> Record:
        return self._store.create_strategy_proposal(**values)

    def get_strategy_proposal(self, proposal_id: str) -> Record:
        return self._store.get_strategy_proposal(proposal_id)

    def activate_strategy_profile(self, **values: Any) -> Record:
        return self._store.activate_strategy_profile(**values)

    def reject_strategy_proposal(self, proposal_id: str, *, note: str = "") -> Record:
        return self._store.reject_strategy_proposal(proposal_id, note=note)

    def list_strategy_proposals(self, limit: int = 50) -> list[Record]:
        return self._store.list_strategy_proposals(limit)
