from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..models import Candidate, CandidateState, utc_now
from ..repositories import CandidateCreatorRepository


class CandidateQueueApplication:
    """Own explicit candidate intake into the production queue."""

    def __init__(
        self,
        *,
        candidates: CandidateCreatorRepository,
        predict_candidate: Callable[[str], dict[str, Any]],
    ) -> None:
        self._candidates = candidates
        self._predict_candidate = predict_candidate

    def ingest(self, candidate: Candidate) -> dict[str, Any]:
        self._candidates.save_candidate(candidate)
        return self._predict_candidate(candidate.id)

    def enqueue(
        self,
        candidate_id: str,
        *,
        source: str = "youtube_radar",
    ) -> dict[str, Any]:
        candidate = self._candidates.candidate(candidate_id)
        if candidate.get("state") in {
            CandidateState.REJECTED.value,
            CandidateState.PUBLISHED.value,
            CandidateState.FAILED.value,
        }:
            raise ValueError(
                "terminal candidate cannot be added to the production queue"
            )
        metadata = dict(candidate.get("metadata") or {})
        existing = dict(metadata.get("candidate_queue") or {})
        if not existing.get("added_at"):
            metadata["candidate_queue"] = {
                "source": source,
                "added_at": utc_now(),
            }
            candidate = self._candidates.update_candidate(
                candidate_id, metadata=metadata
            )
        return {
            "candidate_id": candidate_id,
            "queued": True,
            "already_queued": bool(existing.get("added_at")),
            "candidate": candidate,
        }
