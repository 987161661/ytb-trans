from __future__ import annotations

from typing import Any, Callable

from ..models import CandidateState
from ..repositories import CandidateCreatorRepository


class CandidateScoringApplication:
    """Own prediction generation and the candidate prediction state."""

    def __init__(
        self,
        *,
        candidates: CandidateCreatorRepository,
        performance_model: Any | Callable[[], Any],
    ) -> None:
        self._candidates = candidates
        self._performance_model = (
            performance_model
            if callable(performance_model)
            else lambda: performance_model
        )

    def predict(
        self,
        candidate_id: str,
        *,
        performance_model: Any | None = None,
    ) -> dict[str, Any]:
        candidate = self._candidates.candidate(candidate_id)
        model = performance_model or self._performance_model()
        prediction = model.predict(candidate)
        self._candidates.save_prediction(prediction)
        if candidate["state"] in {
            CandidateState.DISCOVERED.value,
            CandidateState.PREDICTED.value,
        }:
            self._candidates.transition_candidate(
                candidate_id, CandidateState.PREDICTED
            )
        return prediction.to_dict()
