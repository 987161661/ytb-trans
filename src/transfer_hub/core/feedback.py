from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from .plugins import PluginDescriptor


class FeedbackAnalystTransientError(RuntimeError):
    """The external analyst failed in a way that may succeed on one retry."""


@dataclass(frozen=True, slots=True)
class StrategyContext:
    """Stable candidate facts used to choose a strategy variant."""

    candidate_id: str
    creator_id: str = ""
    creator_name: str = ""
    topic: str = ""

    @classmethod
    def from_candidate(cls, candidate: Mapping[str, Any]) -> StrategyContext:
        return cls(
            candidate_id=str(candidate.get("id") or ""),
            creator_id=str(candidate.get("creator_id") or ""),
            creator_name=str(candidate.get("creator_name") or ""),
            topic=str(candidate.get("topic") or ""),
        )


@dataclass(frozen=True, slots=True)
class StrategyAssignment(Mapping[str, Any]):
    """Typed, serializable strategy handoff for scoring and creative stages."""

    strategy_version: str = "base-v1"
    variant: str = "control"
    bucket: float = 0.0
    rollout_fraction: float = 0.0
    weights: Mapping[str, float] = field(default_factory=dict)
    creator_multiplier: float = 1.0
    topic_multiplier: float = 1.0
    title_guidance: tuple[str, ...] = ()
    cover_guidance: tuple[str, ...] = ()

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None) -> StrategyAssignment:
        payload = value or {}
        return cls(
            strategy_version=str(payload.get("strategy_version") or "base-v1"),
            variant=str(payload.get("variant") or "control"),
            bucket=float(payload.get("bucket") or 0.0),
            rollout_fraction=float(payload.get("rollout_fraction") or 0.0),
            weights={
                str(key): float(item)
                for key, item in dict(payload.get("weights") or {}).items()
            },
            creator_multiplier=float(payload.get("creator_multiplier") or 1.0),
            topic_multiplier=float(payload.get("topic_multiplier") or 1.0),
            title_guidance=tuple(
                str(item).strip()
                for item in (payload.get("title_guidance") or [])
                if str(item).strip()
            ),
            cover_guidance=tuple(
                str(item).strip()
                for item in (payload.get("cover_guidance") or [])
                if str(item).strip()
            ),
        )

    @classmethod
    def from_candidate(cls, candidate: Mapping[str, Any]) -> StrategyAssignment:
        metadata = candidate.get("metadata")
        if not isinstance(metadata, Mapping):
            return cls()
        selection = metadata.get("topic_selection")
        if not isinstance(selection, Mapping):
            return cls()
        assignment = selection.get("strategy_assignment")
        return cls.from_mapping(
            assignment if isinstance(assignment, Mapping) else None
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_version": self.strategy_version,
            "variant": self.variant,
            "bucket": self.bucket,
            "rollout_fraction": self.rollout_fraction,
            "weights": dict(self.weights),
            "creator_multiplier": self.creator_multiplier,
            "topic_multiplier": self.topic_multiplier,
            "title_guidance": list(self.title_guidance),
            "cover_guidance": list(self.cover_guidance),
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.to_dict())

    def __len__(self) -> int:
        return 9


@runtime_checkable
class FeedbackDataProvider(Protocol):
    def build(self, *, max_cases: int) -> dict[str, Any]:
        ...


@runtime_checkable
class FeedbackAnalyst(Protocol):
    @property
    def descriptor(self) -> PluginDescriptor:
        ...

    @property
    def model(self) -> str:
        ...

    def preflight(self, configuration: Mapping[str, Any]) -> Mapping[str, Any]:
        ...

    def analyze(self, evidence: dict[str, Any]) -> dict[str, Any]:
        ...


@runtime_checkable
class FeedbackAnalysisRepository(Protocol):
    def latest_feedback_analysis(self) -> dict[str, Any] | None:
        ...

    def create_feedback_analysis(
        self,
        *,
        run_id: str,
        protocol: str,
        input_hash: str,
        model: str,
        input_payload: dict[str, Any],
    ) -> dict[str, Any]:
        ...

    def complete_feedback_analysis(
        self, run_id: str, *, result: dict[str, Any], model: str
    ) -> dict[str, Any]:
        ...

    def fail_feedback_analysis(
        self, run_id: str, *, error: str
    ) -> dict[str, Any]:
        ...


@runtime_checkable
class StrategyRepository(Protocol):
    def active_strategy_profile(self) -> dict[str, Any] | None:
        ...

    def create_strategy_proposal(self, **values: Any) -> dict[str, Any]:
        ...

    def get_strategy_proposal(self, proposal_id: str) -> dict[str, Any]:
        ...

    def activate_strategy_profile(self, **values: Any) -> dict[str, Any]:
        ...

    def reject_strategy_proposal(
        self, proposal_id: str, *, note: str = ""
    ) -> dict[str, Any]:
        ...


@runtime_checkable
class StrategyProfileProvider(Protocol):
    def profile(self) -> dict[str, Any]:
        ...

    def assignment(self, context: StrategyContext) -> StrategyAssignment:
        ...
