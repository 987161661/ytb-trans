from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, runtime_checkable


class LocalizationError(RuntimeError):
    """Base class for failures at the video-localization seam."""


class InvalidLocalizationRequest(LocalizationError):
    """The request is deterministically invalid and must not be retried."""


class UnsupportedLocalizationCapability(LocalizationError):
    """The selected engine cannot satisfy the frozen request."""


class LocalizationPreflightError(LocalizationError):
    """The engine environment or configuration is not ready."""


class LocalizationTransientError(LocalizationError):
    """A bounded retry may succeed without changing the request."""


class LocalizationRunLost(LocalizationError):
    """A previously checkpointed external run can no longer be found."""


class LocalizationQualityRejected(LocalizationError):
    """Artifacts were produced but failed a quality gate."""


class LocalizationCancelled(LocalizationError):
    """The framework or engine cancelled the run cooperatively."""


@dataclass(frozen=True, slots=True)
class LocalizationRequest:
    run_id: str
    job_id: str
    candidate_id: str
    source_url: str | None
    source_video: Path | None
    source_language: str
    target_language: str
    workspace: Path
    prepared_subtitle: Path | None
    profile: str
    idempotency_key: str

    def __post_init__(self) -> None:
        required = {
            "run_id": self.run_id,
            "job_id": self.job_id,
            "candidate_id": self.candidate_id,
            "source_language": self.source_language,
            "target_language": self.target_language,
            "profile": self.profile,
            "idempotency_key": self.idempotency_key,
        }
        missing = tuple(name for name, value in required.items() if not value.strip())
        if missing:
            raise InvalidLocalizationRequest(
                f"localization request is missing: {', '.join(missing)}"
            )
        if not self.source_url and self.source_video is None:
            raise InvalidLocalizationRequest(
                "localization request requires a source URL or source video"
            )


@dataclass(frozen=True, slots=True)
class LocalizationArtifactManifest:
    kind: str
    path: Path
    sha256: str
    schema_version: str = "1"
    media_type: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.kind.strip():
            raise ValueError("artifact kind must not be empty")
        if not self.schema_version.strip():
            raise ValueError("artifact schema version must not be empty")


# The short name is convenient for adapters while the long name is explicit in
# persisted contracts. Both names denote the same immutable value type.
ArtifactManifest = LocalizationArtifactManifest


@dataclass(frozen=True, slots=True)
class LocalizationResult:
    engine_id: str
    engine_version: str
    profile: str
    route: str
    artifacts: tuple[LocalizationArtifactManifest, ...]
    receipt: Mapping[str, Any]
    quality_evidence: Mapping[str, Any]
    input_hash: str
    configuration_fingerprint: str

    def artifact(self, kind: str) -> LocalizationArtifactManifest:
        matches = tuple(item for item in self.artifacts if item.kind == kind)
        if not matches:
            raise KeyError(f"localization artifact not found: {kind}")
        if len(matches) > 1:
            raise ValueError(f"localization artifact is not unique: {kind}")
        return matches[0]


@dataclass(frozen=True, slots=True)
class EngineDescriptor:
    engine_id: str
    engine_version: str
    capabilities: tuple[str, ...]
    profiles: tuple[str, ...]
    configuration_schema_version: str
    artifact_schema_versions: Mapping[str, str]

    def __post_init__(self) -> None:
        if not self.engine_id.strip():
            raise ValueError("engine id must not be empty")
        if not self.engine_version.strip():
            raise ValueError("engine version must not be empty")
        if not self.profiles:
            raise ValueError("localization engine must declare at least one profile")


@runtime_checkable
class LocalizationRuntime(Protocol):
    def report_stage(
        self, stage: str, status: str, payload: Mapping[str, Any]
    ) -> None:
        ...

    def save_checkpoint(self, state: Mapping[str, Any]) -> None:
        ...

    def load_checkpoint(self) -> Mapping[str, Any] | None:
        ...

    def is_cancelled(self) -> bool:
        ...


@runtime_checkable
class VideoLocalizationEngine(Protocol):
    @property
    def descriptor(self) -> EngineDescriptor:
        ...

    def preflight(self, request: LocalizationRequest) -> Mapping[str, Any]:
        ...

    def execute(
        self, request: LocalizationRequest, runtime: LocalizationRuntime
    ) -> LocalizationResult:
        ...
