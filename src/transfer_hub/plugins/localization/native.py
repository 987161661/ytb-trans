from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from transfer_hub.core.localization import (
    ArtifactManifest,
    EngineDescriptor,
    InvalidLocalizationRequest,
    LocalizationCancelled,
    LocalizationError,
    LocalizationRequest,
    LocalizationResult,
    LocalizationRunLost,
    LocalizationRuntime,
    LocalizationTransientError,
    UnsupportedLocalizationCapability,
)


StageCallback = Callable[[str, str, Mapping[str, Any]], None]


class NativeLocalizationRunner(Protocol):
    """Narrow seam around the existing native localization implementation."""

    def __call__(
        self,
        request: LocalizationRequest,
        *,
        stage_callback: StageCallback,
        checkpoint: Mapping[str, Any] | None,
    ) -> Mapping[str, Any]: ...


class RunnerLocalizationEngine:
    """Normalize a callable localization runner behind the engine seam.

    The injected runner owns provider-specific work. This adapter owns only
    lifecycle forwarding and conversion to the stable Transfer Hub result.
    """

    engine_id = "runner-localization"

    def __init__(
        self,
        runner: NativeLocalizationRunner,
        *,
        engine_version: str = "1.0.0",
        profiles: tuple[str, ...] = ("default", "native-production"),
        configuration_fingerprint: str = "",
        engine_metadata: Mapping[str, Any] | None = None,
        artifact_schema_versions: Mapping[str, str] | None = None,
    ) -> None:
        if not engine_version.strip():
            raise ValueError("engine_version must not be empty")
        if not profiles or any(not profile.strip() for profile in profiles):
            raise ValueError("profiles must contain non-empty values")
        self._runner = runner
        self.engine_version = engine_version
        self._profiles = tuple(dict.fromkeys(profiles))
        self._engine_metadata = self._json_safe(dict(engine_metadata or {}))
        self._artifact_schema_versions = dict(
            artifact_schema_versions or {"localization": "1"}
        )
        self._configuration_fingerprint = (
            configuration_fingerprint
            or self._stable_hash(
                {
                    "engine_id": self.engine_id,
                    "engine_version": engine_version,
                    "profiles": self._profiles,
                    "engine_metadata": self._engine_metadata,
                }
            )
        )

    @property
    def descriptor(self) -> EngineDescriptor:
        return EngineDescriptor(
            engine_id=self.engine_id,
            engine_version=self.engine_version,
            profiles=self._profiles,
            capabilities=self.capabilities(),
            configuration_schema_version="1",
            artifact_schema_versions=self._artifact_schema_versions,
        )

    def capabilities(self) -> tuple[str, ...]:
        return (
            "source_url",
            "source_video",
            "prepared_subtitle",
            "stage_events",
            "checkpoint_resume",
        )

    def preflight(self, request: LocalizationRequest) -> dict[str, Any]:
        if not request.source_url and request.source_video is None:
            raise InvalidLocalizationRequest(
                f"{self.engine_id} localization requires source_url or source_video"
            )
        if request.source_video is not None and not request.source_video.is_file():
            raise InvalidLocalizationRequest(
                f"source video does not exist: {request.source_video}"
            )
        if (
            request.prepared_subtitle is not None
            and not request.prepared_subtitle.is_file()
        ):
            raise InvalidLocalizationRequest(
                f"prepared subtitle does not exist: {request.prepared_subtitle}"
            )
        if not request.profile.strip():
            raise InvalidLocalizationRequest("localization profile must not be empty")
        if request.profile not in self._profiles:
            raise UnsupportedLocalizationCapability(
                f"{self.engine_id} localization does not support profile: {request.profile}"
            )

        status: dict[str, Any] = {
            "ready": True,
            "engine_id": self.engine_id,
            "engine_version": self.engine_version,
            "profile": request.profile,
        }
        delegated_preflight = getattr(self._runner, "preflight", None)
        if callable(delegated_preflight):
            delegated = delegated_preflight(request)
            if delegated is not None:
                if not isinstance(delegated, Mapping):
                    raise TypeError(
                        f"{self.engine_id} runner preflight must return a mapping"
                    )
                status.update(dict(delegated))
                status.update(
                    {
                        "engine_id": self.engine_id,
                        "engine_version": self.engine_version,
                        "profile": request.profile,
                    }
                )
        return status

    def execute(
        self,
        request: LocalizationRequest,
        runtime: LocalizationRuntime,
    ) -> LocalizationResult:
        self.preflight(request)
        if runtime.is_cancelled():
            raise LocalizationCancelled(
                f"{self.engine_id} localization was cancelled"
            )

        restored = runtime.load_checkpoint()
        restored_checkpoint = dict(restored) if restored is not None else None
        stage_receipts: list[dict[str, Any]] = []

        def forward_stage(
            stage: str,
            status: str,
            payload: Mapping[str, Any],
        ) -> None:
            safe_payload = self._json_safe(dict(payload))
            runtime.report_stage(stage, status, safe_payload)
            stage_receipts.append(
                {
                    "stage": stage,
                    "status": status,
                    "payload": safe_payload,
                }
            )
            explicit_checkpoint = safe_payload.get("checkpoint")
            if isinstance(explicit_checkpoint, Mapping):
                runtime.save_checkpoint(dict(explicit_checkpoint))

        started_at = self._utc_now()
        try:
            raw = self._runner(
                request,
                stage_callback=forward_stage,
                checkpoint=restored_checkpoint,
            )
        except LocalizationError:
            raise
        except Exception as exc:
            raise LocalizationTransientError(
                f"{self.engine_id} localization runner failed: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        if not isinstance(raw, Mapping):
            raise LocalizationRunLost(
                f"{self.engine_id} localization runner returned no result mapping"
            )
        if not raw.get("ok", False):
            error = str(
                raw.get("error")
                or f"{self.engine_id} localization did not succeed"
            )
            raise LocalizationTransientError(error)

        returned_checkpoint = raw.get("checkpoint")
        if isinstance(returned_checkpoint, Mapping):
            runtime.save_checkpoint(dict(returned_checkpoint))
        if runtime.is_cancelled():
            raise LocalizationCancelled(
                f"{self.engine_id} localization completed after cancellation"
            )

        route = str(raw.get("route") or raw.get("mode") or "generated_localization")
        artifacts = self._normalize_artifacts(request.workspace, raw)
        input_hash = str(raw.get("input_hash") or self._input_hash(request))
        receipt = {
            "schema_version": "1",
            "status": "succeeded",
            "engine_id": self.engine_id,
            "engine_version": self.engine_version,
            "profile": request.profile,
            "route": route,
            "run_id": request.run_id,
            "job_id": request.job_id,
            "candidate_id": request.candidate_id,
            "idempotency_key": request.idempotency_key,
            "input_hash": input_hash,
            "configuration_fingerprint": self._configuration_fingerprint,
            "engine_metadata": self._engine_metadata,
            "started_at": started_at,
            "completed_at": self._utc_now(),
            "stages": stage_receipts,
            "artifacts": {
                item.kind: {
                    "path": str(item.path),
                    "sha256": item.sha256,
                    "schema_version": item.schema_version,
                }
                for item in artifacts
            },
        }
        receipt_path = (
            request.workspace.resolve() / f"{self.engine_id}_engine_receipt.json"
        )
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_json_atomic(receipt_path, receipt)
        artifacts = tuple(
            item for item in artifacts if item.kind != "engine_receipt"
        ) + (
            ArtifactManifest(
                kind="engine_receipt",
                path=receipt_path,
                sha256=self._file_sha256(receipt_path),
                schema_version="1",
                media_type="application/json",
                metadata={},
            ),
        )

        quality_evidence = raw.get("quality_evidence")
        return LocalizationResult(
            engine_id=self.engine_id,
            engine_version=self.engine_version,
            profile=request.profile,
            route=route,
            artifacts=artifacts,
            receipt=receipt,
            quality_evidence=(
                dict(quality_evidence)
                if isinstance(quality_evidence, Mapping)
                else {}
            ),
            input_hash=input_hash,
            configuration_fingerprint=self._configuration_fingerprint,
        )

    @classmethod
    def _normalize_artifacts(
        cls,
        workspace: Path,
        raw: Mapping[str, Any],
    ) -> tuple[ArtifactManifest, ...]:
        artifact_values = raw.get("artifacts")
        if not isinstance(artifact_values, Mapping):
            raise LocalizationRunLost(
                "native localization result has no artifact mapping"
            )
        normalized_values = dict(artifact_values)
        aliases = {
            "final_video": ("dubbed_video",),
            "target_subtitle": (
                "dubbing_subtitle",
                "minimax_contextual_subtitle",
            ),
        }
        for canonical, candidates in aliases.items():
            if canonical not in normalized_values:
                for candidate in candidates:
                    if candidate in normalized_values:
                        normalized_values[canonical] = normalized_values[candidate]
                        break

        manifests: list[ArtifactManifest] = []
        for kind, value in normalized_values.items():
            metadata: Mapping[str, Any] = {}
            media_type = ""
            schema_version = "1"
            path_value = value
            if isinstance(value, Mapping):
                path_value = value.get("path")
                metadata_value = value.get("metadata")
                if isinstance(metadata_value, Mapping):
                    metadata = dict(metadata_value)
                media_type_value = value.get("media_type")
                if media_type_value is not None:
                    media_type = str(media_type_value)
                schema_version = str(value.get("schema_version") or "1")
            if not isinstance(path_value, (str, Path)):
                continue
            path = Path(path_value)
            if not path.is_absolute():
                path = workspace / path
            path = path.resolve()
            if not path.is_file():
                continue
            manifests.append(
                ArtifactManifest(
                    kind=str(kind),
                    path=path,
                    sha256=cls._file_sha256(path),
                    schema_version=schema_version,
                    media_type=media_type,
                    metadata=metadata,
                )
            )

        present = {item.kind for item in manifests}
        missing = {"final_video", "target_subtitle"} - present
        if missing:
            raise LocalizationRunLost(
                "native localization result is missing artifacts: "
                + ", ".join(sorted(missing))
            )
        return tuple(manifests)

    @classmethod
    def _input_hash(cls, request: LocalizationRequest) -> str:
        source_video_hash = None
        if request.source_video is not None and request.source_video.is_file():
            source_video_hash = cls._file_sha256(request.source_video)
        subtitle_hash = None
        if (
            request.prepared_subtitle is not None
            and request.prepared_subtitle.is_file()
        ):
            subtitle_hash = cls._file_sha256(request.prepared_subtitle)
        return cls._stable_hash(
            {
                "candidate_id": request.candidate_id,
                "source_url": request.source_url,
                "source_video_sha256": source_video_hash,
                "prepared_subtitle_sha256": subtitle_hash,
                "source_language": request.source_language,
                "target_language": request.target_language,
                "profile": request.profile,
            }
        )

    @staticmethod
    def _file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _stable_hash(payload: Mapping[str, Any]) -> str:
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @classmethod
    def _json_safe(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            sanitized: dict[str, Any] = {}
            for key, item in value.items():
                key_text = str(key)
                normalized_key = key_text.lower().replace("-", "_")
                if any(
                    marker in normalized_key
                    for marker in (
                        "api_key",
                        "authorization",
                        "cookie",
                        "credential",
                        "password",
                        "secret",
                        "token",
                    )
                ):
                    sanitized[key_text] = "[REDACTED]"
                else:
                    sanitized[key_text] = cls._json_safe(item)
            return sanitized
        if isinstance(value, (list, tuple)):
            return [cls._json_safe(item) for item in value]
        if isinstance(value, Path):
            return str(value)
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        return repr(value)

    @staticmethod
    def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(path)

    @staticmethod
    def _utc_now() -> str:
        return datetime.now(timezone.utc).isoformat()


class NativeLocalizationEngine(RunnerLocalizationEngine):
    """Retired engine identity kept only for frozen legacy-run recovery."""

    engine_id = "native"
