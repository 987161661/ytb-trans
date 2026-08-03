from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Mapping

from transfer_hub.core.localization import (
    ArtifactManifest,
    LocalizationCancelled,
    LocalizationQualityRejected,
    LocalizationRequest,
    LocalizationResult,
    LocalizationRunLost,
    UnsupportedLocalizationCapability,
    VideoLocalizationEngine,
)
from transfer_hub.storage import Store


class StoreLocalizationRuntime:
    """Persist engine progress and expose cooperative cancellation."""

    def __init__(self, store: Store, run_id: str, *, job_id: str) -> None:
        self._store = store
        self._run_id = run_id
        self._job_id = job_id

    def report_stage(
        self,
        stage: str,
        status: str,
        payload: Mapping[str, Any],
    ) -> None:
        current = self.load_checkpoint() or {}
        checkpoint = {
            **current,
            "last_stage": stage,
            "last_stage_status": status,
            "last_stage_payload": self._json_safe(payload),
        }
        self._persist_checkpoint(checkpoint)

    def save_checkpoint(self, state: Mapping[str, Any]) -> None:
        self._persist_checkpoint(self._json_safe(state))

    def load_checkpoint(self) -> Mapping[str, Any] | None:
        checkpoint = self._store.get_localization_run(self._run_id)["checkpoint"]
        return dict(checkpoint) if checkpoint else None

    def is_cancelled(self) -> bool:
        run = self._store.get_localization_run(self._run_id)
        if run["status"] == "cancelled":
            return True
        if not self._job_id:
            return False
        try:
            return self._store.get_job(self._job_id)["status"] == "cancelled"
        except KeyError:
            return False

    def _persist_checkpoint(self, state: Mapping[str, Any]) -> None:
        external_run_id = (
            state.get("external_run_id")
            or state.get("external_task_id")
            or state.get("task_id")
        )
        self._store.update_localization_run(
            self._run_id,
            checkpoint=dict(state),
            external_run_id=(
                str(external_run_id) if external_run_id is not None else None
            ),
        )

    @classmethod
    def _json_safe(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            sanitized: dict[str, Any] = {}
            for key, item in value.items():
                key_text = str(key)
                normalized = key_text.lower().replace("-", "_")
                if any(
                    marker in normalized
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


class LocalizationApplication:
    """Own one recoverable localization attempt from engine to promotion."""

    MODULE_ID = "localization.run-controller"
    MODULE_VERSION = "1.0.0"
    INTERFACE_ID = "localization-run-controller"
    INTERFACE_VERSION = "1.0.0"

    def __init__(
        self,
        store: Store,
        engine: VideoLocalizationEngine,
        quality_gate: Any,
        *,
        configuration_fingerprint: str,
        quality_gate_version: str,
    ) -> None:
        if not configuration_fingerprint.strip():
            raise ValueError("configuration_fingerprint must not be empty")
        if not quality_gate_version.strip():
            raise ValueError("quality_gate_version must not be empty")
        self._store = store
        self._engine = engine
        self._quality_gate = quality_gate
        self._configuration_fingerprint = configuration_fingerprint
        self._quality_gate_version = quality_gate_version

    def execute(self, request: LocalizationRequest) -> LocalizationResult:
        descriptor = self._engine.descriptor
        if request.profile not in descriptor.profiles:
            raise UnsupportedLocalizationCapability(
                f"{descriptor.engine_id} does not support profile: "
                f"{request.profile}"
            )
        frozen = self._store.create_localization_run(
            run_id=request.run_id,
            candidate_id=request.candidate_id,
            job_id=request.job_id,
            engine_id=descriptor.engine_id,
            engine_version=descriptor.engine_version,
            profile=request.profile,
            idempotency_key=request.idempotency_key,
            input_hash=self._request_input_hash(request),
            configuration_fingerprint=self._configuration_fingerprint,
            quality_gate_version=self._quality_gate_version,
            request=self._serialize_request(request),
        )
        if frozen["status"] == "succeeded":
            if frozen.get("last_error"):
                self._store.update_localization_run(
                    frozen["id"],
                    last_error="",
                )
            return self._restore_result(frozen)
        if frozen["status"] == "cancelled":
            raise LocalizationCancelled(
                f"localization run is already cancelled: {frozen['id']}"
            )
        self._assert_frozen_engine(frozen, request)
        frozen_request = self._restore_request(frozen)
        self._store.update_localization_run(
            frozen["id"],
            status="running",
            last_error="",
        )
        runtime = StoreLocalizationRuntime(
            self._store,
            frozen["id"],
            job_id=str(frozen["job_id"]),
        )

        try:
            result = self._engine.execute(frozen_request, runtime)
            self._assert_result_matches_frozen(result, frozen)
            artifact_ids = self._save_artifact_versions(
                frozen["id"],
                frozen["candidate_id"],
                result,
            )
            serialized_result = self._serialize_result(result)
            self._store.update_localization_run(
                frozen["id"],
                status="quality_check",
                result={"localization": serialized_result},
            )
            quality = self._quality_gate.validate(result)
            if not quality.passed:
                raise LocalizationQualityRejected(
                    "localization quality gate returned passed=false"
                )
            quality_payload = self._serialize_quality(quality)
            for artifact_id in artifact_ids:
                self._store.promote_artifact_version(artifact_id)
            self._store.update_localization_run(
                frozen["id"],
                status="succeeded",
                last_error="",
                result={
                    "localization": serialized_result,
                    "quality": quality_payload,
                },
            )
            return result
        except LocalizationCancelled as exc:
            self._record_failure(frozen["id"], "cancelled", exc)
            raise
        except LocalizationQualityRejected as exc:
            self._record_failure(frozen["id"], "quality_rejected", exc)
            raise
        except Exception as exc:
            self._record_failure(frozen["id"], "failed", exc)
            raise

    def cancel(self, run_id: str) -> Mapping[str, Any]:
        run = self._store.get_localization_run(run_id)
        if run["status"] == "succeeded":
            raise ValueError("a succeeded localization run cannot be cancelled")
        if run["status"] == "cancelled":
            return run
        return self._store.update_localization_run(run_id, status="cancelled")

    def _assert_frozen_engine(
        self,
        run: Mapping[str, Any],
        request: LocalizationRequest,
    ) -> None:
        descriptor = self._engine.descriptor
        expected = (
            descriptor.engine_id,
            descriptor.engine_version,
            request.profile,
            self._configuration_fingerprint,
            self._quality_gate_version,
        )
        actual = (
            run["engine_id"],
            run["engine_version"],
            run["profile"],
            run["configuration_fingerprint"],
            run["quality_gate_version"],
        )
        if actual != expected:
            raise UnsupportedLocalizationCapability(
                "the frozen localization attempt requires a different engine, "
                "profile, configuration, or quality gate version"
            )

    def _assert_result_matches_frozen(
        self,
        result: LocalizationResult,
        run: Mapping[str, Any],
    ) -> None:
        if (
            result.engine_id != run["engine_id"]
            or result.engine_version != run["engine_version"]
            or result.profile != run["profile"]
            or result.configuration_fingerprint
            != run["configuration_fingerprint"]
        ):
            raise LocalizationRunLost(
                "localization result does not match its frozen run"
            )

    def _save_artifact_versions(
        self,
        run_id: str,
        candidate_id: str,
        result: LocalizationResult,
    ) -> tuple[str, ...]:
        artifact_ids: list[str] = []
        for artifact in result.artifacts:
            artifact_id = hashlib.sha256(
                f"{run_id}:{artifact.kind}".encode("utf-8")
            ).hexdigest()
            self._store.save_artifact_version(
                artifact_id=artifact_id,
                candidate_id=candidate_id,
                run_id=run_id,
                kind=artifact.kind,
                path=artifact.path,
                sha256=artifact.sha256,
                schema_version=artifact.schema_version,
                metadata=dict(artifact.metadata),
            )
            artifact_ids.append(artifact_id)
        return tuple(artifact_ids)

    def _restore_result(self, run: Mapping[str, Any]) -> LocalizationResult:
        result_root = run.get("result")
        if not isinstance(result_root, Mapping):
            raise LocalizationRunLost("succeeded run has no result")
        payload = result_root.get("localization")
        if not isinstance(payload, Mapping):
            raise LocalizationRunLost("succeeded run has no localization result")
        versions = self._store.list_artifact_versions(str(run["id"]))
        if not versions:
            raise LocalizationRunLost("succeeded run has no artifact versions")
        artifacts = tuple(
            ArtifactManifest(
                kind=str(item["kind"]),
                path=Path(item["path"]),
                sha256=str(item["sha256"]),
                schema_version=str(item["schema_version"]),
                metadata=dict(item["metadata"]),
            )
            for item in versions
        )
        return LocalizationResult(
            engine_id=str(payload["engine_id"]),
            engine_version=str(payload["engine_version"]),
            profile=str(payload["profile"]),
            route=str(payload["route"]),
            artifacts=artifacts,
            receipt=dict(payload.get("receipt") or {}),
            quality_evidence=dict(payload.get("quality_evidence") or {}),
            input_hash=str(payload["input_hash"]),
            configuration_fingerprint=str(
                payload["configuration_fingerprint"]
            ),
        )

    @staticmethod
    def _serialize_request(request: LocalizationRequest) -> dict[str, Any]:
        return {
            "run_id": request.run_id,
            "job_id": request.job_id,
            "candidate_id": request.candidate_id,
            "source_url": request.source_url,
            "source_video": (
                str(request.source_video) if request.source_video else None
            ),
            "source_language": request.source_language,
            "target_language": request.target_language,
            "workspace": str(request.workspace),
            "prepared_subtitle": (
                str(request.prepared_subtitle)
                if request.prepared_subtitle
                else None
            ),
            "profile": request.profile,
            "idempotency_key": request.idempotency_key,
        }

    @staticmethod
    def _restore_request(run: Mapping[str, Any]) -> LocalizationRequest:
        payload = run["request"]
        if not isinstance(payload, Mapping):
            raise LocalizationRunLost("frozen run has no request")
        try:
            return LocalizationRequest(
                run_id=str(run["id"]),
                job_id=str(run["job_id"]),
                candidate_id=str(run["candidate_id"]),
                source_url=(
                    str(payload["source_url"])
                    if payload.get("source_url")
                    else None
                ),
                source_video=(
                    Path(payload["source_video"])
                    if payload.get("source_video")
                    else None
                ),
                source_language=str(payload["source_language"]),
                target_language=str(payload["target_language"]),
                workspace=Path(payload["workspace"]),
                prepared_subtitle=(
                    Path(payload["prepared_subtitle"])
                    if payload.get("prepared_subtitle")
                    else None
                ),
                profile=str(run["profile"]),
                idempotency_key=str(run["idempotency_key"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise LocalizationRunLost(
                f"frozen localization request is invalid: {exc}"
            ) from exc

    @classmethod
    def _serialize_result(
        cls,
        result: LocalizationResult,
    ) -> dict[str, Any]:
        return {
            "engine_id": result.engine_id,
            "engine_version": result.engine_version,
            "profile": result.profile,
            "route": result.route,
            "receipt": StoreLocalizationRuntime._json_safe(result.receipt),
            "quality_evidence": StoreLocalizationRuntime._json_safe(
                result.quality_evidence
            ),
            "input_hash": result.input_hash,
            "configuration_fingerprint": result.configuration_fingerprint,
        }

    @staticmethod
    def _serialize_quality(quality: Any) -> dict[str, Any]:
        if is_dataclass(quality):
            payload = asdict(quality)
        elif isinstance(quality, Mapping):
            payload = dict(quality)
        else:
            payload = {
                "passed": bool(quality.passed),
                "engine_id": str(quality.engine_id),
                "engine_version": str(quality.engine_version),
                "checks": dict(quality.checks),
                "evidence": dict(quality.evidence),
            }
        return StoreLocalizationRuntime._json_safe(payload)

    @classmethod
    def _request_input_hash(cls, request: LocalizationRequest) -> str:
        source_video_sha256 = (
            cls._file_sha256(request.source_video)
            if request.source_video is not None
            and request.source_video.is_file()
            else None
        )
        subtitle_sha256 = (
            cls._file_sha256(request.prepared_subtitle)
            if request.prepared_subtitle is not None
            and request.prepared_subtitle.is_file()
            else None
        )
        payload = {
            "candidate_id": request.candidate_id,
            "source_url": request.source_url,
            "source_video_sha256": source_video_sha256,
            "prepared_subtitle_sha256": subtitle_sha256,
            "source_language": request.source_language,
            "target_language": request.target_language,
            "profile": request.profile,
        }
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _record_failure(
        self,
        run_id: str,
        status: str,
        error: Exception,
    ) -> None:
        self._store.update_localization_run(
            run_id,
            status=status,
            last_error=self._safe_error(error),
        )

    @staticmethod
    def _safe_error(error: Exception) -> str:
        message = f"{type(error).__name__}: {error}"
        message = re.sub(
            (
                r"(?i)\b(api[_-]?key|authorization|cookie|credential|password|"
                r"secret|token)\b\s*[:=]\s*[^\s,;]+"
            ),
            lambda match: f"{match.group(1)}=[REDACTED]",
            message,
        )
        return re.sub(
            r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+",
            "Bearer [REDACTED]",
            message,
        )
