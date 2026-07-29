"""YouDub adapter for the end-to-end video-localization seam."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

from ...core.localization import (
    EngineDescriptor,
    InvalidLocalizationRequest,
    LocalizationArtifactManifest,
    LocalizationCancelled,
    LocalizationPreflightError,
    LocalizationQualityRejected,
    LocalizationRequest,
    LocalizationResult,
    LocalizationRunLost,
    LocalizationRuntime,
    LocalizationTransientError,
    UnsupportedLocalizationCapability,
)


STAGE_MAP = {
    "download": "acquire",
    "separate": "separate_audio",
    "asr": "subtitle",
    "asr_fix": "subtitle",
    "translate": "subtitle",
    "split_audio": "synthesize",
    "tts": "synthesize",
    "merge_audio": "mix",
    "merge_video": "render",
    "done": "done",
}
TERMINAL_FAILURES = {"failed", "cancelled"}
ACTIVE_STATES = {"queued", "running", "paused"}
ALLOWED_ARTIFACTS = {
    "final_video": ("youdub_final.mp4", True),
    "target_subtitle": ("youdub_target_subtitle.srt", True),
    "source_video": ("youdub_source.mp4", False),
    "dubbed_audio": ("youdub_dubbed_audio.wav", False),
    "background_audio": ("youdub_background_audio.wav", False),
    "source_vocals": ("youdub_source_vocals.wav", False),
    "translation": ("youdub_translation.json", False),
    "timings": ("youdub_timings.json", False),
    "source_asr": ("youdub_source_asr.json", False),
}


class YouDubMachineError(RuntimeError):
    """The local YouDub machine process rejected or corrupted a command."""


class YouDubMachine(Protocol):
    def capabilities(self) -> Mapping[str, Any]:
        ...

    def status(self, task_id: str) -> Mapping[str, Any]:
        ...

    def ensure_run(
        self, task_id: str, request: LocalizationRequest
    ) -> None:
        ...

    def manifest(self, task_id: str) -> Mapping[str, Any]:
        ...

    def cancel(self, task_id: str) -> Mapping[str, Any]:
        ...


class YouDubMachineClient:
    """Subprocess client for ``scripts/youdub-machine-interface.py``.

    It never reads credentials. The selected YouDub Python process loads the
    checkout's existing .env, SQLite settings and cookies itself.
    """

    def __init__(
        self,
        python_executable: Path,
        youdub_root: Path,
        interface_script: Path | None = None,
        *,
        command_timeout_seconds: float = 60,
        environment_loader: Callable[[], Mapping[str, str]] | None = None,
    ) -> None:
        self.python_executable = Path(python_executable).resolve()
        self.youdub_root = Path(youdub_root).resolve()
        self.interface_script = (
            Path(interface_script).resolve()
            if interface_script is not None
            else (
                Path(__file__).resolve().parents[4]
                / "scripts"
                / "youdub-machine-interface.py"
            )
        )
        self.command_timeout_seconds = max(1.0, command_timeout_seconds)
        self._environment_loader = environment_loader
        self._processes: dict[str, subprocess.Popen[bytes]] = {}

    def capabilities(self) -> Mapping[str, Any]:
        self._validate_runtime()
        return self._invoke("capabilities")

    def status(self, task_id: str) -> Mapping[str, Any]:
        payload = dict(self._invoke("status", "--task-id", task_id))
        process = self._processes.get(task_id)
        if process is not None:
            returncode = process.poll()
            payload["runner_returncode"] = returncode
            if returncode is not None:
                self._processes.pop(task_id, None)
        return payload

    def ensure_run(
        self, task_id: str, request: LocalizationRequest
    ) -> None:
        self._validate_runtime()
        existing = self._processes.get(task_id)
        if existing is not None and existing.poll() is None:
            return
        command = [
            *self._base_command(),
            "run",
            "--task-id",
            task_id,
            "--source-language",
            request.source_language,
            "--target-language",
            request.target_language,
            "--profile",
            request.profile,
        ]
        if request.source_video is not None:
            command.extend(["--source-video", str(request.source_video.resolve())])
        elif request.source_url:
            command.extend(["--source-url", request.source_url])
        else:
            raise InvalidLocalizationRequest(
                "YouDub requires a source URL or source video"
            )
        if request.prepared_subtitle is not None:
            command.extend(
                ["--subtitle", str(request.prepared_subtitle.resolve())]
            )
        self._processes[task_id] = subprocess.Popen(
            command,
            cwd=self.youdub_root,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=_no_window_flags(),
            env=self._subprocess_environment(),
        )

    def manifest(self, task_id: str) -> Mapping[str, Any]:
        return self._invoke("manifest", "--task-id", task_id)

    def cancel(self, task_id: str) -> Mapping[str, Any]:
        payload: Mapping[str, Any]
        try:
            payload = self._invoke("cancel", "--task-id", task_id)
        finally:
            process = self._processes.pop(task_id, None)
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
        return payload

    def _validate_runtime(self) -> None:
        if not self.python_executable.is_file():
            raise YouDubMachineError(
                f"YouDub Python is missing: {self.python_executable}"
            )
        if not self.interface_script.is_file():
            raise YouDubMachineError(
                f"YouDub machine interface is missing: {self.interface_script}"
            )
        if not (
            self.youdub_root / "backend" / "app" / "pipeline.py"
        ).is_file():
            raise YouDubMachineError(
                f"YouDub backend is missing: {self.youdub_root}"
            )

    def _base_command(self) -> list[str]:
        return [
            str(self.python_executable),
            str(self.interface_script),
            "--youdub-root",
            str(self.youdub_root),
        ]

    def _invoke(self, command: str, *arguments: str) -> Mapping[str, Any]:
        self._validate_runtime()
        result = subprocess.run(
            [*self._base_command(), command, *arguments],
            cwd=self.youdub_root,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=self.command_timeout_seconds,
            creationflags=_no_window_flags(),
            env=self._subprocess_environment(),
        )
        lines = [line for line in result.stdout.splitlines() if line.strip()]
        if len(lines) != 1:
            raise YouDubMachineError(
                f"YouDub {command} returned an invalid JSON stream"
            )
        try:
            payload = json.loads(lines[0])
        except json.JSONDecodeError as exc:
            raise YouDubMachineError(
                f"YouDub {command} returned invalid JSON"
            ) from exc
        if not isinstance(payload, dict):
            raise YouDubMachineError(
                f"YouDub {command} returned a non-object response"
            )
        if result.returncode != 0 or not payload.get("ok", False):
            error = payload.get("error")
            message = (
                str(error.get("message") or "")
                if isinstance(error, dict)
                else ""
            )
            raise YouDubMachineError(
                message or f"YouDub {command} failed without diagnostics"
            )
        return payload

    def _subprocess_environment(self) -> Mapping[str, str] | None:
        if self._environment_loader is None:
            return None
        try:
            provided = dict(self._environment_loader())
        except Exception as exc:
            raise YouDubMachineError(
                "YouDub credential environment could not be loaded"
            ) from exc
        environment = dict(os.environ)
        for key in (
            "OPENAI_API_KEY",
            "TRANSFER_HUB_YOUDUB_TRANSLATE_CONCURRENCY",
        ):
            value = str(provided.get(key) or "").strip()
            if value:
                environment[key] = value
        return environment


class YouDubLocalizationEngine:
    """Deep module that owns YouDub idempotency, recovery and artifact import."""

    engine_id = "youdub"

    def __init__(
        self,
        machine: YouDubMachine,
        *,
        engine_version: str | None = None,
        configuration_fingerprint: str = "",
        poll_interval_seconds: float = 2,
        max_runtime_seconds: float = 6 * 60 * 60,
    ) -> None:
        self.machine = machine
        self.configuration_fingerprint = configuration_fingerprint
        self.poll_interval_seconds = max(0.0, poll_interval_seconds)
        self.max_runtime_seconds = max(1.0, max_runtime_seconds)
        self._engine_version = (engine_version or "").strip() or "unknown"
        if engine_version is None:
            try:
                detected = str(
                    machine.capabilities().get("engine_version") or ""
                ).strip()
                if detected:
                    self._engine_version = detected
            except Exception:
                # Construction remains side-effect free for the application.
                # preflight() reports a typed, actionable readiness failure.
                pass

    @property
    def descriptor(self) -> EngineDescriptor:
        return EngineDescriptor(
            engine_id=self.engine_id,
            engine_version=self._engine_version,
            capabilities=self.capabilities(),
            profiles=("default", "production", "youdub-production"),
            configuration_schema_version="1",
            artifact_schema_versions={
                kind: "1" for kind in (*ALLOWED_ARTIFACTS, "engine_receipt")
            },
        )

    def capabilities(self) -> tuple[str, ...]:
        return (
            "end_to_end_localization",
            "checkpoint_resume",
            "idempotent_external_task",
            "prepared_subtitle_with_local_video",
            "cooperative_cancel",
            "artifact_manifest",
        )

    def preflight(self, request: LocalizationRequest) -> Mapping[str, Any]:
        self._validate_request_files(request)
        try:
            capabilities = dict(self.machine.capabilities())
        except Exception as exc:
            raise LocalizationPreflightError(
                f"YouDub machine interface is unavailable: {exc}"
            ) from exc
        if not capabilities.get("ready", False):
            raise LocalizationPreflightError("YouDub reported that it is not ready")
        pair = (
            f"{_normalize_language(request.source_language)}->"
            f"{_normalize_language(request.target_language)}"
        )
        supported = {
            str(value) for value in capabilities.get("language_pairs") or ()
        }
        if pair not in supported:
            raise UnsupportedLocalizationCapability(
                f"YouDub does not support language pair {pair}"
            )
        detected_version = str(
            capabilities.get("engine_version") or ""
        ).strip()
        if detected_version:
            self._engine_version = detected_version
        return {
            "ready": True,
            "engine_id": self.engine_id,
            "engine_version": self._engine_version,
            "profile": request.profile,
            "interface_version": str(
                capabilities.get("interface_version") or "unknown"
            ),
            "language_pair": pair,
            "cancellation": capabilities.get("cancellation")
            or {"mode": "cooperative"},
        }

    def execute(
        self, request: LocalizationRequest, runtime: LocalizationRuntime
    ) -> LocalizationResult:
        checkpoint = dict(runtime.load_checkpoint() or {})
        task_id = str(checkpoint.get("external_task_id") or "").strip()
        if runtime.is_cancelled():
            if task_id:
                self._cancel(task_id)
            raise LocalizationCancelled("YouDub localization was cancelled")

        preflight = self.preflight(request)
        was_checkpointed = bool(task_id)
        if not task_id:
            task_id = _external_task_id(request.idempotency_key)
            checkpoint = {
                "external_task_id": task_id,
                "external_created": False,
            }
            runtime.save_checkpoint(checkpoint)

        external_created = bool(checkpoint.get("external_created"))
        started_at = time.monotonic()
        launched = False
        missing_polls = 0
        last_observed: tuple[str, str, object] | None = None
        receipt_stages: list[dict[str, Any]] = []

        while True:
            if runtime.is_cancelled():
                self._cancel(task_id)
                raise LocalizationCancelled("YouDub localization was cancelled")
            if time.monotonic() - started_at > self.max_runtime_seconds:
                raise LocalizationTransientError(
                    f"YouDub task {task_id} exceeded the runtime budget"
                )
            try:
                status = dict(self.machine.status(task_id))
            except Exception as exc:
                raise LocalizationTransientError(
                    f"YouDub status check failed: {exc}"
                ) from exc

            state = str(status.get("status") or "unknown").lower()
            if status.get("cancel_requested"):
                raise LocalizationCancelled(
                    f"YouDub task {task_id} has a recorded cancellation request"
                )
            if state == "not_found":
                if was_checkpointed and external_created and not launched:
                    raise LocalizationRunLost(
                        f"checkpointed YouDub task no longer exists: {task_id}"
                    )
                if not launched:
                    self._ensure_run(task_id, request)
                    launched = True
                    external_created = True
                    checkpoint.update(
                        {
                            "external_task_id": task_id,
                            "external_created": True,
                            "external_status": "submitted",
                        }
                    )
                    runtime.save_checkpoint(checkpoint)
                else:
                    missing_polls += 1
                    returncode = status.get("runner_returncode")
                    if (
                        isinstance(returncode, int) and returncode != 0
                    ) or missing_polls >= 10:
                        raise LocalizationRunLost(
                            f"YouDub runner did not create task {task_id}"
                        )
                    self._sleep()
                continue

            normalized_stage = str(
                status.get("normalized_stage")
                or STAGE_MAP.get(str(status.get("current_stage") or ""), "unknown")
            )
            progress = _current_progress(status)
            observed = (state, normalized_stage, progress)
            if observed != last_observed:
                event_status = "succeeded" if state == "succeeded" else state
                event_payload = {
                    "external_task_id": task_id,
                    "external_stage": str(status.get("current_stage") or ""),
                    "progress": progress,
                }
                runtime.report_stage(
                    normalized_stage, event_status, event_payload
                )
                receipt_stages.append(
                    {
                        "stage": normalized_stage,
                        "external_stage": event_payload["external_stage"],
                        "status": event_status,
                        "progress": progress,
                    }
                )
                checkpoint.update(
                    {
                        "external_task_id": task_id,
                        "external_created": True,
                        "external_status": state,
                        "external_stage": event_payload["external_stage"],
                    }
                )
                runtime.save_checkpoint(checkpoint)
                last_observed = observed

            if state == "succeeded":
                break
            if state == "cancelled":
                raise LocalizationCancelled(
                    f"YouDub task {task_id} was cancelled"
                )
            if state == "failed":
                if launched:
                    raise LocalizationTransientError(
                        f"YouDub task failed: {status.get('error_message') or task_id}"
                    )
                self._ensure_run(task_id, request)
                launched = True
                self._sleep()
                continue
            if state in ACTIVE_STATES:
                runner_alive = bool(status.get("runner_alive"))
                runner_returncode = status.get("runner_returncode")
                if not runner_alive and not launched:
                    self._ensure_run(task_id, request)
                    launched = True
                elif (
                    not runner_alive
                    and launched
                    and isinstance(runner_returncode, int)
                    and runner_returncode != 0
                ):
                    raise LocalizationTransientError(
                        f"YouDub runner exited with code {runner_returncode}"
                    )
                self._sleep()
                continue
            raise LocalizationTransientError(
                f"YouDub returned unknown task status: {state}"
            )

        try:
            external_manifest = dict(self.machine.manifest(task_id))
        except Exception as exc:
            raise LocalizationQualityRejected(
                f"YouDub artifact manifest is unavailable: {exc}"
            ) from exc
        artifacts, receipt = self._import_artifacts(
            request=request,
            task_id=task_id,
            preflight=preflight,
            external_manifest=external_manifest,
            stages=receipt_stages,
        )
        return LocalizationResult(
            engine_id=self.engine_id,
            engine_version=str(
                external_manifest.get("engine_version")
                or self._engine_version
            ),
            profile=request.profile,
            route="generated_localization",
            artifacts=artifacts,
            receipt=receipt,
            quality_evidence={
                "engine": self.engine_id,
                "manifest_verified": True,
                "required_artifacts": [
                    "final_video",
                    "target_subtitle",
                    "engine_receipt",
                ],
                "cancellation_mode": "cooperative",
            },
            input_hash=_input_hash(request),
            configuration_fingerprint=(
                self.configuration_fingerprint
                or _configuration_fingerprint(
                    self._engine_version, request.profile, preflight
                )
            ),
        )

    def _validate_request_files(self, request: LocalizationRequest) -> None:
        if request.source_video is not None:
            if (
                not request.source_video.is_file()
                or request.source_video.stat().st_size <= 0
            ):
                raise InvalidLocalizationRequest(
                    f"source video is missing or empty: {request.source_video}"
                )
        if request.prepared_subtitle is not None:
            if (
                not request.prepared_subtitle.is_file()
                or request.prepared_subtitle.stat().st_size <= 0
            ):
                raise InvalidLocalizationRequest(
                    "prepared subtitle is missing or empty: "
                    f"{request.prepared_subtitle}"
                )
            if request.source_video is None:
                raise UnsupportedLocalizationCapability(
                    "YouDub requires source_video when prepared_subtitle is set"
                )

    def _ensure_run(
        self, task_id: str, request: LocalizationRequest
    ) -> None:
        try:
            self.machine.ensure_run(task_id, request)
        except Exception as exc:
            raise LocalizationTransientError(
                f"YouDub runner could not start: {exc}"
            ) from exc

    def _cancel(self, task_id: str) -> None:
        try:
            self.machine.cancel(task_id)
        except Exception as exc:
            raise LocalizationTransientError(
                f"YouDub cancellation could not be recorded: {exc}"
            ) from exc

    def _sleep(self) -> None:
        if self.poll_interval_seconds:
            time.sleep(self.poll_interval_seconds)

    def _import_artifacts(
        self,
        *,
        request: LocalizationRequest,
        task_id: str,
        preflight: Mapping[str, Any],
        external_manifest: Mapping[str, Any],
        stages: list[dict[str, Any]],
    ) -> tuple[tuple[LocalizationArtifactManifest, ...], dict[str, Any]]:
        raw_artifacts = external_manifest.get("artifacts")
        if not isinstance(raw_artifacts, list):
            raise LocalizationQualityRejected(
                "YouDub manifest has no artifact list"
            )
        by_kind: dict[str, Mapping[str, Any]] = {}
        for item in raw_artifacts:
            if not isinstance(item, dict):
                raise LocalizationQualityRejected(
                    "YouDub manifest contains a non-object artifact"
                )
            kind = str(item.get("kind") or "")
            if kind not in ALLOWED_ARTIFACTS:
                continue
            if kind in by_kind:
                raise LocalizationQualityRejected(
                    f"YouDub manifest contains duplicate artifact: {kind}"
                )
            by_kind[kind] = item
        missing = [
            kind
            for kind, (_, required) in ALLOWED_ARTIFACTS.items()
            if required and kind not in by_kind
        ]
        if missing:
            raise LocalizationQualityRejected(
                "YouDub manifest is missing required artifacts: "
                + ", ".join(missing)
            )

        request.workspace.mkdir(parents=True, exist_ok=True)
        imported: list[LocalizationArtifactManifest] = []
        receipt_artifacts: list[dict[str, Any]] = []
        for kind, item in by_kind.items():
            filename, _ = ALLOWED_ARTIFACTS[kind]
            source = Path(str(item.get("path") or "")).resolve()
            expected_hash = str(item.get("sha256") or "").lower()
            if (
                not source.is_file()
                or source.stat().st_size <= 0
                or len(expected_hash) != 64
            ):
                raise LocalizationQualityRejected(
                    f"YouDub artifact is missing or invalid: {kind}"
                )
            source_hash = _file_sha256(source)
            if source_hash != expected_hash:
                raise LocalizationQualityRejected(
                    f"YouDub artifact sha256 mismatch: {kind}"
                )
            destination = (request.workspace / filename).resolve()
            _copy_verified(source, destination, expected_hash)
            manifest = LocalizationArtifactManifest(
                kind=kind,
                path=destination,
                sha256=expected_hash,
                schema_version=str(item.get("schema_version") or "1"),
                media_type=str(item.get("media_type") or ""),
                metadata={
                    "external_task_id": task_id,
                    "source_size_bytes": source.stat().st_size,
                },
            )
            imported.append(manifest)
            receipt_artifacts.append(
                {
                    "kind": kind,
                    "path": str(destination),
                    "sha256": expected_hash,
                    "schema_version": manifest.schema_version,
                }
            )

        receipt: dict[str, Any] = {
            "schema_version": "1",
            "status": "succeeded",
            "engine_id": self.engine_id,
            "engine_version": str(
                external_manifest.get("engine_version")
                or self._engine_version
            ),
            "interface_version": str(
                external_manifest.get("interface_version")
                or preflight.get("interface_version")
                or "unknown"
            ),
            "profile": request.profile,
            "run_id": request.run_id,
            "job_id": request.job_id,
            "candidate_id": request.candidate_id,
            "idempotency_key": request.idempotency_key,
            "external_task_id": task_id,
            "route": "generated_localization",
            "cancellation_mode": "cooperative",
            "input_hash": _input_hash(request),
            "stages": stages,
            "artifacts": receipt_artifacts,
        }
        receipt_path = (request.workspace / "youdub_engine_receipt.json").resolve()
        _write_json_atomic(receipt_path, receipt)
        imported.append(
            LocalizationArtifactManifest(
                kind="engine_receipt",
                path=receipt_path,
                sha256=_file_sha256(receipt_path),
                schema_version="1",
                media_type="application/json",
                metadata={"external_task_id": task_id},
            )
        )
        return tuple(imported), receipt


def _no_window_flags() -> int:
    return (
        int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if os.name == "nt"
        else 0
    )


def _external_task_id(idempotency_key: str) -> str:
    digest = hashlib.sha256(idempotency_key.encode("utf-8")).hexdigest()
    return f"th-{digest[:32]}"


def _normalize_language(value: str) -> str:
    language = value.strip().lower().replace("_", "-").split("-", 1)[0]
    if language not in {"en", "zh"}:
        raise UnsupportedLocalizationCapability(
            f"YouDub does not support language {value}"
        )
    return language


def _current_progress(status: Mapping[str, Any]) -> object:
    current = str(status.get("current_stage") or "")
    for item in status.get("stages") or ():
        if isinstance(item, dict) and str(item.get("name") or "") == current:
            return item.get("progress")
    return None


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_verified(source: Path, destination: Path, expected_hash: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.is_file() and _file_sha256(destination) == expected_hash:
            return
        raise LocalizationQualityRejected(
            f"workspace artifact conflicts with YouDub output: {destination.name}"
        )
    temporary = destination.with_name(
        f".{destination.name}.{os.getpid()}.partial"
    )
    try:
        shutil.copy2(source, temporary)
        if _file_sha256(temporary) != expected_hash:
            raise LocalizationQualityRejected(
                f"copied YouDub artifact sha256 mismatch: {destination.name}"
            )
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _input_hash(request: LocalizationRequest) -> str:
    payload = {
        "source_url": request.source_url or "",
        "source_video_sha256": (
            _file_sha256(request.source_video)
            if request.source_video is not None
            else ""
        ),
        "prepared_subtitle_sha256": (
            _file_sha256(request.prepared_subtitle)
            if request.prepared_subtitle is not None
            else ""
        ),
        "source_language": request.source_language,
        "target_language": request.target_language,
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _configuration_fingerprint(
    engine_version: str,
    profile: str,
    preflight: Mapping[str, Any],
) -> str:
    payload = {
        "engine_id": "youdub",
        "engine_version": engine_version,
        "profile": profile,
        "interface_version": str(
            preflight.get("interface_version") or "unknown"
        ),
        "language_pair": str(preflight.get("language_pair") or ""),
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
