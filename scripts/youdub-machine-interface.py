"""Local, non-interactive machine interface for the vendored YouDub runtime.

The script is deliberately kept outside the YouDub checkout.  It imports the
checkout with its own Python interpreter, so the existing .env, SQLite
database, cookies, model cache, and runtime configuration remain authoritative.
Every successful command writes exactly one JSON document to stdout.  Pipeline
and dependency output is redirected to stderr.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator


INTERFACE_VERSION = "1"
TASK_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,96}$")
SECRET_PATTERN = re.compile(
    r"(?i)(authorization:\s*bearer\s+|api[_-]?key[\"'=:\s]+|"
    r"password[\"'=:\s]+|cookie[\"'=:\s]+)([^\s,;\"']+)"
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


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _redact(value: object) -> object:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, dict):
        return {str(key): _redact(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact(item) for item in value]
    text = str(value)
    return SECRET_PATTERN.sub(lambda match: f"{match.group(1)}[REDACTED]", text)


def _emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(
        json.dumps(_redact(payload), ensure_ascii=False, separators=(",", ":"))
        + "\n"
    )
    sys.stdout.flush()


@contextlib.contextmanager
def _pipeline_output_to_stderr() -> Iterator[None]:
    """Redirect Python and inherited child-process stdout while YouDub runs."""

    sys.stdout.flush()
    saved_fd: int | None = None
    try:
        saved_fd = os.dup(sys.stdout.fileno())
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        with contextlib.redirect_stdout(sys.stderr):
            yield
    finally:
        if saved_fd is not None:
            sys.stderr.flush()
            os.dup2(saved_fd, sys.stdout.fileno())
            os.close(saved_fd)


def _load_backend(root: Path) -> SimpleNamespace:
    resolved = root.resolve()
    required = (
        resolved / "backend" / "app" / "database.py",
        resolved / "backend" / "app" / "pipeline.py",
        resolved / "backend" / "app" / "config.py",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "YouDub backend is incomplete: " + ", ".join(missing)
        )
    sys.path.insert(0, str(resolved))
    with _pipeline_output_to_stderr():
        from backend.app import config, database, pipeline, sources, stages

        database.init_db()
        _install_environment_credential_fallback(database)
        _install_minimax_response_compatibility()
    return SimpleNamespace(
        root=resolved,
        config=config,
        database=database,
        pipeline=pipeline,
        sources=sources,
        stages=stages,
    )


def _install_environment_credential_fallback(database: Any) -> None:
    """Use a launcher-injected key only when YouDub has no saved key."""
    get_settings = getattr(database, "get_openai_settings", None)
    if not callable(get_settings):
        return

    def machine_openai_settings() -> dict[str, str]:
        settings = dict(get_settings())
        if not str(settings.get("api_key") or "").strip():
            injected = os.getenv("OPENAI_API_KEY", "").strip()
            if injected:
                settings["api_key"] = injected
        concurrency = os.getenv(
            "TRANSFER_HUB_YOUDUB_TRANSLATE_CONCURRENCY", ""
        ).strip()
        if concurrency.isdigit() and 1 <= int(concurrency) <= 32:
            settings["translate_concurrency"] = concurrency
        return settings

    database.get_openai_settings = machine_openai_settings


def _strip_minimax_reasoning(raw: str) -> str:
    """Return the strict-JSON portion of a MiniMax reasoning response."""
    return re.sub(
        r"<think>[\s\S]*?</think>\s*",
        "",
        raw,
        flags=re.IGNORECASE,
    ).strip()


def _install_minimax_response_compatibility() -> None:
    """Strip MiniMax M3 reasoning blocks before YouDub parses strict JSON."""
    try:
        from backend.app.adapters import openai_translate
    except ImportError:
        return
    extract_json = getattr(openai_translate, "_extract_json", None)
    if not callable(extract_json):
        return

    def extract_without_reasoning(raw: str) -> dict[str, Any]:
        return extract_json(_strip_minimax_reasoning(raw))

    openai_translate._extract_json = extract_without_reasoning


def _translation_credential_configured(backend: SimpleNamespace) -> bool | None:
    get_settings = getattr(backend.database, "get_openai_settings", None)
    if not callable(get_settings):
        return None
    try:
        settings = get_settings()
    except Exception:
        return False
    return bool(str(settings.get("api_key") or "").strip())


def _is_transient_render_failure(task: dict[str, Any] | None) -> bool:
    if not task or str(task.get("status") or "").lower() != "failed":
        return False
    if str(task.get("current_stage") or "").lower() != "merge_video":
        return False
    message = str(task.get("error_message") or "").lower()
    return "ffmpeg" in message or "returned non-zero exit status" in message


def _remove_failed_render_output(
    backend: SimpleNamespace, task: dict[str, Any] | None
) -> None:
    if not _is_transient_render_failure(task):
        return
    session_value = str((task or {}).get("session_path") or "").strip()
    if not session_value:
        return
    session = Path(session_value).resolve()
    workfolder = Path(backend.config.WORKFOLDER).resolve()
    if not session.is_relative_to(workfolder):
        raise ValueError("YouDub failed-render session is outside WORKFOLDER")
    final_video = (session / "media" / "video_final.mp4").resolve()
    if not final_video.is_relative_to(session):
        raise ValueError("YouDub failed-render artifact escapes its session")
    final_video.unlink(missing_ok=True)


def _engine_version(root: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    revision = result.stdout.strip()
    return revision if result.returncode == 0 and revision else "unknown"


def _normalize_language(value: str) -> str:
    language = value.strip().lower().replace("_", "-").split("-", 1)[0]
    if language not in {"en", "zh"}:
        raise ValueError(f"Unsupported YouDub language: {value}")
    return language


def _validate_task_id(value: str) -> str:
    if not TASK_ID_RE.fullmatch(value):
        raise ValueError(
            "task-id must contain only ASCII letters, digits, '_' or '-' "
            "and be at most 96 characters"
        )
    return value


def _machine_dir(backend: SimpleNamespace) -> Path:
    path = Path(backend.config.DATA_DIR) / "machine-runs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _lock_path(backend: SimpleNamespace, task_id: str) -> Path:
    return _machine_dir(backend) / f"{_validate_task_id(task_id)}.lock.json"


def _cancel_path(backend: SimpleNamespace, task_id: str) -> Path:
    return _machine_dir(backend) / f"{_validate_task_id(task_id)}.cancel.json"


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        process_query_limited_information = 0x1000
        still_active = 259
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [
            wintypes.DWORD,
            wintypes.BOOL,
            wintypes.DWORD,
        ]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.GetExitCodeProcess.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.DWORD),
        ]
        kernel32.GetExitCodeProcess.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        handle = kernel32.OpenProcess(
            process_query_limited_information, False, pid
        )
        if not handle:
            return False
        try:
            exit_code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(
                handle, ctypes.byref(exit_code)
            ):
                return False
            return exit_code.value == still_active
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _read_lock(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _runner_alive(backend: SimpleNamespace, task_id: str) -> bool:
    lock = _read_lock(_lock_path(backend, task_id))
    try:
        return bool(lock) and _pid_alive(int(lock.get("pid") or 0))
    except (TypeError, ValueError):
        return False


@contextlib.contextmanager
def _task_lock(backend: SimpleNamespace, task_id: str) -> Iterator[bool]:
    path = _lock_path(backend, task_id)
    payload = json.dumps(
        {"task_id": task_id, "pid": os.getpid(), "started_at": _now_iso()},
        ensure_ascii=False,
    ).encode("utf-8")
    acquired = False
    for _ in range(2):
        try:
            descriptor = os.open(
                path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600
            )
        except FileExistsError:
            if _runner_alive(backend, task_id):
                break
            path.unlink(missing_ok=True)
            continue
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
        acquired = True
        break
    try:
        yield acquired
    finally:
        if acquired:
            current = _read_lock(path)
            if current and int(current.get("pid") or 0) == os.getpid():
                path.unlink(missing_ok=True)


def _safe_stage(stage: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": str(stage.get("name") or ""),
        "normalized_stage": STAGE_MAP.get(
            str(stage.get("name") or ""), "unknown"
        ),
        "status": str(stage.get("status") or "unknown"),
        "progress": stage.get("progress"),
        "started_at": stage.get("started_at"),
        "completed_at": stage.get("completed_at"),
        "last_message": _redact(stage.get("last_message")),
        "error_message": _redact(stage.get("error_message")),
    }


def _status_payload(
    backend: SimpleNamespace, task_id: str, *, missing_ok: bool = True
) -> dict[str, Any]:
    task = backend.database.get_task(_validate_task_id(task_id))
    if task is None:
        if missing_ok:
            return {
                "ok": True,
                "task_id": task_id,
                "status": "not_found",
                "runner_alive": False,
                "cancel_requested": False,
            }
        raise LookupError(f"YouDub task not found: {task_id}")
    return {
        "ok": True,
        "task_id": task_id,
        "status": str(task.get("status") or "unknown"),
        "current_stage": str(task.get("current_stage") or ""),
        "normalized_stage": STAGE_MAP.get(
            str(task.get("current_stage") or ""), "unknown"
        ),
        "error_message": _redact(task.get("error_message")),
        "created_at": task.get("created_at"),
        "started_at": task.get("started_at"),
        "completed_at": task.get("completed_at"),
        "runner_alive": _runner_alive(backend, task_id),
        "cancel_requested": _cancel_path(backend, task_id).is_file(),
        "stages": [_safe_stage(stage) for stage in task.get("stages") or []],
    }


def _copy_idempotent(source: Path, destination: Path) -> None:
    source = source.resolve()
    if not source.is_file() or source.stat().st_size <= 0:
        raise FileNotFoundError(f"Input artifact is missing or empty: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.is_file() and _sha256(destination) == _sha256(source):
            return
        raise FileExistsError(
            f"Idempotent YouDub input differs from existing file: {destination}"
        )
    temporary = destination.with_name(
        f".{destination.name}.{os.getpid()}.partial"
    )
    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _prepare_input(
    backend: SimpleNamespace, args: argparse.Namespace
) -> tuple[str, str]:
    source_language = _normalize_language(args.source_language)
    target_language = _normalize_language(args.target_language)
    pair = f"{source_language}->{target_language}"
    if pair not in {"en->zh", "zh->en"}:
        raise ValueError(f"YouDub does not support language pair {pair}")

    source_video = Path(args.source_video).resolve() if args.source_video else None
    subtitle = Path(args.subtitle).resolve() if args.subtitle else None
    if source_video is None:
        if not args.source_url:
            raise ValueError("run requires --source-url or --source-video")
        if subtitle is not None:
            raise ValueError(
                "YouDub accepts prepared subtitles only with --source-video"
            )
        detected = backend.sources.detect_source(args.source_url)
        detected_pair = (
            f"{_normalize_language(detected.asr_language)}->"
            f"{_normalize_language(detected.target_language)}"
        )
        if detected_pair != pair:
            raise ValueError(
                f"URL source implies {detected_pair}, requested {pair}"
            )
        return args.source_url.strip(), pair

    task_id = _validate_task_id(args.task_id)
    direction = pair.replace("->", "-")
    upload_root = Path(backend.config.WORKFOLDER) / "_uploads" / task_id
    suffix = source_video.suffix.lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,8}", suffix):
        suffix = ".mp4"
    _copy_idempotent(source_video, upload_root / "video" / f"source{suffix}")
    if subtitle is not None:
        if subtitle.suffix.lower() != ".srt":
            raise ValueError("Prepared YouDub subtitles must use .srt")
        _copy_idempotent(
            subtitle, upload_root / "subtitle" / "target_subtitle.srt"
        )
    return f"local://upload/{task_id}?direction={direction}", pair


def _capabilities(backend: SimpleNamespace) -> dict[str, Any]:
    stage_names = [stage.name for stage in backend.stages.STAGES]
    translation_credential = _translation_credential_configured(backend)
    return {
        "ok": True,
        "interface_version": INTERFACE_VERSION,
        "engine_id": "youdub",
        "engine_version": _engine_version(backend.root),
        "ready": translation_credential is not False,
        "translation_credential_configured": translation_credential,
        "execution": "local-process",
        "authentication": "existing-youdub-runtime",
        "language_pairs": ["en->zh", "zh->en"],
        "sources": ["youtube", "bilibili", "local"],
        "prepared_subtitle": "local-video-only",
        "idempotency": "caller-task-id",
        "checkpoint_resume": True,
        "cancellation": {
            "mode": "cooperative",
            "guarantee": (
                "status is cancelled immediately; a runner owned by the caller "
                "may be terminated; late artifacts are never promoted"
            ),
        },
        "stages": [
            {
                "name": name,
                "normalized_stage": STAGE_MAP.get(name, "unknown"),
            }
            for name in stage_names
        ],
    }


def _run(backend: SimpleNamespace, args: argparse.Namespace) -> dict[str, Any]:
    task_id = _validate_task_id(args.task_id)
    source, pair = _prepare_input(backend, args)
    existing = backend.database.get_task(task_id)
    if existing is None:
        backend.database.create_task(source, task_id=task_id)
    elif str(existing.get("url") or "") != source:
        raise ValueError(
            "Idempotency conflict: task-id already belongs to a different input"
        )

    current = backend.database.get_task(task_id)
    status = str((current or {}).get("status") or "")
    if _cancel_path(backend, task_id).is_file() and status != "cancelled":
        backend.database.update_task(
            task_id,
            status="cancelled",
            error_message="Cancellation requested by Transfer Hub.",
            completed_at=backend.database.now_iso(),
        )
        current = backend.database.get_task(task_id)
        status = "cancelled"
    if status == "succeeded":
        payload = _status_payload(backend, task_id, missing_ok=False)
        payload.update({"reused": True, "language_pair": pair})
        return payload
    if status == "cancelled":
        payload = _status_payload(backend, task_id, missing_ok=False)
        payload.update({"reused": True, "language_pair": pair})
        return payload

    with _task_lock(backend, task_id) as acquired:
        if not acquired:
            payload = _status_payload(backend, task_id, missing_ok=False)
            payload.update({"reused": True, "language_pair": pair})
            return payload

        _cancel_path(backend, task_id).unlink(missing_ok=True)
        current = backend.database.get_task(task_id)
        status = str((current or {}).get("status") or "")
        if status in {"failed", "running"}:
            _remove_failed_render_output(backend, current)
            backend.database.reset_failed_for_resume(task_id)
        elif status == "paused":
            backend.database.queue_task_for_continue(task_id)

        with _pipeline_output_to_stderr():
            try:
                backend.pipeline.run_task(task_id)
            except Exception:
                failed = backend.database.get_task(task_id)
                if not _is_transient_render_failure(failed):
                    raise
                _remove_failed_render_output(backend, failed)
                backend.database.reset_failed_for_resume(task_id)
                backend.pipeline.run_task(task_id)
            else:
                failed = backend.database.get_task(task_id)
                if _is_transient_render_failure(failed):
                    _remove_failed_render_output(backend, failed)
                    backend.database.reset_failed_for_resume(task_id)
                    backend.pipeline.run_task(task_id)

        if _cancel_path(backend, task_id).is_file():
            backend.database.update_task(
                task_id,
                status="cancelled",
                error_message="Cancellation requested by Transfer Hub.",
                completed_at=backend.database.now_iso(),
            )

    payload = _status_payload(backend, task_id, missing_ok=False)
    payload.update({"reused": False, "language_pair": pair})
    if payload["status"] not in {"succeeded", "cancelled"}:
        payload["ok"] = False
    return payload


def _artifact(
    kind: str, path: Path, media_type: str, session: Path
) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_relative_to(session):
        raise ValueError(f"YouDub artifact escapes its session: {kind}")
    if not resolved.is_file() or resolved.stat().st_size <= 0:
        raise FileNotFoundError(f"YouDub artifact is missing or empty: {kind}")
    return {
        "kind": kind,
        "path": str(resolved),
        "sha256": _sha256(resolved),
        "size_bytes": resolved.stat().st_size,
        "schema_version": "1",
        "media_type": media_type,
    }


def _manifest(backend: SimpleNamespace, task_id: str) -> dict[str, Any]:
    task = backend.database.get_task(_validate_task_id(task_id))
    if task is None:
        raise LookupError(f"YouDub task not found: {task_id}")
    if _cancel_path(backend, task_id).is_file():
        raise RuntimeError("YouDub task was cancelled; artifacts are not promotable")
    if task.get("status") != "succeeded":
        raise RuntimeError(
            f"YouDub manifest is unavailable while task is {task.get('status')}"
        )
    session_value = str(task.get("session_path") or "").strip()
    if not session_value:
        raise RuntimeError("Succeeded YouDub task has no session path")
    session = Path(session_value).resolve()
    workfolder = Path(backend.config.WORKFOLDER).resolve()
    if not session.is_dir() or not session.is_relative_to(workfolder):
        raise ValueError("YouDub session is outside WORKFOLDER")

    source = backend.sources.detect_source(str(task.get("url") or ""))
    candidates = (
        (
            "final_video",
            session / "media" / "video_final.mp4",
            "video/mp4",
            True,
        ),
        (
            "target_subtitle",
            session
            / "metadata"
            / f"subtitles.{source.target_language}.srt",
            "application/x-subrip",
            True,
        ),
        (
            "source_video",
            session / "media" / "video_source.mp4",
            "video/mp4",
            False,
        ),
        (
            "dubbed_audio",
            session / "tmp" / "audio_dubbing.wav",
            "audio/wav",
            False,
        ),
        (
            "background_audio",
            session / "media" / "audio_bgm.wav",
            "audio/wav",
            False,
        ),
        (
            "source_vocals",
            session / "media" / "audio_vocals.wav",
            "audio/wav",
            False,
        ),
        (
            "translation",
            session
            / "metadata"
            / f"translation.{source.target_language}.json",
            "application/json",
            False,
        ),
        (
            "timings",
            session / "metadata" / "timings.json",
            "application/json",
            False,
        ),
        (
            "source_asr",
            session / "metadata" / "asr.json",
            "application/json",
            False,
        ),
    )
    artifacts: list[dict[str, Any]] = []
    for kind, path, media_type, required in candidates:
        if path.is_file():
            artifacts.append(_artifact(kind, path, media_type, session))
        elif required:
            raise FileNotFoundError(f"YouDub required artifact is missing: {kind}")
    return {
        "ok": True,
        "interface_version": INTERFACE_VERSION,
        "engine_id": "youdub",
        "engine_version": _engine_version(backend.root),
        "task_id": task_id,
        "status": "succeeded",
        "session_path": str(session),
        "artifacts": artifacts,
    }


def _cancel(backend: SimpleNamespace, task_id: str) -> dict[str, Any]:
    task_id = _validate_task_id(task_id)
    task = backend.database.get_task(task_id)
    if task is None:
        raise LookupError(f"YouDub task not found: {task_id}")
    if task.get("status") == "succeeded":
        return {
            "ok": True,
            "task_id": task_id,
            "status": "succeeded",
            "cancel_requested": False,
            "cancellation_mode": "cooperative",
        }
    marker = _cancel_path(backend, task_id)
    temporary = marker.with_name(f".{marker.name}.{os.getpid()}.partial")
    temporary.write_text(
        json.dumps({"task_id": task_id, "requested_at": _now_iso()}),
        encoding="utf-8",
    )
    os.replace(temporary, marker)
    backend.database.update_task(
        task_id,
        status="cancelled",
        error_message="Cancellation requested by Transfer Hub.",
        completed_at=backend.database.now_iso(),
    )
    return {
        "ok": True,
        "task_id": task_id,
        "status": "cancelled",
        "cancel_requested": True,
        "runner_alive": _runner_alive(backend, task_id),
        "cancellation_mode": "cooperative",
    }


def _parser() -> argparse.ArgumentParser:
    default_root = Path(__file__).resolve().parents[1] / "components" / "YouDub-webui"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--youdub-root", type=Path, default=default_root)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("capabilities")
    status = commands.add_parser("status")
    status.add_argument("--task-id", required=True)
    manifest = commands.add_parser("manifest")
    manifest.add_argument("--task-id", required=True)
    cancel = commands.add_parser("cancel")
    cancel.add_argument("--task-id", required=True)
    run = commands.add_parser("run")
    run.add_argument("--task-id", required=True)
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--source-url")
    source.add_argument("--source-video")
    run.add_argument("--source-language", required=True)
    run.add_argument("--target-language", required=True)
    run.add_argument("--subtitle")
    run.add_argument("--profile", default="default")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        backend = _load_backend(args.youdub_root)
        if args.command == "capabilities":
            payload = _capabilities(backend)
        elif args.command == "status":
            payload = _status_payload(backend, args.task_id)
        elif args.command == "run":
            payload = _run(backend, args)
        elif args.command == "manifest":
            payload = _manifest(backend, args.task_id)
        elif args.command == "cancel":
            payload = _cancel(backend, args.task_id)
        else:  # pragma: no cover - argparse enforces the command choices
            raise ValueError(f"Unsupported command: {args.command}")
    except Exception as exc:
        payload = {
            "ok": False,
            "error": {
                "type": type(exc).__name__,
                "message": _redact(str(exc)),
            },
        }
    _emit(payload)
    return 0 if payload.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
