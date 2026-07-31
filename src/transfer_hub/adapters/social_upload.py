from __future__ import annotations

import json
import os
import re
import shutil
import site
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator

from ..config import Settings


BILIBILI_LEGACY_TITLE_PREFIX = "【中译】"
BILIBILI_TITLE_MAX_CHARS = 80
BILIBILI_COPYRIGHT_ORIGINAL = 1


def format_bilibili_title(title: str) -> str:
    body = str(title).strip()
    while body.startswith(BILIBILI_LEGACY_TITLE_PREFIX):
        body = body[len(BILIBILI_LEGACY_TITLE_PREFIX) :].lstrip()
    if not body:
        raise ValueError("Bilibili title body is required")
    return body[:BILIBILI_TITLE_MAX_CHARS]


class _RemotePublicationFound(Exception):
    def __init__(
        self,
        archive: dict[str, Any],
        *,
        output: str,
        attempts: int,
    ):
        super().__init__("remote publication found before local retry")
        self.archive = archive
        self.output = output
        self.attempts = attempts


class BilibiliRateLimitError(RuntimeError):
    def __init__(self, message: str, *, retry_after_seconds: int = 10 * 60):
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class BilibiliTransportError(RuntimeError):
    def __init__(self, message: str, *, retry_after_seconds: int = 60):
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class SocialAutoUploadAdapter:
    """Production boundary for localized original-work submissions."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._active_bilibili_proxy = ""

    @property
    def account_file(self) -> Path:
        return (
            self.settings.social_repo
            / "cookies"
            / f"bilibili_{self.settings.bilibili_account}.json"
        )

    def runtime_prefix(self) -> list[str]:
        executable_name = "biliup.exe" if sys.platform == "win32" else "biliup"
        platform_name = (
            "windows-x86_64" if sys.platform == "win32" else "linux-x86_64"
        )
        candidates = [
            self.settings.root
            / ".venv"
            / ("Scripts" if sys.platform == "win32" else "bin")
            / executable_name,
            self.settings.social_repo
            / ".runtime"
            / "biliup"
            / platform_name
            / executable_name,
            Path.home()
            / ".social-auto-upload"
            / "tools"
            / "biliup"
            / platform_name
            / executable_name,
        ]
        try:
            scripts = (
                Path(site.getuserbase())
                / f"Python{sys.version_info.major}{sys.version_info.minor}"
                / "Scripts"
            )
            candidates.append(scripts / executable_name)
        except OSError:
            pass
        for candidate in candidates:
            try:
                if candidate.is_file():
                    return [str(candidate)]
            except OSError:
                continue
        try:
            executable = shutil.which("biliup")
            if executable and Path(executable).is_file():
                return [executable]
        except OSError:
            pass
        raise FileNotFoundError("biliup runtime is not installed")

    def status(self) -> dict[str, Any]:
        runtime_error = ""
        try:
            runtime = self.runtime_prefix()[0]
            runtime_ready = True
        except (FileNotFoundError, OSError, RuntimeError) as exc:
            runtime = ""
            runtime_ready = False
            runtime_error = f"{type(exc).__name__}: {exc}"
        cookie_names: set[str] = set()
        token_info: dict[str, Any] = {}
        session_error = ""
        try:
            if self.account_file.is_file():
                payload = json.loads(self.account_file.read_text(encoding="utf-8"))
                cookie_names = {
                    item.get("name", "")
                    for item in (payload.get("cookie_info") or {}).get("cookies", [])
                }
                token_info = payload.get("token_info") or {}
        except (OSError, ValueError, TypeError) as exc:
            session_error = f"{type(exc).__name__}: {exc}"
        session_ready = (
            {"SESSDATA", "bili_jct"}.issubset(cookie_names)
            and bool(token_info.get("access_token"))
            and isinstance(token_info.get("expires_in"), int)
            and isinstance(token_info.get("mid"), int)
            and bool(token_info.get("refresh_token"))
        )
        return {
            "available": runtime_ready and session_ready,
            "runtime_ready": runtime_ready,
            "runtime": runtime,
            "runtime_error": runtime_error,
            "account": self.settings.bilibili_account,
            "session_ready": session_ready,
            "session_error": session_error,
            "publish_enabled": self.settings.publish_enabled,
            "tid": self.settings.bilibili_tid,
            "tags": self.settings.tags,
            "copyright": BILIBILI_COPYRIGHT_ORIGINAL,
            "upload_line": self.settings.bilibili_upload_line,
            "upload_limit": self.settings.bilibili_upload_limit,
            "submit_mode": self.settings.bilibili_submit_mode,
            "transport": (
                "configured_proxy"
                if self.settings.bilibili_https_proxy
                else "direct"
            ),
        }

    def probe(self) -> dict[str, Any]:
        prefix = self.runtime_prefix()
        result = subprocess.run(
            [*prefix, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        if result.returncode:
            raise RuntimeError((result.stderr or result.stdout or "biliup probe failed")[-1000:])
        return {**self.status(), "version": (result.stdout or result.stderr).strip()}

    def command(
        self,
        *,
        video: Path,
        title: str,
        description: str,
        cover: Path,
        source_url: str,
        schedule: str | None = None,
        require_runtime: bool = True,
    ) -> list[str]:
        title = format_bilibili_title(title)
        self._validate(
            video,
            title,
            description,
            cover,
            source_url,
            require_runtime=require_runtime,
        )
        runtime = self.runtime_prefix() if require_runtime else ["biliup"]
        command = [
            *runtime,
            "-u",
            str(self.account_file),
            "upload",
            str(video.resolve()),
            "--copyright",
            str(BILIBILI_COPYRIGHT_ORIGINAL),
            "--title",
            title[:80],
            "--desc",
            description[:2000],
            "--tid",
            str(self.settings.bilibili_tid),
            "--tag",
            ",".join(self.settings.tags[:10]),
            "--cover",
            str(cover.resolve()),
            "--line",
            self.settings.bilibili_upload_line,
            "--limit",
            str(self.settings.bilibili_upload_limit),
            "--submit",
            self.settings.bilibili_submit_mode,
        ]
        if schedule:
            command.extend(["--dtime", str(self._schedule_timestamp(schedule))])
        return command

    def publish(
        self,
        *,
        video: Path,
        title: str,
        description: str,
        cover: Path,
        source_url: str,
        schedule: str | None = None,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        title = format_bilibili_title(title)
        command = self.command(
            video=video,
            title=title,
            description=description,
            cover=cover,
            source_url=source_url,
            schedule=schedule,
            require_runtime=not dry_run,
        )
        safe_command = [
            "<LOCAL_BILIBILI_SESSION>" if value == str(self.account_file) else value
            for value in command
        ]
        safe_command[0] = "bilibili"
        if dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "command": safe_command,
                "publisher": "biliup",
                "copyright": "original",
                "source": source_url,
            }
        with self._publication_transport() as transport_proxy:
            command = self._with_transport_proxy(command, transport_proxy)
            self._ensure_cli_credentials()
            if not self.status()["session_ready"]:
                raise PermissionError("Bilibili login session is missing or invalid")
            reconciled = self._reconcile_publication(title, source_url)
            if reconciled:
                return self._reconciled_result(
                    safe_command,
                    source_url,
                    reconciled,
                    upload_skipped=True,
                )
            cooldown = self._submission_cooldown_remaining()
            if cooldown > 0:
                raise BilibiliRateLimitError(
                    "Bilibili submission pacing window is still active; "
                    "defer the existing artifact before upload",
                    retry_after_seconds=cooldown,
                )
            try:
                _, output, attempts = self._run_upload(
                    command,
                    reconcile_before_retry=lambda: self._reconcile_after_attempt(
                        title, source_url
                    ),
                )
            except _RemotePublicationFound as found:
                return self._reconciled_result(
                    safe_command,
                    source_url,
                    found.archive,
                    upload_skipped=False,
                    output=found.output,
                    attempts=found.attempts,
                )
            except RuntimeError:
                reconciled = self._reconcile_after_attempt(title, source_url)
                if reconciled:
                    return self._reconciled_result(
                        safe_command,
                        source_url,
                        reconciled,
                        upload_skipped=False,
                    )
                raise
            bvid_match = re.search(r"\b(BV[0-9A-Za-z]{10})\b", output)
            bvid = bvid_match.group(1) if bvid_match else ""
            if not bvid:
                reconciled = self._reconcile_after_attempt(title, source_url)
                if reconciled:
                    return self._reconciled_result(
                        safe_command,
                        source_url,
                        reconciled,
                        upload_skipped=False,
                        output=output,
                        attempts=attempts,
                    )
            return {
                "ok": True,
                "dry_run": False,
                "publisher": "biliup",
                "bvid": bvid,
                "stdout": output[-4000:],
                "command": safe_command,
                "transport_attempts": attempts,
                "reconciled": False,
                "copyright": "original",
                "source": source_url,
            }

    @contextmanager
    def _publication_transport(self) -> Iterator[str]:
        # Bilibili's domestic upload endpoints should not inherit the global
        # proxy used by YouTube and overseas model APIs. If publishing has a
        # dedicated proxy, pass it straight to biliup; wrapping it in another
        # local CONNECT relay makes large UPOS transfers unnecessarily fragile.
        proxy = self.settings.bilibili_https_proxy
        previous = self._active_bilibili_proxy
        self._active_bilibili_proxy = proxy
        try:
            yield proxy
        finally:
            self._active_bilibili_proxy = previous

    @staticmethod
    def _with_transport_proxy(command: list[str], proxy: str) -> list[str]:
        if not proxy:
            return command
        try:
            account_index = command.index("-u")
        except ValueError:
            return command
        return [
            *command[:account_index],
            "-p",
            proxy,
            *command[account_index:],
        ]

    def _reconcile_publication(
        self, title: str, source_url: str
    ) -> dict[str, Any] | None:
        rows = self._list_remote_archives(title=title, source_url=source_url)
        expected_title = title[:80].strip().casefold()
        matches = [
            row
            for row in rows
            if str(row.get("title", "")).strip().casefold() == expected_title
            and source_url in str(row.get("desc", ""))
            and re.fullmatch(r"BV[0-9A-Za-z]{10}", str(row.get("bvid", "")))
            and row.get("state") != -2
        ]
        if not matches:
            return None
        return max(
            matches,
            key=lambda row: int(row.get("ptime") or row.get("ctime") or 0),
        )

    def _list_remote_archives(
        self, *, title: str = "", source_url: str = ""
    ) -> list[dict[str, Any]]:
        helper = self.settings.root / "scripts" / "list_bilibili_archives.py"
        if not helper.is_file():
            return []
        command = [
            sys.executable,
            str(helper),
            "--account-file",
            str(self.account_file),
        ]
        if title:
            command.extend(["--title", title[:80]])
        if source_url:
            command.extend(["--source-url", source_url])
        proxy = (
            self._active_bilibili_proxy
            or self.settings.bilibili_https_proxy
        )
        if proxy:
            command.extend(["--proxy", proxy])
        commands = [command]
        if sys.platform == "win32" and shutil.which("wsl.exe"):
            commands.append([*command, "--wsl"])
        result: subprocess.CompletedProcess[str] | None = None
        for archive_command in commands:
            try:
                candidate_result = subprocess.run(
                    archive_command,
                    cwd=self.settings.root,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=75,
                    env=self._publication_environment(),
                )
            except (OSError, subprocess.SubprocessError):
                continue
            if candidate_result.returncode == 0:
                result = candidate_result
                break
        if result is None:
            return []
        try:
            rows = json.loads(result.stdout)
        except (TypeError, ValueError):
            return []
        return [row for row in rows if isinstance(row, dict)]

    def _submission_cooldown_remaining(self) -> int:
        interval = self.settings.bilibili_min_submit_interval_seconds
        if interval <= 0:
            return 0
        archives = self._list_remote_archives()
        timestamps = [
            int(row.get("ptime") or row.get("ctime") or 0)
            for row in archives
            if row.get("state") != -2
            and re.fullmatch(r"BV[0-9A-Za-z]{10}", str(row.get("bvid", "")))
        ]
        if not timestamps:
            return 0
        elapsed = max(0, int(time.time()) - max(timestamps))
        return max(0, interval - elapsed + 60)

    def _reconcile_after_attempt(
        self, title: str, source_url: str
    ) -> dict[str, Any] | None:
        for delay in (0, 5, 15):
            if delay:
                time.sleep(delay)
            reconciled = self._reconcile_publication(title, source_url)
            if reconciled:
                return reconciled
        return None

    @staticmethod
    def _reconciled_result(
        safe_command: list[str],
        source_url: str,
        archive: dict[str, Any],
        *,
        upload_skipped: bool,
        output: str = "",
        attempts: int = 0,
    ) -> dict[str, Any]:
        return {
            "ok": True,
            "dry_run": False,
            "publisher": "biliup",
            "bvid": str(archive["bvid"]),
            "stdout": output[-4000:],
            "command": safe_command,
            "transport_attempts": attempts,
            "reconciled": True,
            "upload_skipped": upload_skipped,
            "publication_state": archive.get("state"),
            "publication_state_desc": archive.get("state_desc", ""),
            "published_at_epoch": archive.get("ptime") or archive.get("ctime"),
            "copyright": "original",
            "source": source_url,
        }

    def _run_upload(
        self,
        command: list[str],
        *,
        reconcile_before_retry: Callable[[], dict[str, Any] | None] | None = None,
    ) -> tuple[subprocess.CompletedProcess[str], str, int]:
        delays = (2, 5, 10)
        for attempt in range(1, len(delays) + 2):
            result = subprocess.run(
                command,
                cwd=self.settings.social_repo,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60 * 60,
                env=self._publication_environment(),
            )
            output = self._redact_output(
                "\n".join(
                    part for part in (result.stdout, result.stderr) if part
                )
            )
            if result.returncode == 0:
                return result, output, attempt
            if self._is_submission_rate_limited(output):
                if reconcile_before_retry is not None:
                    reconciled = reconcile_before_retry()
                    if reconciled:
                        raise _RemotePublicationFound(
                            reconciled,
                            output=output,
                            attempts=attempt,
                        )
                raise BilibiliRateLimitError(
                    "Bilibili rejected the submission as too frequent "
                    "(code 21566); defer the existing artifact before retrying"
                )
            if attempt <= len(delays) and self._is_transient_transport_error(
                output
            ):
                if reconcile_before_retry is not None:
                    reconciled = reconcile_before_retry()
                    if reconciled:
                        raise _RemotePublicationFound(
                            reconciled,
                            output=output,
                            attempts=attempt,
                        )
                time.sleep(delays[attempt - 1])
                continue
            if self._is_transient_transport_error(output):
                raise BilibiliTransportError(
                    "Bilibili transport remained unavailable after bounded "
                    f"retries: {output[-2000:]}"
                )
            raise RuntimeError(f"Bilibili upload failed: {output[-2000:]}")
        raise AssertionError("unreachable")

    @staticmethod
    def _is_submission_rate_limited(output: str) -> bool:
        lowered = output.casefold()
        return "code: 21566" in lowered or "投稿过于频繁" in output

    @staticmethod
    def _is_transient_transport_error(output: str) -> bool:
        lowered = output.casefold()
        return any(
            marker in lowered
            for marker in (
                "tls handshake eof",
                "unexpected_eof_while_reading",
                "unexpected eof while reading",
                "client error (connect)",
                "connection reset",
                "connection aborted",
                "os error 10054",
                "远程主机强迫关闭",
                "500 internal server error",
                "502 bad gateway",
                "503 service unavailable",
                "504 gateway timeout",
                "timed out",
            )
        )

    @staticmethod
    def _redact_output(output: str) -> str:
        safe = re.sub(
            r"(?i)(access_key|access_token|refresh_token|api[_-]?key)"
            r"=([^&\s]+)",
            r"\1=<redacted>",
            output,
        )
        return re.sub(
            r"(?i)Bearer\s+[A-Za-z0-9._~+/=-]+",
            "Bearer <redacted>",
            safe,
        )

    def _publication_environment(self) -> dict[str, str]:
        environment = dict(os.environ)
        proxy_names = {
            "http_proxy",
            "https_proxy",
            "all_proxy",
            "no_proxy",
        }
        for name in tuple(environment):
            if name.casefold() in proxy_names:
                environment.pop(name, None)
        if not self.settings.bilibili_https_proxy:
            environment["NO_PROXY"] = "*"
            environment["no_proxy"] = "*"
        return environment

    def _ensure_cli_credentials(self) -> None:
        try:
            payload = json.loads(self.account_file.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError) as exc:
            raise RuntimeError(
                f"Bilibili credential file is unreadable: {type(exc).__name__}"
            ) from exc
        token_info = payload.get("token_info") or {}
        required = {"access_token", "expires_in", "mid", "refresh_token"}
        if (
            required.issubset(token_info)
            and bool(token_info.get("access_token"))
            and isinstance(token_info.get("expires_in"), int)
            and isinstance(token_info.get("mid"), int)
        ):
            return
        helper = self.settings.root / "scripts" / "refresh_bilibili_credentials.py"
        if not helper.is_file():
            raise FileNotFoundError(
                f"Bilibili credential refresh helper is missing: {helper}"
            )
        command = [
            str(self.settings.social_python),
            str(helper),
            "--account-file",
            str(self.account_file),
        ]
        proxy = (
            self._active_bilibili_proxy
            or self.settings.bilibili_https_proxy
        )
        if proxy:
            command.extend(["--proxy", proxy])
        result = subprocess.run(
            command,
            cwd=self.settings.root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            env=self._publication_environment(),
        )
        if result.returncode:
            raise RuntimeError(
                "Bilibili web session could not be converted to biliup credentials: "
                + self._redact_output(
                    result.stderr or result.stdout or "unknown error"
                )[-1500:]
            )
        refreshed = json.loads(self.account_file.read_text(encoding="utf-8"))
        refreshed_token = refreshed.get("token_info") or {}
        if not (
            required.issubset(refreshed_token)
            and bool(refreshed_token.get("access_token"))
        ):
            raise RuntimeError("Bilibili credential conversion produced invalid output")

    def _validate(
        self,
        video: Path,
        title: str,
        description: str,
        cover: Path,
        source_url: str,
        *,
        require_runtime: bool = True,
    ) -> None:
        if require_runtime:
            status = self.status()
            if not status["runtime_ready"]:
                raise FileNotFoundError("biliup runtime is not installed")
        if not video.is_file():
            raise FileNotFoundError(f"publish video does not exist: {video}")
        if not cover.is_file():
            raise FileNotFoundError(f"publish cover does not exist: {cover}")
        if not title.strip():
            raise ValueError("Bilibili title is required")
        if not description.strip():
            raise ValueError("Bilibili description is required")
        if not re.match(r"^https?://(?:www\.)?(?:youtube\.com|youtu\.be)/", source_url):
            raise ValueError(
                "a valid YouTube source URL is required for source attribution"
            )

    @staticmethod
    def _schedule_timestamp(value: str) -> int:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("schedule must be an ISO-8601 datetime") from exc
        return int(parsed.timestamp())
