from __future__ import annotations

import json
import os
import shutil
import site
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Callable, ContextManager

from ..config import Settings
from ..dubbing.contracts import SubtitleCue
from ..dubbing.voxcpm import (
    VOXCPM_REFERENCE_PROTOCOL,
    VoxCPMReferencePipeline,
)
from ..dubbing.master_script import (
    load_chinese_master_script,
    write_chinese_master_script,
)
from ..dubbing.subtitles import format_srt, normalize_srt_layout, parse_srt
from .audio_separator import AudioSeparatorAdapter


LocalizationStageCallback = Callable[[str, str, dict[str, Any]], None]
DubbingResourceGuard = Callable[[], ContextManager[Any]]


class YouTubeSubtitleBackpressureError(RuntimeError):
    """Defer caption retrieval when YouTube throttles the subtitle endpoint."""

    def __init__(self, message: str, *, retry_after_seconds: int = 5 * 60):
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class SourceCaptionUnavailableError(FileNotFoundError):
    """Carry detected source language into the ASR fallback stage."""

    def __init__(self, message: str, *, source_language: str = ""):
        super().__init__(message)
        self.source_language = source_language


class KrillinAIAdapter:
    SOURCE_CAPTION_PROTOCOL = "youtube-source-caption-v1"
    ORIGIN_VIDEO_FORMAT = (
        "bv*[vcodec^=avc1][ext=mp4]+ba[acodec^=mp4a]/"
        "bv*[vcodec^=avc1]+ba/"
        "b[ext=mp4][vcodec^=avc1]/"
        "bv*+ba/b"
    )

    def __init__(self, settings: Settings):
        self.settings = settings
        self.voxcpm_dubbing = VoxCPMReferencePipeline(settings)
        self.audio_separator = AudioSeparatorAdapter(settings)
        self._origin_video_locks_guard = threading.Lock()
        self._origin_video_locks: dict[Path, threading.Lock] = {}
        self._voxcpm_runtime_users_guard = threading.Lock()
        self._voxcpm_runtime_users = 0

    def plan(self, source_url: str, workdir: Path) -> list[list[str]]:
        executable = str(self.settings.krillin_executable)
        subtitle = [
            executable,
            "subtitle",
            source_url,
            "--origin-lang",
            self.settings.origin_language,
            "--target-lang",
            self.settings.target_language,
            "--workdir",
            str(workdir),
            "--caption-source",
            "any",
        ]
        tts = [
            "voxcpm-reference-dubbing",
            "run",
            "--protocol",
            VOXCPM_REFERENCE_PROTOCOL,
            "--input-srt",
            str(workdir / "target_language_srt.srt"),
            "--source-speech",
            str(workdir / "audio_separation" / "speech_removed.wav"),
            "--output-subtitle",
            str(workdir / "dubbing_subtitle.srt"),
        ]
        render = [
            executable,
            "render-horizontal",
            "--workdir",
            str(workdir),
            "--video",
            str(workdir / "video_with_tts.mp4"),
            "--subtitle",
            str(workdir / "dubbing_subtitle.srt"),
            "--dubbed",
        ]
        commands = [subtitle]
        if self.settings.audio_separator_enabled:
            commands.append(
                self.audio_separator.plan(
                    workdir / "origin_video.mp4",
                    workdir / "audio_separation",
                )
            )
        commands.extend([tts, render])
        return commands

    def run(
        self,
        source_url: str,
        workdir: Path,
        dry_run: bool = True,
        *,
        prepared_subtitle: Path | None = None,
        prepared_background: Path | None = None,
        creator_id: str = "",
        stage_callback: LocalizationStageCallback | None = None,
        dubbing_resource_guard: DubbingResourceGuard | None = None,
    ) -> dict[str, Any]:
        commands = self.plan(source_url, workdir)
        if dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "commands": commands,
                "prepared_subtitle": (
                    str(prepared_subtitle) if prepared_subtitle else None
                ),
                "artifacts": {},
            }
        if prepared_subtitle is None:
            raise ValueError(
                "production localization requires a validated full-context subtitle"
            )
        if not self.settings.krillin_executable.exists():
            raise FileNotFoundError(
                f"KrillinAI CLI not built: {self.settings.krillin_executable}"
            )
        workdir.mkdir(parents=True, exist_ok=True)
        responses = []
        prepared_caption = self._prepare_contextual_caption(
            source_url, workdir, prepared_subtitle
        )
        tts_index = 1
        if self.settings.audio_separator_enabled:
            if prepared_background is None or not prepared_background.is_file():
                raise FileNotFoundError(
                    "production localization requires a validated separated "
                    "background track"
                )
            responses.append(prepared_caption)
            responses.append(
                {
                    "ok": True,
                    "stage": "audio_separation",
                    "prepared": True,
                    "background_audio": str(prepared_background.resolve()),
                }
            )
            tts_index = 2
        active_stage: str | None = None

        def report_stage(
            stage: str, status: str, payload: dict[str, Any]
        ) -> None:
            nonlocal active_stage
            active_stage = stage if status == "started" else None
            if stage_callback:
                stage_callback(stage, status, payload)

        for index, command in enumerate(commands):
            if index == 0:
                if not responses:
                    responses.append(prepared_caption)
                continue
            if self.settings.audio_separator_enabled and index == 1:
                continue
            if index == tts_index:
                try:
                    source_speech = (
                        workdir / "audio_separation" / "speech_removed.wav"
                    )
                    if not source_speech.is_file():
                        raise FileNotFoundError(
                            "VoxCPM dubbing requires the locally isolated source "
                            f"speech track: {source_speech}"
                        )
                    response = self._run_dubbing_stage(
                        workdir / "target_language_srt.srt",
                        self._source_subtitle_path(workdir),
                        workdir / "origin_video.mp4",
                        source_speech,
                        workdir,
                        background_audio=prepared_background,
                        creator_id=creator_id or source_url,
                        stage_callback=report_stage,
                        resource_guard=dubbing_resource_guard,
                    )
                except Exception as exc:
                    if getattr(exc, "retry_after_seconds", None):
                        if active_stage and stage_callback:
                            stage_callback(
                                active_stage,
                                "deferred",
                                {"error": f"{type(exc).__name__}: {exc}"},
                            )
                        active_stage = None
                        raise
                    if active_stage and stage_callback:
                        stage_callback(
                            active_stage,
                            "failed",
                            {"error": f"{type(exc).__name__}: {exc}"},
                        )
                    active_stage = None
                    raise RuntimeError(
                        f"{VOXCPM_REFERENCE_PROTOCOL} stage failed: {exc}"
                    ) from exc
                responses.append(response)
                continue
            is_render = command[1] == "render-horizontal"
            if is_render:
                report_stage(
                    "render",
                    "started",
                    {"input": str(workdir / "video_with_tts.mp4")},
                )
            result = subprocess.run(
                command,
                cwd=self.settings.krillin_repo,
                capture_output=True,
                text=True,
                timeout=60 * 60,
                env=self._subprocess_environment(),
            )
            response = self._response(result)
            responses.append(response)
            if result.returncode != 0 or not response.get("ok", False):
                if is_render and stage_callback:
                    stage_callback(
                        "render",
                        "failed",
                        {
                            "error": (
                                response.get("error") or result.stderr[-1000:]
                            )
                        },
                    )
                active_stage = None
                raise RuntimeError(
                    f"KrillinAI stage failed ({command[1]}): "
                    f"{response.get('error') or result.stderr[-1000:]}"
                )
            if is_render:
                report_stage("render", "succeeded", {"response": response})
        manifest_path = workdir / "krillinai_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return {
            "ok": True,
            "dry_run": False,
            "responses": responses,
            "manifest": str(manifest_path),
            "artifacts": self._collect_artifacts(workdir, manifest),
        }

    def _run_dubbing_stage(
        self,
        subtitle_path: Path,
        source_subtitle_path: Path,
        video_path: Path,
        source_speech_path: Path,
        workdir: Path,
        *,
        background_audio: Path | None,
        creator_id: str,
        stage_callback: LocalizationStageCallback | None,
        resource_guard: DubbingResourceGuard | None,
    ) -> dict[str, object]:
        resources = ExitStack()
        resource_acquired = False
        resource_reservation: Any = None
        runtime_retained = False

        def acquire_synthesis_resource() -> None:
            nonlocal resource_acquired, resource_reservation, runtime_retained
            if resource_guard is not None and not resource_acquired:
                resource_reservation = resources.enter_context(
                    resource_guard()
                )
                resource_acquired = True
                self._retain_voxcpm_runtime()
                runtime_retained = True
            acquire_active = getattr(
                resource_reservation, "acquire_active", None
            )
            if callable(acquire_active):
                acquire_active()

        def release_synthesis_resource() -> None:
            release_to_idle = getattr(
                resource_reservation, "release_to_idle", None
            )
            if callable(release_to_idle):
                release_to_idle()

        def wait_for_synthesis_resource() -> None:
            while True:
                try:
                    acquire_synthesis_resource()
                    return
                except Exception as exc:
                    retry_after = getattr(exc, "retry_after_seconds", None)
                    if retry_after is None:
                        raise
                    time.sleep(max(0.5, min(float(retry_after), 5.0)))

        try:
            return self.voxcpm_dubbing.run(
                subtitle_path,
                source_subtitle_path,
                video_path,
                source_speech_path,
                workdir,
                background_audio=background_audio,
                creator_id=creator_id,
                stage_callback=stage_callback,
                synthesis_resource_acquire=(
                    acquire_synthesis_resource
                    if resource_guard is not None
                    else None
                ),
                synthesis_resource_release=(
                    release_synthesis_resource
                    if resource_guard is not None
                    else None
                ),
                synthesis_resource_wait=(
                    wait_for_synthesis_resource
                    if resource_guard is not None
                    else None
                ),
            )
        finally:
            try:
                if runtime_retained:
                    self._release_voxcpm_runtime()
            finally:
                resources.close()

    def _retain_voxcpm_runtime(self) -> None:
        with self._voxcpm_runtime_users_guard:
            self._voxcpm_runtime_users += 1

    def _release_voxcpm_runtime(self) -> None:
        with self._voxcpm_runtime_users_guard:
            if self._voxcpm_runtime_users < 1:
                raise RuntimeError("VoxCPM runtime reference count underflow")
            self._voxcpm_runtime_users -= 1
            if self._voxcpm_runtime_users == 0:
                self.voxcpm_dubbing.release_runtime()

    def resolve_localization_route(
        self,
        source_url: str,
        *,
        override: dict[str, Any] | None = None,
        probe: bool = True,
    ) -> dict[str, Any]:
        if isinstance(override, dict) and override.get("mode"):
            return dict(override)
        if isinstance(override, dict):
            legacy = self._validated_native_localization(override)
            if legacy is not None:
                legacy["mode"] = "native_audio_official_subtitle"
                legacy["subtitle_source"] = "official"
                return legacy
        if not probe:
            return {"mode": "generated_localization", "evidence": "unprobed"}
        try:
            yt_dlp = self._yt_dlp_executable()
            if yt_dlp is None:
                raise FileNotFoundError("yt-dlp is not available")
            result = subprocess.run(
                [
                    yt_dlp,
                    *self._youtube_args(),
                    "--skip-download",
                    "--dump-single-json",
                    source_url,
                ],
                capture_output=True,
                text=True,
                timeout=300,
                env=self._subprocess_environment(),
            )
            if result.returncode != 0:
                raise RuntimeError(result.stderr[-1000:])
            return self.localization_route_from_info(json.loads(result.stdout))
        except (
            FileNotFoundError,
            RuntimeError,
            json.JSONDecodeError,
            subprocess.SubprocessError,
        ):
            return {"mode": "generated_localization", "evidence": "probe_failed"}

    def probe_native_localization(
        self, source_url: str
    ) -> dict[str, Any] | None:
        yt_dlp = self._yt_dlp_executable()
        if yt_dlp is None:
            raise FileNotFoundError("yt-dlp is not available")
        result = subprocess.run(
            [
                yt_dlp,
                *self._youtube_args(),
                "--skip-download",
                "--dump-single-json",
                source_url,
            ],
            capture_output=True,
            text=True,
            timeout=300,
            env=self._subprocess_environment(),
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"native localization probe failed: {result.stderr[-1000:]}"
            )
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "native localization probe returned invalid JSON"
            ) from exc
        return self.native_localization_from_info(payload)

    def run_native_localization(
        self,
        source_url: str,
        workdir: Path,
        localization: dict[str, Any],
        *,
        prepared_subtitle: Path | None = None,
        dry_run: bool = True,
        stage_callback: LocalizationStageCallback | None = None,
    ) -> dict[str, Any]:
        resolved = self._validated_native_localization(localization)
        if resolved is None:
            raise ValueError(
                "native localization requires target audio and subtitle languages"
            )
        if not resolved.get("audio_format_id") and not dry_run:
            try:
                detected = self.probe_native_localization(source_url)
            except (FileNotFoundError, RuntimeError, subprocess.SubprocessError):
                detected = None
            if detected:
                resolved = {**resolved, **detected}
        yt_dlp = self._yt_dlp_executable()
        if yt_dlp is None:
            raise FileNotFoundError("yt-dlp is not available")
        video_format = str(resolved.get("video_format_id") or "bv*")
        audio_format = str(
            resolved.get("audio_format_id")
            or f"ba[language^={self._language_prefix(self.settings.target_language)}]"
        )
        video_command = [
            yt_dlp,
            *self._youtube_args(),
            "-f",
            f"{video_format}+{audio_format}",
            "--merge-output-format",
            "mp4",
            "-o",
            str(workdir / "origin_video.%(ext)s"),
            source_url,
        ]
        subtitle_command = None
        if prepared_subtitle is None:
            subtitle_command = [
                yt_dlp,
                *self._youtube_args(),
                "--sleep-subtitles",
                "5",
                "--retries",
                "10",
                "--retry-sleep",
                "5",
                "--write-subs",
                "--sub-langs",
                str(resolved["subtitle_language"]),
                "--sub-format",
                "srt",
                "--skip-download",
                "-o",
                str(workdir / "native_target_subtitle.%(ext)s"),
                source_url,
            ]
        render_command = [
            str(self.settings.krillin_executable),
            "render-horizontal",
            "--workdir",
            str(workdir),
            "--video",
            str(workdir / "origin_video.mp4"),
            "--subtitle",
            str(workdir / "target_language_srt.srt"),
            "--dubbed",
        ]
        commands = [
            command
            for command in (video_command, subtitle_command, render_command)
            if command is not None
        ]
        if dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "localization_mode": "native_target",
                "native_localization": resolved,
                "commands": commands,
                "artifacts": {},
            }
        if not self.settings.krillin_executable.exists():
            raise FileNotFoundError(
                f"KrillinAI CLI not built: {self.settings.krillin_executable}"
            )
        workdir.mkdir(parents=True, exist_ok=True)
        prepared_native: Path | None = None
        if prepared_subtitle is not None:
            if not prepared_subtitle.is_file():
                raise FileNotFoundError(
                    f"prepared native subtitle is missing: {prepared_subtitle}"
                )
            prepared_native = workdir / "native_target_subtitle.asr.srt"
            if prepared_subtitle.resolve() != prepared_native.resolve():
                shutil.copyfile(prepared_subtitle, prepared_native)
        responses: list[dict[str, Any]] = []
        acquisitions = [(video_command, "native_audio")]
        if subtitle_command is not None:
            acquisitions.append((subtitle_command, "native_subtitle"))
        for command, label in acquisitions:
            if label == "native_audio" and (workdir / "origin_video.mp4").is_file():
                responses.append(
                    {
                        "ok": True,
                        "stage": label,
                        "prepared": True,
                        "path": str(workdir / "origin_video.mp4"),
                    }
                )
                continue
            if label == "native_subtitle" and any(
                workdir.glob("native_target_subtitle*.srt")
            ):
                responses.append(
                    {
                        "ok": True,
                        "stage": label,
                        "prepared": True,
                    }
                )
                continue
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=60 * 60,
                env=self._subprocess_environment(),
            )
            response = self._response(result)
            responses.append(response)
            if result.returncode != 0:
                raise RuntimeError(
                    f"{label} acquisition failed: {result.stderr[-1000:]}"
                )
        origin_video = workdir / "origin_video.mp4"
        if not origin_video.is_file():
            downloaded = sorted(
                workdir.glob("origin_video.*"),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
            if downloaded:
                downloaded[0].replace(origin_video)
        if not origin_video.is_file():
            raise FileNotFoundError("native audio download produced no video")
        if prepared_native is not None:
            native_subtitle = prepared_native
        else:
            subtitle_matches = sorted(
                workdir.glob("native_target_subtitle*.srt"),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
            if not subtitle_matches:
                raise FileNotFoundError(
                    "native subtitle download produced no target SRT"
                )
            native_subtitle = subtitle_matches[0]
        target_subtitle = workdir / "target_language_srt.srt"
        bilingual_subtitle = workdir / "bilingual_srt.srt"
        normalized_subtitle = normalize_srt_layout(
            native_subtitle.read_text(encoding="utf-8-sig")
        )
        if not normalized_subtitle.strip():
            raise ValueError("native subtitle layout normalization produced no cues")
        for subtitle_path in (
            native_subtitle,
            target_subtitle,
            bilingual_subtitle,
        ):
            self._write_text_if_changed(
                subtitle_path,
                normalized_subtitle,
            )
        if stage_callback:
            stage_callback(
                "render",
                "started",
                {"input": str(origin_video), "localization_mode": "native_target"},
            )
        rendered_video = workdir / "horizontal_dubbed.mp4"
        render_cached = self._render_cache_is_current(
            rendered_video,
            (origin_video, target_subtitle),
        )
        if render_cached:
            render_response = {
                "ok": True,
                "cached": True,
                "output": str(rendered_video),
            }
            render_result = None
        else:
            render_result = subprocess.run(
                render_command,
                cwd=self.settings.krillin_repo,
                capture_output=True,
                text=True,
                timeout=60 * 60,
                env=self._subprocess_environment(),
            )
            render_response = self._response(render_result)
        responses.append(render_response)
        if (
            render_result is not None
            and (
                render_result.returncode != 0
                or not render_response.get("ok", False)
            )
        ):
            if stage_callback:
                stage_callback(
                    "render",
                    "failed",
                    {"error": render_response.get("error") or render_result.stderr[-1000:]},
                )
            raise RuntimeError(
                "native localization render failed: "
                f"{render_response.get('error') or render_result.stderr[-1000:]}"
            )
        if stage_callback:
            stage_callback(
                "render",
                "succeeded",
                {
                    "response": render_response,
                    "localization_mode": "native_target",
                    "cached": render_cached,
                },
            )
        manifest_path = workdir / "krillinai_manifest.json"
        manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.is_file()
            else {}
        )
        artifacts = self._collect_artifacts(workdir, manifest)
        artifacts.update(
            {
                "native_audio_video": str(origin_video),
                "native_target_subtitle": str(native_subtitle),
                "target_subtitle": str(target_subtitle),
            }
        )
        return {
            "ok": True,
            "dry_run": False,
            "localization_mode": "native_target",
            "native_localization": resolved,
            "responses": responses,
            "manifest": str(manifest_path) if manifest_path.is_file() else "",
            "artifacts": artifacts,
        }

    @staticmethod
    def _write_text_if_changed(path: Path, content: str) -> bool:
        if path.is_file():
            try:
                if path.read_text(encoding="utf-8-sig") == content:
                    return False
            except OSError:
                pass
        path.write_text(content, encoding="utf-8")
        return True

    @staticmethod
    def _render_cache_is_current(
        output: Path,
        inputs: tuple[Path, ...],
    ) -> bool:
        if (
            not output.is_file()
            or output.stat().st_size <= 0
            or any(not path.is_file() for path in inputs)
        ):
            return False
        output_mtime = output.stat().st_mtime_ns
        return all(
            output_mtime >= path.stat().st_mtime_ns
            for path in inputs
        )

    def native_localization_from_info(
        self, payload: dict[str, Any]
    ) -> dict[str, Any] | None:
        route = self.localization_route_from_info(payload)
        if route["mode"] != "native_audio_official_subtitle":
            return None
        return route

    def localization_route_from_info(
        self, payload: dict[str, Any]
    ) -> dict[str, Any]:
        target_prefix = self._language_prefix(self.settings.target_language)
        audio_formats = [
            item
            for item in payload.get("formats", [])
            if item.get("acodec") not in {None, "none"}
            and self._language_prefix(str(item.get("language") or ""))
            == target_prefix
        ]
        selected_audio = None
        if audio_formats:
            audio_only = [
                item
                for item in audio_formats
                if item.get("vcodec") in {None, "none"}
            ]
            selected_audio = max(
                audio_only or audio_formats,
                key=lambda item: (
                    str(item.get("protocol") or "") == "https",
                    "-dashy" not in str(item.get("format_id") or ""),
                    str(item.get("ext") or "") == "m4a",
                    str(item.get("acodec") or "").startswith("mp4a"),
                    float(item.get("abr") or 0),
                    float(item.get("tbr") or 0),
                ),
            )
        official_matches = [
            language
            for language in (payload.get("subtitles") or {})
            if self._language_prefix(language) == target_prefix
        ]
        automatic_matches = [
            language
            for language in (payload.get("automatic_captions") or {})
            if self._language_prefix(language) == target_prefix
        ]
        subtitle_language = (
            self._preferred_language(official_matches)
            if official_matches
            else ""
        )
        video_formats = [
            item
            for item in payload.get("formats", [])
            if item.get("vcodec") not in {None, "none"}
            and item.get("acodec") in {None, "none"}
        ]
        selected_video = (
            max(
                video_formats,
                key=lambda item: (
                    str(item.get("protocol") or "") == "https",
                    "-dashy" not in str(item.get("format_id") or ""),
                    str(item.get("ext") or "") == "mp4",
                    str(item.get("vcodec") or "").startswith("avc1"),
                    int(item.get("height") or 0),
                    float(item.get("tbr") or 0),
                ),
            )
            if video_formats
            else None
        )
        common = {
            "video_format_id": (
                str(selected_video.get("format_id") or "")
                if selected_video
                else ""
            ),
            "evidence": "yt_dlp",
        }
        if selected_audio and subtitle_language:
            return {
                **common,
                "mode": "native_audio_official_subtitle",
                "audio_language": str(selected_audio.get("language") or ""),
                "subtitle_language": subtitle_language,
                "subtitle_source": "official",
                "audio_format_id": str(selected_audio.get("format_id") or ""),
            }
        if selected_audio:
            route = {
                **common,
                "mode": "native_audio_asr_subtitle",
                "audio_language": str(selected_audio.get("language") or ""),
                "audio_format_id": str(selected_audio.get("format_id") or ""),
            }
            if automatic_matches:
                route["ignored_automatic_subtitle_language"] = (
                    self._preferred_language(automatic_matches)
                )
            return route
        if subtitle_language:
            return {
                **common,
                "mode": "official_subtitle_dubbing",
                "subtitle_language": subtitle_language,
                "subtitle_source": "official",
            }
        return {
            **common,
            "mode": "generated_localization",
        }

    def _validated_native_localization(
        self, value: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        if not isinstance(value, dict):
            return None
        target_prefix = self._language_prefix(self.settings.target_language)
        audio_language = str(value.get("audio_language") or "")
        subtitle_language = str(value.get("subtitle_language") or "")
        mode = str(value.get("mode") or "native_audio_official_subtitle")
        if mode == "native_audio_asr_subtitle" and not subtitle_language:
            subtitle_language = self.settings.target_language
        if (
            self._language_prefix(audio_language) != target_prefix
            or self._language_prefix(subtitle_language) != target_prefix
        ):
            return None
        return {
            **value,
            "mode": mode,
            "audio_language": audio_language,
            "subtitle_language": subtitle_language,
            "subtitle_source": str(value.get("subtitle_source") or "automatic"),
            "evidence": str(value.get("evidence") or "configured"),
        }

    def acquire_native_audio_video(
        self,
        source_url: str,
        workdir: Path,
        localization: dict[str, Any],
    ) -> Path:
        resolved = self._validated_native_localization(localization)
        if resolved is None:
            raise ValueError("native audio acquisition requires target audio")
        yt_dlp = self._yt_dlp_executable()
        if yt_dlp is None:
            raise FileNotFoundError("yt-dlp is not available")
        workdir.mkdir(parents=True, exist_ok=True)
        native_video = workdir / "native_audio_video.mp4"
        origin_video = workdir / "origin_video.mp4"
        if native_video.is_file():
            if (
                not origin_video.is_file()
                or origin_video.stat().st_size != native_video.stat().st_size
            ):
                shutil.copyfile(native_video, origin_video)
            return native_video
        video_format = str(resolved.get("video_format_id") or "bv*")
        audio_format = str(
            resolved.get("audio_format_id")
            or f"ba[language^={self._language_prefix(self.settings.target_language)}]"
        )
        result = subprocess.run(
            [
                yt_dlp,
                *self._youtube_args(),
                "-f",
                f"{video_format}+{audio_format}",
                "--merge-output-format",
                "mp4",
                "-o",
                str(workdir / "native_audio_video.%(ext)s"),
                source_url,
            ],
            capture_output=True,
            text=True,
            timeout=60 * 60,
            env=self._subprocess_environment(),
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"native audio acquisition failed: {result.stderr[-1000:]}"
            )
        downloaded = sorted(
            workdir.glob("native_audio_video.*"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if not native_video.is_file() and downloaded:
            downloaded[0].replace(native_video)
        if not native_video.is_file():
            raise FileNotFoundError("native audio acquisition produced no video")
        shutil.copyfile(native_video, origin_video)
        return native_video

    @staticmethod
    def _language_prefix(value: str) -> str:
        return value.strip().casefold().replace("_", "-").split("-", 1)[0]

    @staticmethod
    def _preferred_language(languages: list[str]) -> str:
        return sorted(
            languages,
            key=lambda language: (
                "hans" not in language.casefold(),
                "cn" not in language.casefold(),
                len(language),
            ),
        )[0]

    def _prepare_contextual_caption(
        self,
        source_url: str,
        workdir: Path,
        prepared_subtitle: Path,
    ) -> dict[str, Any]:
        if not prepared_subtitle.exists():
            raise FileNotFoundError(
                f"prepared subtitle does not exist: {prepared_subtitle}"
            )
        workdir.mkdir(parents=True, exist_ok=True)
        target_srt = workdir / "target_language_srt.srt"
        bilingual_srt = workdir / "bilingual_srt.srt"
        origin_video = self._download_origin_video(source_url, workdir)
        prepared_cues = parse_srt(
            prepared_subtitle.read_text(encoding="utf-8-sig")
        )
        all_prepared_ids = [cue.index for cue in prepared_cues]
        semantic_sentences = None
        media_duration_ms = (
            self.voxcpm_dubbing.assembler.video_duration_ms(origin_video)
        )
        comparison = workdir.parent / "subtitle-comparison"
        source_path = self._source_subtitle_path(workdir)
        source_cues = parse_srt(
            source_path.read_text(encoding="utf-8-sig")
        )
        in_media_source = self._trim_cues_to_media_semantic_boundary(
            source_cues,
            media_duration_ms,
        )
        eligible_ids = {cue.index for cue in in_media_source}
        prepared_cues = [
            cue for cue in prepared_cues if cue.index in eligible_ids
        ]
        prepared_ids = {cue.index for cue in prepared_cues}
        in_media_source = [
            cue for cue in in_media_source if cue.index in prepared_ids
        ]
        semantic_sentences = self._load_semantic_sentence_map(
            comparison,
            all_prepared_ids,
            prepared_ids,
        )
        (comparison / "english_in_media.en.srt").write_text(
            format_srt(in_media_source, preserve_indices=True),
            encoding="utf-8",
        )
        master_script = workdir / "chinese_master_script.json"
        write_chinese_master_script(
            prepared_cues,
            master_script,
            semantic_sentences=semantic_sentences,
        )
        frozen_cues = load_chinese_master_script(master_script)
        target_srt.write_text(
            format_srt(frozen_cues, preserve_indices=True),
            encoding="utf-8",
        )
        shutil.copyfile(target_srt, bilingual_srt)
        return {
            "ok": True,
            "stage": "subtitle",
            "caption_source": "minimax_full_context",
            "translation_prepared": True,
            "outputs": {
                "target_srt": str(target_srt),
                "chinese_master_script": str(master_script),
                "origin_video": str(origin_video),
            },
        }

    def download_official_subtitle(
        self,
        source_url: str,
        language: str,
        workdir: Path,
        *,
        stem: str,
    ) -> Path:
        yt_dlp = self._yt_dlp_executable()
        if yt_dlp is None:
            raise FileNotFoundError("yt-dlp is not available")
        workdir.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(
            [
                yt_dlp,
                *self._youtube_args(),
                "--write-subs",
                "--sub-langs",
                language,
                "--sub-format",
                "srt",
                "--skip-download",
                "-o",
                str(workdir / f"{stem}.%(ext)s"),
                source_url,
            ],
            capture_output=True,
            text=True,
            timeout=300,
            env=self._subprocess_environment(),
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"official subtitle download failed: {result.stderr[-1000:]}"
            )
        matches = sorted(
            workdir.glob(f"{stem}*.srt"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if not matches:
            raise FileNotFoundError(
                f"official subtitle download produced no {language} SRT"
            )
        return matches[0]

    @classmethod
    def source_caption_from_info(cls, payload: dict[str, Any]) -> dict[str, Any]:
        """Select the video's native caption track, never a translated track."""

        def clean_languages(value: Any) -> list[str]:
            if not isinstance(value, dict):
                return []
            return [
                str(language).strip()
                for language in value
                if str(language).strip()
                and str(language).strip().casefold() != "live_chat"
            ]

        source_language = str(payload.get("language") or "").strip()
        source_base = cls._language_prefix(source_language)
        target_base = cls._language_prefix(
            str(payload.get("target_language") or "zh")
        )
        official = clean_languages(payload.get("subtitles"))
        automatic = clean_languages(payload.get("automatic_captions"))

        def eligible(languages: list[str]) -> list[str]:
            return [
                language
                for language in languages
                if cls._language_prefix(language) != target_base
            ]

        official = eligible(official)
        automatic = eligible(automatic)
        preferred = []
        if source_language:
            preferred.extend(
                [
                    source_language,
                    f"{source_language}-orig",
                    source_base,
                    f"{source_base}-orig",
                ]
            )
        preferred = list(dict.fromkeys(item for item in preferred if item))

        official_match = next(
            (language for language in preferred if language in official),
            None,
        )
        if official_match is None and len(official) == 1:
            official_match = official[0]
        if official_match is not None:
            return {
                "protocol": cls.SOURCE_CAPTION_PROTOCOL,
                "source_language": source_language or official_match,
                "caption_language": official_match,
                "caption_kind": "official",
                "available_official": official,
                "available_automatic_original": [
                    language
                    for language in automatic
                    if language.casefold().endswith("-orig")
                ],
            }

        automatic_preferred = [
            language
            for language in preferred
            if language.casefold().endswith("-orig")
        ] + [
            language
            for language in preferred
            if not language.casefold().endswith("-orig")
        ]
        automatic_match = next(
            (
                language
                for language in automatic_preferred
                if language in automatic
            ),
            None,
        )
        original_tracks = [
            language
            for language in automatic
            if language.casefold().endswith("-orig")
        ]
        if automatic_match is None and len(original_tracks) == 1:
            automatic_match = original_tracks[0]
        if automatic_match is None:
            raise SourceCaptionUnavailableError(
                "YouTube exposes no identifiable native-language subtitle track",
                source_language=source_language,
            )
        return {
            "protocol": cls.SOURCE_CAPTION_PROTOCOL,
            "source_language": source_language or automatic_match,
            "caption_language": automatic_match,
            "caption_kind": "automatic",
            "available_official": official,
            "available_automatic_original": original_tracks,
        }

    def _source_caption_plan(
        self,
        source_url: str,
        workdir: Path,
        *,
        stem: str,
    ) -> dict[str, Any]:
        plan_path = workdir / f"{stem}.source-caption-plan.json"
        if plan_path.is_file():
            try:
                cached = json.loads(plan_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                cached = {}
            if (
                cached.get("protocol") == self.SOURCE_CAPTION_PROTOCOL
                and cached.get("source_url") == source_url
                and cached.get("caption_language")
            ):
                return cached
        yt_dlp = self._yt_dlp_executable()
        if yt_dlp is None:
            raise FileNotFoundError("yt-dlp is not available")
        result = subprocess.run(
            [
                yt_dlp,
                *self._youtube_args(),
                "--skip-download",
                "--dump-single-json",
                source_url,
            ],
            capture_output=True,
            text=True,
            timeout=300,
            env=self._subprocess_environment(),
        )
        if result.returncode != 0:
            message = f"source subtitle inventory failed: {result.stderr[-1000:]}"
            if "429" in result.stderr or "Too Many Requests" in result.stderr:
                raise YouTubeSubtitleBackpressureError(message)
            raise RuntimeError(message)
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "source subtitle inventory returned invalid JSON"
            ) from exc
        payload["target_language"] = self.settings.target_language
        plan = {
            **self.source_caption_from_info(payload),
            "source_url": source_url,
        }
        plan_path.write_text(
            json.dumps(plan, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return plan

    def download_source_subtitle(
        self,
        source_url: str,
        workdir: Path,
        *,
        stem: str = "english_source",
    ) -> tuple[Path, str]:
        workdir.mkdir(parents=True, exist_ok=True)
        existing = sorted(
            workdir.glob(f"{stem}*.srt"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if existing:
            return existing[0], "cached"
        plan = self._source_caption_plan(source_url, workdir, stem=stem)
        language = str(plan["caption_language"])
        kind = str(plan["caption_kind"])
        if kind == "official":
            try:
                path = self.download_official_subtitle(
                    source_url, language, workdir, stem=stem
                )
            except RuntimeError as exc:
                message = str(exc)
                if "429" in message or "Too Many Requests" in message:
                    raise YouTubeSubtitleBackpressureError(message) from exc
                raise
            return path, f"youtube_official_{language}"

        yt_dlp = self._yt_dlp_executable()
        if yt_dlp is None:
            raise FileNotFoundError("yt-dlp is not available")
        result = subprocess.run(
            [
                yt_dlp,
                *self._youtube_args(),
                "--write-auto-subs",
                "--sub-langs",
                language,
                "--sub-format",
                "srt",
                "--skip-download",
                "-o",
                str(workdir / f"{stem}.%(ext)s"),
                source_url,
            ],
            capture_output=True,
            text=True,
            timeout=300,
            env=self._subprocess_environment(),
        )
        if result.returncode != 0:
            message = (
                f"automatic {language} source subtitle download failed: "
                f"{result.stderr[-1000:]}"
            )
            if "429" in result.stderr or "Too Many Requests" in result.stderr:
                raise YouTubeSubtitleBackpressureError(message)
            raise RuntimeError(message)
        matches = sorted(
            workdir.glob(f"{stem}*.srt"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if not matches:
            raise FileNotFoundError(
                f"YouTube produced no {language} source-language SRT"
            )
        return matches[0], f"youtube_auto_{language}"

    def download_english_subtitle(
        self,
        source_url: str,
        workdir: Path,
        *,
        stem: str = "english_source",
    ) -> tuple[Path, str]:
        """Compatibility alias for native-language source caption retrieval."""

        return self.download_source_subtitle(
            source_url,
            workdir,
            stem=stem,
        )

    def _origin_video_lock(self, workdir: Path) -> threading.Lock:
        key = (workdir / "origin_video.mp4").resolve()
        with self._origin_video_locks_guard:
            return self._origin_video_locks.setdefault(key, threading.Lock())

    def _download_origin_video(self, source_url: str, workdir: Path) -> Path:
        origin_video = workdir / "origin_video.mp4"
        if origin_video.exists():
            return origin_video
        with self._origin_video_lock(workdir):
            # Subtitle preparation and audio separation intentionally run in
            # parallel, but they consume the same source media. Recheck after
            # acquiring the candidate-scoped lock so only one yt-dlp process
            # owns its .part files and every consumer shares the final artifact.
            if origin_video.exists():
                return origin_video
            yt_dlp = self._yt_dlp_executable()
            if yt_dlp is None:
                raise FileNotFoundError("yt-dlp is not available")
            video_result = subprocess.run(
                [
                    yt_dlp,
                    *self._youtube_args(),
                    "-f",
                    self.ORIGIN_VIDEO_FORMAT,
                    "--merge-output-format",
                    "mp4",
                    "-o",
                    str(workdir / "origin_video.%(ext)s"),
                    source_url,
                ],
                capture_output=True,
                text=True,
                timeout=60 * 60,
                env=self._subprocess_environment(),
            )
            if video_result.returncode != 0:
                raise RuntimeError(
                    f"source video download failed: {video_result.stderr[-1000:]}"
                )
            downloaded = sorted(
                workdir.glob("origin_video.*"),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
            if not origin_video.exists() and downloaded:
                downloaded[0].replace(origin_video)
            if not origin_video.exists():
                raise FileNotFoundError(
                    "video download produced no origin_video.mp4"
                )
            return origin_video

    def ensure_origin_video(self, source_url: str, workdir: Path) -> Path:
        return self._download_origin_video(source_url, workdir)

    @staticmethod
    def _yt_dlp_executable() -> str | None:
        discovered = shutil.which("yt-dlp")
        if discovered:
            return discovered
        executable_name = "yt-dlp.exe" if sys.platform == "win32" else "yt-dlp"
        candidates = [
            Path(sys.executable).resolve().parent / executable_name,
            (
                Path(site.getuserbase())
                / f"Python{sys.version_info.major}{sys.version_info.minor}"
                / "Scripts"
                / executable_name
            ),
        ]
        for candidate in candidates:
            try:
                if candidate.is_file():
                    return str(candidate)
            except OSError:
                continue
        return None

    def _youtube_args(self) -> list[str]:
        node = shutil.which("node")
        runtime = f"node:{node}" if node else "node"
        return [
            "--js-runtimes",
            runtime,
            "--remote-components",
            "ejs:github",
            "--retries",
            "10",
            "--fragment-retries",
            "10",
            "--extractor-retries",
            "10",
            "--retry-sleep",
            "http:exp=1:20",
            "--retry-sleep",
            "extractor:exp=1:20",
            "--http-chunk-size",
            "10M",
            "--extractor-args",
            "youtube:player_client=web_embedded;formats=duplicate",
        ]

    @staticmethod
    def _load_semantic_sentence_map(
        comparison: Path,
        all_cue_ids: list[int],
        eligible_ids: set[int],
    ) -> list[dict[str, int]] | None:
        plan_path = comparison / "semantic_batches" / "global_plan.json"
        if not plan_path.is_file():
            return None
        try:
            stored = json.loads(plan_path.read_text(encoding="utf-8"))
            raw = (stored.get("plan") or {}).get("semantic_sentences")
        except (OSError, json.JSONDecodeError, AttributeError) as exc:
            raise ValueError(
                f"cannot read subtitle semantic sentence map: {exc}"
            ) from exc
        if not isinstance(raw, list) or not raw:
            raise ValueError(
                "subtitle global plan omitted semantic sentence boundaries"
            )
        position_by_id = {
            cue_id: position for position, cue_id in enumerate(all_cue_ids)
        }
        clipped: list[dict[str, int]] = []
        for item in raw:
            try:
                start = position_by_id[int(item["start_id"])]
                end = position_by_id[int(item["end_id"])]
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    "subtitle semantic sentence map contains unknown cue ids"
                ) from exc
            kept = [
                cue_id
                for cue_id in all_cue_ids[start : end + 1]
                if cue_id in eligible_ids
            ]
            if kept:
                clipped.append(
                    {"start_id": kept[0], "end_id": kept[-1]}
                )
        flattened = [
            cue_id
            for item in clipped
            for cue_id in all_cue_ids[
                position_by_id[item["start_id"]]
                : position_by_id[item["end_id"]] + 1
            ]
            if cue_id in eligible_ids
        ]
        expected = [
            cue_id for cue_id in all_cue_ids if cue_id in eligible_ids
        ]
        if flattened != expected:
            raise ValueError(
                "subtitle semantic sentence map does not cover media cues"
            )
        return clipped

    def prepare_in_media_source_subtitle(
        self,
        source_url: str,
        comparison_dir: Path,
        source_path: Path,
    ) -> Path:
        output = comparison_dir / "english_in_media.en.srt"
        source_cues = parse_srt(source_path.read_text(encoding="utf-8-sig"))
        if output.is_file():
            prepared_cues = parse_srt(output.read_text(encoding="utf-8-sig"))
            source_prefix = source_cues[: len(prepared_cues)]
            if prepared_cues and len(source_prefix) == len(prepared_cues) and all(
                prepared.index == source.index
                and prepared.start_ms == source.start_ms
                and prepared.end_ms <= source.end_ms
                and prepared.text == source.text
                for prepared, source in zip(
                    prepared_cues, source_prefix, strict=True
                )
            ):
                return output
        localization_dir = comparison_dir.parent / "localization"
        origin_video = self.ensure_origin_video(
            source_url,
            localization_dir,
        )
        duration_ms = self.voxcpm_dubbing.assembler.video_duration_ms(
            origin_video
        )
        in_media = self._trim_cues_to_media_semantic_boundary(
            source_cues,
            duration_ms,
        )
        output.write_text(
            format_srt(in_media, preserve_indices=True),
            encoding="utf-8",
        )
        return output

    @staticmethod
    def _trim_cues_to_media_semantic_boundary(
        cues: list[SubtitleCue],
        media_duration_ms: int,
    ) -> list[SubtitleCue]:
        return [
            SubtitleCue(
                index=cue.index,
                start_ms=cue.start_ms,
                end_ms=min(cue.end_ms, media_duration_ms),
                text=cue.text,
            )
            for cue in cues
            if cue.start_ms < media_duration_ms
        ]

    @property
    def active_tts_protocol(self) -> str:
        return VOXCPM_REFERENCE_PROTOCOL

    @staticmethod
    def _source_subtitle_path(workdir: Path) -> Path:
        comparison = workdir.parent / "subtitle-comparison"
        spoken_in_media = comparison / "english_spoken_in_media.en.srt"
        if spoken_in_media.is_file():
            return spoken_in_media
        in_media = comparison / "english_in_media.en.srt"
        if in_media.is_file():
            return in_media
        preferred = comparison / "english_official.en.srt"
        if preferred.is_file():
            return preferred
        candidates = sorted(comparison.glob("english*.srt"))
        if candidates:
            return candidates[0]
        raise FileNotFoundError(
            "VoxCPM requires a source-language subtitle with matching cue IDs "
            f"under {comparison}"
        )

    @staticmethod
    def _response(result: subprocess.CompletedProcess[str]) -> dict[str, Any]:
        lines = [line for line in result.stdout.splitlines() if line.strip()]
        if not lines:
            return {"ok": result.returncode == 0, "stderr": result.stderr}
        try:
            return json.loads(lines[-1])
        except json.JSONDecodeError:
            return {"ok": result.returncode == 0, "stdout": result.stdout, "stderr": result.stderr}

    @staticmethod
    def _collect_artifacts(workdir: Path, manifest: dict[str, Any]) -> dict[str, str]:
        names = {
            "origin_video": "origin_video.mp4",
            "target_subtitle": "target_language_srt.srt",
            "bilingual_subtitle": "bilingual_srt.srt",
            "tts_audio": "tts_final_audio.wav",
            "dubbed_video": "video_with_tts.mp4",
            "final_video": "horizontal_dubbed.mp4",
            "background_audio": "audio_separation/background_preserved.wav",
            "removed_speech": "audio_separation/speech_removed.wav",
            "source_audio_analysis": "source_audio_analysis.json",
            "chinese_master_script": "chinese_master_script.json",
            "semantic_speech_plan": "semantic_speech_plan.json",
            "spoken_text_plan": "spoken_text_plan.json",
            "voxcpm_sentence_plan": "voxcpm_sentence_plan.json",
            "voxcpm_validation": "voxcpm_validation.json",
            "dubbing_subtitle": "dubbing_subtitle.srt",
            "dubbing_run_receipt": "dubbing_run_receipt.json",
            "audio_separation_receipt": (
                "audio_separation/audio_separator_receipt.json"
            ),
        }
        artifacts: dict[str, str] = {}
        flattened = json.dumps(manifest, ensure_ascii=False)
        for kind, filename in names.items():
            path = workdir / filename
            if path.exists():
                artifacts[kind] = str(path)
            elif filename in flattened:
                artifacts[kind] = filename
        if "final_video" not in artifacts and "dubbed_video" in artifacts:
            artifacts["final_video"] = artifacts["dubbed_video"]
        for receipt_name in ("dubbing_run_receipt.json",):
            receipt_path = workdir / receipt_name
            if receipt_path.is_file():
                artifacts["tts_receipt"] = str(receipt_path)
                break
        return artifacts

    def _subprocess_environment(self) -> dict[str, str]:
        environment = os.environ.copy()
        if self.settings.minimax_api_key:
            environment["MINIMAX_API_KEY"] = self.settings.minimax_api_key
        runtime_paths = [
            Path(sys.executable).resolve().parent,
            self.settings.work_dir / "audio_separator_runtime" / "bin",
        ]
        user_scripts = (
            Path(site.getuserbase())
            / f"Python{sys.version_info.major}{sys.version_info.minor}"
            / "Scripts"
        )
        try:
            if user_scripts.is_dir():
                runtime_paths.append(user_scripts)
        except OSError:
            pass
        environment["PATH"] = os.pathsep.join(
            [*(str(path) for path in runtime_paths), environment.get("PATH", "")]
        )
        return environment
