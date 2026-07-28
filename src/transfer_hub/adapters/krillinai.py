from __future__ import annotations

import json
import os
import shutil
import site
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

from ..config import Settings
from .audio_cpp import AudioCppTTSAdapter
from .audio_separator import AudioSeparatorAdapter
from .minimax_tts import MiniMaxTTSAdapter


LocalizationStageCallback = Callable[[str, str, dict[str, Any]], None]


class KrillinAIAdapter:
    ORIGIN_VIDEO_FORMAT = (
        "bv*[vcodec^=avc1][ext=mp4]+ba[acodec^=mp4a]/"
        "bv*[vcodec^=avc1]+ba/"
        "b[ext=mp4][vcodec^=avc1]/"
        "bv*+ba/b"
    )

    def __init__(self, settings: Settings):
        self.settings = settings
        self.audio_cpp = AudioCppTTSAdapter(settings)
        self.minimax_tts = MiniMaxTTSAdapter(settings)
        self.audio_separator = AudioSeparatorAdapter(settings)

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
        if self._uses_minimax_tts:
            tts = [
                "minimax-http",
                "tts",
                "--model",
                self.settings.minimax_tts_model,
                "--voice",
                self.settings.minimax_tts_voice_id,
                "--input-srt",
                str(workdir / "target_language_srt.srt"),
            ]
        elif self._uses_audio_cpp:
            tts = [
                "audio.cpp-http",
                "tts",
                "--base-url",
                self.settings.audio_cpp_base_url,
                "--model",
                self.settings.audio_cpp_model,
                "--input-srt",
                str(workdir / "target_language_srt.srt"),
                "--voice-ref",
                str(self.settings.audio_cpp_voice_ref),
            ]
        else:
            tts = [
                executable,
                "tts",
                "--workdir",
                str(workdir),
                "--input-srt",
                str(workdir / "target_language_srt.srt"),
                "--line-mode",
                "target-only",
                "--video",
                str(workdir / "origin_video.mp4"),
                "--voice",
                self.settings.tts_voice,
            ]
        render = [
            executable,
            "render-horizontal",
            "--workdir",
            str(workdir),
            "--video",
            str(workdir / "video_with_tts.mp4"),
            "--subtitle",
            str(workdir / "target_language_srt.srt"),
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
        stage_callback: LocalizationStageCallback | None = None,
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
        if self.settings.audio_separator_enabled and not (
            self._uses_minimax_tts or self._uses_audio_cpp
        ):
            raise ValueError(
                "audio separation requires MiniMax TTS or audio.cpp TTS mixing"
            )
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
            if index == tts_index and (
                self._uses_minimax_tts or self._uses_audio_cpp
            ):
                try:
                    adapter = (
                        self.minimax_tts
                        if self._uses_minimax_tts
                        else self.audio_cpp
                    )
                    response = adapter.dub_srt(
                        workdir / "target_language_srt.srt",
                        workdir / "origin_video.mp4",
                        workdir,
                        background_audio=prepared_background,
                        stage_callback=report_stage,
                    )
                except Exception as exc:
                    if active_stage and stage_callback:
                        stage_callback(
                            active_stage,
                            "failed",
                            {"error": f"{type(exc).__name__}: {exc}"},
                        )
                    active_stage = None
                    raise RuntimeError(
                        f"{self.settings.tts_provider} stage failed: {exc}"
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
        if prepared_subtitle.resolve() != target_srt.resolve():
            shutil.copyfile(prepared_subtitle, target_srt)
        shutil.copyfile(target_srt, bilingual_srt)
        origin_video = self._download_origin_video(source_url, workdir)
        return {
            "ok": True,
            "stage": "subtitle",
            "caption_source": "minimax_full_context",
            "translation_prepared": True,
            "outputs": {
                "target_srt": str(target_srt),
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

    def download_english_subtitle(
        self,
        source_url: str,
        workdir: Path,
        *,
        stem: str = "english_source",
    ) -> tuple[Path, str]:
        existing = sorted(
            workdir.glob(f"{stem}*.srt"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if existing:
            return existing[0], "cached"
        try:
            return (
                self.download_official_subtitle(
                    source_url, "en", workdir, stem=stem
                ),
                "youtube_official_en",
            )
        except (FileNotFoundError, RuntimeError):
            yt_dlp = self._yt_dlp_executable()
            if yt_dlp is None:
                raise FileNotFoundError("yt-dlp is not available")
            result = subprocess.run(
                [
                    yt_dlp,
                    "--write-auto-subs",
                    "--sub-langs",
                    "en",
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
                    f"automatic English subtitle download failed: "
                    f"{result.stderr[-1000:]}"
                )
            matches = sorted(
                workdir.glob(f"{stem}*.srt"),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
            if not matches:
                raise FileNotFoundError(
                    "YouTube produced no official or automatic English SRT"
                )
            return matches[0], "youtube_auto_en"

    def _download_origin_video(self, source_url: str, workdir: Path) -> Path:
        origin_video = workdir / "origin_video.mp4"
        if origin_video.exists():
            return origin_video
        yt_dlp = self._yt_dlp_executable()
        if yt_dlp is None:
            raise FileNotFoundError("yt-dlp is not available")
        video_result = subprocess.run(
            [
                yt_dlp,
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
            raise FileNotFoundError("video download produced no origin_video.mp4")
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

    @property
    def _uses_audio_cpp(self) -> bool:
        return self.settings.tts_provider.casefold() in {
            "index-tts2",
            "indextts2",
            "audio.cpp",
            "audio-cpp",
        }

    @property
    def _uses_minimax_tts(self) -> bool:
        return self.settings.tts_provider.casefold() in {
            "minimax",
            "minimax-tts",
            "speech-2.8",
        }

    @property
    def active_tts_protocol(self) -> str:
        if self._uses_minimax_tts:
            return self.minimax_tts.dubbing_protocol
        if self._uses_audio_cpp:
            return self.audio_cpp.dubbing_protocol
        return "krillinai-line-mode-v1"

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
        for receipt_name in (
            "minimax_tts_receipt.json",
            "index_tts2_receipt.json",
        ):
            receipt_path = workdir / receipt_name
            if receipt_path.is_file():
                artifacts["tts_receipt"] = str(receipt_path)
                break
        chunk_plan = workdir / "dubbing_chunk_plan.json"
        if chunk_plan.is_file():
            artifacts["tts_chunk_plan"] = str(chunk_plan)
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
