from __future__ import annotations

import shutil
import sys
import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import Settings
from .dubbing.contracts import PROTOCOL
from .dubbing.voxcpm import VOXCPM_REFERENCE_PROTOCOL
from .adapters.audio_separator import AudioSeparatorAdapter
from .adapters.social_upload import SocialAutoUploadAdapter


@dataclass(frozen=True)
class ReadinessCheck:
    name: str
    status: str
    detail: str
    remediation: str = ""
    required_for: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "detail": self.detail,
            "remediation": self.remediation,
            "required_for": list(self.required_for),
        }


class RuntimeReadiness:
    """Summarize local dependencies from safe, precomputed service probes."""

    def __init__(self, settings: Settings):
        self.settings = settings

    def inspect(
        self,
        radar_status: dict[str, Any] | None = None,
        audio_tts_status: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        checks = [
            self._youtube(),
            self._minimax(),
            self._cover(),
            self._krillin(),
            self._publisher(),
            self._bilibili_account(),
            self._trend_radar(radar_status or {}),
            self._worker_storage(),
            self._audio_separator(),
            self._tool("yt-dlp", "YouTube fallback download/discovery"),
            self._tool("ffmpeg", "video rendering"),
        ]
        if self._uses_voxcpm:
            status = audio_tts_status or {}
            checks.extend(
                (
                    self._voxcpm(status.get("voxcpm") or status),
                    self._dubbing_analysis(status.get("analysis") or {}),
                )
            )
        elif self._uses_dubbing_v2:
            status = audio_tts_status or {}
            checks.extend(
                (
                    self._minimax_tts(status.get("primary") or status),
                    self._audio_cpp(status.get("fallback") or {}),
                    self._dubbing_analysis(status.get("analysis") or {}),
                )
            )
        else:
            checks.append(self._unsupported_dubbing_protocol())
        counts = {
            status: sum(check.status == status for check in checks)
            for status in ("ready", "degraded", "blocked")
        }
        if counts["blocked"]:
            overall = "blocked"
        elif counts["degraded"]:
            overall = "degraded"
        else:
            overall = "ready"
        return {
            "overall": overall,
            "counts": counts,
            "live_publish_ready": all(
                check.status == "ready"
                for check in checks
                if "live_publish" in check.required_for
            ),
            "checks": [check.to_dict() for check in checks],
        }

    def _youtube(self) -> ReadinessCheck:
        if self.settings.youtube_api_key:
            return ReadinessCheck(
                "youtube_api",
                "ready",
                "YouTube Data API credential is configured.",
                required_for=("topic_discovery",),
            )
        return ReadinessCheck(
            "youtube_api",
            "blocked",
            "YouTube Data API credential is not configured.",
            "Configure YOUTUBE_DATA_API_KEY or store the key with the credential command.",
            ("topic_discovery",),
        )

    def _minimax(self) -> ReadinessCheck:
        if not self.settings.minimax_enabled:
            return ReadinessCheck(
                "minimax_m3",
                "degraded",
                "MiniMax intelligence is disabled; template preprocessing still works.",
                "Set minimax.enabled=true to enable agent preprocessing.",
                ("agent_preprocess",),
            )
        if not self.settings.minimax_api_key:
            return ReadinessCheck(
                "minimax_m3",
                "blocked",
                f"{self.settings.minimax_model} is enabled but has no credential.",
                "Store the MiniMax Token Plan credential in the OS credential store.",
                ("agent_preprocess",),
            )
        if self.settings.minimax_model != "MiniMax-M3":
            return ReadinessCheck(
                "minimax_m3",
                "blocked",
                f"Configured model is {self.settings.minimax_model}, not MiniMax-M3.",
                "Set minimax.model to MiniMax-M3.",
                ("agent_preprocess",),
            )
        return ReadinessCheck(
            "minimax_m3",
            "ready",
            "MiniMax-M3 Token Plan credential is configured.",
            required_for=("agent_preprocess",),
        )

    def _krillin(self) -> ReadinessCheck:
        executable = self.settings.krillin_executable
        if executable.is_file():
            return ReadinessCheck(
                "krillinai",
                "ready",
                f"KrillinAI CLI is available at {executable}.",
                required_for=("localize", "live_publish"),
            )
        repo_detail = (
            "source checkout is present"
            if self.settings.krillin_repo.is_dir()
            else "source checkout is missing"
        )
        return ReadinessCheck(
            "krillinai",
            "blocked",
            f"KrillinAI CLI is not built ({repo_detail}).",
            "Build components/KrillinAI and point krillinai.executable to the CLI.",
            ("localize", "live_publish"),
        )

    def _cover(self) -> ReadinessCheck:
        if not self.settings.cover_ai_enabled:
            return ReadinessCheck(
                "cover_generation",
                "degraded",
                "AI cover localization is disabled; only the template renderer is available.",
                "Enable cover.ai_enabled and start the configured local ComfyUI instance.",
                ("agent_preprocess",),
            )
        if not self.settings.minimax_api_key:
            return ReadinessCheck(
                "cover_generation",
                "blocked",
                "AI cover localization requires MiniMax visual understanding.",
                "Configure the MiniMax Token Plan credential.",
                ("agent_preprocess", "live_publish"),
            )
        from .adapters.comfyui_cover import ComfyUICoverClient

        local = ComfyUICoverClient(
            base_url=self.settings.cover_comfyui_url,
            timeout_seconds=self.settings.cover_comfyui_timeout_seconds,
            unet=self.settings.cover_comfyui_unet,
            clip=self.settings.cover_comfyui_clip,
            vae=self.settings.cover_comfyui_vae,
            steps=self.settings.cover_comfyui_steps,
        ).status()
        if not local["ready"]:
            return ReadinessCheck(
                "cover_generation",
                "blocked",
                "AI cover localization requires the configured local ComfyUI instance.",
                f"Start the configured ComfyUI instance at {self.settings.cover_comfyui_url}.",
                ("agent_preprocess", "live_publish"),
            )
        return ReadinessCheck(
            "cover_generation",
            "ready",
            "MiniMax typography design, local Flux clean plate, and deterministic Chinese rendering are ready.",
            required_for=("agent_preprocess", "live_publish"),
        )

    def _publisher(self) -> ReadinessCheck:
        cli = self.settings.social_repo / "sau_cli.py"
        if not cli.is_file():
            return ReadinessCheck(
                "social_auto_upload",
                "blocked",
                "social-auto-upload CLI is missing.",
                "Install the component under components/social-auto-upload.",
                ("live_publish",),
            )
        publisher = SocialAutoUploadAdapter(self.settings).status()
        if not publisher["runtime_ready"]:
            runtime_error = publisher.get("runtime_error", "")
            inaccessible = runtime_error.startswith(
                ("PermissionError:", "OSError:")
            )
            return ReadinessCheck(
                "social_auto_upload",
                "blocked",
                (
                    "social-auto-upload is present but the biliup runtime "
                    f"could not be inspected ({runtime_error})."
                    if inaccessible
                    else "social-auto-upload is present but the biliup runtime is missing."
                ),
                (
                    "Make the configured biliup executable readable by the worker."
                    if inaccessible
                    else "Run scripts/bootstrap.ps1 to install the pinned biliup runtime."
                ),
                ("live_publish",),
            )
        status = "ready" if self.settings.publish_enabled else "degraded"
        detail = (
            f"biliup runtime is ready ({publisher['runtime']})."
            if self.settings.publish_enabled
            else "biliup and social-auto-upload are ready; live publishing is intentionally disabled."
        )
        return ReadinessCheck(
            "social_auto_upload",
            status,
            detail,
            "" if self.settings.publish_enabled else "Set app.publish_enabled=true only after a manual dry-run review.",
            ("live_publish",),
        )

    def _bilibili_account(self) -> ReadinessCheck:
        publisher = SocialAutoUploadAdapter(self.settings).status()
        if publisher["session_ready"]:
            return ReadinessCheck(
                "bilibili_account",
                "ready",
                f"Bilibili account session exists for '{self.settings.bilibili_account}'.",
                required_for=("live_publish",),
            )
        return ReadinessCheck(
            "bilibili_account",
            "blocked",
            f"No valid Bilibili session exists for '{self.settings.bilibili_account}'.",
            "Open 账号配置 in the dashboard and scan the Bilibili login QR code.",
            ("live_publish",),
        )

    def _trend_radar(self, status: dict[str, Any]) -> ReadinessCheck:
        state = str(status.get("state") or "").casefold()
        available = bool(status.get("available") or status.get("connected")) or state == "ready"
        if available:
            source = (
                status.get("selected_input")
                or status.get("database")
                or status.get("source")
                or "external output"
            )
            return ReadinessCheck(
                "trend_radar",
                "ready",
                f"TrendRadar output is available from {source}.",
                required_for=("advanced_radar",),
            )
        diagnostics = status.get("diagnostics") or []
        detail = str(
            status.get("detail")
            or status.get("reason")
            or (diagnostics[0] if diagnostics else "")
            or "No TrendRadar output was found."
        )
        return ReadinessCheck(
            "trend_radar",
            "degraded",
            detail,
            "Install/run TrendRadar or continue with the built-in YouTube topic radar.",
            ("advanced_radar",),
        )

    def _worker_storage(self) -> ReadinessCheck:
        database = self.settings.database
        parent = database.parent
        if not parent.exists():
            return ReadinessCheck(
                "task_storage",
                "blocked",
                f"Database directory does not exist: {parent}.",
                "Run transfer-hub init before starting workers.",
                ("task_worker",),
            )
        return ReadinessCheck(
            "task_storage",
            "ready",
            f"SQLite task storage is available at {database}.",
            required_for=("task_worker",),
        )

    def _audio_separator(self) -> ReadinessCheck:
        status = AudioSeparatorAdapter(self.settings).status()
        if not status["enabled"]:
            return ReadinessCheck(
                "audio_separator",
                "blocked",
                "BS-RoFormer audio separation is disabled.",
                "Set audio_separator.enabled=true; production localization "
                "does not bypass this stage.",
                ("localize", "live_publish"),
            )
        missing = [
            label
            for label, ready in (
                ("isolated Python runtime", status["runtime_ready"]),
                ("stage script", status["script_ready"]),
                ("verified model manifest", status["models_ready"]),
            )
            if not ready
        ]
        if missing:
            return ReadinessCheck(
                "audio_separator",
                "blocked",
                "BS-RoFormer is missing: " + ", ".join(missing) + ".",
                "Run run-audio-separator-bs-roformer.cmd and complete the "
                "verified model setup.",
                ("localize", "live_publish"),
            )
        return ReadinessCheck(
            "audio_separator",
            "ready",
            f"BS-RoFormer preset '{status['preset']}' is verified.",
            required_for=("localize", "live_publish"),
        )

    def _audio_cpp(self, status: dict[str, Any]) -> ReadinessCheck:
        missing_refs = [
            value
            for value in self.settings.dubbing_local_voice_refs
            if not Path(value).is_file()
        ]
        if missing_refs:
            return ReadinessCheck(
                "indextts2_fallback",
                "blocked",
                "Synthetic IndexTTS2 references are missing: "
                + ", ".join(missing_refs)
                + ".",
                "Run D:/LocalToolset/audio/runtime/"
                "provision-synthetic-voices.ps1.",
                ("localize", "live_publish"),
            )
        if status.get("available"):
            return ReadinessCheck(
                "indextts2_fallback",
                "ready",
                "IndexTTS2 fallback is serving model "
                f"'{self.settings.audio_cpp_model}' with four synthetic voices.",
                required_for=("localize", "live_publish"),
            )
        models = ", ".join(status.get("models") or [])
        detail = (
            f"audio.cpp is online but model '{self.settings.audio_cpp_model}' is not registered"
            + (f" (available: {models})." if models else ".")
            if status.get("available")
            else "audio.cpp IndexTTS2 service is not reachable."
        )
        return ReadinessCheck(
            "indextts2_fallback",
            "blocked",
            detail,
            "Start D:/LocalToolset/audio/runtime/start-index-tts2.ps1, "
            "then restart the worker.",
            ("localize", "live_publish"),
        )

    def _voxcpm(self, status: dict[str, Any]) -> ReadinessCheck:
        if (
            status.get("status") == "ok"
            and status.get("protocol") == VOXCPM_REFERENCE_PROTOCOL
        ):
            return ReadinessCheck(
                "voxcpm",
                "ready",
                "Local VoxCPM reference-aligned synthesis is ready.",
                required_for=("localize", "live_publish"),
            )
        detail = str(
            status.get("error")
            or "the local VoxCPM service is not reachable"
        )
        return ReadinessCheck(
            "voxcpm",
            "blocked",
            f"VoxCPM synthesis is unavailable: {detail}.",
            f"Start the configured VoxCPM service at {self.settings.voxcpm_base_url}.",
            ("localize", "live_publish"),
        )

    def _minimax_tts(self, status: dict[str, Any]) -> ReadinessCheck:
        if not self.settings.minimax_api_key:
            return ReadinessCheck(
                "minimax_tts",
                "blocked",
                "MiniMax TTS is selected but no Token Plan credential is configured.",
                "Store the China Token Plan key in the OS credential manager.",
                ("localize", "live_publish"),
            )
        if status.get("available") and status.get("model_available"):
            return ReadinessCheck(
                "minimax_tts",
                "ready",
                f"MiniMax TTS model '{self.settings.minimax_tts_model}' is configured.",
                required_for=("localize", "live_publish"),
            )
        return ReadinessCheck(
            "minimax_tts",
            "blocked",
            "MiniMax TTS configuration is incomplete.",
            "Check the MiniMax region, Token Plan credential, model, and voice ID.",
            ("localize", "live_publish"),
        )

    def _dubbing_analysis(self, status: dict[str, Any]) -> ReadinessCheck:
        if (
            status.get("status") == "ok"
            and status.get("protocol")
            == PROTOCOL
            and not status.get("missing")
        ):
            return ReadinessCheck(
                "dubbing_analysis_v2",
                "ready",
                "Loopback diarization, prosody and speech validation are ready.",
                required_for=("localize", "live_publish"),
            )
        detail = str(
            status.get("error")
            or ", ".join(str(value) for value in status.get("missing") or ())
            or "analysis service is not reachable"
        )
        return ReadinessCheck(
            "dubbing_analysis_v2",
            "blocked",
            f"Dubbing V2 local analysis is unavailable: {detail}.",
            "Start D:/LocalToolset/audio/runtime/start-analysis.ps1 "
            "after installing all analysis models.",
            ("localize", "live_publish"),
        )

    @property
    def _uses_dubbing_v2(self) -> bool:
        return self.settings.dubbing_protocol == PROTOCOL

    @property
    def _uses_voxcpm(self) -> bool:
        return self.settings.dubbing_protocol == VOXCPM_REFERENCE_PROTOCOL

    def _unsupported_dubbing_protocol(self) -> ReadinessCheck:
        return ReadinessCheck(
            "dubbing_protocol",
            "blocked",
            f"Unsupported dubbing protocol: {self.settings.dubbing_protocol}.",
            "Select the configured VoxCPM or speaker-aware dubbing protocol.",
            ("localize", "live_publish"),
        )

    def _tool(self, command: str, purpose: str) -> ReadinessCheck:
        path = shutil.which(command)
        if not path and command == "ffmpeg":
            shared = (
                self.settings.work_dir
                / "audio_separator_runtime"
                / "bin"
                / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")
            )
            try:
                if shared.is_file():
                    path = str(shared)
            except OSError:
                pass
        if not path and command == "yt-dlp" and importlib.util.find_spec("yt_dlp"):
            path = f"{sys.executable} -m yt_dlp"
        if path:
            return ReadinessCheck(
                f"tool_{command}",
                "ready",
                f"{command} is available at {path}.",
                required_for=("localize",),
            )
        return ReadinessCheck(
            f"tool_{command}",
            "degraded",
            f"{command} was not found on PATH ({purpose}).",
            f"Install {command} and restart the worker process.",
            ("localize",),
        )
