from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from ..config import Settings


STAGE_VERSION = "bs-roformer-instrumental-clean-v1"


class AudioSeparationError(RuntimeError):
    def __init__(self, message: str, receipt: dict[str, Any] | None = None):
        super().__init__(message)
        self.receipt = receipt or {}


class AudioSeparatorAdapter:
    """Run the pinned CUDA separator in its isolated Python environment."""

    def __init__(self, settings: Settings):
        self.settings = settings

    def plan(
        self,
        input_video: Path,
        output_dir: Path,
        *,
        input_hash: str | None = None,
    ) -> list[str]:
        command = [
            str(self.settings.audio_separator_python),
            str(self.settings.audio_separator_script),
            "--input",
            str(input_video),
            "--output-dir",
            str(output_dir),
            "--model-dir",
            str(self.settings.audio_separator_model_dir),
            "--preset",
            self.settings.audio_separator_preset,
        ]
        if input_hash:
            command.extend(
                [
                    "--stage-version",
                    STAGE_VERSION,
                    "--input-hash",
                    input_hash,
                ]
            )
        command.append("--full")
        return command

    def input_hash(self, input_video: Path) -> str:
        payload = {
            "stage_version": STAGE_VERSION,
            "input_sha256": self._file_sha256(input_video),
            "preset": self.settings.audio_separator_preset,
            "model_manifest_sha256": self._file_sha256(
                self.settings.audio_separator_model_dir
                / "audio_separator_model_manifest.json"
            ),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def separate(self, input_video: Path, output_dir: Path) -> dict[str, Any]:
        input_video = input_video.resolve()
        output_dir = output_dir.resolve()
        receipt_path = output_dir / "audio_separator_receipt.json"
        input_hash = self.input_hash(input_video)
        cached = self._cached_receipt(receipt_path, input_hash)
        if cached is not None:
            return {
                **cached,
                "cache_hit": True,
                "command": self.plan(
                    input_video, output_dir, input_hash=input_hash
                ),
            }

        command = self.plan(input_video, output_dir, input_hash=input_hash)
        output_dir.mkdir(parents=True, exist_ok=True)
        environment = os.environ.copy()
        environment["TRANSFER_HUB_AUDIO_SEPARATOR_INPUT_HASH"] = input_hash
        environment["TRANSFER_HUB_AUDIO_SEPARATOR_STAGE_VERSION"] = STAGE_VERSION
        try:
            completed = subprocess.run(
                command,
                cwd=self.settings.root,
                capture_output=True,
                text=True,
                timeout=self.settings.audio_separator_timeout_seconds,
                env=environment,
            )
        except subprocess.TimeoutExpired as exc:
            raise AudioSeparationError(
                "audio separation timed out",
                {
                    "status": "failed",
                    "error": {
                        "category": "timeout",
                        "message": (
                            f"exceeded {self.settings.audio_separator_timeout_seconds}s"
                        ),
                    },
                },
            ) from exc

        receipt = self._read_receipt(receipt_path)
        if completed.returncode or receipt.get("status") != "completed":
            error = receipt.get("error") or {}
            category = error.get("category") or "subprocess_failed"
            message = error.get("message") or completed.stderr[-1500:].strip()
            raise AudioSeparationError(
                f"audio separation failed ({category}): {message}",
                receipt,
            )
        validated = self._validate_receipt(receipt, input_hash)
        return {
            **validated,
            "cache_hit": False,
            "command": command,
            "stdout_tail": completed.stdout[-1000:],
        }

    def status(self) -> dict[str, Any]:
        manifest_path = (
            self.settings.audio_separator_model_dir
            / "audio_separator_model_manifest.json"
        )
        manifest = self._read_receipt(manifest_path)
        return {
            "enabled": self.settings.audio_separator_enabled,
            "stage_version": STAGE_VERSION,
            "python": str(self.settings.audio_separator_python),
            "script": str(self.settings.audio_separator_script),
            "model_dir": str(self.settings.audio_separator_model_dir),
            "preset": self.settings.audio_separator_preset,
            "runtime_ready": self.settings.audio_separator_python.is_file(),
            "script_ready": self.settings.audio_separator_script.is_file(),
            "models_ready": manifest.get("status") == "completed",
        }

    def _cached_receipt(
        self, receipt_path: Path, input_hash: str
    ) -> dict[str, Any] | None:
        receipt = self._read_receipt(receipt_path)
        if receipt.get("status") != "completed":
            return None
        try:
            return self._validate_receipt(receipt, input_hash)
        except (FileNotFoundError, RuntimeError, ValueError):
            return None

    @staticmethod
    def _read_receipt(path: Path) -> dict[str, Any]:
        if not path.is_file():
            return {}
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}

    @staticmethod
    def _validate_receipt(
        receipt: dict[str, Any], input_hash: str
    ) -> dict[str, Any]:
        if receipt.get("stage_version") != STAGE_VERSION:
            raise RuntimeError("audio separation stage version changed")
        if receipt.get("input_hash") != input_hash:
            raise RuntimeError("audio separation input hash changed")
        outputs = receipt.get("outputs") or {}
        for key in ("background_preserved", "speech_removed"):
            item = outputs.get(key) or {}
            path = Path(str(item.get("path") or ""))
            if not path.is_file() or path.stat().st_size < 44:
                raise FileNotFoundError(f"missing audio separation output: {key}")
            if float(item.get("duration_seconds") or 0) <= 0:
                raise RuntimeError(f"invalid audio separation duration: {key}")
        return receipt

    @staticmethod
    def _file_sha256(path: Path) -> str:
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
