from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from transfer_hub.core.localization import (
    ArtifactManifest,
    LocalizationQualityRejected,
    LocalizationResult,
)
MediaProbe = Callable[[Path], Mapping[str, Any]]
_REQUIRED_ARTIFACTS = frozenset(
    {"final_video", "target_subtitle", "engine_receipt"}
)
_YOUTOME_REQUIRED_MODULE_SLOTS = frozenset(
    {
        "source-input",
        "subtitle-translation",
        "semantic-segmentation",
        "audio-separation",
        "dubbing",
        "render",
    }
)
_TIMING = re.compile(
    r"^(?P<start>\d{2,}:\d{2}:\d{2},\d{3})\s+-->\s+"
    r"(?P<end>\d{2,}:\d{2}:\d{2},\d{3})$"
)


@dataclass(frozen=True, slots=True)
class LocalizationQualityReport:
    passed: bool
    engine_id: str
    engine_version: str
    checks: Mapping[str, bool]
    evidence: Mapping[str, Any]


class NativeLocalizationQualityChecker:
    """Validate native-route evidence without changing produced artifacts."""

    def validate(
        self,
        result: LocalizationResult,
        artifacts: Mapping[str, ArtifactManifest],
    ) -> Mapping[str, Any]:
        route = result.route.strip()
        if not route:
            LocalizationQualityGate._reject(
                "native quality evidence has no localization route"
            )
        validation = artifacts.get("voxcpm_validation")
        if validation is not None:
            try:
                payload = json.loads(
                    validation.path.read_text(encoding="utf-8")
                )
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                LocalizationQualityGate._reject(
                    f"invalid native dubbing validation: {exc}"
                )
            if not isinstance(payload, dict):
                LocalizationQualityGate._reject(
                    "invalid native dubbing validation payload"
                )
            passed = payload.get("passed")
            if passed is None:
                passed = payload.get("ok")
            if passed is False:
                LocalizationQualityGate._reject(
                    "native VoxCPM validation did not pass"
                )
        return {
            "route": route,
            "voxcpm_validation_present": validation is not None,
            "native_target_audio": route.startswith("native_"),
        }

class YouDubLocalizationQualityChecker:
    """Require the verified manifest and recoverable external task receipt."""

    def validate(
        self,
        result: LocalizationResult,
        _artifacts: Mapping[str, ArtifactManifest],
    ) -> Mapping[str, Any]:
        if result.quality_evidence.get("manifest_verified") is not True:
            LocalizationQualityGate._reject(
                "YouDub artifact manifest was not verified"
            )
        external_task_id = str(
            result.receipt.get("external_task_id") or ""
        ).strip()
        if not external_task_id:
            LocalizationQualityGate._reject(
                "YouDub receipt has no external task id"
            )
        if result.receipt.get("cancellation_mode") != "cooperative":
            LocalizationQualityGate._reject(
                "YouDub receipt has no cancellation contract"
            )
        return {
            "manifest_verified": True,
            "external_task_recorded": True,
            "cancellation_mode": "cooperative",
        }


class YoutomeLocalizationQualityChecker:
    """Validate the common native evidence and frozen YouToMe module lock."""

    def __init__(self) -> None:
        self._native = NativeLocalizationQualityChecker()

    def validate(
        self,
        result: LocalizationResult,
        artifacts: Mapping[str, ArtifactManifest],
    ) -> Mapping[str, Any]:
        evidence = dict(self._native.validate(result, artifacts))
        metadata = result.receipt.get("engine_metadata")
        if not isinstance(metadata, Mapping):
            LocalizationQualityGate._reject(
                "YouToMe receipt has no engine metadata"
            )
        module_lock = metadata.get("module_lock")
        if not isinstance(module_lock, Mapping):
            LocalizationQualityGate._reject(
                "YouToMe receipt has no frozen module lock"
            )
        bindings = module_lock.get("bindings")
        if not isinstance(bindings, list):
            LocalizationQualityGate._reject(
                "YouToMe module lock has no bindings"
            )
        slots = {
            str(item.get("slot") or "")
            for item in bindings
            if isinstance(item, Mapping)
        }
        if slots != _YOUTOME_REQUIRED_MODULE_SLOTS:
            LocalizationQualityGate._reject(
                "YouToMe module lock does not cover the required slots"
            )
        encoded = json.dumps(
            module_lock,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        actual_fingerprint = hashlib.sha256(encoded).hexdigest()
        if metadata.get("module_lock_fingerprint") != actual_fingerprint:
            LocalizationQualityGate._reject(
                "YouToMe module lock fingerprint mismatch"
            )
        evidence.update(
            {
                "module_lock_verified": True,
                "module_lock_fingerprint": actual_fingerprint,
                "module_slots": sorted(slots),
            }
        )
        return evidence


class LocalizationQualityGate:
    """Read-only structural gate shared by all localization engines."""

    MODULE_ID = "quality.localization"
    MODULE_VERSION = "1.0.0"
    INTERFACE_ID = "localization-quality-gate"
    INTERFACE_VERSION = "1.0.0"

    def __init__(
        self,
        *,
        media_probe: MediaProbe | None = None,
        allowed_root: Path | None = None,
        engine_checkers: Mapping[str, Any] | None = None,
    ) -> None:
        self._media_probe = media_probe or self._ffprobe
        self._allowed_root = (
            allowed_root.resolve() if allowed_root is not None else None
        )
        self._engine_checkers = {
            "native": NativeLocalizationQualityChecker(),
            "youtome": YoutomeLocalizationQualityChecker(),
            "youdub": YouDubLocalizationQualityChecker(),
            **dict(engine_checkers or {}),
        }

    def validate(self, result: LocalizationResult) -> LocalizationQualityReport:
        checks: dict[str, bool] = {}
        artifacts: dict[str, ArtifactManifest] = {}
        for artifact in result.artifacts:
            if artifact.kind in artifacts:
                self._reject(f"duplicate artifact kind: {artifact.kind}")
            artifacts[artifact.kind] = artifact

        missing = _REQUIRED_ARTIFACTS - artifacts.keys()
        if missing:
            self._reject(
                "missing required artifact: " + ", ".join(sorted(missing))
            )
        checks["required_artifacts"] = True

        for artifact in artifacts.values():
            self._validate_path(artifact)
            actual_hash = self._file_sha256(artifact.path)
            if actual_hash.lower() != artifact.sha256.lower():
                self._reject(f"sha256 mismatch for artifact: {artifact.kind}")
        checks["artifact_integrity"] = True

        subtitle = artifacts["target_subtitle"].path
        try:
            subtitle_text = subtitle.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            self._reject(f"invalid SRT encoding: {exc}")
        cue_count = self._validate_srt(subtitle_text)
        checks["subtitle_structure"] = True

        receipt_path = artifacts["engine_receipt"].path
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            self._reject(f"invalid engine receipt: {exc}")
        if not isinstance(receipt, dict):
            self._reject("invalid engine receipt: root must be an object")
        if receipt.get("engine_id") != result.engine_id:
            self._reject("invalid engine receipt: engine_id mismatch")
        if receipt.get("engine_version") != result.engine_version:
            self._reject("invalid engine receipt: engine_version mismatch")
        if receipt.get("status") != "succeeded":
            self._reject("invalid engine receipt: status is not succeeded")
        checks["engine_receipt"] = True

        final_video = artifacts["final_video"].path
        try:
            media = dict(self._media_probe(final_video))
        except Exception as exc:
            self._reject(f"media probe failed: {type(exc).__name__}: {exc}")
        if (
            media.get("video_stream") is not True
            or media.get("audio_stream") is not True
            or not self._positive_number(media.get("duration_seconds"))
        ):
            self._reject(
                "media probe rejected final video: "
                "video, audio and positive duration are required"
            )
        checks["media_streams"] = True

        engine_evidence: Mapping[str, Any] = {}
        checker = self._engine_checkers.get(result.engine_id)
        if checker is not None:
            engine_evidence = dict(checker.validate(result, artifacts))
            checks["engine_specific"] = True

        return LocalizationQualityReport(
            passed=True,
            engine_id=result.engine_id,
            engine_version=result.engine_version,
            checks=checks,
            evidence={
                "subtitle_cue_count": cue_count,
                "duration_seconds": float(media["duration_seconds"]),
                "artifact_count": len(artifacts),
                "engine_specific": engine_evidence,
            },
        )

    def _validate_path(self, artifact: ArtifactManifest) -> None:
        path = artifact.path
        if not path.is_absolute():
            self._reject(f"artifact path must be absolute: {artifact.kind}")
        resolved = path.resolve()
        if self._allowed_root is not None and not resolved.is_relative_to(
            self._allowed_root
        ):
            self._reject(f"artifact path is outside allowed root: {artifact.kind}")
        if not path.is_file():
            self._reject(f"artifact is not a regular file: {artifact.kind}")
        try:
            if path.stat().st_size <= 0:
                self._reject(f"artifact is empty: {artifact.kind}")
        except OSError as exc:
            self._reject(f"artifact cannot be inspected: {artifact.kind}: {exc}")

    @classmethod
    def _validate_srt(cls, value: str) -> int:
        normalized = value.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not normalized:
            cls._reject("invalid SRT: subtitle is empty")
        blocks = re.split(r"\n[ \t]*\n", normalized)
        previous_index = 0
        previous_start = -1
        for block in blocks:
            lines = [line.rstrip() for line in block.splitlines()]
            if len(lines) < 3:
                cls._reject("invalid SRT: cue requires index, timing and text")
            try:
                cue_index = int(lines[0].strip())
            except ValueError:
                cls._reject("invalid SRT: cue index is not an integer")
            if cue_index <= previous_index:
                cls._reject("invalid SRT: cue indices must increase")
            timing = _TIMING.fullmatch(lines[1].strip())
            if timing is None:
                cls._reject("invalid SRT: malformed cue timing")
            start = cls._timestamp_ms(timing.group("start"))
            end = cls._timestamp_ms(timing.group("end"))
            if start < previous_start or end <= start:
                cls._reject("invalid SRT: non-monotonic or empty cue timing")
            if not any(line.strip() for line in lines[2:]):
                cls._reject("invalid SRT: cue text is empty")
            previous_index = cue_index
            previous_start = start
        return len(blocks)

    @staticmethod
    def _timestamp_ms(value: str) -> int:
        hours, minutes, seconds_millis = value.split(":")
        seconds, millis = seconds_millis.split(",")
        minute_value = int(minutes)
        second_value = int(seconds)
        if minute_value > 59 or second_value > 59:
            LocalizationQualityGate._reject(
                "invalid SRT: timestamp component out of range"
            )
        return (
            int(hours) * 3_600_000
            + minute_value * 60_000
            + second_value * 1_000
            + int(millis)
        )

    @staticmethod
    def _positive_number(value: Any) -> bool:
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and value > 0
        )

    @staticmethod
    def _file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _ffprobe(path: Path) -> Mapping[str, Any]:
        executable = shutil.which("ffprobe")
        if executable is None:
            raise FileNotFoundError("ffprobe is required for media validation")
        completed = subprocess.run(
            [
                executable,
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=codec_type",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr[-1000:])
        payload = json.loads(completed.stdout)
        streams = payload.get("streams")
        if not isinstance(streams, list):
            streams = []
        stream_types = {
            str(stream.get("codec_type"))
            for stream in streams
            if isinstance(stream, Mapping)
        }
        duration = (payload.get("format") or {}).get("duration")
        try:
            duration_value = float(duration)
        except (TypeError, ValueError):
            duration_value = 0.0
        return {
            "video_stream": "video" in stream_types,
            "audio_stream": "audio" in stream_types,
            "duration_seconds": duration_value,
        }

    @staticmethod
    def _reject(reason: str) -> None:
        raise LocalizationQualityRejected(reason)
