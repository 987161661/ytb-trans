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
from transfer_hub.dubbing.contracts import (
    PROTOCOL,
    SOURCE_CONTENT_PLAN_VERSION,
)


MediaProbe = Callable[[Path], Mapping[str, Any]]
_REQUIRED_ARTIFACTS = frozenset(
    {"final_video", "target_subtitle", "engine_receipt"}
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
        validation = artifacts.get("dubbing_validation")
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
                    "native Dubbing V2 validation did not pass"
                )
        content_evidence: dict[str, Any] = {}
        # VoxCPM records its own sentence-level preservation evidence.  It does
        # not emit the legacy source-content-plan files, so applying that gate
        # after a valid VoxCPM run would reject an otherwise complete manifest.
        if (
            result.engine_version.endswith(SOURCE_CONTENT_PLAN_VERSION)
            and "voxcpm_sentence_plan" not in artifacts
        ):
            content_evidence = self._validate_source_content_plan(artifacts)
        return {
            "route": route,
            "dubbing_validation_present": validation is not None,
            "native_target_audio": route.startswith("native_"),
            **content_evidence,
        }

    @staticmethod
    def _validate_source_content_plan(
        artifacts: Mapping[str, ArtifactManifest],
    ) -> dict[str, Any]:
        required = (
            "source_audio_analysis",
            "source_content_plan",
            "dubbing_run_receipt",
        )
        missing = [kind for kind in required if kind not in artifacts]
        if missing:
            LocalizationQualityGate._reject(
                "native source-content plan is missing artifacts: "
                + ", ".join(missing)
            )
        try:
            analysis = json.loads(
                artifacts["source_audio_analysis"].path.read_text(
                    encoding="utf-8"
                )
            )
            plan = json.loads(
                artifacts["source_content_plan"].path.read_text(
                    encoding="utf-8"
                )
            )
            receipt = json.loads(
                artifacts["dubbing_run_receipt"].path.read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            LocalizationQualityGate._reject(
                f"invalid native source-content evidence: {exc}"
            )
        if (
            not isinstance(analysis, dict)
            or not isinstance(plan, dict)
            or not isinstance(receipt, dict)
        ):
            LocalizationQualityGate._reject(
                "invalid native source-content evidence payload"
            )
        if (
            plan.get("protocol") != PROTOCOL
            or plan.get("version") != SOURCE_CONTENT_PLAN_VERSION
            or plan.get("source_audio_sha256")
            != analysis.get("audio_sha256")
        ):
            LocalizationQualityGate._reject(
                "native source-content plan does not match source analysis"
            )
        if int(plan.get("unassigned_vocal_duration_ms") or 0) != 0:
            LocalizationQualityGate._reject(
                "native source-content plan has unassigned vocal content"
            )
        dispositions = plan.get("dispositions")
        if not isinstance(dispositions, list):
            LocalizationQualityGate._reject(
                "native source-content plan has invalid dispositions"
            )
        preserve_spans = 0
        preserve_duration_ms = 0
        translated_duration_ms = 0
        for item in dispositions:
            if not isinstance(item, dict):
                LocalizationQualityGate._reject(
                    "native source-content plan has invalid disposition"
                )
            action = item.get("action")
            start_ms = int(item.get("start_ms") or 0)
            end_ms = int(item.get("end_ms") or 0)
            if action not in {"preserve", "translate"} or end_ms <= start_ms:
                LocalizationQualityGate._reject(
                    "native source-content plan has invalid disposition"
                )
            if action == "preserve":
                preserve_spans += 1
                preserve_duration_ms += end_ms - start_ms
            else:
                translated_duration_ms += end_ms - start_ms
        if (
            preserve_duration_ms
            != int(plan.get("preserved_duration_ms") or 0)
            or translated_duration_ms
            != int(plan.get("translated_duration_ms") or 0)
        ):
            LocalizationQualityGate._reject(
                "native source-content plan duration accounting failed"
            )
        summary = receipt.get("source_content_plan") or {}
        assembly = receipt.get("assembly") or {}
        if (
            summary.get("version") != SOURCE_CONTENT_PLAN_VERSION
            or summary.get("input_hash") != plan.get("input_hash")
            or int(summary.get("preserved_duration_ms") or 0)
            != preserve_duration_ms
            or int(summary.get("translated_duration_ms") or 0)
            != translated_duration_ms
            or int(summary.get("unassigned_vocal_duration_ms") or 0) != 0
        ):
            LocalizationQualityGate._reject(
                "native source-content receipt does not match its plan"
            )
        if (
            int(assembly.get("preserved_source_spans") or 0)
            != preserve_spans
            or abs(
                int(assembly.get("preserved_source_duration_ms") or 0)
                - preserve_duration_ms
            )
            > max(preserve_spans, 1)
        ):
            LocalizationQualityGate._reject(
                "native source-content plan was not fully mixed"
            )
        return {
            "source_content_plan_version": SOURCE_CONTENT_PLAN_VERSION,
            "preserved_vocal_spans": preserve_spans,
            "preserved_vocal_duration_ms": preserve_duration_ms,
            "unassigned_vocal_duration_ms": 0,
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


class LocalizationQualityGate:
    """Read-only structural gate shared by all localization engines."""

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
