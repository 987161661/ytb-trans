from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..dubbing.subtitles import parse_srt, subtitle_overlap_count
from ..models import CandidateState, utc_now
from ..repositories import ArtifactReceiptRepository, CandidateCreatorRepository
from ..runtime.module_catalog import InternalModuleCatalog


ArtifactValidator = Callable[[dict[str, str]], dict[str, Any]]
RequiredArtifacts = Callable[[dict[str, str]], tuple[str, ...]]


class LocalizationQualityApplication:
    """Own the deterministic quality decision and its recoverable receipt."""

    MODULE_ID = "quality.localization"
    MODULE_VERSION = "1.0.0"
    INTERFACE_ID = "localization-quality-gate"
    INTERFACE_VERSION = "1.0.0"

    def __init__(
        self,
        *,
        candidates: CandidateCreatorRepository,
        artifacts: ArtifactReceiptRepository,
        module_catalog: InternalModuleCatalog,
        required_artifacts: RequiredArtifacts,
        validate_bypass: ArtifactValidator,
        validate_dubbing: ArtifactValidator,
    ) -> None:
        self._candidates = candidates
        self._artifacts = artifacts
        self._module_catalog = module_catalog
        self._required_artifacts = required_artifacts
        self._validate_bypass = validate_bypass
        self._validate_dubbing = validate_dubbing

    def evaluate(self, candidate_id: str) -> dict[str, Any]:
        """Validate one frozen localization projection without modifying media."""

        self._module_catalog.assert_compatible((self.MODULE_ID,))
        candidate = self._candidates.candidate(candidate_id)
        self._require_approved(candidate)
        artifacts = self._artifacts.artifact_paths(candidate_id)
        required = self._required_artifacts(artifacts)
        missing = [
            kind
            for kind in required
            if kind not in artifacts or not Path(artifacts[kind]).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                "quality gate missing artifacts: " + ", ".join(missing)
            )
        empty = [
            kind
            for kind in required
            if Path(artifacts[kind]).stat().st_size == 0
        ]
        if empty:
            raise ValueError(
                "quality gate found empty artifacts: " + ", ".join(empty)
            )
        if "localization_bypass_receipt" in required:
            dubbing_evidence = self._validate_bypass(artifacts)
        elif "dubbing_run_receipt" in required:
            dubbing_evidence = self._validate_dubbing(artifacts)
        else:
            dubbing_evidence = {
                "mode": "native_target",
                "dubbing_bypassed": True,
            }
        subtitle_layout = self._validate_native_subtitle(artifacts, required)
        started = utc_now()
        result: dict[str, Any] = {
            "ok": True,
            "module": {
                "id": self.MODULE_ID,
                "version": self.MODULE_VERSION,
                "interface": self.INTERFACE_ID,
                "interface_version": self.INTERFACE_VERSION,
            },
            "required_artifacts": list(required),
            "sizes": {
                kind: Path(artifacts[kind]).stat().st_size for kind in required
            },
            "dubbing_evidence": dubbing_evidence,
        }
        if subtitle_layout is not None:
            result["subtitle_layout"] = subtitle_layout
        input_hash = self.input_hash(candidate_id, artifacts, required)
        self._artifacts.record_receipt(
            candidate_id,
            "quality_gate",
            "succeeded",
            input_hash,
            result,
            started,
        )
        return result

    def cached(self, candidate_id: str) -> dict[str, Any] | None:
        self._module_catalog.assert_compatible((self.MODULE_ID,))
        artifacts = self._artifacts.artifact_paths(candidate_id)
        required = self._required_artifacts(artifacts)
        if any(
            kind not in artifacts
            or not Path(artifacts[kind]).is_file()
            or Path(artifacts[kind]).stat().st_size == 0
            for kind in required
        ):
            return None
        receipt = self._artifacts.latest_stage_result(
            candidate_id, "quality_gate", status="succeeded"
        )
        if receipt is None:
            return None
        try:
            current_input_hash = self.input_hash(
                candidate_id, artifacts, required
            )
        except (PermissionError, ValueError):
            return None
        if receipt["input_hash"] != current_input_hash:
            return None
        payload = dict(receipt["payload"])
        if not payload.get("ok"):
            return None
        return {
            **payload,
            "cached": True,
            "receipt_id": receipt["id"],
            "finished_at": receipt["finished_at"],
        }

    def cached_localization(self, candidate_id: str) -> dict[str, Any] | None:
        """Return cached localization only after the evidence still validates."""

        self._module_catalog.assert_compatible(
            ("localization.run-controller",)
        )
        artifacts = self._artifacts.artifact_paths(candidate_id)
        required = tuple(
            kind
            for kind in self._required_artifacts(artifacts)
            if kind not in {"cover", "description"}
        )
        if any(
            kind not in artifacts
            or not Path(artifacts[kind]).is_file()
            or Path(artifacts[kind]).stat().st_size == 0
            for kind in required
        ):
            return None
        if "dubbing_run_receipt" in required:
            self._validate_dubbing(artifacts)
        if "localization_bypass_receipt" in required:
            self._validate_bypass(artifacts)
        return {
            "ok": True,
            "dry_run": False,
            "cached": True,
            "cache_reason": "validated localization artifacts matched",
            "artifacts": artifacts,
        }

    def input_hash(
        self,
        candidate_id: str,
        artifacts: dict[str, str],
        required: tuple[str, ...],
    ) -> str:
        candidate = self._candidates.candidate(candidate_id)
        intelligence = (candidate.get("metadata") or {}).get(
            "intelligence"
        ) or {}
        payload = {
            "quality_module": {
                "id": self.MODULE_ID,
                "version": self.MODULE_VERSION,
            },
            "localized_publish_title": str(
                intelligence.get("chinese_title") or ""
            ).strip(),
            "artifacts": {
                kind: self._file_sha256(Path(artifacts[kind]))
                for kind in required
            },
        }
        encoded = json.dumps(
            payload, ensure_ascii=False, sort_keys=True
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _validate_native_subtitle(
        artifacts: dict[str, str], required: tuple[str, ...]
    ) -> dict[str, Any] | None:
        if "native_target_subtitle" not in required:
            return None
        subtitle_cues = parse_srt(
            Path(artifacts["native_target_subtitle"]).read_text(
                encoding="utf-8-sig"
            )
        )
        if not subtitle_cues:
            raise ValueError("quality gate found no native subtitle cues")
        overlaps = subtitle_overlap_count(subtitle_cues)
        if overlaps:
            raise ValueError(
                "quality gate found overlapping native subtitle cues: "
                f"{overlaps}"
            )
        layout: dict[str, Any] = {
            "cue_count": len(subtitle_cues),
            "overlap_count": overlaps,
            "single_track_safe": True,
        }
        if "native_audio_transcription_receipt" not in required:
            return layout
        receipt = json.loads(
            Path(artifacts["native_audio_transcription_receipt"]).read_text(
                encoding="utf-8"
            )
        )
        if (
            receipt.get("protocol") != "native-chinese-asr-v1"
            or receipt.get("provider") != "local-qwen3-asr-1.7b"
            or int(receipt.get("word_timestamp_count") or 0) <= 0
            or int(receipt.get("overlap_count") or 0) != 0
        ):
            raise ValueError(
                "quality gate found invalid native Chinese ASR evidence"
            )
        if receipt.get("input_audio_sha256") != LocalizationQualityApplication._file_sha256(
            Path(artifacts["native_audio_for_asr"])
        ):
            raise ValueError(
                "native Chinese ASR receipt does not match its audio"
            )
        layout["asr_evidence"] = {
            "provider": receipt["provider"],
            "word_timestamp_count": receipt["word_timestamp_count"],
            "fallback_from": receipt.get("fallback_from"),
        }
        return layout

    @staticmethod
    def _require_approved(candidate: dict[str, Any]) -> None:
        if candidate["state"] != CandidateState.APPROVED.value:
            raise PermissionError(
                "candidate must pass authorization and the configured approval gate"
            )

    @staticmethod
    def _file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
