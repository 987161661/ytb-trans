from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from ..config import Settings
from ..core.plugins import PluginDescriptor
from ..models import CandidateState, utc_now
from ..preprocess import CoverRenderer
from ..repositories import ArtifactReceiptRepository, CandidateCreatorRepository


StageCallback = Callable[[str, str, dict[str, Any]], None]
CandidateOperation = Callable[[str], Mapping[str, Any]]
PrepareArtifacts = Callable[..., Mapping[str, Any]]
PrepareDescription = Callable[[str, str | None], Mapping[str, Any]]


class CandidatePreparationApplication:
    """Own preprocessing orchestration and localization acceptance preflight."""

    def __init__(
        self,
        *,
        settings: Settings,
        candidates: CandidateCreatorRepository,
        artifacts: ArtifactReceiptRepository,
        cover_renderer: CoverRenderer,
        dedupe: CandidateOperation,
        intelligence: CandidateOperation,
        prepare_artifacts: PrepareArtifacts,
        prepare_description: PrepareDescription,
    ) -> None:
        self._settings = settings
        self._candidates = candidates
        self._artifacts = artifacts
        self._cover = cover_renderer
        self._dedupe = dedupe
        self._intelligence = intelligence
        self._prepare_artifacts = prepare_artifacts
        self._prepare_description = prepare_description

    def preprocess(
        self,
        candidate_id: str,
        *,
        require_dedupe: bool = True,
        stage_callback: StageCallback | None = None,
        duplicate_detector: CandidateOperation | None = None,
        intelligence_provider: CandidateOperation | None = None,
        cover_producer: Callable[..., Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        candidate = self._candidates.candidate(candidate_id)
        if candidate["state"] in {
            CandidateState.REJECTED.value,
            CandidateState.PUBLISHED.value,
            CandidateState.FAILED.value,
        }:
            raise ValueError(
                f"candidate cannot be preprocessed from state={candidate['state']}"
            )
        started = utc_now()
        input_hash = self._hash(
            {
                "version": "preprocess-agent-v7-single-cover-path",
                "candidate_id": candidate_id,
                "source_id": candidate["source_id"],
                "title": candidate["title"],
                "minimax_model": self._settings.minimax_model,
                "cover_ai_enabled": self._settings.cover_ai_enabled,
                "cover_model": self._settings.cover_comfyui_unet,
                "cover_protocol": "minimax-vision-comfyui-local-type-v1",
                "require_dedupe": require_dedupe,
                "capability_plugins": {
                    "duplicate_detector": self._plugin_identity(
                        duplicate_detector
                    ),
                    "content_intelligence": self._plugin_identity(
                        intelligence_provider
                    ),
                    "cover_producer": self._plugin_identity(cover_producer),
                },
            }
        )
        result: dict[str, Any] = {
            "candidate_id": candidate_id,
            "version": "preprocess-agent-v7-single-cover-path",
            "stages": [],
        }
        check_duplicate = duplicate_detector or self._dedupe
        enrich = intelligence_provider or self._intelligence
        try:
            if require_dedupe:
                self._notify_stage(stage_callback, "dedupe", "started")
                try:
                    dedupe = dict(check_duplicate(candidate_id))
                except Exception as exc:
                    self._notify_stage(
                        stage_callback,
                        "dedupe",
                        "failed",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    raise
                self._notify_stage(
                    stage_callback, "dedupe", "succeeded", result=dedupe
                )
                result["stages"].append({"stage": "dedupe", "result": dedupe})
                if dedupe["status"] not in {
                    "clear",
                    "localization_opportunity",
                }:
                    raise ValueError(
                        f"preprocess blocked by dedupe status={dedupe['status']}"
                    )
            self._notify_stage(
                stage_callback, "semantic_enrichment", "started"
            )
            try:
                intelligence = dict(enrich(candidate_id))
            except Exception as exc:
                self._notify_stage(
                    stage_callback,
                    "semantic_enrichment",
                    "failed",
                    error=f"{type(exc).__name__}: {exc}",
                )
                raise
            self._notify_stage(
                stage_callback,
                "semantic_enrichment",
                "succeeded",
                result=intelligence,
            )
            result["stages"].append(
                {
                    "stage": "semantic_enrichment",
                    "model": self._settings.minimax_model,
                    "result": intelligence,
                }
            )
            prepared = dict(
                self._prepare_artifacts(
                    candidate_id,
                    stage_callback=stage_callback,
                    cover_producer=cover_producer,
                )
            )
            result["stages"].append(
                {"stage": "artifact_generation", "result": prepared}
            )
            result["ok"] = True
            self._artifacts.record_receipt(
                candidate_id,
                "agent_preprocess",
                "succeeded",
                input_hash,
                result,
                started,
            )
            return result
        except Exception as exc:
            result.update({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            self._artifacts.record_receipt(
                candidate_id,
                "agent_preprocess",
                "failed",
                input_hash,
                result,
                started,
            )
            raise

    def prepare_for_localization_acceptance(
        self, candidate_id: str
    ) -> dict[str, Any]:
        candidate = self._candidates.candidate(candidate_id)
        if candidate["state"] in {
            CandidateState.REJECTED.value,
            CandidateState.PUBLISHED.value,
            CandidateState.FAILED.value,
        }:
            raise ValueError(
                "candidate cannot be prepared for localization from "
                f"state={candidate['state']}"
            )
        existing_artifacts = self._artifacts.artifact_paths(candidate_id)
        required = {
            "cover_reference",
            "source_subtitle",
            "intelligence",
            "description",
        }
        if (
            candidate["state"] == CandidateState.APPROVED.value
            and required <= existing_artifacts.keys()
            and all(
                Path(existing_artifacts[kind]).is_file()
                and Path(existing_artifacts[kind]).stat().st_size > 0
                for kind in required
            )
        ):
            return {
                "candidate_id": candidate_id,
                "state": candidate["state"],
                "cover_source": existing_artifacts["cover_reference"],
                "cached": True,
                "publish_package_generated": False,
            }
        thumbnail_url = str(candidate.get("thumbnail_url") or "").strip()
        if not thumbnail_url:
            raise FileNotFoundError(
                "candidate has no cover source for acceptance preflight"
            )
        workdir = self._settings.work_dir / candidate_id
        workdir.mkdir(parents=True, exist_ok=True)
        cover_reference = workdir / "acceptance_cover_reference.jpg"
        if not cover_reference.is_file() or cover_reference.stat().st_size <= 0:
            self._cover.download_reference(thumbnail_url, cover_reference)
        self._artifacts.save_artifact(
            candidate_id,
            "cover_reference",
            cover_reference,
            {"acceptance_preflight": True},
        )
        intelligence = dict(self._intelligence(candidate_id))
        description = dict(
            self._prepare_description(
                candidate_id,
                str(intelligence.get("intro") or "") or None,
            )
        )
        prepared = self._candidates.transition_candidate(
            candidate_id, CandidateState.PREPARED
        )
        return {
            "candidate_id": candidate_id,
            "state": prepared["state"],
            "cover_source": str(cover_reference),
            "intelligence": intelligence,
            "description": description,
            "publish_package_generated": False,
        }

    @staticmethod
    def _hash(payload: Any) -> str:
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _plugin_identity(value: Any) -> dict[str, str]:
        if value is None:
            return {}
        descriptor: PluginDescriptor | None = getattr(value, "descriptor", None)
        if descriptor is None:
            owner = getattr(value, "__self__", None)
            descriptor = getattr(owner, "descriptor", None)
        if descriptor is None:
            return {"implementation": type(value).__qualname__}
        return {
            "plugin_id": str(descriptor.plugin_id),
            "plugin_version": str(descriptor.plugin_version),
        }

    @staticmethod
    def _notify_stage(
        callback: StageCallback | None,
        stage: str,
        status: str,
        **payload: Any,
    ) -> None:
        if callback is not None:
            callback(stage, status, payload)
