from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from ..config import Settings
from ..models import CandidateState, utc_now
from ..preprocess import build_description
from ..repositories import ArtifactReceiptRepository, CandidateCreatorRepository


StageCallback = Callable[[str, str, dict[str, Any]], None]


class CandidatePackagingApplication:
    """Own parallel cover/description packaging before final approval."""

    def __init__(
        self,
        *,
        settings: Settings,
        candidates: CandidateCreatorRepository,
        artifacts: ArtifactReceiptRepository,
        generate_cover: Callable[..., dict[str, Any]],
        approve: Callable[..., dict[str, Any]],
    ) -> None:
        self.settings = settings
        self._candidates = candidates
        self._artifacts = artifacts
        self._generate_cover = generate_cover
        self._approve = approve

    def prepare(
        self,
        candidate_id: str,
        short_intro: str | None = None,
        cover_prompt: str | None = None,
        cover_reference: str | None = None,
        *,
        stage_callback: StageCallback | None = None,
        cover_producer: Callable[..., dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        candidate = self._candidates.candidate(candidate_id)
        workdir = self.settings.work_dir / candidate_id
        workdir.mkdir(parents=True, exist_ok=True)
        intelligence = candidate.get("metadata", {}).get("intelligence", {})
        intro = short_intro or intelligence.get("intro")
        produce_cover = cover_producer or self._generate_cover

        def run_stage(
            stage: str, operation: Callable[[], dict[str, Any]]
        ) -> dict[str, Any]:
            self._notify_stage(stage_callback, stage, "started")
            try:
                result = operation()
            except Exception as exc:
                self._notify_stage(
                    stage_callback,
                    stage,
                    "failed",
                    error=f"{type(exc).__name__}: {exc}",
                )
                raise
            self._notify_stage(stage_callback, stage, "succeeded", result=result)
            return result

        with ThreadPoolExecutor(
            max_workers=2, thread_name_prefix=f"prepare-{candidate_id[:8]}"
        ) as executor:
            futures = {
                executor.submit(
                    run_stage,
                    "cover_generation",
                    lambda: dict(produce_cover(
                        candidate_id,
                        prompt=cover_prompt,
                        reference_image=cover_reference,
                    )),
                ): "cover_generation",
                executor.submit(
                    run_stage,
                    "description_generation",
                    lambda: self.prepare_description(candidate_id, intro),
                ): "description_generation",
            }
            results: dict[str, dict[str, Any]] = {}
            for future in as_completed(futures):
                results[futures[future]] = future.result()

        cover_result = results["cover_generation"]
        cover_path = Path(cover_result["cover"])
        description_result = results["description_generation"]
        description_path = Path(description_result["description"])
        self._candidates.transition_candidate(
            candidate_id, CandidateState.PREPARED
        )
        result = {
            "candidate_id": candidate_id,
            "cover": str(cover_path),
            "cover_generation": cover_result,
            "description": str(description_path),
            "description_generation": description_result,
            "used_minimax_intelligence": bool(intelligence),
            "parallel": True,
        }
        if self.settings.unattended_mode:
            self._notify_stage(stage_callback, "approval_gate", "started")
            try:
                result["approval"] = self._approve(
                    candidate_id, automated=True
                )
            except Exception as exc:
                self._notify_stage(
                    stage_callback,
                    "approval_gate",
                    "failed",
                    error=f"{type(exc).__name__}: {exc}",
                )
                raise
            self._notify_stage(
                stage_callback,
                "approval_gate",
                "succeeded",
                result={"state": result["approval"]["state"], "mode": "unattended"},
            )
        return result

    def prepare_description(
        self, candidate_id: str, short_intro: str | None = None
    ) -> dict[str, Any]:
        candidate = self._candidates.candidate(candidate_id)
        workdir = self.settings.work_dir / candidate_id
        workdir.mkdir(parents=True, exist_ok=True)
        description_path = workdir / "description.txt"
        started = utc_now()
        input_hash = self._hash(
            {
                "protocol": "authorized-localized-original-description-v2",
                "candidate_id": candidate_id,
                "source_url": candidate.get("source_url"),
                "creator_name": candidate.get("creator_name"),
                "short_intro": short_intro or "",
            }
        )
        try:
            description_path.write_text(
                build_description(candidate, short_intro),
                encoding="utf-8",
            )
            result = {
                "description": str(description_path),
                "input_hash": input_hash,
                "protocol": "authorized-localized-original-description-v2",
            }
            self._artifacts.save_artifact(
                candidate_id, "description", description_path, result
            )
            self._artifacts.record_receipt(
                candidate_id,
                "description_generation",
                "succeeded",
                input_hash,
                result,
                started,
            )
            self._candidates.invalidate_approval(candidate_id)
            return result
        except Exception as exc:
            self._artifacts.record_receipt(
                candidate_id,
                "description_generation",
                "failed",
                input_hash,
                {"error": f"{type(exc).__name__}: {exc}"},
                started,
            )
            raise

    @staticmethod
    def _notify_stage(
        callback: StageCallback | None,
        stage: str,
        status: str,
        **payload: Any,
    ) -> None:
        if callback is not None:
            callback(stage, status, payload)

    @staticmethod
    def _hash(payload: Any) -> str:
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
        return hashlib.sha256(encoded).hexdigest()
