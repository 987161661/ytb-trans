from __future__ import annotations

import hashlib
import json
from typing import Any

from ..config import Settings
from ..models import CandidateState, utc_now
from ..repositories import (
    ArtifactReceiptRepository,
    CandidateCreatorRepository,
    SelectionBatchRepository,
)


class CandidateApprovalApplication:
    """Own the authorization and duplicate-evidence approval gate."""

    def __init__(
        self,
        *,
        settings: Settings,
        candidates: CandidateCreatorRepository,
        artifacts: ArtifactReceiptRepository,
        duplicate_evidence: SelectionBatchRepository,
    ) -> None:
        self._settings = settings
        self._candidates = candidates
        self._artifacts = artifacts
        self._duplicate_evidence = duplicate_evidence

    def approve(
        self, candidate_id: str, *, automated: bool = False
    ) -> dict[str, Any]:
        candidate = self._candidates.candidate(candidate_id)
        if candidate["license_status"] not in {
            "owned",
            "authorized",
            "cc_allowed",
        }:
            raise PermissionError(
                "candidate has no acceptable license/authorization status"
            )
        if not candidate.get("authorization_ref"):
            raise PermissionError(
                "authorization_ref is required before approval"
            )
        if automated and not self._settings.unattended_mode:
            raise PermissionError(
                "automated approval requires app.unattended_mode=true"
            )
        if automated:
            self.require_unattended_dedupe(candidate_id)
        if candidate["state"] not in {
            CandidateState.PREDICTED.value,
            CandidateState.PREPARED.value,
            CandidateState.APPROVED.value,
        }:
            raise ValueError(
                "candidate cannot enter the authorization gate from "
                f"state={candidate['state']}"
            )
        started = utc_now()
        result = self._candidates.transition_candidate(
            candidate_id, CandidateState.APPROVED
        )
        mode = "unattended" if automated else "manual"
        self._artifacts.record_receipt(
            candidate_id,
            "approval_gate",
            "succeeded",
            self._hash(
                {
                    "candidate_id": candidate_id,
                    "mode": mode,
                    "authorization_ref": candidate["authorization_ref"],
                }
            ),
            {
                "mode": mode,
                "authorization_ref_present": True,
                "required_artifacts": [],
                "gate_position": "before_render",
            },
            started,
        )
        return result

    @staticmethod
    def require_approved(candidate: dict[str, Any]) -> None:
        if candidate["state"] != CandidateState.APPROVED.value:
            raise PermissionError(
                "candidate must pass authorization and the configured approval gate"
            )

    def require_unattended_dedupe(
        self, candidate_id: str
    ) -> dict[str, Any]:
        checks = self._duplicate_evidence.duplicate_checks(candidate_id)
        if not checks:
            raise PermissionError(
                "unattended approval requires a successful dedupe gate"
            )
        latest = checks[0]
        if latest.get("status") not in {
            "clear",
            "localization_opportunity",
        }:
            raise PermissionError(
                "unattended approval blocked by dedupe "
                f"status={latest.get('status') or 'unknown'}"
            )
        return latest

    def invalidate(self, candidate_id: str) -> None:
        self._candidates.invalidate_approval(candidate_id)

    @staticmethod
    def _hash(payload: Any) -> str:
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
        return hashlib.sha256(encoded).hexdigest()
