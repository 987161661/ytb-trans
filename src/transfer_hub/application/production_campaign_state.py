from __future__ import annotations

import re
from typing import Any, Callable

from ..models import CandidateState, utc_now
from ..repositories import CandidateCreatorRepository, SelectionBatchRepository
from ..selection import SCORING_VERSION


StageCallback = Callable[[str, str, dict[str, Any]], None]


class ProductionCampaignApplication:
    """Own candidate lifecycle state inside one continuous campaign."""

    def __init__(
        self,
        *,
        candidates: CandidateCreatorRepository,
        batches: SelectionBatchRepository,
        create_topic_selection_batch: Callable[..., dict[str, Any]],
    ) -> None:
        self._candidates = candidates
        self._batches = batches
        self._create_topic_selection_batch = create_topic_selection_batch

    def production_campaign_candidates(
        self, campaign_id: str
    ) -> list[dict[str, Any]]:
        return [
            candidate
            for candidate in self._candidates.candidates()
            if (
                (candidate.get("metadata") or {})
                .get("production_campaign", {})
                .get("id")
                == campaign_id
            )
        ]

    def production_campaign_summary(
        self,
        campaign_id: str,
        *,
        target_count: int | None,
    ) -> dict[str, Any]:
        candidates = self.production_campaign_candidates(campaign_id)
        published = [
            candidate
            for candidate in candidates
            if candidate.get("state") == CandidateState.PUBLISHED.value
            and re.fullmatch(
                r"BV[0-9A-Za-z]{10}",
                str(
                    (candidate.get("metadata") or {}).get(
                        "bilibili_bvid", ""
                    )
                ),
            )
        ]
        published.sort(
            key=lambda item: int(
                (
                    (item.get("metadata") or {})
                    .get("production_campaign", {})
                    .get("round")
                    or 0
                )
            )
        )
        selected = published if target_count is None else published[:target_count]
        return {
            "campaign_id": campaign_id,
            "target_count": target_count,
            "published_count": len(published),
            "publications": [
                {
                    "round": (
                        (item.get("metadata") or {})
                        .get("production_campaign", {})
                        .get("round")
                    ),
                    "candidate_id": item["id"],
                    "source_id": item["source_id"],
                    "creator_name": item["creator_name"],
                    "bvid": (item.get("metadata") or {}).get(
                        "bilibili_bvid"
                    ),
                }
                for item in selected
            ],
            "feedback_skipped": True,
        }

    def select_production_campaign_candidate(
        self,
        campaign_id: str,
        *,
        round_number: int,
        stage_callback: StageCallback | None = None,
    ) -> dict[str, Any]:
        """Select and freeze one new campaign candidate for durable fan-out."""
        current = self.production_campaign_candidates(campaign_id)
        selection_attempt = (
            sum(
                int(
                    (
                        (item.get("metadata") or {})
                        .get("production_campaign", {})
                        .get("round")
                        or 0
                    )
                )
                == round_number
                for item in current
            )
            + 1
        )
        self._notify_stage(
            stage_callback,
            "round_selection_batch",
            "started",
            campaign_id=campaign_id,
            round=round_number,
        )
        selection_batch = self._create_topic_selection_batch(
            excluded_source_ids={item["source_id"] for item in current},
            seed=(
                "production-campaign-selection-v2:"
                f"{campaign_id}:round:{round_number}"
                + (
                    ""
                    if selection_attempt == 1
                    else f":attempt:{selection_attempt}"
                )
            ),
            resume=True,
        )
        self._notify_stage(
            stage_callback,
            "round_selection_batch",
            "succeeded",
            campaign_id=campaign_id,
            round=round_number,
            result={
                "batch_id": selection_batch["id"],
                "status": selection_batch["status"],
                "selected_candidate_id": selection_batch[
                    "selected_candidate_id"
                ],
            },
        )
        selected = self._candidates.candidate(
            selection_batch["selected_candidate_id"]
        )
        metadata = dict(selected.get("metadata") or {})
        metadata["production_campaign"] = {
            "id": campaign_id,
            "round": round_number,
            "status": "ready_for_production",
            "selection_batch_id": selection_batch["id"],
            "selection_attempt": selection_attempt,
            "selected_at": utc_now(),
        }
        selected = self._candidates.update_candidate(
            selected["id"], metadata=metadata
        )
        self._notify_stage(
            stage_callback,
            "round_selection",
            "succeeded",
            campaign_id=campaign_id,
            round=round_number,
            result={
                "candidate_id": selected["id"],
                "source_id": selected["source_id"],
                "creator_name": selected["creator_name"],
                "selection_batch_id": selection_batch["id"],
                "score": (
                    selection_batch["payload"]
                    .get("ranking", [{}])[0]
                    .get("total_score")
                ),
            },
        )
        creator = self._candidates.creator(selected["creator_id"])
        if (
            creator.get("license_status") in AUTHORIZED
            and creator.get("authorization_ref")
        ):
            if (
                selected.get("license_status")
                != creator.get("license_status")
                or selected.get("authorization_ref")
                != creator.get("authorization_ref")
            ):
                selected = self._candidates.update_candidate(
                    selected["id"],
                    license_status=creator["license_status"],
                    authorization_ref=creator["authorization_ref"],
                )
            return selected
        campaign = dict(metadata["production_campaign"])
        campaign["status"] = "awaiting_authorization"
        metadata["production_campaign"] = campaign
        self._candidates.update_candidate(selected["id"], metadata=metadata)
        raise PermissionError(
            "the highest-scoring topic is awaiting creator authorization: "
            f"{selected['creator_name']} / {selected['title']}"
        )

    def reject_production_campaign_candidate(
        self,
        candidate_id: str,
        *,
        campaign_id: str,
        round_number: int,
        error: Exception,
    ) -> dict[str, Any]:
        candidate = self._candidates.candidate(candidate_id)
        metadata = dict(candidate.get("metadata") or {})
        campaign = dict(metadata.get("production_campaign") or {})
        campaign.update(
            {
                "id": campaign_id,
                "round": round_number,
                "status": "rejected_not_localizable",
                "last_error": f"{type(error).__name__}: {error}"[-1000:],
                "rejected_at": utc_now(),
            }
        )
        metadata["production_campaign"] = campaign
        rejected = self._candidates.update_candidate(
            candidate_id,
            state=CandidateState.REJECTED.value,
            metadata=metadata,
        )
        self._batches.mark_pool_status(
            candidate_id,
            (
                (metadata.get("topic_selection") or {}).get(
                    "scoring_version"
                )
                or SCORING_VERSION
            ),
            "rejected",
        )
        return rejected

    def fail_production_campaign_candidate(
        self,
        candidate_id: str,
        *,
        campaign_id: str,
        round_number: int,
        error: Exception,
    ) -> dict[str, Any]:
        candidate = self._candidates.candidate(candidate_id)
        metadata = dict(candidate.get("metadata") or {})
        campaign = dict(metadata.get("production_campaign") or {})
        campaign.update(
            {
                "id": campaign_id,
                "round": round_number,
                "status": "production_failed",
                "last_error": f"{type(error).__name__}: {error}"[-1000:],
                "failed_at": utc_now(),
            }
        )
        metadata["production_campaign"] = campaign
        return self._candidates.update_candidate(candidate_id, metadata=metadata)

    def complete_production_campaign_candidate(
        self,
        candidate_id: str,
        *,
        campaign_id: str,
        round_number: int,
        production: dict[str, Any],
    ) -> dict[str, Any]:
        publication = production.get("publication") or {}
        bvid = str(publication.get("bvid") or "")
        if not production.get("published") or not re.fullmatch(
            r"BV[0-9A-Za-z]{10}", bvid
        ):
            raise RuntimeError(
                "campaign production did not return a verified Bilibili BV id"
            )
        completed = self._candidates.candidate(candidate_id)
        metadata = dict(completed.get("metadata") or {})
        campaign = dict(metadata.get("production_campaign") or {})
        campaign.update(
            {
                "id": campaign_id,
                "round": round_number,
                "status": "published",
                "bvid": bvid,
                "published_at": utc_now(),
                "feedback_skipped": True,
            }
        )
        metadata["production_campaign"] = campaign
        updated = self._candidates.update_candidate(
            candidate_id,
            state=CandidateState.PUBLISHED.value,
            metadata=metadata,
        )
        self._batches.mark_pool_status(
            candidate_id,
            (
                (metadata.get("topic_selection") or {}).get(
                    "scoring_version"
                )
                or SCORING_VERSION
            ),
            "published",
        )
        return updated

    @staticmethod
    def _notify_stage(
        callback: StageCallback | None,
        stage: str,
        status: str,
        **payload: Any,
    ) -> None:
        if callback is not None:
            callback(stage, status, payload)
