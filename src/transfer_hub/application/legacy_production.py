from __future__ import annotations

import re
from typing import Any, Callable

from ..core.errors import ProductionCampaignCancelled, SourceNotLocalizableError
from ..models import CandidateState, LicenseStatus, utc_now
from ..selection import SCORING_VERSION


AUTHORIZED = {
    LicenseStatus.OWNED.value,
    LicenseStatus.AUTHORIZED.value,
    LicenseStatus.CC_ALLOWED.value,
}
StageCallback = Callable[[str, str, dict[str, Any]], None]


class LegacyProductionCompatibility:
    """Resume pre-DAG jobs while all new production uses modular DAG stages."""

    def __init__(
        self,
        *,
        settings: Any,
        store: Any,
        topic_selection: Any,
        candidate_approval: Any,
        content_intelligence: Any,
        localization_workflow: Any,
        candidate_packaging: Any,
        publication: Any,
        localization_quality: Any,
    ) -> None:
        self.settings = settings
        self.store = store
        self._topic_selection = topic_selection
        self._candidate_approval = candidate_approval
        self._content_intelligence = content_intelligence
        self._localization_workflow = localization_workflow
        self._candidate_packaging = candidate_packaging
        self._publication = publication
        self._localization_quality = localization_quality

    def create_topic_selection_batch(self, **kwargs: Any) -> dict[str, Any]:
        return self._topic_selection.create_batch(**kwargs)

    def approve(self, candidate_id: str, *, automated: bool) -> dict[str, Any]:
        return self._candidate_approval.approve(
            candidate_id, automated=automated
        )

    def enrich_candidate(self, candidate_id: str) -> dict[str, Any]:
        return self._content_intelligence.enrich_candidate(candidate_id)

    def localize(self, candidate_id: str, **kwargs: Any) -> dict[str, Any]:
        return self._localization_workflow.localize(candidate_id, **kwargs)

    def prepare(self, candidate_id: str, **kwargs: Any) -> dict[str, Any]:
        return self._candidate_packaging.prepare(candidate_id, **kwargs)

    def publish(self, candidate_id: str, **kwargs: Any) -> dict[str, Any]:
        return self._publication.publish(candidate_id, **kwargs)

    def quality_gate(self, candidate_id: str) -> dict[str, Any]:
        return self._localization_quality.evaluate(candidate_id)

    def _cached_localization(self, candidate_id: str) -> dict[str, Any] | None:
        return self._localization_quality.cached_localization(candidate_id)

    def _cached_quality_gate(self, candidate_id: str) -> dict[str, Any] | None:
        return self._localization_quality.cached(candidate_id)

    def run_production_campaign(
        self,
        campaign_id: str,
        *,
        target_count: int | None = None,
        job_id: str | None = None,
        stage_callback: StageCallback | None = None,
        publisher: Any | None = None,
        subtitle_translator: Any | None = None,
        audio_separator: Any | None = None,
        intelligence_provider: Any | None = None,
        cover_producer: Any | None = None,
    ) -> dict[str, Any]:
        """Compatibility synchronous runner for bounded tools and tests.

        The queued production path is owned by ``ProductionCampaignScheduler``
        and fans out durable ``candidate.production`` jobs instead.
        """
        if not campaign_id.strip():
            raise ValueError("campaign_id is required")
        if target_count is not None and (target_count < 1 or target_count > 100):
            raise ValueError("target_count must be between 1 and 100")

        def ensure_running() -> None:
            if job_id and self.store.get_job(job_id).get("status") == "cancelled":
                raise ProductionCampaignCancelled("production campaign cancelled by operator")

        def campaign_candidates() -> list[dict[str, Any]]:
            return [
                candidate
                for candidate in self.store.list_candidates()
                if (
                    (candidate.get("metadata") or {})
                    .get("production_campaign", {})
                    .get("id")
                    == campaign_id
                )
            ]

        existing = campaign_candidates()
        resumed = bool(existing)
        while True:
            ensure_running()
            current = campaign_candidates()
            published = [
                candidate
                for candidate in current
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
            if target_count is not None and len(published) >= target_count:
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
                return {
                    "campaign_id": campaign_id,
                    "target_count": target_count,
                    "published_count": len(published),
                    "resumed": resumed,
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
                        for item in published[:target_count]
                    ],
                    "feedback_skipped": True,
                }

            pending = [
                candidate
                for candidate in current
                if candidate.get("state")
                not in {
                    CandidateState.PUBLISHED.value,
                    CandidateState.REJECTED.value,
                    CandidateState.FAILED.value,
                }
            ]
            if pending:
                selected = min(
                    pending,
                    key=lambda item: int(
                        (
                            (item.get("metadata") or {})
                            .get("production_campaign", {})
                            .get("round")
                            or (target_count + 1 if target_count is not None else 10**9)
                        )
                    ),
                )
                round_number = int(
                    (
                        (selected.get("metadata") or {})
                        .get("production_campaign", {})
                        .get("round")
                        or len(published) + 1
                    )
                )
            else:
                round_number = len(published) + 1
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
                selection_batch = self.create_topic_selection_batch(
                    excluded_source_ids={
                        item["source_id"] for item in current
                    },
                    seed=(
                        "production-campaign-selection-v1:"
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
                selected = self.store.get_candidate(
                    selection_batch["selected_candidate_id"]
                )
                metadata = dict(selected.get("metadata") or {})
                metadata["production_campaign"] = {
                    "id": campaign_id,
                    "round": round_number,
                    "status": selection_batch["status"],
                    "selection_batch_id": selection_batch["id"],
                    "selection_attempt": selection_attempt,
                    "selected_at": utc_now(),
                }
                selected = self.store.update_candidate(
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

            creator = self.store.get_creator(selected["creator_id"])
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
                    selected = self.store.update_candidate(
                        selected["id"],
                        license_status=creator["license_status"],
                        authorization_ref=creator["authorization_ref"],
                    )
            else:
                metadata = dict(selected.get("metadata") or {})
                campaign = dict(metadata.get("production_campaign") or {})
                campaign["status"] = "awaiting_authorization"
                metadata["production_campaign"] = campaign
                self.store.update_candidate(
                    selected["id"], metadata=metadata
                )
                raise PermissionError(
                    "the highest-scoring topic is awaiting creator "
                    f"authorization: {selected['creator_name']} / "
                    f"{selected['title']}"
                )

            try:
                production = self.run_production(
                    selected["id"],
                    execute_publish=True,
                    stage_callback=stage_callback,
                    publisher=publisher,
                    subtitle_translator=subtitle_translator,
                    audio_separator=audio_separator,
                    intelligence_provider=intelligence_provider,
                    cover_producer=cover_producer,
                )
            except ProductionCampaignCancelled:
                raise
            except SourceNotLocalizableError as exc:
                rejected = self.store.get_candidate(selected["id"])
                metadata = dict(rejected.get("metadata") or {})
                campaign = dict(metadata.get("production_campaign") or {})
                campaign.update(
                    {
                        "id": campaign_id,
                        "round": round_number,
                        "status": "rejected_not_localizable",
                        "last_error": f"{type(exc).__name__}: {exc}"[-1000:],
                        "rejected_at": utc_now(),
                    }
                )
                metadata["production_campaign"] = campaign
                self.store.update_candidate(
                    selected["id"],
                    state=CandidateState.REJECTED.value,
                    metadata=metadata,
                )
                self.store.mark_selection_pool_status(
                    selected["id"],
                    (
                        (metadata.get("topic_selection") or {}).get(
                            "scoring_version"
                        )
                        or SCORING_VERSION
                    ),
                    "rejected",
                )
                self._notify_stage(
                    stage_callback,
                    "round_source_rejected",
                    "succeeded",
                    campaign_id=campaign_id,
                    round=round_number,
                    candidate_id=selected["id"],
                    source_id=selected["source_id"],
                    reason=str(exc),
                )
                continue
            except Exception as exc:
                failed = self.store.get_candidate(selected["id"])
                metadata = dict(failed.get("metadata") or {})
                campaign = dict(metadata.get("production_campaign") or {})
                campaign.update(
                    {
                        "id": campaign_id,
                        "round": round_number,
                        "status": "production_failed",
                        "last_error": f"{type(exc).__name__}: {exc}"[-1000:],
                        "failed_at": utc_now(),
                    }
                )
                metadata["production_campaign"] = campaign
                self.store.update_candidate(
                    selected["id"], metadata=metadata
                )
                raise
            publication = production.get("publication") or {}
            bvid = str(publication.get("bvid") or "")
            if not production.get("published") or not re.fullmatch(
                r"BV[0-9A-Za-z]{10}", bvid
            ):
                raise RuntimeError(
                    "campaign production did not return a verified Bilibili BV id"
                )
            completed = self.store.get_candidate(selected["id"])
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
            self.store.update_candidate(
                selected["id"],
                state=CandidateState.PUBLISHED.value,
                metadata=metadata,
            )
            self.store.mark_selection_pool_status(
                selected["id"],
                (
                    (metadata.get("topic_selection") or {}).get(
                        "scoring_version"
                    )
                    or SCORING_VERSION
                ),
                "published",
            )
    def run_production(
        self,
        candidate_id: str,
        *,
        execute_publish: bool | None = None,
        stage_callback: StageCallback | None = None,
        publisher: Any | None = None,
        subtitle_translator: Any | None = None,
        audio_separator: Any | None = None,
        intelligence_provider: Any | None = None,
        cover_producer: Any | None = None,
        resource_manager: Any | None = None,
        resource_owner: str = "",
    ) -> dict[str, Any]:
        """Run the authorized candidate through the complete recoverable chain."""
        candidate = self.store.get_candidate(candidate_id)
        if candidate["state"] != CandidateState.APPROVED.value:
            if not self.settings.unattended_mode:
                raise PermissionError(
                    "candidate is waiting for the configured approval gate"
                )
            self._notify_stage(stage_callback, "approval_gate", "started")
            try:
                approval = self.approve(candidate_id, automated=True)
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
                result={"state": approval["state"], "mode": "unattended"},
            )
            candidate = approval

        if candidate["state"] != CandidateState.APPROVED.value:
            raise PermissionError("candidate did not pass the configured approval gate")

        postproduction = None
        cached_quality = self._cached_quality_gate(candidate_id)
        if cached_quality is not None:
            localization = {
                "ok": True,
                "dry_run": False,
                "cached": True,
                "cache_reason": "quality-gate artifact fingerprint matched",
                "artifacts": self.store.artifacts(candidate_id),
            }
            self._notify_stage(
                stage_callback,
                "subtitle_full_context",
                "succeeded",
                result={"cached": True},
            )
            self._notify_stage(
                stage_callback,
                "audio_separation",
                "succeeded",
                result={"cached": True},
            )
            for stage in ("dubbing", "mix", "render"):
                self._notify_stage(
                    stage_callback,
                    stage,
                    "succeeded",
                    result={"cached": True},
                )
            quality = cached_quality
            self._notify_stage(
                stage_callback,
                "quality_gate",
                "succeeded",
                result=quality,
            )
        else:
            cached_localization = self._cached_localization(candidate_id)
            if cached_localization is not None:
                localization = cached_localization
                self._notify_stage(
                    stage_callback,
                    "subtitle_full_context",
                    "succeeded",
                    result={"cached": True},
                )
                self._notify_stage(
                    stage_callback,
                    "audio_separation",
                    "succeeded",
                    result={"cached": True},
                )
                for stage in ("dubbing", "mix", "render"):
                    self._notify_stage(
                        stage_callback,
                        stage,
                        "succeeded",
                        result={"cached": True},
                    )
            else:
                localization = self.localize(
                    candidate_id,
                    dry_run=False,
                    stage_callback=stage_callback,
                    subtitle_translator=subtitle_translator,
                    audio_separator=audio_separator,
                    resource_manager=resource_manager,
                    resource_owner=resource_owner,
                )
            self._notify_stage(stage_callback, "title_generation", "started")
            try:
                enrich = (
                    intelligence_provider.enrich_candidate
                    if intelligence_provider is not None
                    else self.enrich_candidate
                )
                intelligence = dict(enrich(candidate_id))
            except Exception as exc:
                self._notify_stage(
                    stage_callback,
                    "title_generation",
                    "failed",
                    error=f"{type(exc).__name__}: {exc}",
                )
                raise
            self._notify_stage(
                stage_callback,
                "title_generation",
                "succeeded",
                result=intelligence,
            )
            prepared = self.prepare(
                candidate_id,
                stage_callback=stage_callback,
                cover_producer=(
                    cover_producer.generate_cover
                    if cover_producer is not None
                    else None
                ),
            )
            postproduction = {
                "intelligence": intelligence,
                "publication_artifacts": prepared,
            }
            self._notify_stage(stage_callback, "quality_gate", "started")
            try:
                quality = self.quality_gate(candidate_id)
            except Exception as exc:
                self._notify_stage(
                    stage_callback,
                    "quality_gate",
                    "failed",
                    error=f"{type(exc).__name__}: {exc}",
                )
                raise
            self._notify_stage(
                stage_callback, "quality_gate", "succeeded", result=quality
            )

        should_publish = (
            self.settings.unattended_mode and self.settings.publish_enabled
            if execute_publish is None
            else execute_publish
        )
        publication = None
        if should_publish:
            self._notify_stage(stage_callback, "publish", "started")
            try:
                publication = self.publish(
                    candidate_id,
                    execute=True,
                    publisher=publisher,
                )
            except Exception as exc:
                self._notify_stage(
                    stage_callback,
                    "publish",
                    "failed",
                    error=f"{type(exc).__name__}: {exc}",
                )
                raise
            self._notify_stage(
                stage_callback, "publish", "succeeded", result=publication
            )
        return {
            "candidate_id": candidate_id,
            "unattended": self.settings.unattended_mode,
            "localization": localization,
            "postproduction": postproduction,
            "quality_gate": quality,
            "publication": publication,
            "published": publication is not None,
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
