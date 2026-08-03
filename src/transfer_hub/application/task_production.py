from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..core.plugins import Capability
from ..feedback import enqueue_next_metric_collection
from ..runtime.resources import PRIMARY_GPU_RESOURCE, LeasedCapability
from ..core.errors import SourceNotLocalizableError
from ..tasks import TaskQueue
from .audio_rework import (
    AUDIO_REWORK_BATCH_JOB_KIND,
    AUDIO_REWORK_JOB_KIND,
    AudioReworkBatchScheduler,
)
from .fault_recovery import (
    FAULT_RETRY_BATCH_JOB_KIND,
    ProductionFaultRecoveryScheduler,
)
from .production_campaign import (
    SELECTION_JOB_KIND,
    ProductionCampaignScheduler,
)
from .production_dag import CandidateProductionDag, DAG_JOB_KIND, STAGE_JOB_PREFIX
from .task_catalog_context import Job, JobHandler, TaskCatalogContext


LOCALIZATION_CONCURRENCY_RESOURCE = "production.localization"


class ProductionTaskRegistrar:
    """Campaign scheduling and the durable per-candidate production DAG."""

    def __init__(self, context: TaskCatalogContext) -> None:
        self._context = context

    def handlers(self) -> dict[str, JobHandler]:
        return {
            "production.campaign": self._production_campaign,
            FAULT_RETRY_BATCH_JOB_KIND: self._production_fault_retry_batch,
            SELECTION_JOB_KIND: self._production_campaign_selection,
            "candidate.production": self._candidate_production,
            AUDIO_REWORK_JOB_KIND: self._candidate_audio_rework,
            AUDIO_REWORK_BATCH_JOB_KIND: self._candidate_audio_rework_batch,
            DAG_JOB_KIND: self._candidate_production_dag,
            f"{STAGE_JOB_PREFIX}approval": self._dag_approval,
            f"{STAGE_JOB_PREFIX}localization": self._dag_localization,
            f"{STAGE_JOB_PREFIX}intelligence": self._dag_intelligence,
            f"{STAGE_JOB_PREFIX}cover": self._dag_cover,
            f"{STAGE_JOB_PREFIX}description": self._dag_description,
            f"{STAGE_JOB_PREFIX}final_approval": self._dag_final_approval,
            f"{STAGE_JOB_PREFIX}quality": self._dag_quality,
            f"{STAGE_JOB_PREFIX}publish": self._dag_publish,
        }

    def _campaign_scheduler(self) -> ProductionCampaignScheduler:
        settings = self._context.service.settings
        return ProductionCampaignScheduler(
            self._context.service,
            TaskQueue(self._context.service.store),
            wip_limit=getattr(settings, "production_campaign_wip", 5),
            queue_limit=getattr(settings, "production_campaign_queue_limit", 8),
            tick_seconds=getattr(settings, "production_campaign_tick_seconds", 5),
        )

    def _campaign_stage_callback(
        self, job: Job, campaign_id: str
    ) -> Callable[[str, str, dict[str, Any]], None]:
        def record(stage: str, status: str, stage_payload: dict[str, Any]) -> None:
            safe_payload: dict[str, Any] = {"campaign_id": campaign_id}
            for key in ("round", "candidate_id", "source_id", "child_job_id"):
                if key in stage_payload:
                    safe_payload[key] = stage_payload[key]
            if error := stage_payload.get("error"):
                safe_payload["error"] = str(error)[-3000:]
            self._context.service.store.add_job_stage_event(
                job["id"], stage, status, safe_payload
            )

        return record

    def _candidate_stage_callback(
        self, job: Job, candidate_id: str, *, audio_rework: bool = False
    ) -> Callable[[str, str, dict[str, Any]], None]:
        def record(stage: str, status: str, stage_payload: dict[str, Any]) -> None:
            safe_payload: dict[str, Any] = {"candidate_id": candidate_id}
            if audio_rework:
                safe_payload["audio_rework"] = True
            if error := stage_payload.get("error"):
                safe_payload["error"] = str(error)[-3000:]
            self._context.service.store.add_job_stage_event(
                job["id"], stage, status, safe_payload
            )

        return record

    def _production_campaign(self, job: Job) -> dict[str, Any]:
        campaign_id = str(job["payload"]["campaign_id"])
        return self._campaign_scheduler().run_tick(
            job,
            stage_callback=self._campaign_stage_callback(job, campaign_id),
        )

    def _production_fault_retry_batch(self, job: Job) -> dict[str, Any]:
        settings = self._context.service.settings
        scheduler = ProductionFaultRecoveryScheduler(
            self._context.service.store,
            queue_limit=getattr(settings, "production_campaign_queue_limit", 8),
            tick_seconds=getattr(settings, "production_campaign_tick_seconds", 5),
        )
        return scheduler.run(job["payload"].get("fault_ids") or [])

    def _production_campaign_selection(self, job: Job) -> dict[str, Any]:
        campaign_id = str(job["payload"]["campaign_id"])
        return self._campaign_scheduler().run_selection(
            job,
            stage_callback=self._campaign_stage_callback(job, campaign_id),
        )

    def _candidate_audio_rework(self, job: Job) -> dict[str, Any]:
        candidate_id = str(job["payload"]["candidate_id"])
        owner = str(job["id"])
        plugins = self._context.production_plugins(owner=owner)
        resource_manager = self._context.resource_manager()
        with resource_manager.hold(
            LOCALIZATION_CONCURRENCY_RESOURCE,
            f"{owner}:audio-rework-slot",
            capacity=self._localization_capacity(),
        ):
            result = self._context.service.localization_workflow.localize(
                candidate_id,
                dry_run=False,
                stage_callback=self._candidate_stage_callback(
                    job, candidate_id, audio_rework=True
                ),
                subtitle_translator=plugins["subtitle_translator"],
                audio_separator=plugins["audio_separator"],
                resource_manager=resource_manager,
                resource_owner=owner,
                _allow_audio_rework=True,
            )
        return {
            **result,
            "audio_rework": True,
            "publication_unchanged": True,
            "original_candidate_state": str(
                job["payload"].get("original_candidate_state") or ""
            ),
        }

    def _candidate_audio_rework_batch(self, job: Job) -> dict[str, Any]:
        settings = self._context.service.settings
        return AudioReworkBatchScheduler(
            TaskQueue(self._context.service.store),
            queue_limit=getattr(settings, "production_campaign_queue_limit", 8),
            tick_seconds=getattr(settings, "production_campaign_tick_seconds", 5),
        ).run(str(job["payload"]["migration_manifest"]))

    def _candidate_production(self, job: Job) -> dict[str, Any]:
        payload = job["payload"]
        candidate_id = str(payload["candidate_id"])
        requested_publish = payload.get("execute_publish")
        execute_publish = (
            bool(
                self._context.service.settings.unattended_mode
                and self._context.service.settings.publish_enabled
            )
            if requested_publish is None
            else bool(requested_publish)
        )
        owner = str(job["id"])
        campaign_id = str(payload.get("campaign_id") or "").strip()
        campaign_round = int(payload.get("campaign_round") or 0)
        try:
            result = self._context.service.legacy_production.run_production(
                candidate_id,
                execute_publish=requested_publish,
                stage_callback=self._candidate_stage_callback(job, candidate_id),
                publisher=self._context.publisher(
                    execute=execute_publish, owner=owner
                ),
                resource_manager=self._context.resource_manager(),
                resource_owner=owner,
                **self._context.production_plugins(owner=owner),
            )
        except SourceNotLocalizableError as exc:
            if not campaign_id:
                raise
            self._context.service.production_campaign.reject_production_campaign_candidate(
                candidate_id,
                campaign_id=campaign_id,
                round_number=campaign_round,
                error=exc,
            )
            return {
                "candidate_id": candidate_id,
                "campaign_id": campaign_id,
                "round": campaign_round,
                "published": False,
                "rejected": True,
                "reason": str(exc),
            }
        except Exception as exc:
            if campaign_id and not getattr(exc, "retry_after_seconds", None):
                self._context.service.production_campaign.fail_production_campaign_candidate(
                    candidate_id,
                    campaign_id=campaign_id,
                    round_number=campaign_round,
                    error=exc,
                )
            raise
        if campaign_id:
            self._context.service.production_campaign.complete_production_campaign_candidate(
                candidate_id,
                campaign_id=campaign_id,
                round_number=campaign_round,
                production=result,
            )
            result = {**result, "campaign_id": campaign_id, "round": campaign_round}
        if result.get("published"):
            self._enqueue_post_publish_discovery(candidate_id)
        return result

    def _candidate_production_dag(self, job: Job) -> dict[str, Any]:
        payload = dict(job["payload"])
        payload.setdefault(
            "engine_id",
            self._default_localization_engine(),
        )
        frozen_job = {**job, "payload": payload}
        return CandidateProductionDag(
            TaskQueue(self._context.service.store)
        ).dispatch(frozen_job)

    def _dag_approval(self, job: Job) -> dict[str, Any]:
        candidate_id = str(job["payload"]["candidate_id"])

        def approve() -> dict[str, Any]:
            candidate = self._context.service.store.get_candidate(candidate_id)
            if candidate["state"] == "discovered":
                self._context.service.candidate_scoring.predict(candidate_id)
            return self._context.service.candidate_approval.approve(
                candidate_id, automated=True
            )

        return self._run_dag_stage(job, "approval_gate", approve)

    def _dag_localization(self, job: Job) -> dict[str, Any]:
        candidate_id = str(job["payload"]["candidate_id"])
        owner = str(job["id"])
        plugins = self._context.production_plugins(owner=owner)
        resource_manager = self._context.resource_manager()
        with resource_manager.hold(
            LOCALIZATION_CONCURRENCY_RESOURCE,
            f"{owner}:localization-slot",
            capacity=self._localization_capacity(),
        ):
            return self._run_dag_stage(
                job,
                "localization",
                lambda: self._context.service.localization_workflow.localize_or_bypass_missing_captions(
                    candidate_id,
                    engine_id=str(
                        job["payload"].get("engine_id")
                        or self._default_localization_engine()
                    ),
                    profile=str(job["payload"].get("profile") or "") or None,
                    job_id=str(job["id"]),
                    stage_callback=self._candidate_stage_callback(job, candidate_id),
                    subtitle_translator=plugins["subtitle_translator"],
                    audio_separator=plugins["audio_separator"],
                    allow_legacy_engine=(
                        str(job["payload"].get("engine_id") or "").lower()
                        == "native"
                    ),
                    resource_manager=resource_manager,
                    resource_owner=owner,
                ),
            )

    def _dag_intelligence(self, job: Job) -> dict[str, Any]:
        candidate_id = str(job["payload"]["candidate_id"])
        intelligence = self._context.plugin(Capability.CONTENT_INTELLIGENCE)
        return self._run_dag_stage(
            job,
            "title_generation",
            lambda: dict(intelligence.enrich_candidate(candidate_id)),
        )

    def _dag_cover(self, job: Job) -> dict[str, Any]:
        candidate_id = str(job["payload"]["candidate_id"])
        owner = str(job["id"])
        cover = LeasedCapability(
            self._context.plugin(Capability.COVER_PRODUCER),
            self._context.resource_manager(),
            method="generate_cover",
            resource=PRIMARY_GPU_RESOURCE,
            owner=f"{owner}:cover-generation",
            capacity=getattr(
                self._context.service.settings, "gpu_memory_budget_gib", 20
            ),
            units=getattr(
                self._context.service.settings, "gpu_cover_generation_gib", 8
            ),
        )
        return self._run_dag_stage(
            job,
            "cover_generation",
            lambda: dict(cover.generate_cover(candidate_id)),
        )

    def _dag_description(self, job: Job) -> dict[str, Any]:
        candidate_id = str(job["payload"]["candidate_id"])

        def describe() -> dict[str, Any]:
            candidate = self._context.service.store.get_candidate(candidate_id)
            intelligence = (candidate.get("metadata") or {}).get("intelligence", {})
            return self._context.service.candidate_packaging.prepare_description(
                candidate_id, intelligence.get("intro")
            )

        return self._run_dag_stage(job, "description_generation", describe)

    def _dag_final_approval(self, job: Job) -> dict[str, Any]:
        candidate_id = str(job["payload"]["candidate_id"])
        return self._run_dag_stage(
            job,
            "approval_gate",
            lambda: self._context.service.candidate_approval.approve(
                candidate_id, automated=True
            ),
        )

    def _dag_quality(self, job: Job) -> dict[str, Any]:
        candidate_id = str(job["payload"]["candidate_id"])
        return self._run_dag_stage(
            job,
            "quality_gate",
            lambda: self._context.service.quality_gate(candidate_id),
        )

    def _dag_publish(self, job: Job) -> dict[str, Any]:
        payload = job["payload"]
        candidate_id = str(payload["candidate_id"])
        execute_publish = bool(payload.get("execute_publish", True))
        publication = self._run_dag_stage(
            job,
            "publish",
            lambda: self._context.service.publish(
                candidate_id,
                execute=execute_publish,
                publisher=self._context.publisher(
                    execute=execute_publish, owner=str(job["id"])
                ),
            ),
        )
        metric_plan: dict[str, Any] | None = None
        if execute_publish:
            try:
                metric_plan = enqueue_next_metric_collection(
                    TaskQueue(self._context.service.store),
                    self._context.service.store.get_candidate(candidate_id),
                )
            except Exception as exc:
                metric_plan = {
                    "status": "schedule_failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
        campaign_id = str(payload.get("campaign_id") or "")
        campaign_round = int(payload.get("campaign_round") or 0)
        if campaign_id:
            self._context.service.production_campaign.complete_production_campaign_candidate(
                candidate_id,
                campaign_id=campaign_id,
                round_number=campaign_round,
                production={
                    "candidate_id": candidate_id,
                    "publication": publication,
                    "published": execute_publish,
                },
            )
            self._enqueue_post_publish_discovery(candidate_id)
        return {
            "candidate_id": candidate_id,
            "campaign_id": campaign_id,
            "round": campaign_round,
            "publication": publication,
            "published": execute_publish,
            "metric_plan": metric_plan,
        }

    def _run_dag_stage(
        self,
        job: Job,
        stage: str,
        operation: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        payload = job["payload"]
        candidate_id = str(payload["candidate_id"])
        campaign_id = str(payload.get("campaign_id") or "")
        campaign_round = int(payload.get("campaign_round") or 0)
        stage_payload = {"candidate_id": candidate_id}
        self._context.service.store.add_job_stage_event(
            job["id"], stage, "started", stage_payload
        )
        try:
            result = dict(operation())
        except SourceNotLocalizableError as exc:
            self._context.service.store.add_job_stage_event(
                job["id"],
                stage,
                "failed",
                {**stage_payload, "error": str(exc)[-3000:]},
            )
            if campaign_id:
                self._context.service.production_campaign.reject_production_campaign_candidate(
                    candidate_id,
                    campaign_id=campaign_id,
                    round_number=campaign_round,
                    error=exc,
                )
            raise ValueError(f"source is not localizable: {exc}") from exc
        except Exception as exc:
            deferred = bool(getattr(exc, "retry_after_seconds", None))
            self._context.service.store.add_job_stage_event(
                job["id"],
                stage,
                "deferred" if deferred else "failed",
                {**stage_payload, "error": str(exc)[-3000:]},
            )
            if campaign_id and not deferred:
                self._context.service.production_campaign.fail_production_campaign_candidate(
                    candidate_id,
                    campaign_id=campaign_id,
                    round_number=campaign_round,
                    error=exc,
                )
            raise
        self._context.service.store.add_job_stage_event(
            job["id"], stage, "succeeded", stage_payload
        )
        return result

    def _localization_capacity(self) -> int:
        settings = self._context.service.settings
        return getattr(
            settings,
            "production_localization_concurrency",
            max(int(settings.worker_concurrency) - 1, 1),
        )

    def _default_localization_engine(self) -> str:
        selector = getattr(
            self._context.service, "localization_default_engine", None
        )
        if callable(selector):
            return str(selector())
        settings = getattr(self._context.service, "settings", None)
        return str(
            getattr(settings, "localization_default_engine", "youtome")
        )

    def _enqueue_post_publish_discovery(self, candidate_id: str) -> None:
        TaskQueue(self._context.service.store).enqueue(
            "discovery.followed",
            {"after_candidate_id": candidate_id},
            idempotency_key=f"post-publish-discovery:v1:{candidate_id}",
            priority=15,
            max_attempts=3,
        )
