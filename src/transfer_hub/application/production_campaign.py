from __future__ import annotations

from typing import Any, Callable

from ..models import CandidateState
from ..tasks import TaskQueue
from .production_dag import DAG_JOB_KIND, STAGE_JOB_PREFIX


StageCallback = Callable[[str, str, dict[str, Any]], None]
SELECTION_JOB_KIND = "production.campaign.selection"


class CampaignTickDeferred(RuntimeError):
    """Signal that a durable campaign coordinator should run another tick."""

    def __init__(
        self, summary: dict[str, Any], *, retry_after_seconds: int
    ) -> None:
        super().__init__(
            "campaign is waiting for candidate jobs: "
            f"active={summary['active_count']} "
            f"published={summary['published_count']}"
        )
        self.summary = summary
        self.retry_after_seconds = retry_after_seconds


class CampaignCapacityDeferred(RuntimeError):
    def __init__(self, queue_count: int, queue_limit: int) -> None:
        super().__init__(
            f"global production queue is full: {queue_count}/{queue_limit}"
        )
        self.retry_after_seconds = 5


class ProductionCampaignScheduler:
    """Short-lived fan-out/fan-in scheduler for a production campaign."""

    CHILD_KIND = DAG_JOB_KIND
    ACTIVE_STATUSES = frozenset({"queued", "running"})

    def __init__(
        self,
        service: Any,
        queue: TaskQueue,
        *,
        wip_limit: int = 5,
        queue_limit: int = 8,
        tick_seconds: int = 5,
    ) -> None:
        self.service = service
        self.queue = queue
        self.wip_limit = max(1, min(5, int(wip_limit)))
        self.queue_limit = max(
            self.wip_limit, min(100, int(queue_limit))
        )
        self.tick_seconds = max(1, min(60, int(tick_seconds)))

    def run_tick(
        self,
        job: dict[str, Any],
        *,
        stage_callback: StageCallback | None = None,
    ) -> dict[str, Any]:
        payload = job["payload"]
        campaign_id = str(payload["campaign_id"])
        raw_target_count = payload.get("target_count")
        target_count = (
            None
            if raw_target_count in (None, "")
            else int(raw_target_count)
        )
        if not campaign_id.strip():
            raise ValueError("campaign_id is required")
        if target_count is not None and not 1 <= target_count <= 100:
            raise ValueError("target_count must be between 1 and 100")

        child_jobs = self._campaign_child_jobs(campaign_id)
        selection_jobs = self._campaign_selection_jobs(campaign_id)
        active_jobs = [
            child for child in child_jobs if child["status"] in self.ACTIVE_STATUSES
        ]
        active_selection_jobs = [
            child
            for child in selection_jobs
            if child["status"] in self.ACTIVE_STATUSES
        ]
        active_candidate_ids = {
            str(child.get("payload", {}).get("candidate_id") or "")
            for child in active_jobs
            if child.get("payload", {}).get("candidate_id")
        }
        campaign = getattr(self.service, "production_campaign", self.service)
        base = campaign.production_campaign_summary(
            campaign_id, target_count=target_count
        )
        global_queue = self.queue.store.production_queue_snapshot()
        if target_count is not None and base["published_count"] >= target_count:
            return {
                **base,
                "parallel": True,
                "wip_limit": self.wip_limit,
                "queue_limit": self.queue_limit,
                "queue_count": global_queue["count"],
                "prepared_buffer_target": max(0, self.wip_limit - 1),
                "active_count": 0,
            }

        active_work_count = len(active_candidate_ids) + len(
            active_selection_jobs
        )
        queue_count = int(global_queue["count"])
        remaining_slots = min(
            self.wip_limit - active_work_count,
            self.queue_limit - queue_count,
        )
        if target_count is not None:
            remaining_slots = min(
                remaining_slots,
                max(
                    0,
                    target_count
                    - base["published_count"]
                    - active_work_count,
                ),
            )
        known_child_candidates = {
            str(child.get("payload", {}).get("candidate_id") or "")
            for child in child_jobs
        }
        candidates = campaign.production_campaign_candidates(campaign_id)
        reusable = sorted(
            (
                candidate
                for candidate in candidates
                if candidate["id"] not in known_child_candidates
                and candidate.get("state")
                not in {
                    CandidateState.PUBLISHED.value,
                    CandidateState.REJECTED.value,
                    CandidateState.FAILED.value,
                }
                and (
                    (candidate.get("metadata") or {})
                    .get("production_campaign", {})
                    .get("status")
                    not in {"production_failed", "production_cancelled"}
                )
            ),
            key=self._round_number,
        )
        next_round = max(
            [
                *(self._round_number(candidate) for candidate in candidates),
                *(
                    int(child.get("payload", {}).get("campaign_round") or 0)
                    for child in selection_jobs
                ),
            ],
            default=0,
        )
        dispatched: list[dict[str, Any]] = []
        for _index in range(remaining_slots):
            if reusable:
                selected = reusable.pop(0)
                round_number = self._round_number(selected)
                child = self._enqueue_candidate_dag(
                    selected,
                    campaign_id=campaign_id,
                    round_number=round_number,
                    parent_job_id=str(job["id"]),
                )
                if child is None:
                    break
                candidate_id = selected["id"]
                source_id = selected["source_id"]
            else:
                next_round += 1
                round_number = next_round
                if campaign is self.service:
                    selected = campaign.select_production_campaign_candidate(
                        campaign_id,
                        round_number=round_number,
                        stage_callback=stage_callback,
                    )
                    child = self._enqueue_candidate_dag(
                        selected,
                        campaign_id=campaign_id,
                        round_number=round_number,
                        parent_job_id=str(job["id"]),
                    )
                    candidate_id = selected["id"]
                    source_id = selected["source_id"]
                else:
                    child = self.queue.enqueue_production_slot(
                        SELECTION_JOB_KIND,
                        {
                            "campaign_id": campaign_id,
                            "campaign_round": round_number,
                            "campaign_job_id": str(job["id"]),
                        },
                        idempotency_key=(
                            "production-campaign-selection-job:v1:"
                            f"{campaign_id}:{round_number}"
                        ),
                        priority=92,
                        max_attempts=10,
                        queue_limit=self.queue_limit,
                    )
                    candidate_id = ""
                    source_id = ""
                if child is None:
                    break
            dispatched.append(child)
            self._notify(
                stage_callback,
                "candidate_selection_dispatched"
                if child["kind"] == SELECTION_JOB_KIND
                else "candidate_dispatched",
                "succeeded",
                campaign_id=campaign_id,
                round=round_number,
                candidate_id=candidate_id,
                source_id=source_id,
                child_job_id=child["id"],
            )

        active_count = active_work_count + sum(
            child["status"] in self.ACTIVE_STATUSES for child in dispatched
        )
        summary = {
            **base,
            "parallel": True,
            "wip_limit": self.wip_limit,
            "queue_limit": self.queue_limit,
            "queue_count": self.queue.store.production_queue_snapshot()[
                "count"
            ],
            "prepared_buffer_target": max(0, self.wip_limit - 1),
            "prepared_buffer_count": max(0, active_count - 1),
            "active_count": active_count,
            "active_job_ids": [
                child["id"]
                for child in [
                    *active_jobs,
                    *active_selection_jobs,
                    *dispatched,
                ]
                if child["status"] in self.ACTIVE_STATUSES
            ],
            "dispatched_count": len(dispatched),
        }
        raise CampaignTickDeferred(
            summary, retry_after_seconds=self.tick_seconds
        )

    def run_selection(
        self,
        job: dict[str, Any],
        *,
        stage_callback: StageCallback | None = None,
    ) -> dict[str, Any]:
        """Select one candidate outside the short-lived coordinator tick."""
        payload = job["payload"]
        campaign_id = str(payload["campaign_id"])
        round_number = int(payload["campaign_round"])
        parent_job_id = str(payload.get("campaign_job_id") or "")
        existing = next(
            (
                candidate
                for candidate in getattr(
                    self.service, "production_campaign", self.service
                ).production_campaign_candidates(
                    campaign_id
                )
                if self._round_number(candidate) == round_number
                and candidate.get("state")
                not in {
                    CandidateState.REJECTED.value,
                    CandidateState.FAILED.value,
                }
            ),
            None,
        )
        selected = existing or getattr(
            self.service, "production_campaign", self.service
        ).select_production_campaign_candidate(
            campaign_id,
            round_number=round_number,
            stage_callback=stage_callback,
        )
        child = self._enqueue_candidate_dag(
            selected,
            campaign_id=campaign_id,
            round_number=round_number,
            parent_job_id=parent_job_id,
            replace_selection_job_id=str(job["id"]),
        )
        if child is None:
            queue = self.queue.store.production_queue_snapshot()
            raise CampaignCapacityDeferred(
                int(queue["count"]), self.queue_limit
            )
        self._notify(
            stage_callback,
            "candidate_dispatched",
            "succeeded",
            campaign_id=campaign_id,
            round=round_number,
            candidate_id=selected["id"],
            source_id=selected["source_id"],
            child_job_id=child["id"],
        )
        return {
            "campaign_id": campaign_id,
            "round": round_number,
            "candidate_id": selected["id"],
            "source_id": selected["source_id"],
            "child_job_id": child["id"],
        }

    def _enqueue_candidate_dag(
        self,
        selected: dict[str, Any],
        *,
        campaign_id: str,
        round_number: int,
        parent_job_id: str,
        replace_selection_job_id: str = "",
    ) -> dict[str, Any] | None:
        return self.queue.enqueue_production_slot(
            self.CHILD_KIND,
            {
                "candidate_id": selected["id"],
                "execute_publish": True,
                "campaign_id": campaign_id,
                "campaign_round": round_number,
                "parent_job_id": parent_job_id,
            },
            idempotency_key=(
                "production-campaign-candidate-dag:v3:"
                f"{campaign_id}:{selected['id']}"
            ),
            priority=90,
            max_attempts=3,
            queue_limit=self.queue_limit,
            replace_selection_job_id=replace_selection_job_id,
        )

    def _campaign_child_jobs(self, campaign_id: str) -> list[dict[str, Any]]:
        return [
            job
            for job in self.service.store.list_jobs(limit=500)
            if (
                job.get("kind") == self.CHILD_KIND
                or str(job.get("kind") or "").startswith(STAGE_JOB_PREFIX)
            )
            and str(job.get("payload", {}).get("campaign_id") or "")
            == campaign_id
        ]

    def _campaign_selection_jobs(
        self, campaign_id: str
    ) -> list[dict[str, Any]]:
        return [
            job
            for job in self.service.store.list_jobs(limit=500)
            if job.get("kind") == SELECTION_JOB_KIND
            and str(job.get("payload", {}).get("campaign_id") or "")
            == campaign_id
        ]

    @staticmethod
    def _round_number(candidate: dict[str, Any]) -> int:
        return int(
            (
                (candidate.get("metadata") or {})
                .get("production_campaign", {})
                .get("round")
                or 0
            )
        )

    @staticmethod
    def _notify(
        callback: StageCallback | None,
        stage: str,
        status: str,
        **payload: Any,
    ) -> None:
        if callback is not None:
            callback(stage, status, payload)
