from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..tasks import TaskQueue


DAG_PROTOCOL = "candidate-production-dag-v2"
DAG_JOB_KIND = "candidate.production.dag"
STAGE_JOB_PREFIX = "candidate.production.stage."
SCHEDULING_POLICY = "finish-line-first-v1"


@dataclass(frozen=True)
class ProductionStage:
    stage_id: str
    depends_on: tuple[str, ...]
    priority: int
    max_attempts: int = 3

    @property
    def kind(self) -> str:
        return f"{STAGE_JOB_PREFIX}{self.stage_id}"


PRODUCTION_STAGES = (
    ProductionStage("approval", (), 80, 1),
    ProductionStage("localization", ("approval",), 72, 3),
    ProductionStage("intelligence", ("localization",), 84, 3),
    ProductionStage("cover", ("intelligence",), 88, 3),
    ProductionStage("description", ("intelligence",), 88, 2),
    ProductionStage("final_approval", ("cover", "description"), 92, 1),
    ProductionStage("quality", ("final_approval",), 96, 2),
    ProductionStage("publish", ("quality",), 100, 3),
)


class CandidateProductionDag:
    """Materialize one candidate's recoverable production dependency graph."""

    def __init__(self, queue: TaskQueue) -> None:
        self.queue = queue

    def dispatch(self, root_job: dict[str, Any]) -> dict[str, Any]:
        payload = dict(root_job["payload"])
        candidate_id = str(payload["candidate_id"])
        campaign_id = str(payload.get("campaign_id") or "")
        campaign_round = int(payload.get("campaign_round") or 0)
        engine_id = str(payload.get("engine_id") or "")
        profile = str(payload.get("profile") or "")
        common_payload = {
            "candidate_id": candidate_id,
            "campaign_id": campaign_id,
            "campaign_round": campaign_round,
            "campaign_job_id": str(payload.get("parent_job_id") or ""),
            "dag_job_id": str(root_job["id"]),
            "dag_protocol": DAG_PROTOCOL,
            "execute_publish": bool(payload.get("execute_publish", True)),
            "engine_id": engine_id,
            "profile": profile,
        }
        jobs_by_stage: dict[str, dict[str, Any]] = {}
        for stage in PRODUCTION_STAGES:
            dependencies = (
                [str(root_job["id"])]
                if not stage.depends_on
                else [
                    str(jobs_by_stage[dependency]["id"])
                    for dependency in stage.depends_on
                ]
            )
            stage_job = self.queue.enqueue(
                stage.kind,
                {**common_payload, "stage_id": stage.stage_id},
                idempotency_key=(
                    f"{DAG_PROTOCOL}:{campaign_id or 'manual'}:"
                    f"{candidate_id}:{engine_id or 'default'}:"
                    f"{profile or 'default'}:{stage.stage_id}"
                ),
                priority=stage.priority,
                max_attempts=stage.max_attempts,
                depends_on=dependencies,
            )
            jobs_by_stage[stage.stage_id] = stage_job
        return {
            "candidate_id": candidate_id,
            "campaign_id": campaign_id,
            "round": campaign_round,
            "dag_protocol": DAG_PROTOCOL,
            "scheduling_policy": SCHEDULING_POLICY,
            "dag_job_id": str(root_job["id"]),
            "engine_id": engine_id,
            "profile": profile,
            "stage_jobs": {
                stage_id: {
                    "id": job["id"],
                    "kind": job["kind"],
                    "status": job["status"],
                    "depends_on": [
                        dependency["id"]
                        for dependency in self.queue.store.job_dependencies(
                            job["id"]
                        )
                    ],
                }
                for stage_id, job in jobs_by_stage.items()
            },
        }
