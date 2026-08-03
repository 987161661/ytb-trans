from __future__ import annotations

from transfer_hub.application.task_catalog import TransferTaskCatalog
from transfer_hub.application.audio_rework import (
    AUDIO_REWORK_BATCH_JOB_KIND,
    AUDIO_REWORK_JOB_KIND,
)
from transfer_hub.application.fault_recovery import FAULT_RETRY_BATCH_JOB_KIND
from transfer_hub.application.production_campaign import SELECTION_JOB_KIND
from transfer_hub.application.production_dag import DAG_JOB_KIND, STAGE_JOB_PREFIX
from transfer_hub.feedback import METRIC_JOB_KIND
from transfer_hub.application.module_regression import MODULE_REGRESSION_JOB_KIND


def test_catalog_preserves_the_complete_durable_job_kind_contract() -> None:
    catalog = TransferTaskCatalog(object(), object())

    assert set(catalog.handlers()) == {
        "radar.scan",
        "discovery.followed",
        "discovery.topic",
        "youtube.radar",
        "dedupe.all",
        "selection.batch",
        "candidate.preprocess",
        "candidate.localize",
        "production.campaign",
        FAULT_RETRY_BATCH_JOB_KIND,
        SELECTION_JOB_KIND,
        "candidate.production",
        AUDIO_REWORK_JOB_KIND,
        AUDIO_REWORK_BATCH_JOB_KIND,
        DAG_JOB_KIND,
        f"{STAGE_JOB_PREFIX}approval",
        f"{STAGE_JOB_PREFIX}localization",
        f"{STAGE_JOB_PREFIX}intelligence",
        f"{STAGE_JOB_PREFIX}cover",
        f"{STAGE_JOB_PREFIX}description",
        f"{STAGE_JOB_PREFIX}final_approval",
        f"{STAGE_JOB_PREFIX}quality",
        f"{STAGE_JOB_PREFIX}publish",
        "candidate.subtitle_compare",
        "candidate.audio_separate",
        "monitor.once",
        METRIC_JOB_KIND,
        MODULE_REGRESSION_JOB_KIND,
    }
