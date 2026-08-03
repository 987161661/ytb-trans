from __future__ import annotations

import json
from pathlib import Path

import pytest

from transfer_hub.application.audio_rework import (
    AUDIO_REWORK_JOB_KIND,
    AudioReworkBatchDeferred,
    AudioReworkBatchScheduler,
)
from transfer_hub.storage import Store
from transfer_hub.tasks import TaskQueue


def _store(tmp_path: Path) -> Store:
    store = Store(tmp_path / "audio-rework.sqlite3")
    store.initialize()
    return store


def test_audio_rework_batch_never_materializes_more_than_eight_videos(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    manifest = tmp_path / "migration.json"
    manifest.write_text(
        json.dumps(
            {
                "target_protocols": {"dubbing": "continuous-v3"},
                "candidates": [
                    {
                        "candidate_id": f"candidate-{index}",
                        "candidate_state": "published",
                        "old_protocols": {"dubbing": "old"},
                    }
                    for index in range(10)
                ],
            }
        ),
        encoding="utf-8",
    )
    scheduler = AudioReworkBatchScheduler(
        TaskQueue(store), queue_limit=8, tick_seconds=1
    )

    with pytest.raises(AudioReworkBatchDeferred):
        scheduler.run(manifest)

    jobs = [
        job
        for job in store.list_jobs(limit=20)
        if job["kind"] == AUDIO_REWORK_JOB_KIND
    ]
    assert len(jobs) == 8
    assert store.production_queue_snapshot()["count"] == 8

    with store.connect() as connection:
        connection.execute(
            "UPDATE jobs SET status='succeeded' WHERE kind=?",
            (AUDIO_REWORK_JOB_KIND,),
        )

    with pytest.raises(AudioReworkBatchDeferred):
        scheduler.run(manifest)

    jobs = [
        job
        for job in store.list_jobs(limit=20)
        if job["kind"] == AUDIO_REWORK_JOB_KIND
    ]
    assert len(jobs) == 10
    assert store.production_queue_snapshot()["count"] == 2

    with store.connect() as connection:
        connection.execute(
            "UPDATE jobs SET status='succeeded' WHERE kind=?",
            (AUDIO_REWORK_JOB_KIND,),
        )

    result = scheduler.run(manifest)

    assert result["ok"] is True
    assert result["materialized_job_count"] == 10
