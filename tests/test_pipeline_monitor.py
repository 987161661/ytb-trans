from __future__ import annotations

from pathlib import Path
import json

from transfer_hub.config import Settings
from transfer_hub.models import Candidate, LicenseStatus
from transfer_hub.pipeline_monitor import pipeline_snapshot
from transfer_hub.storage import Store


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        root=tmp_path,
        database=tmp_path / "transfer.db",
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
    )


def test_pipeline_snapshot_exposes_first_failed_stage_without_job_payload(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    store = Store(settings.database)
    store.initialize()
    job = store.enqueue_job(
        job_id="job-1",
        kind="discovery.followed",
        payload={"api_key": "must-not-leak"},
        idempotency_key="monitor-test",
    )
    claimed = store.claim_job(
        "worker-1", job["created_at"], "2099-01-01T00:00:00+00:00"
    )
    assert claimed and claimed["id"] == job["id"]
    store.fail_job(
        job["id"],
        "download failed",
        retryable=False,
        delay_seconds=0,
        worker_id="worker-1",
    )
    readiness = {
        "checks": [
            {"name": "youtube_api", "status": "ready", "detail": "", "remediation": ""},
            {"name": "trend_radar", "status": "ready", "detail": "", "remediation": ""},
            {"name": "tool_yt-dlp", "status": "ready", "detail": "", "remediation": ""},
        ]
    }

    result = pipeline_snapshot(store, settings, readiness)

    assert result["parallelism"]["worker_concurrency"] == 5
    assert result["parallelism"]["campaign_wip"] == 5
    assert result["parallelism"]["prepared_buffer_target"] == 4
    assert result["parallelism"]["gpu_memory_budget_gib"] == 20
    assert result["parallelism"]["gpu_memory_in_use_gib"] == 0
    assert result["parallelism"]["gpu_memory_available_gib"] == 20
    assert result["parallelism"]["resource_leases"] == []

    assert result["overall"] == "failed"
    assert result["first_failure"]["stage"] == "acquire"
    assert result["first_failure"]["error"] == "download failed"
    assert "must-not-leak" not in str(result)


def test_pipeline_snapshot_models_post_publish_as_next_round_without_feedback(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    store = Store(settings.database)
    store.initialize()

    result = pipeline_snapshot(store, settings, {"checks": []})

    stages = {stage["key"]: stage for stage in result["stages"]}
    assert "loop" not in stages
    assert stages["feedback"]["label"] == "下一轮搜索选题"


def test_newer_subtitle_success_supersedes_historical_failure(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    store = Store(settings.database)
    store.initialize()
    store.add_receipt(
        "candidate-1",
        "subtitle_compare",
        "failed",
        "old-hash",
        {"error": "old parse failure"},
        "2026-01-01T00:00:00+00:00",
    )
    store.add_receipt(
        "candidate-1",
        "subtitle_compare",
        "succeeded",
        "new-hash",
        {"cache_hit": True},
        "2026-01-01T00:01:00+00:00",
    )
    subtitle = tmp_path / "subtitle.srt"
    subtitle.write_text("subtitle", encoding="utf-8")
    store.save_artifact("candidate-1", "minimax_contextual_subtitle", subtitle)

    result = pipeline_snapshot(store, settings, {"checks": []})
    inventory = store.candidate_evidence_inventory()

    stages = {stage["key"]: stage for stage in result["stages"]}
    assert stages["subtitle"]["status"] == "succeeded"
    assert inventory["artifact_kinds_by_candidate"]["candidate-1"] == {
        "minimax_contextual_subtitle"
    }


def test_audio_separation_has_its_own_monitored_stage(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    store = Store(settings.database)
    store.initialize()
    store.add_receipt(
        "candidate-1",
        "audio_separate",
        "failed",
        "audio-hash",
        {"error": "CUDA out of memory"},
        "2026-01-01T00:00:00+00:00",
    )

    result = pipeline_snapshot(store, settings, {"checks": []})

    stages = {stage["key"]: stage for stage in result["stages"]}
    assert stages["separation"]["status"] == "failed"
    assert result["first_failure"]["stage"] == "separation"
    assert result["first_failure"]["error"] == "CUDA out of memory"


def test_manual_localization_run_marks_current_stage_running(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    store = Store(settings.database)
    store.initialize()
    localization = settings.work_dir / "candidate-1" / "localization"
    localization.mkdir(parents=True)
    (localization / "origin_video.f399.mp4.part").write_bytes(b"x" * (5 * 1024 * 1024))
    (localization / "manual_localization_run.json").write_text(
        json.dumps(
            {
                "run_id": "run-live-123456",
                "candidate_id": "candidate-1",
                "started_at": "2026-01-01T00:00:00+00:00",
                "status": "running",
                "stages": [
                    {
                        "stage": "subtitle_full_context",
                        "status": "succeeded",
                        "finished_at": "2026-01-01T00:04:00+00:00",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    result = pipeline_snapshot(store, settings, {"checks": []})

    stages = {stage["key"]: stage for stage in result["stages"]}
    assert result["overall"] == "running"
    assert result["active_stage"] == "separation"
    assert result["active_candidate_id"] == "candidate-1"
    assert stages["separation"]["status"] == "running"
    assert stages["separation"]["active_detail"] == "正在下载原视频 · 5.0 MB"
    assert any(event["source"] == "manual_run" for event in result["events"])


def test_manual_parallel_group_joins_after_both_branches_finish(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    store = Store(settings.database)
    store.initialize()
    localization = settings.work_dir / "candidate-1" / "localization"
    localization.mkdir(parents=True)
    (localization / "manual_localization_run.json").write_text(
        json.dumps(
            {
                "run_id": "run-parallel-join",
                "candidate_id": "candidate-1",
                "started_at": "2026-01-01T00:00:00+00:00",
                "status": "running",
                "stages": [
                    {
                        "stage": "audio_separation",
                        "status": "succeeded",
                        "finished_at": "2026-01-01T00:03:00+00:00",
                    },
                    {
                        "stage": "subtitle_full_context",
                        "status": "succeeded",
                        "finished_at": "2026-01-01T00:04:00+00:00",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    result = pipeline_snapshot(store, settings, {"checks": []})

    assert result["active_stages"] == ["dubbing"]
    assert result["active_stage"] == "dubbing"


def test_legacy_composite_success_projects_to_all_split_stages(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    store = Store(settings.database)
    store.initialize()
    localization = settings.work_dir / "candidate-1" / "localization"
    localization.mkdir(parents=True)
    (localization / "manual_localization_run.json").write_text(
        json.dumps(
            {
                "run_id": "legacy-composite",
                "candidate_id": "candidate-1",
                "started_at": "2026-01-01T00:00:00+00:00",
                "status": "running",
                "stages": [
                    {
                        "stage": "dubbing_mix_render",
                        "status": "succeeded",
                        "finished_at": "2026-01-01T00:10:00+00:00",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    result = pipeline_snapshot(store, settings, {"checks": []})
    stages = {stage["key"]: stage for stage in result["stages"]}

    assert stages["dubbing"]["status"] == "succeeded"
    assert stages["mix"]["status"] == "succeeded"
    assert stages["render"]["status"] == "succeeded"
    assert stages["quality"]["status"] == "running"


def test_running_production_scopes_future_stage_status_to_current_run(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    store = Store(settings.database)
    store.initialize()
    store.upsert_candidate(
        Candidate(
            id="candidate-current",
            source_id="source-current",
            source_url="https://youtube.test/watch?v=current",
            creator_id="creator-current",
            creator_name="Creator",
            title="Current run",
            topic="science",
            published_at="2026-01-01T00:00:00+00:00",
            license_status=LicenseStatus.AUTHORIZED,
            authorization_ref="contract-1",
        )
    )
    old_final = tmp_path / "old-final.mp4"
    old_final.write_bytes(b"old completed render")
    store.save_artifact("candidate-current", "final_video", old_final)
    store.add_receipt(
        "candidate-current",
        "quality_gate",
        "succeeded",
        "old-quality-hash",
        {},
        "2026-01-01T00:00:00+00:00",
    )
    job = store.enqueue_job(
        job_id="job-current-production",
        kind="candidate.production",
        payload={"candidate_id": "candidate-current"},
        idempotency_key="current-production-monitor",
    )
    claimed = store.claim_job(
        "worker-1", job["created_at"], "2099-01-01T00:00:00+00:00"
    )
    assert claimed and claimed["id"] == job["id"]
    for stage, status in (
        ("subtitle_full_context", "succeeded"),
        ("audio_separation", "succeeded"),
        ("dubbing", "succeeded"),
        ("mix", "running"),
    ):
        store.add_job_stage_event(
            job["id"],
            stage,
            status,
            {"candidate_id": "candidate-current"},
        )

    result = pipeline_snapshot(store, settings, {"checks": []})

    stages = {stage["key"]: stage for stage in result["stages"]}
    assert result["view_mode"] == "current_run"
    assert result["focus_trace_id"] == "job-current-"
    assert stages["dubbing"]["status"] == "succeeded"
    assert stages["mix"]["status"] == "running"
    assert stages["render"]["status"] == "waiting"
    assert stages["quality"]["status"] == "waiting"
    assert stages["quality"]["historical_status"] == "succeeded"


def test_parallel_video_runs_receive_distinct_stable_project_colors(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    store = Store(settings.database)
    store.initialize()
    for suffix, title in (("octopus", "章鱼"), ("math", "数学王国")):
        candidate_id = f"candidate-{suffix}"
        store.upsert_candidate(
            Candidate(
                id=candidate_id,
                source_id=f"source-{suffix}",
                source_url=f"https://youtube.test/watch?v={suffix}",
                creator_id=f"creator-{suffix}",
                creator_name="Creator",
                title=title,
                topic="science",
                published_at="2026-01-01T00:00:00+00:00",
            )
        )
        job = store.enqueue_job(
            job_id=f"job-{suffix}",
            kind="candidate.production",
            payload={"candidate_id": candidate_id},
            idempotency_key=f"production-{suffix}",
        )
        claimed = store.claim_job(
            f"worker-{suffix}",
            job["created_at"],
            "2099-01-01T00:00:00+00:00",
        )
        assert claimed and claimed["id"] == job["id"]
        store.add_job_stage_event(
            job["id"],
            "dubbing",
            "running",
            {"candidate_id": candidate_id},
        )

    first = pipeline_snapshot(store, settings, {"checks": []})
    second = pipeline_snapshot(store, settings, {"checks": []})

    assert first["view_mode"] == "multi_run"
    assert {project["title"] for project in first["projects"]} == {
        "章鱼",
        "数学王国",
    }
    colors = {project["color"] for project in first["projects"]}
    assert len(colors) == 2
    assert first["projects"] == second["projects"]
    dubbing = next(stage for stage in first["stages"] if stage["key"] == "dubbing")
    assert {project["candidate_id"] for project in dubbing["projects"]} == {
        "candidate-octopus",
        "candidate-math",
    }
    assert all(project["status"] == "running" for project in dubbing["projects"])


def test_running_preprocess_job_lights_preproduction_not_screening(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    store = Store(settings.database)
    store.initialize()
    job = store.enqueue_job(
        job_id="job-preprocess",
        kind="candidate.preprocess",
        payload={"candidate_id": "candidate-1"},
        idempotency_key="preprocess-monitor-test",
    )
    claimed = store.claim_job(
        "worker-1", job["created_at"], "2099-01-01T00:00:00+00:00"
    )
    assert claimed and claimed["id"] == job["id"]

    result = pipeline_snapshot(store, settings, {"checks": []})

    stages = {stage["key"]: stage for stage in result["stages"]}
    assert stages["preprocess"]["status"] == "running"
    assert stages["screen"]["status"] != "running"


def test_production_job_exposes_parallel_internal_stages(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    store = Store(settings.database)
    store.initialize()
    job = store.enqueue_job(
        job_id="job-production",
        kind="candidate.production",
        payload={"candidate_id": "candidate-1"},
        idempotency_key="production-monitor-test",
    )
    claimed = store.claim_job(
        "worker-1", job["created_at"], "2099-01-01T00:00:00+00:00"
    )
    assert claimed and claimed["id"] == job["id"]
    store.add_job_stage_event(
        job["id"],
        "cover_generation",
        "running",
        {"candidate_id": "candidate-1"},
    )
    store.add_job_stage_event(
        job["id"],
        "description_generation",
        "running",
        {"candidate_id": "candidate-1"},
    )

    result = pipeline_snapshot(store, settings, {"checks": []})

    assert set(result["active_stages"]) == {"cover", "description"}
    assert result["active_candidate_id"] == "candidate-1"
    stages = {stage["key"]: stage for stage in result["stages"]}
    assert stages["preprocess"]["status"] != "running"


def test_latest_failed_production_remains_monitor_focus_and_redacts_secrets(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    store = Store(settings.database)
    store.initialize()
    job = store.enqueue_job(
        job_id="job-latest-octopus",
        kind="candidate.production",
        payload={"candidate_id": "octopus"},
        idempotency_key="latest-octopus-monitor",
        max_attempts=1,
    )
    claimed = store.claim_job(
        "worker-1", job["created_at"], "2099-01-01T00:00:00+00:00"
    )
    assert claimed
    store.add_job_stage_event(
        job["id"],
        "publish",
        "failed",
        {
            "candidate_id": "octopus",
            "error": "TLS EOF access_key=do-not-expose&ts=1",
        },
    )
    store.fail_job(
        job["id"],
        "TLS EOF access_key=do-not-expose&ts=1",
        retryable=False,
        delay_seconds=0,
        worker_id="worker-1",
    )

    result = pipeline_snapshot(store, settings, {"checks": []})

    assert result["focus_candidate_id"] == "octopus"
    assert result["first_failure"]["stage"] == "publish"
    assert "do-not-expose" not in repr(result)
    assert "<redacted>" in result["first_failure"]["error"]


def test_focus_run_exposes_title_and_scopes_recent_events_from_history(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    store = Store(settings.database)
    store.initialize()
    for candidate_id, title in (
        ("candidate-history", "An older completed production"),
        (
            "candidate-current",
            "The Insane Biology of: The Octopus — Complete Chinese Edition",
        ),
    ):
        store.upsert_candidate(
            Candidate(
                id=candidate_id,
                source_id=f"source-{candidate_id}",
                source_url=f"https://youtube.test/watch?v={candidate_id}",
                creator_id=f"creator-{candidate_id}",
                creator_name="Creator",
                title=title,
                topic="science",
                published_at="2026-01-01T00:00:00+00:00",
            )
        )

    old_job = store.enqueue_job(
        job_id="run-history-00000001",
        kind="candidate.production",
        payload={"candidate_id": "candidate-history"},
        idempotency_key="focus-history",
        max_attempts=1,
    )
    old_claim = store.claim_job(
        "worker-history",
        old_job["created_at"],
        "2099-01-01T00:00:00+00:00",
    )
    assert old_claim
    store.add_job_stage_event(
        old_job["id"],
        "quality_gate",
        "failed",
        {
            "candidate_id": "candidate-history",
            "error": "historical quality failure",
        },
    )
    store.fail_job(
        old_job["id"],
        "historical quality failure",
        retryable=False,
        delay_seconds=0,
        worker_id="worker-history",
    )

    current_job = store.enqueue_job(
        job_id="run-current-00000002",
        kind="candidate.production",
        payload={"candidate_id": "candidate-current"},
        idempotency_key="focus-current",
    )
    current_claim = store.claim_job(
        "worker-current",
        current_job["created_at"],
        "2099-01-01T00:00:00+00:00",
    )
    assert current_claim
    store.add_job_stage_event(
        current_job["id"],
        "cover_generation",
        "running",
        {"candidate_id": "candidate-current"},
    )

    result = pipeline_snapshot(store, settings, {"checks": []})

    assert result["focus_title"] == (
        "The Insane Biology of: The Octopus — Complete Chinese Edition"
    )
    assert result["focus_candidate_id"] == "candidate-current"
    assert result["focus_run_id"] == current_job["id"]
    assert result["focus_trace_id"] == current_job["id"][:12]
    assert result["events"]
    assert {
        event.get("run_id") for event in result["events"]
    } == {current_job["id"]}
    assert {
        event.get("candidate_id") for event in result["events"]
    } == {"candidate-current"}
    assert any(
        event.get("run_id") == old_job["id"]
        for event in result["all_events"]
    )
    assert {project["candidate_id"] for project in result["projects"]} == {
        "candidate-current"
    }


def test_cover_and_description_are_independently_visible_pipeline_stages(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    store = Store(settings.database)
    store.initialize()
    store.upsert_candidate(
        Candidate(
            id="candidate-1",
            source_id="source-1",
            source_url="https://youtube.test/watch?v=source-1",
            creator_id="creator-1",
            creator_name="Creator",
            title="Test",
            topic="science",
            published_at="2026-01-01T00:00:00+00:00",
        )
    )
    cover = tmp_path / "cover.png"
    cover.write_bytes(b"cover")
    store.save_artifact("candidate-1", "cover", cover)

    result = pipeline_snapshot(store, settings, {"checks": []})

    stages = {stage["key"]: stage for stage in result["stages"]}
    assert stages["cover"]["status"] == "succeeded"
    assert stages["description"]["status"] == "ready"


def test_active_candidate_jobs_populate_clickable_video_queue(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    store = Store(settings.database)
    store.initialize()
    store.upsert_candidate(
        Candidate(
            id="candidate-active",
            source_id="video-active",
            source_url="https://youtube.test/watch?v=active",
            creator_id="creator-active",
            creator_name="Physics Lab",
            title="Active physics video",
            topic="physics",
            published_at="2026-01-01T00:00:00+00:00",
            views=123456,
            thumbnail_url="https://img.test/active.jpg",
            license_status=LicenseStatus.AUTHORIZED,
            authorization_ref="contract-active",
        )
    )
    job = store.enqueue_job(
        job_id="job-active-subtitle",
        kind="candidate.production.stage.localization",
        payload={"candidate_id": "candidate-active", "stage_id": "localization"},
        idempotency_key="active-subtitle-monitor",
    )
    claimed = store.claim_job(
        "worker-active", job["created_at"], "2099-01-01T00:00:00+00:00"
    )
    assert claimed
    store.add_job_stage_event(
        job["id"],
        "subtitle_full_context",
        "running",
        {"candidate_id": "candidate-active"},
    )

    result = pipeline_snapshot(store, settings, {"checks": []})

    assert result["version"] == "pipeline-monitor-v3"
    assert len(result["video_queue"]) == 1
    queued = result["video_queue"][0]
    assert queued["candidate_id"] == "candidate-active"
    assert queued["creator"] == "Physics Lab"
    assert queued["views"] == 123456
    assert queued["status"] == "running"
    assert queued["current_stage"] == "subtitle"
    assert queued["elapsed_ms"] is not None
    assert queued["updated_at"]
    assert queued["color"].startswith("#")
