from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import pytest

from transfer_hub.config import Settings
from transfer_hub.feedback import enqueue_next_metric_collection
from transfer_hub.feedback_analysis import (
    FEEDBACK_AGENT_PROTOCOL,
    FeedbackAnalysisCoordinator,
    build_feedback_evidence,
    validate_feedback_analysis,
)
from transfer_hub.models import Candidate, CandidateState, LicenseStatus
from transfer_hub.monitor import BilibiliMetricsUnavailable
from transfer_hub.service import TransferService
from transfer_hub.tasks import TaskQueue


def make_service(root: Path) -> TransferService:
    service = TransferService(
        Settings(
            root=root,
            database=root / "data.db",
            work_dir=root / "work",
            model_path=root / "model.json",
        )
    )
    service.initialize()
    return service


def published_candidate(
    *, candidate_id: str = "candidate-feedback", hours_ago: float = 0
) -> Candidate:
    published_at = datetime.now(timezone.utc) - timedelta(hours=hours_ago)
    return Candidate(
        id=candidate_id,
        source_id=f"source-{candidate_id}",
        source_url="https://www.youtube.com/watch?v=feedback",
        creator_id="creator-feedback",
        creator_name="Feedback Lab",
        title="A measurable publication",
        topic="science",
        published_at=published_at.isoformat(),
        thumbnail_url="https://i.ytimg.com/vi/feedback/hqdefault.jpg",
        license_status=LicenseStatus.AUTHORIZED,
        authorization_ref="contract://feedback",
        state=CandidateState.PUBLISHED,
        metadata={
            "bilibili_bvid": "BV1234567890",
            "bilibili_published_at": published_at.isoformat(),
        },
    )


def test_historical_backfill_enqueues_only_latest_due_window(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    candidate = published_candidate(hours_ago=4)
    service.store.upsert_candidate(candidate)

    job = enqueue_next_metric_collection(
        TaskQueue(service.store),
        service.store.get_candidate(candidate.id),
        backfill=True,
    )

    assert job is not None
    assert job["kind"] == "metrics.capture"
    assert job["payload"]["window"] == "3h"
    assert job["payload"]["backfill"] is True


def test_backfill_never_fabricates_an_older_missing_window(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    candidate = published_candidate(hours_ago=8 * 24)
    service.store.upsert_candidate(candidate)
    service.store.record_metric_snapshot(
        candidate_id=candidate.id,
        bvid="BV1234567890",
        window="7d",
        visibility="visible",
        metrics={"views": 10, "likes": 0, "comments": 0},
        source="test",
    )

    job = enqueue_next_metric_collection(
        TaskQueue(service.store),
        service.store.get_candidate(candidate.id),
        backfill=True,
    )

    assert job is not None
    assert job["payload"]["window"] == "14d"


def test_visible_zero_and_not_visible_are_distinct_dashboard_states(
    tmp_path: Path,
) -> None:
    service = make_service(tmp_path)
    candidate = published_candidate(hours_ago=2)
    service.store.upsert_candidate(candidate)
    service.store.record_metric_snapshot(
        candidate_id=candidate.id,
        bvid="BV1234567890",
        window="15m",
        visibility="visible",
        metrics={
            "views": 0,
            "likes": 0,
            "comments": 0,
            "coins": 0,
            "favorites": 0,
            "danmaku": 0,
            "shares": 0,
        },
        source="test",
    )
    service.store.record_metric_snapshot(
        candidate_id=candidate.id,
        bvid="BV1234567890",
        window="1h",
        visibility="not_visible",
        metrics=None,
        source="test",
        error="publication under review",
    )

    dashboard = service.store.playback_dashboard()

    assert dashboard["summary"]["covered"] == 1
    assert dashboard["summary"]["visible"] == 0
    assert dashboard["summary"]["not_visible"] == 1
    assert dashboard["summary"]["total_views"] == 0
    assert dashboard["videos"][0]["status"] == "not_visible"
    assert dashboard["videos"][0]["latest"]["views"] == 0


def test_12h_capture_preserves_legacy_training_outcome(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    candidate = published_candidate(hours_ago=13)
    service.store.upsert_candidate(candidate)

    class Collector:
        def collect(self, _bvid: str) -> dict[str, int]:
            return {
                "views": 321,
                "likes": 12,
                "comments": 4,
                "coins": 3,
                "favorites": 8,
                "danmaku": 2,
                "shares": 1,
            }

    snapshot = service.capture_publication_metrics(
        candidate.id, "12h", metrics_collector=Collector()
    )

    assert snapshot["visibility"] == "visible"
    assert snapshot["coins"] == 3
    assert service.store.has_outcome(candidate.id) is True
    assert service.store.training_rows()[0][1] == (321, 12, 4)


def test_unobservable_publication_is_saved_without_fake_zeroes(
    tmp_path: Path,
) -> None:
    service = make_service(tmp_path)
    candidate = published_candidate(hours_ago=1)
    service.store.upsert_candidate(candidate)

    class Collector:
        def collect(self, _bvid: str) -> dict[str, int]:
            raise BilibiliMetricsUnavailable("not public", code=-404)

    snapshot = service.capture_publication_metrics(
        candidate.id, "1h", metrics_collector=Collector()
    )

    assert snapshot["visibility"] == "not_visible"
    assert snapshot["views"] is None
    assert snapshot["error"] == "not public"


def test_console_exposes_playback_feedback_page() -> None:
    root = Path(__file__).parents[1] / "src" / "transfer_hub" / "static"
    html = (root / "index.html").read_text(encoding="utf-8")
    javascript = (root / "app.js").read_text(encoding="utf-8")

    assert 'data-page-link="playback"' in html
    assert 'id="playback-lifecycle-chart"' in html
    assert 'id="playback-search"' in html
    assert 'data-playback-filter="attention"' in html
    assert 'id="playback-pagination"' in html
    assert 'id="playback-analysis-summary"' in html
    assert 'data-action="playback-analysis"' in html
    assert "function renderPlayback" in javascript
    assert "function renderPlaybackLedger" in javascript
    assert "function renderPlaybackAnalysis" in javascript
    assert '"/playback/collection/backfill?limit=25"' in javascript


def test_feedback_analysis_is_persisted_as_advisory_only(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    for index, views in enumerate((12, 30)):
        candidate = published_candidate(
            candidate_id=f"candidate-analysis-{index}", hours_ago=13
        )
        service.store.upsert_candidate(candidate)
        service.store.record_metric_snapshot(
            candidate_id=candidate.id,
            bvid="BV1234567890",
            window="12h",
            visibility="visible",
            metrics={
                "views": views,
                "likes": index,
                "comments": 0,
                "coins": 0,
                "favorites": 0,
                "danmaku": 0,
                "shares": 0,
            },
            source="test",
        )

    class Analyst:
        model = "fixture/minimax"

        def analyze(self, evidence):
            assert evidence["protocol"] == FEEDBACK_AGENT_PROTOCOL
            assert evidence["analysis_brief"]["protocol"] == (
                "bilibili-distribution-screen-v2"
            )
            assert len(evidence["analysis_brief"]["case_shortlist"]) <= 8
            assert len(evidence["analysis_brief"]["segment_candidates"]) <= 20
            reference = evidence["cases"][0]["evidence_ref"]
            return {
                "protocol": FEEDBACK_AGENT_PROTOCOL,
                "advisory_only": True,
                "strategy_change_requested": False,
                "summary": "当前样本只足以形成初步观察，不能直接调整生产策略。",
                "confidence": 0.4,
                "sample_assessment": {
                    "maturity": "preliminary",
                    "limitations": ["样本量小"],
                },
                "findings": [
                    {
                        "area": "data_quality",
                        "signal": "只有两条同时间窗样本，结论不稳定。",
                        "direction": "insufficient",
                        "confidence": 0.9,
                        "evidence_refs": [reference],
                    }
                ],
                "recommendations": [],
                "abstentions": ["暂不提出调权建议"],
                "model": "fixture/minimax",
                "usage": {},
                "audit_events": [],
            }

    result = FeedbackAnalysisCoordinator(
        service.store, Analyst(), max_cases=10
    ).run(force=True)

    assert result["status"] == "succeeded"
    assert result["result"]["strategy_state"] == "unchanged"
    assert result["result"]["review_status"] == "awaiting_operator_review"
    assert service.store.latest_feedback_analysis()["id"] == result["id"]


def test_feedback_coordinator_depends_on_provider_and_run_repository() -> None:
    evidence = {
        "protocol": FEEDBACK_AGENT_PROTOCOL,
        "dataset": {"case_count": 1, "window_counts": {"3h": 1}},
        "cases": [{"evidence_ref": "case:one"}],
        "segments": [],
        "evidence_refs": ["dataset:summary", "case:one"],
    }

    class Provider:
        def build(self, *, max_cases: int):
            assert max_cases == 10
            return evidence

    class Repository:
        latest = None

        def latest_feedback_analysis(self):
            return self.latest

        def create_feedback_analysis(self, **values):
            self.latest = {
                "id": values["run_id"],
                "status": "running",
                "input_hash": values["input_hash"],
            }
            return self.latest

        def complete_feedback_analysis(self, run_id, *, result, model):
            self.latest = {
                "id": run_id,
                "status": "succeeded",
                "model": model,
                "result": result,
            }
            return self.latest

        def fail_feedback_analysis(self, run_id, *, error):
            self.latest = {"id": run_id, "status": "failed", "error": error}
            return self.latest

    class Analyst:
        model = "fixture/minimax"

        def analyze(self, _evidence):
            return {
                "protocol": FEEDBACK_AGENT_PROTOCOL,
                "advisory_only": True,
                "automatic_apply": False,
                "strategy_change_requested": False,
                "summary": "The isolated provider evidence is sufficient for a no-change fixture analysis.",
                "confidence": 0.2,
                "sample_assessment": {
                    "maturity": "insufficient",
                    "limitations": ["single sample"],
                },
                "findings": [
                    {
                        "area": "data_quality",
                        "signal": "Only one independent sample is currently available.",
                        "direction": "insufficient",
                        "confidence": 0.9,
                        "evidence_refs": ["case:one"],
                    }
                ],
                "recommendations": [],
                "abstentions": ["no strategy proposal"],
                "model": self.model,
                "usage": {},
                "audit_events": [],
            }

    repository = Repository()
    result = FeedbackAnalysisCoordinator(
        repository,
        Analyst(),
        data_provider=Provider(),
        max_cases=10,
    ).run(force=True)

    assert result["status"] == "succeeded"
    assert result["result"]["analyst_receipt"]["plugin_id"] == (
        "injected.feedback-analyst"
    )
    assert result["result"]["strategy_state"] == "unchanged"


def test_feedback_analysis_brief_is_bounded_and_materially_smaller(
    tmp_path: Path,
) -> None:
    service = make_service(tmp_path)
    for index in range(12):
        candidate = published_candidate(
            candidate_id=f"candidate-brief-{index}", hours_ago=13
        )
        candidate.title = (
            f"为什么第{index}个实验值得复现？"
            if index % 2
            else f"第{index}个实验观察记录"
        )
        candidate.metadata["bilibili_bvid"] = f"BV{index:010d}"
        service.store.upsert_candidate(candidate)
        service.store.record_metric_snapshot(
            candidate_id=candidate.id,
            bvid=f"BV{index:010d}",
            window="12h",
            visibility="visible",
            metrics={
                "views": index * 10,
                "likes": index % 3,
                "comments": 0,
                "coins": 0,
                "favorites": 0,
                "danmaku": 0,
                "shares": 0,
            },
            source="test",
        )

    evidence = build_feedback_evidence(service.store, max_cases=60)
    full_size = len(
        json.dumps(
            {
                "dataset": evidence["dataset"],
                "segments": evidence["segments"],
                "cases": evidence["cases"],
            },
            ensure_ascii=False,
        )
    )
    brief_size = len(json.dumps(evidence["analysis_brief"], ensure_ascii=False))

    assert evidence["analysis_brief"]["data_quality"]["case_count"] == 12
    assert len(evidence["analysis_brief"]["case_shortlist"]) <= 8
    assert len(evidence["analysis_brief"]["segment_candidates"]) <= 20
    assert brief_size < full_size * 0.5


def test_feedback_analysis_rejects_publish_timing_changes() -> None:
    response = {
        "protocol": FEEDBACK_AGENT_PROTOCOL,
        "advisory_only": True,
        "strategy_change_requested": False,
        "summary": "这是一条长度足够的只读反馈分析总结，不会自动生效。",
        "confidence": 0.5,
        "sample_assessment": {"maturity": "preliminary", "limitations": []},
        "findings": [
            {
                "area": "selection",
                "signal": "选题证据目前仍然有限。",
                "direction": "insufficient",
                "confidence": 0.5,
                "evidence_refs": ["dataset:summary"],
            }
        ],
        "recommendations": [
            {
                "lever": "selection",
                "action": "调整发布时间以获得更多曝光",
                "reason": "fixture",
                "confidence": 0.4,
                "evidence_refs": ["dataset:summary"],
                "requires_experiment": True,
            }
        ],
    }

    with pytest.raises(ValueError, match="frozen policy"):
        validate_feedback_analysis(response, {"dataset:summary"})
