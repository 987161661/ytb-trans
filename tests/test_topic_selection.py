from __future__ import annotations

import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pytest

from transfer_hub.adapters.pi_topic_editor import (
    validate_topic_editor_response,
)
from transfer_hub.config import Settings
from transfer_hub.models import Candidate, LicenseStatus
from transfer_hub.selection import (
    SCORING_VERSION,
    WEIGHTS,
    combine_score,
    duration_score,
    objective_score,
)
from transfer_hub.service import TransferService
from transfer_hub.selection_feedback import SelectionWeightCalibrator


class FakeDiscovery:
    def discover_creator(self, creator, *, include_archive=False):
        assert include_archive is True
        output = []
        for index in range(4):
            source_id = f"{creator['channel_id']}-video-{index}"
            output.append(
                Candidate(
                    id=f"candidate-{source_id}",
                    source_id=source_id,
                    source_url=f"https://www.youtube.com/watch?v={source_id}",
                    creator_id=creator["id"],
                    creator_name=creator["name"],
                    title=f"Interesting science subject {source_id}",
                    topic="science",
                    published_at=datetime.now(timezone.utc).isoformat(),
                    duration_seconds=600 + index * 30,
                    views=10_000 + index * 1_000,
                    likes=800 + index * 20,
                    comments=60 + index,
                    license_status=LicenseStatus(
                        creator["license_status"]
                    ),
                    authorization_ref=creator["authorization_ref"],
                    metadata={
                        "source_description": "A broad, evergreen science explainer.",
                        "creator_subscriber_count": 100_000,
                    },
                )
            )
        return output


class FakeTopicEditor:
    def __init__(self):
        self.calls = []

    def score_batch(self, candidates, *, cached_scores=None):
        cached_scores = cached_scores or {}
        self.calls.append(
            {
                "candidate_ids": [
                    item["candidate_id"] for item in candidates
                ],
                "cached_ids": sorted(cached_scores),
            }
        )
        scores = []
        for position, item in enumerate(candidates):
            candidate_id = item["candidate_id"]
            if candidate_id in cached_scores:
                scores.append(cached_scores[candidate_id]["subjective"])
                continue
            scores.append(
                {
                    "candidate_id": candidate_id,
                    "audience_breadth": 50 + position,
                    "timeliness": 20,
                    "topic": 40 + position,
                    "political_or_current_affairs": False,
                    "confidence": 0.8,
                    "rationale": "Synthetic batch-relative score.",
                    "evidence_refs": ["fixture"],
                }
            )
        return {
            "protocol": "pi-minimax-topic-editor-v1",
            "model": "fake/minimax",
            "scores": scores,
            "audit_events": [{"event": "fixture"}],
            "usage": {},
        }


def configured(root: Path) -> Settings:
    return Settings(
        root=root,
        database=root / "data.db",
        work_dir=root / "work",
        model_path=root / "model.json",
        minimax_api_key="fixture-secret",
        minimax_enabled=True,
        selection_creator_sample_size=10,
        selection_videos_per_creator=2,
        selection_pi_script=root / "unused.mjs",
        krillin_repo=root / "components/KrillinAI",
        krillin_executable=root
        / "components/KrillinAI/build/krillinai-cli.exe",
        social_repo=root / "components/social-auto-upload",
        social_python=root / ".venv/Scripts/python.exe",
    )


def add_creators(service: TransferService, *, authorized: bool = True) -> None:
    for index in range(10):
        creator = service.add_creator(
            f"Creator {index}",
            f"https://www.youtube.com/@creator{index}/videos",
            f"UC-{index}",
            ["science"],
            "authorized" if authorized else "unknown",
            f"contract://creator-{index}" if authorized else "",
        )
        if not authorized:
            service.set_creator_authorization(
                creator["id"], authorized=False, source="test"
            )


def test_objective_contract_and_negative_subjective_scores() -> None:
    assert duration_score(300) == 100
    assert duration_score(900) == 100
    assert duration_score(60) < duration_score(300)
    assert duration_score(1800) == 0
    objective = objective_score(
        {
            "duration_seconds": 600,
            "views": 1_000_000,
            "likes": 50_000,
            "comments": 2_000,
            "published_at": datetime.now(timezone.utc).isoformat(),
            "metadata": {"creator_subscriber_count": 500_000},
        },
        None,
        {"status": "clear"},
    )
    combined = combine_score(
        objective,
        {
            "candidate_id": "candidate-1",
            "audience_breadth": -50,
            "timeliness": -100,
            "topic": -100,
            "political_or_current_affairs": False,
        },
    )
    assert sum(WEIGHTS.values()) == pytest.approx(1.0)
    assert combined["total_score"] < 0
    assert set(combined["components"]) == set(WEIGHTS)


def test_pi_response_enforces_full_coverage_and_politics_floor() -> None:
    ids = [f"candidate-{index}" for index in range(20)]
    scores = [
        {
            "candidate_id": candidate_id,
            "audience_breadth": 10,
            "timeliness": 20,
            "topic": 30,
            "political_or_current_affairs": index == 0,
            "confidence": 0.7,
            "rationale": "fixture",
            "evidence_refs": [],
        }
        for index, candidate_id in enumerate(ids)
    ]
    result = validate_topic_editor_response(
        {
            "protocol": "pi-minimax-topic-editor-v1",
            "model": "fake",
            "scores": scores,
        },
        ids,
    )
    assert result["scores"][0]["topic"] == -100
    with pytest.raises(ValueError, match="coverage mismatch"):
        validate_topic_editor_response(
            {
                "protocol": "pi-minimax-topic-editor-v1",
                "scores": scores[:-1],
            },
            ids,
        )


def test_exact_ten_by_two_batch_scores_and_reuses_candidate_pool() -> None:
    with tempfile.TemporaryDirectory() as temp:
        service = TransferService(configured(Path(temp)))
        service.initialize()
        add_creators(service)
        service.discovery = FakeDiscovery()
        editor = FakeTopicEditor()
        service.topic_editor = editor
        service.check_candidate_duplicate = lambda candidate_id: {
            "entity_type": "candidate",
            "entity_id": candidate_id,
            "status": "clear",
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }

        first = service.create_topic_selection_batch(seed="repeatable-seed")
        first_ids = first["payload"]["candidate_ids"]
        creator_counts = Counter(
            service.store.get_candidate(candidate_id)["creator_id"]
            for candidate_id in first_ids
        )

        assert first["status"] == "ready_for_production"
        assert len(first["payload"]["creator_ids"]) == 10
        assert len(first_ids) == 20
        assert set(creator_counts.values()) == {2}
        scores = service.store.list_selection_scores(
            scoring_version=SCORING_VERSION
        )
        assert len(scores) == 20
        assert Counter(item["pool_status"] for item in scores) == {
            "available": 19,
            "selected": 1,
        }
        assert scores[0]["candidate_id"] == first["selected_candidate_id"]

        second = service.create_topic_selection_batch(seed="repeatable-seed")
        assert second["selected_candidate_id"] != first["selected_candidate_id"]
        assert editor.calls[1]["cached_ids"]
        assert any(
            item["cache_reused"] for item in second["payload"]["ranking"]
        )


def test_highest_unauthorized_topic_waits_instead_of_bypassing_rights() -> None:
    with tempfile.TemporaryDirectory() as temp:
        service = TransferService(configured(Path(temp)))
        service.initialize()
        add_creators(service, authorized=False)
        service.discovery = FakeDiscovery()
        service.topic_editor = FakeTopicEditor()
        service.check_candidate_duplicate = lambda candidate_id: {
            "entity_type": "candidate",
            "entity_id": candidate_id,
            "status": "clear",
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }

        batch = service.create_topic_selection_batch(seed="authorization-gate")

        assert batch["status"] == "awaiting_authorization"
        assert batch["payload"]["production_ready"] is False
        selected_score = service.store.get_selection_score(
            batch["selected_candidate_id"], SCORING_VERSION
        )
        assert selected_score is not None
        assert selected_score["pool_status"] == "selected"


def test_bilibili_outcomes_can_recalibrate_all_six_score_parameters(
    tmp_path: Path,
) -> None:
    rows = []
    for index in range(20):
        components = {
            name: float((index * (position + 3) * 7) % 201 - 100)
            for position, name in enumerate(WEIGHTS)
        }
        components["duration"] = abs(components["duration"])
        components["youtube_performance"] = abs(
            components["youtube_performance"]
        )
        components["bilibili_originality"] = abs(
            components["bilibili_originality"]
        )
        rows.append(
            {
                "score": {"components": components},
                "outcome": {
                    "views_12h": 1_000 + index * 500,
                    "likes_12h": 50 + index * 10,
                    "comments_12h": 5 + index,
                },
            }
        )
    calibrator = SelectionWeightCalibrator(
        tmp_path / "selection-weights.json", min_samples=20
    )

    trained = calibrator.train(rows)

    assert trained["trained"] is True
    assert set(trained["weights"]) == set(WEIGHTS)
    assert sum(trained["weights"].values()) == pytest.approx(1.0, abs=1e-5)
    assert calibrator.profile()["version"].startswith("feedback-")
