from __future__ import annotations

from pathlib import Path

import pytest

from transfer_hub.core.feedback import StrategyAssignment, StrategyContext
from transfer_hub.selection import WEIGHTS, combine_score
from transfer_hub.storage import Store
from transfer_hub.strategy_control import (
    BASE_STRATEGY_VERSION,
    StrategyProfileManager,
)


def _recommendations() -> list[dict]:
    refs = ["case:one", "case:two"]
    return [
        {
            "lever": "selection_weight",
            "target": "topic",
            "delta": 0.10,
            "confidence": 0.9,
            "evidence_refs": refs,
        },
        {
            "lever": "creator_weight",
            "target": "creator-good",
            "delta": 0.10,
            "confidence": 0.8,
            "evidence_refs": refs,
        },
        {
            "lever": "title_guidance",
            "guidance": "突出视频真正兑现的核心观看收益，不套固定句式。",
            "confidence": 0.8,
            "evidence_refs": refs,
        },
    ]


def test_strategy_proposal_requires_review_and_compiles_bounded_challenger(
    tmp_path: Path,
) -> None:
    store = Store(tmp_path / "strategy.db")
    store.initialize()
    manager = StrategyProfileManager(store)

    proposal = manager.create_proposal(
        analysis_run_id="analysis-1",
        recommendations=_recommendations(),
        case_count=20,
        input_hash="evidence-hash",
    )

    assert proposal is not None
    assert proposal["status"] == "awaiting_review"
    assert manager.profile()["version"] == BASE_STRATEGY_VERSION
    changes = proposal["proposal"]["changes"]
    assert next(item for item in changes if item["lever"] == "selection_weight")[
        "delta"
    ] == 0.03
    assert next(item for item in changes if item["lever"] == "creator_weight")[
        "delta"
    ] == 0.05

    active = manager.approve(proposal["id"], note="approved fixture")

    assert active["status"] == "active"
    assert active["profile"]["rollout"]["fraction"] == 0.20
    assert sum(active["profile"]["weights"].values()) == pytest.approx(
        1.0, abs=1e-5
    )
    assert active["profile"]["creator_multipliers"]["creator-good"] == 1.05


def test_challenger_assignment_is_deterministic_and_bounded(
    tmp_path: Path,
) -> None:
    store = Store(tmp_path / "strategy.db")
    store.initialize()
    manager = StrategyProfileManager(store)
    proposal = manager.create_proposal(
        analysis_run_id="analysis-1",
        recommendations=_recommendations(),
        case_count=20,
        input_hash="evidence-hash",
    )
    assert proposal is not None
    manager.approve(proposal["id"])

    assignments = [
        manager.assignment(
            StrategyContext(
                candidate_id=f"candidate-{index}",
                creator_id="creator-good",
                topic="science",
            )
        )
        for index in range(1000)
    ]

    challenger_count = sum(
        item["variant"] == "challenger" for item in assignments
    )
    assert 150 <= challenger_count <= 250
    sample = manager.assignment(
        StrategyContext(
            candidate_id="candidate-42",
            creator_id="creator-good",
            topic="science",
        )
    )
    assert sample == manager.assignment(
        StrategyContext(
            candidate_id="candidate-42",
            creator_id="creator-good",
            topic="science",
        )
    )
    if sample["variant"] == "challenger":
        assert sample["creator_multiplier"] == 1.05
    else:
        assert sample["creator_multiplier"] == 1.0


def test_strategy_assignment_resolves_candidate_metadata_once() -> None:
    assignment = StrategyAssignment.from_candidate(
        {
            "metadata": {
                "topic_selection": {
                    "strategy_assignment": {
                        "strategy_version": "challenger-fixture",
                        "variant": "challenger",
                        "title_guidance": ["focus on the actual viewing payoff"],
                        "cover_guidance": ["show the central visual conflict"],
                    }
                }
            }
        }
    )

    assert assignment.strategy_version == "challenger-fixture"
    assert assignment.variant == "challenger"
    assert assignment.title_guidance == (
        "focus on the actual viewing payoff",
    )
    assert assignment.to_dict()["cover_guidance"] == [
        "show the central visual conflict"
    ]


def test_selection_multipliers_are_visible_and_do_not_rewrite_components() -> None:
    objective = {
        "components": {
            "duration": 50.0,
            "youtube_performance": 50.0,
            "bilibili_originality": 50.0,
        },
        "features": {
            "youtube_performance": {
                "published_at_known": True,
                "age_days": 1,
            }
        },
        "hard_block": False,
    }
    subjective = {
        "audience_breadth": 50,
        "timeliness": 50,
        "topic": 50,
        "content_lifecycle": "evergreen",
        "political_or_current_affairs": False,
    }

    result = combine_score(
        objective,
        subjective,
        weights=WEIGHTS,
        creator_multiplier=1.05,
        topic_multiplier=1.05,
    )

    assert result["base_total_score"] == 50.0
    assert result["total_score"] == pytest.approx(55.125)
    assert result["strategy_multipliers"] == {
        "creator": 1.05,
        "topic": 1.05,
    }
