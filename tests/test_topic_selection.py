from __future__ import annotations

import tempfile
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from transfer_hub.adapters.pi_topic_editor import (
    PiTopicEditorClient,
    PiTopicEditorTransientError,
    validate_topic_editor_response,
)
from transfer_hub.config import Settings
from transfer_hub.models import Candidate, LicenseStatus
from transfer_hub.selection import (
    SCORING_VERSION,
    SUBJECTIVE_AGENT_VERSION,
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

    def discover_related_topics(
        self,
        topics,
        *,
        limit,
        seed,
        max_topic_queries=4,
        excluded_source_ids=None,
        excluded_channel_ids=None,
    ):
        assert any("science" in str(topic).casefold() for topic in topics)
        blocked_sources = set(excluded_source_ids or set())
        blocked_channels = set(excluded_channel_ids or set())
        output = []
        for index in range(40):
            source_id = f"related-science-video-{index}"
            channel_id = f"UC-related-{index}"
            if source_id in blocked_sources or channel_id in blocked_channels:
                continue
            output.append(
                Candidate(
                    id=f"candidate-{source_id}",
                    source_id=source_id,
                    source_url=(
                        f"https://www.youtube.com/watch?v={source_id}"
                    ),
                    creator_id=channel_id,
                    creator_name=f"Related Science Creator {index}",
                    title=f"Related science subject {index}",
                    topic="science",
                    published_at=datetime.now(timezone.utc).isoformat(),
                    duration_seconds=540 + index,
                    views=20_000 + index * 1_000,
                    likes=1_000 + index * 20,
                    comments=100 + index,
                    license_status=LicenseStatus.UNKNOWN,
                    metadata={
                        "channel_id": channel_id,
                        "channel_url": (
                            f"https://www.youtube.com/channel/{channel_id}/videos"
                        ),
                        "selection_origin": "youtube_related_topic",
                        "selection_matched_topic": "science",
                        "creator_subscriber_count": 200_000,
                        "source_description": (
                            "A same-topic discovery from a new channel."
                        ),
                    },
                )
            )
            if len(output) == limit:
                break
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
            is_related = (
                item.get("selection_origin") == "youtube_related_topic"
            )
            scores.append(
                {
                    "candidate_id": candidate_id,
                    "content_lifecycle": "evergreen",
                    "audience_breadth": (
                        10 + position if is_related else 50 + position
                    ),
                    "timeliness": 20,
                    "topic": 10 + position if is_related else 40 + position,
                    "political_or_current_affairs": False,
                    "confidence": 0.8,
                    "rationale": "Synthetic batch-relative score.",
                    "evidence_refs": ["fixture"],
                }
            )
        return {
            "protocol": SUBJECTIVE_AGENT_VERSION,
            "model": "fake/minimax",
            "scores": scores,
            "audit_events": [{"event": "fixture"}],
            "usage": {},
        }


class RelatedWinnerTopicEditor(FakeTopicEditor):
    def score_batch(self, candidates, *, cached_scores=None):
        result = super().score_batch(
            candidates, cached_scores=cached_scores
        )
        origins = {
            item["candidate_id"]: item.get("selection_origin")
            for item in candidates
        }
        for score in result["scores"]:
            related = (
                origins[score["candidate_id"]]
                == "youtube_related_topic"
            )
            score.update(
                {
                    "audience_breadth": 100 if related else -100,
                    "timeliness": 100 if related else -100,
                    "topic": 100 if related else -100,
                }
            )
        return result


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


def test_missing_publish_date_is_not_invented_as_thirty_days_old() -> None:
    objective = objective_score(
        {
            "duration_seconds": 600,
            "views": 166_000,
            "metadata": {"creator_subscriber_count": 1_830_000},
        },
        None,
        {"status": "clear"},
    )

    performance = objective["features"]["youtube_performance"]

    assert performance["published_at_known"] is False
    assert performance["age_days"] is None
    assert performance["views_per_day"] is None


@pytest.mark.parametrize("age_days", [61, 108, 290])
def test_fast_iteration_content_older_than_sixty_days_has_negative_timeliness(
    age_days: int,
) -> None:
    objective = objective_score(
        {
            "duration_seconds": 468,
            "views": 258_191,
            "likes": 12_393,
            "comments": 958,
            "published_at": (
                datetime.now(timezone.utc) - timedelta(days=age_days)
            ).isoformat(),
            "metadata": {"creator_subscriber_count": 1_830_000},
        },
        None,
        {"status": "clear"},
    )

    combined = combine_score(
        objective,
        {
            "candidate_id": "veo-3",
            "content_lifecycle": "fast_iteration",
            "audience_breadth": 72,
            "timeliness": 70,
            "topic": 80,
            "political_or_current_affairs": False,
        },
    )

    assert combined["components"]["timeliness"] < 0
    assert combined["timeliness_policy"]["source_score"] == 70
    assert combined["timeliness_policy"]["age_days"] == pytest.approx(
        age_days, abs=0.1
    )


def test_evergreen_content_is_not_penalized_only_because_it_is_old() -> None:
    objective = objective_score(
        {
            "duration_seconds": 600,
            "views": 1_000_000,
            "published_at": (
                datetime.now(timezone.utc) - timedelta(days=2_000)
            ).isoformat(),
        },
        None,
        {"status": "clear"},
    )

    combined = combine_score(
        objective,
        {
            "candidate_id": "evergreen-math",
            "content_lifecycle": "evergreen",
            "audience_breadth": 60,
            "timeliness": 50,
            "topic": 75,
            "political_or_current_affairs": False,
        },
    )

    assert combined["components"]["timeliness"] == 50
    assert combined["hard_block"] is False


def test_fast_iteration_content_requires_a_real_publish_date() -> None:
    objective = objective_score(
        {
            "duration_seconds": 600,
            "views": 166_000,
        },
        None,
        {"status": "clear"},
    )

    combined = combine_score(
        objective,
        {
            "candidate_id": "unknown-date-ai",
            "content_lifecycle": "fast_iteration",
            "audience_breadth": 70,
            "timeliness": 80,
            "topic": 80,
            "political_or_current_affairs": False,
        },
    )

    assert combined["hard_block"] is True
    assert "time_sensitive_content_missing_publish_date" in combined[
        "block_reasons"
    ]


def test_pi_response_enforces_full_coverage_and_politics_floor() -> None:
    ids = [f"candidate-{index}" for index in range(30)]
    scores = [
        {
            "candidate_id": candidate_id,
            "content_lifecycle": "fast_iteration",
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
            "protocol": SUBJECTIVE_AGENT_VERSION,
            "model": "fake",
            "scores": scores,
        },
        ids,
    )
    assert result["scores"][0]["topic"] == -100
    with pytest.raises(ValueError, match="coverage mismatch"):
        validate_topic_editor_response(
            {
                "protocol": SUBJECTIVE_AGENT_VERSION,
                "scores": scores[:-1],
            },
            ids,
        )
    invalid_lifecycle = [dict(item) for item in scores]
    invalid_lifecycle[1]["content_lifecycle"] = "whatever_is_popular"
    with pytest.raises(ValueError, match="content_lifecycle"):
        validate_topic_editor_response(
            {
                "protocol": SUBJECTIVE_AGENT_VERSION,
                "scores": invalid_lifecycle,
            },
            ids,
        )


def test_pi_connection_failure_is_deferred_without_consuming_job_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "topic-editor.mjs"
    script.write_text("// fixture", encoding="utf-8")

    class FailedProcess:
        returncode = 1
        stdout = ""
        stderr = (
            "Error: Pi agent ended without scores: Connection error.\n"
            "    at run (topic-editor.mjs:349:11)"
        )

    monkeypatch.setattr(
        "transfer_hub.adapters.pi_topic_editor.subprocess.run",
        lambda *_args, **_kwargs: FailedProcess(),
    )
    client = PiTopicEditorClient(
        api_key="fixture-secret",
        region="cn",
        model="MiniMax-M3",
        node_command="node",
        script=script,
        timeout_seconds=60,
    )

    with pytest.raises(PiTopicEditorTransientError) as raised:
        client.score_batch(
            [{"candidate_id": f"candidate-{index}"} for index in range(30)]
        )

    assert raised.value.retry_after_seconds == 60


def test_exact_twenty_plus_ten_batch_scores_and_reuses_candidate_pool() -> None:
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
        followed_ids = first["payload"]["followed_candidate_ids"]
        creator_counts = Counter(
            service.store.get_candidate(candidate_id)["creator_id"]
            for candidate_id in followed_ids
        )

        assert first["status"] == "ready_for_production"
        assert len(first["payload"]["creator_ids"]) == 10
        assert len(first_ids) == 30
        assert len(followed_ids) == 20
        assert len(first["payload"]["related_candidate_ids"]) == 10
        assert first["payload"]["related_topics"] == ["science"]
        assert set(creator_counts.values()) == {2}
        scores = service.store.list_selection_scores(
            scoring_version=SCORING_VERSION
        )
        assert len(scores) == 30
        assert Counter(item["pool_status"] for item in scores) == {
            "available": 29,
            "selected": 1,
        }
        assert scores[0]["candidate_id"] == first["selected_candidate_id"]
        assert first["payload"]["selected_origin"] == "followed_creator"
        assert first["payload"]["auto_followed_creator"] is None

        second = service.create_topic_selection_batch(seed="repeatable-seed")
        assert second["selected_candidate_id"] != first["selected_candidate_id"]
        assert editor.calls[1]["cached_ids"]
        assert any(
            item["cache_reused"] for item in second["payload"]["ranking"]
        )
        refreshed_cached = [
            item
            for item in service.store.list_selection_scores(
                scoring_version=SCORING_VERSION
            )
            if item["payload"].get("cache_reused")
        ]
        assert refreshed_cached
        assert all(
            item["payload"]["batch_id"] == second["id"]
            and item["payload"]["timeliness_policy"]["version"]
            == "content-lifecycle-v1"
            for item in refreshed_cached
        )


def test_related_topic_winner_is_auto_followed_and_authorized() -> None:
    with tempfile.TemporaryDirectory() as temp:
        service = TransferService(configured(Path(temp)))
        service.initialize()
        add_creators(service)
        service.discovery = FakeDiscovery()
        service.topic_editor = RelatedWinnerTopicEditor()
        service.check_candidate_duplicate = lambda candidate_id: {
            "entity_type": "candidate",
            "entity_id": candidate_id,
            "status": "clear",
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }

        batch = service.create_topic_selection_batch(
            seed="related-winner"
        )

        selected = service.store.get_candidate(
            batch["selected_candidate_id"]
        )
        followed = batch["payload"]["auto_followed_creator"]
        creator = service.store.get_creator(followed["id"])

        assert batch["status"] == "ready_for_production"
        assert batch["payload"]["selected_origin"] == (
            "youtube_related_topic"
        )
        assert selected["creator_id"] == creator["id"]
        assert selected["license_status"] == "authorized"
        assert selected["authorization_ref"].startswith(
            "user-directed://automatic-production/"
        )
        assert creator["enabled"] is True
        assert creator["license_status"] == "authorized"
        assert creator["authorization_ref"] == selected["authorization_ref"]
        assert creator["metadata"]["authorization_policy"][
            "explicitly_unauthorized"
        ] is False
        assert creator["metadata"]["authorization_policy"]["source"] == (
            "user_enabled_automatic_production_authorization"
        )
        assert creator["metadata"]["auto_follow"]["batch_id"] == batch["id"]
        assert selected["metadata"]["auto_followed_creator"][
            "authorization_granted"
        ] is True
        selected_score = service.store.get_selection_score(
            selected["id"], SCORING_VERSION
        )
        assert selected_score is not None
        assert selected_score["payload"]["authorization_eligible"] is True
        assert len(service.store.list_creators(enabled_only=False)) == 11


def test_unlabeled_creators_use_selected_video_titles_as_related_queries() -> None:
    with tempfile.TemporaryDirectory() as temp:
        service = TransferService(configured(Path(temp)))
        service.initialize()
        for index in range(10):
            service.add_creator(
                f"Creator {index}",
                f"https://www.youtube.com/@creator{index}/videos",
                f"UC-{index}",
                [],
                "authorized",
                f"contract://creator-{index}",
            )
        service.discovery = FakeDiscovery()
        service.topic_editor = FakeTopicEditor()
        service.check_candidate_duplicate = lambda candidate_id: {
            "entity_type": "candidate",
            "entity_id": candidate_id,
            "status": "clear",
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }

        batch = service.create_topic_selection_batch(
            seed="title-derived-topics"
        )

        assert batch["status"] == "ready_for_production"
        assert len(batch["payload"]["related_topics"]) == 20
        assert all(
            "science" in query.casefold()
            for query in batch["payload"]["related_topics"]
        )


def test_campaign_selection_resumes_frozen_batch_after_transient_model_failure(
    tmp_path: Path,
) -> None:
    service = TransferService(configured(tmp_path))
    service.initialize()
    add_creators(service)

    class CountingDiscovery(FakeDiscovery):
        def __init__(self) -> None:
            self.calls = 0

        def discover_creator(self, creator, *, include_archive=False):
            self.calls += 1
            return super().discover_creator(
                creator, include_archive=include_archive
            )

    class FlakyTopicEditor(FakeTopicEditor):
        def score_batch(self, candidates, *, cached_scores=None):
            if not self.calls:
                self.calls.append(
                    {
                        "candidate_ids": [
                            item["candidate_id"] for item in candidates
                        ],
                        "cached_ids": sorted(cached_scores or {}),
                    }
                )
                raise PiTopicEditorTransientError("connection unavailable")
            return super().score_batch(
                candidates, cached_scores=cached_scores
            )

    discovery = CountingDiscovery()
    editor = FlakyTopicEditor()
    service.discovery = discovery
    service.topic_editor = editor
    service.check_candidate_duplicate = lambda candidate_id: {
        "entity_type": "candidate",
        "entity_id": candidate_id,
        "status": "clear",
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }

    with pytest.raises(PiTopicEditorTransientError):
        service.create_topic_selection_batch(
            seed="campaign-1:round:1", resume=True
        )
    resumed = service.create_topic_selection_batch(
        seed="campaign-1:round:1", resume=True
    )

    assert resumed["status"] == "ready_for_production"
    assert discovery.calls == 10
    assert len(service.store.list_selection_batches()) == 1
    assert editor.calls[0]["candidate_ids"] == editor.calls[1]["candidate_ids"]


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
