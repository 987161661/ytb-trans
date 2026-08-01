from __future__ import annotations

from pathlib import Path

import pytest

from transfer_hub.config import Settings
from transfer_hub.models import Candidate, LicenseStatus
from transfer_hub.service import TransferService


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


def test_watchlist_entry_is_authorized_and_preserves_subscriber_count(
    tmp_path: Path,
) -> None:
    service = make_service(tmp_path)

    creator = service.add_creator(
        "Real Creator",
        "https://youtube.com/channel/UC-real/videos",
        "UC-real",
        ["science"],
        "unknown",
        "",
        123_456,
        False,
    )

    assert creator["license_status"] == "authorized"
    assert creator["authorization_ref"].startswith(
        "user-confirmed://watchlist-entry/"
    )
    assert creator["metadata"]["subscriber_count"] == 123_456
    assert creator["metadata"]["subscriber_count_hidden"] is False


def test_authorization_toggle_propagates_and_survives_initialize(
    tmp_path: Path,
) -> None:
    service = make_service(tmp_path)
    creator = service.add_creator(
        "Creator",
        "https://youtube.com/channel/UC-toggle/videos",
        "UC-toggle",
        ["science"],
        "authorized",
        "contract://fixture",
        50_000,
    )
    candidate = Candidate(
        id="candidate-toggle",
        source_id="source-toggle",
        source_url="https://youtube.com/watch?v=source-toggle",
        creator_id=creator["id"],
        creator_name=creator["name"],
        title="Fixture",
        topic="science",
        published_at="2026-07-29T00:00:00+00:00",
        license_status=LicenseStatus.AUTHORIZED,
        authorization_ref=creator["authorization_ref"],
    )
    service.store.upsert_candidate(candidate)
    service.store.create_selection_batch(
        batch_id="batch-toggle",
        seed="fixture",
        scoring_version="fixture-v1",
        status="ready_for_production",
        payload={"production_ready": True},
    )
    service.store.update_selection_batch(
        "batch-toggle",
        status="ready_for_production",
        selected_candidate_id=candidate.id,
        payload={"production_ready": True},
    )
    service.store.save_selection_score(
        candidate_id=candidate.id,
        scoring_version="fixture-v1",
        batch_id="batch-toggle",
        total_score=80,
        pool_status="selected",
        payload={"authorization_eligible": True},
    )

    revoked = service.set_creator_authorization(
        creator["id"], authorized=False
    )

    assert revoked["license_status"] == "unknown"
    assert revoked["authorization_ref"] == ""
    assert service.store.get_candidate(candidate.id)["license_status"] == "unknown"
    assert (
        service.store.get_selection_batch("batch-toggle")["status"]
        == "awaiting_authorization"
    )
    assert (
        service.store.get_selection_score(candidate.id, "fixture-v1")[
            "payload"
        ]["authorization_eligible"]
        is False
    )

    service.initialize()
    assert service.store.get_creator(creator["id"])["license_status"] == "unknown"

    restored = service.set_creator_authorization(
        creator["id"], authorized=True
    )
    assert restored["license_status"] == "authorized"
    assert restored["authorization_ref"] == "contract://fixture"
    assert (
        service.store.get_selection_batch("batch-toggle")["status"]
        == "ready_for_production"
    )


def test_radar_candidate_can_be_promoted_to_candidate_queue(
    tmp_path: Path,
) -> None:
    service = make_service(tmp_path)
    candidate = Candidate(
        id="radar-candidate",
        source_id="radar-source",
        source_url="https://youtube.com/watch?v=radar-source",
        creator_id="UC-radar",
        creator_name="Radar Creator",
        title="A new physics video",
        topic="physics",
        published_at="2026-07-30T00:00:00+00:00",
        metadata={"channel_id": "UC-radar"},
    )
    service.store.upsert_candidate(candidate)

    first = service.add_candidate_to_queue(candidate.id)
    second = service.add_candidate_to_queue(candidate.id)

    stored = service.store.get_candidate(candidate.id)
    assert first["queued"] is True
    assert first["already_queued"] is False
    assert second["already_queued"] is True
    assert stored["metadata"]["candidate_queue"]["source"] == (
        "youtube_radar"
    )


def test_radar_follow_authorizes_creator_and_all_discovered_videos(
    tmp_path: Path,
) -> None:
    service = make_service(tmp_path)
    for index in range(2):
        service.store.upsert_candidate(
            Candidate(
                id=f"radar-candidate-{index}",
                source_id=f"radar-source-{index}",
                source_url=(
                    f"https://youtube.com/watch?v=radar-source-{index}"
                ),
                creator_id="UC-radar-new",
                creator_name="New Radar Creator",
                title=f"New video {index}",
                topic="chemistry",
                published_at="2026-07-30T00:00:00+00:00",
                metadata={
                    "channel_id": "UC-radar-new",
                    "channel_url": (
                        "https://youtube.com/channel/UC-radar-new/videos"
                    ),
                    "creator_subscriber_count": 88_000,
                },
            )
        )

    result = service.follow_candidate_creator("radar-candidate-0")

    creator = result["creator"]
    assert result["authorization_granted"] is True
    assert result["candidates_updated"] == 2
    assert creator["enabled"] is True
    assert creator["license_status"] == "authorized"
    assert creator["authorization_ref"].startswith(
        "user-confirmed://watchlist-entry/"
    )
    assert creator["metadata"]["radar_follow"]["candidate_id"] == (
        "radar-candidate-0"
    )
    for index in range(2):
        stored = service.store.get_candidate(f"radar-candidate-{index}")
        assert stored["creator_id"] == creator["id"]
        assert stored["license_status"] == "authorized"
        assert stored["authorization_ref"] == creator["authorization_ref"]


def test_radar_title_translation_is_cached_and_preserves_source_title(
    tmp_path: Path,
) -> None:
    service = make_service(tmp_path)
    candidate = Candidate(
        id="radar-title-candidate",
        source_id="radar-title-source",
        source_url="https://youtube.com/watch?v=radar-title-source",
        creator_id="UC-radar-title",
        creator_name="Radar Title Creator",
        title="Why Quantum Computers Need To Be Cold",
        topic="physics",
        published_at="2026-07-22T12:30:00+00:00",
        metadata={"channel_id": "UC-radar-title"},
    )
    service.store.upsert_candidate(candidate)
    calls: list[list[dict[str, str]]] = []

    def translate(items: list[dict[str, str]]) -> dict[str, str]:
        calls.append(items)
        return {"radar-title-candidate": "量子计算机为什么需要低温环境"}

    first = service.translate_radar_titles(
        [candidate.id], translator=translate
    )
    second = service.translate_radar_titles(
        [candidate.id], translator=translate
    )
    service.add_candidate_to_queue(candidate.id)

    stored = service.store.get_candidate(candidate.id)
    receipt = stored["metadata"]["radar_title_translation"]
    assert first["translated"] == 1
    assert second["translated"] == 0
    assert second["cache_hits"] == 1
    assert len(calls) == 1
    assert stored["title"] == "Why Quantum Computers Need To Be Cold"
    assert receipt["title_zh"] == "量子计算机为什么需要低温环境"
    assert receipt["display_scope"] == "youtube_radar_only"


def test_radar_title_translation_failure_is_persisted_for_retry(
    tmp_path: Path,
) -> None:
    service = make_service(tmp_path)
    candidate = Candidate(
        id="radar-title-failure",
        source_id="radar-title-failure-source",
        source_url="https://youtube.com/watch?v=radar-title-failure-source",
        creator_id="UC-radar-title-failure",
        creator_name="Radar Failure Creator",
        title="A title that must be translated",
        topic="science",
        published_at="2026-07-20T00:00:00+00:00",
    )
    service.store.upsert_candidate(candidate)

    def unavailable(_items: list[dict[str, str]]) -> dict[str, str]:
        raise RuntimeError("MiniMax unavailable")

    with pytest.raises(RuntimeError, match="MiniMax unavailable"):
        service.translate_radar_titles(
            [candidate.id], translator=unavailable
        )

    stored = service.store.get_candidate(candidate.id)
    receipt = stored["metadata"]["radar_title_translation"]
    assert stored["title"] == "A title that must be translated"
    assert receipt["status"] == "failed"
    assert "MiniMax unavailable" in receipt["error"]


def test_radar_title_translation_resumes_only_failed_batch(
    tmp_path: Path,
) -> None:
    service = make_service(tmp_path)
    candidate_ids: list[str] = []
    for index in range(10):
        candidate_id = f"radar-title-batch-{index}"
        candidate_ids.append(candidate_id)
        service.store.upsert_candidate(
            Candidate(
                id=candidate_id,
                source_id=f"source-{index}",
                source_url=f"https://youtube.com/watch?v=source-{index}",
                creator_id=f"UC-{index}",
                creator_name=f"Creator {index}",
                title=f"Source title {index}",
                topic="science",
                published_at="2026-07-20T00:00:00+00:00",
            )
        )
    batches: list[list[str]] = []

    def fail_second_batch(items: list[dict[str, str]]) -> dict[str, str]:
        ids = [item["id"] for item in items]
        batches.append(ids)
        if len(batches) == 2:
            raise RuntimeError("second batch failed")
        return {item["id"]: f"中文 {item['id']}" for item in items}

    with pytest.raises(RuntimeError, match="second batch failed"):
        service.translate_radar_titles(
            candidate_ids, translator=fail_second_batch
        )

    assert [len(batch) for batch in batches] == [8, 2]
    assert all(
        service.store.get_candidate(candidate_id)["metadata"]
        ["radar_title_translation"]["status"]
        == "complete"
        for candidate_id in candidate_ids[:8]
    )
    retried: list[list[str]] = []

    def succeed(items: list[dict[str, str]]) -> dict[str, str]:
        retried.append([item["id"] for item in items])
        return {item["id"]: f"重试 {item['id']}" for item in items}

    result = service.translate_radar_titles(
        candidate_ids, translator=succeed
    )

    assert retried == [candidate_ids[8:]]
    assert result["cache_hits"] == 8
    assert result["translated"] == 2
