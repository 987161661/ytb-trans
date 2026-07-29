from __future__ import annotations

from pathlib import Path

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
