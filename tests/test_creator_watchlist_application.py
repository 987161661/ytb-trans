from __future__ import annotations

from pathlib import Path

from transfer_hub.application.creator_watchlist import CreatorWatchlistApplication
from transfer_hub.models import Candidate, LicenseStatus
from transfer_hub.repositories import (
    StoreCandidateCreatorRepository,
    StoreSelectionBatchRepository,
)
from transfer_hub.storage import Store


def build_application(tmp_path: Path):
    store = Store(tmp_path / "state.db")
    store.initialize()
    candidates = StoreCandidateCreatorRepository(store)
    application = CreatorWatchlistApplication(
        candidates=candidates,
        batches=StoreSelectionBatchRepository(store),
        creator_statistics=lambda channel_id: {
            "subscriber_count": 42_000,
            "channel_id": channel_id,
        },
    )
    return store, candidates, application


def test_watchlist_module_owns_authorization_propagation(tmp_path: Path) -> None:
    store, candidates, application = build_application(tmp_path)
    creator = application.add(
        "Creator",
        "https://youtube.com/channel/UC-module/videos",
        "UC-module",
        ["science"],
        authorization_ref="contract://module",
    )
    candidates.save_candidate(
        Candidate(
            id="candidate-module",
            source_id="source-module",
            source_url="https://youtube.com/watch?v=source-module",
            creator_id=creator["id"],
            creator_name=creator["name"],
            title="Fixture",
            topic="science",
            published_at="2026-08-04T00:00:00+00:00",
            license_status=LicenseStatus.AUTHORIZED,
            authorization_ref=creator["authorization_ref"],
        )
    )

    result = application.set_authorization(creator["id"], authorized=False)

    assert result["license_status"] == "unknown"
    assert candidates.candidate("candidate-module")["license_status"] == "unknown"
    assert store.list_creators(enabled_only=False)[0]["id"] == creator["id"]


def test_topic_winner_auto_follow_is_a_direct_module_operation(
    tmp_path: Path,
) -> None:
    _store, candidates, application = build_application(tmp_path)
    candidates.save_candidate(
        Candidate(
            id="related-winner",
            source_id="winner-video",
            source_url="https://youtube.com/watch?v=winner-video",
            creator_id="UC-winner",
            creator_name="Winner",
            title="Winner video",
            topic="physics",
            published_at="2026-08-04T00:00:00+00:00",
            metadata={"channel_id": "UC-winner"},
        )
    )

    creator = application.auto_follow_winner(
        candidates.candidate("related-winner"), batch_id="batch-module"
    )

    updated = candidates.candidate("related-winner")
    assert creator["license_status"] == "authorized"
    assert updated["creator_id"] == creator["id"]
    assert updated["metadata"]["auto_followed_creator"]["batch_id"] == (
        "batch-module"
    )
