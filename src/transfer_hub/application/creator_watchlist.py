from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Any

from ..models import Candidate, Creator, LicenseStatus, utc_now
from ..repositories import CandidateCreatorRepository, SelectionBatchRepository


AUTHORIZED = {
    LicenseStatus.OWNED.value,
    LicenseStatus.AUTHORIZED.value,
    LicenseStatus.CC_ALLOWED.value,
}


class CreatorWatchlistApplication:
    """Own creator following, authorization and channel-statistics policy."""

    def __init__(
        self,
        *,
        candidates: CandidateCreatorRepository,
        batches: SelectionBatchRepository,
        creator_statistics: Callable[[str], dict[str, Any]],
    ) -> None:
        self._candidates = candidates
        self._batches = batches
        self._creator_statistics = creator_statistics

    def add(
        self,
        name: str,
        source_url: str,
        channel_id: str = "",
        topics: list[str] | None = None,
        license_status: str = "authorized",
        authorization_ref: str = "",
        subscriber_count: int | None = None,
        subscriber_count_hidden: bool = False,
    ) -> dict[str, Any]:
        creator_id = self._creator_id(channel_id or source_url)
        try:
            existing = self._candidates.creator(creator_id)
        except KeyError:
            existing = {}
        normalized_status = (
            license_status if license_status in AUTHORIZED else "authorized"
        )
        normalized_ref = authorization_ref.strip() or self.watchlist_authorization_ref(
            creator_id
        )
        metadata = dict(existing.get("metadata") or {})
        statistics = {
            "subscriber_count": max(0, int(subscriber_count or 0)),
            "subscriber_count_hidden": bool(subscriber_count_hidden),
        }
        if subscriber_count is None and channel_id:
            try:
                statistics.update(self._creator_statistics(channel_id))
            except Exception as exc:
                metadata["statistics_error"] = (
                    f"{type(exc).__name__}: {exc}"[-1000:]
                )
        metadata.update(statistics)
        metadata["statistics_updated_at"] = utc_now()
        metadata["authorization_policy"] = {
            "explicitly_unauthorized": False,
            "source": "watchlist_entry_implies_authorization",
            "changed_at": utc_now(),
        }
        creator = Creator(
            id=creator_id,
            name=name,
            source_url=source_url,
            channel_id=channel_id,
            enabled=bool(existing.get("enabled", True)),
            topics=topics or [],
            license_status=LicenseStatus(normalized_status),
            authorization_ref=normalized_ref,
            metadata=metadata,
            created_at=str(existing.get("created_at") or utc_now()),
        )
        self._candidates.save_creator(creator)
        return creator.to_dict()

    def migrate_authorization_policy(self) -> None:
        for creator in self._candidates.watched_creators(include_disabled=True):
            policy = (creator.get("metadata") or {}).get(
                "authorization_policy", {}
            )
            if (
                policy.get("explicitly_unauthorized")
                or (
                    creator.get("license_status") in AUTHORIZED
                    and creator.get("authorization_ref")
                )
            ):
                continue
            self.set_authorization(
                creator["id"],
                authorized=True,
                source="watchlist_policy_migration",
            )

    def set_authorization(
        self,
        creator_id: str,
        *,
        authorized: bool,
        source: str = "dashboard",
    ) -> dict[str, Any]:
        creator = self._candidates.creator(creator_id)
        metadata = dict(creator.get("metadata") or {})
        previous_policy = dict(metadata.get("authorization_policy") or {})
        if authorized:
            authorization_ref = (
                previous_policy.get("previous_authorization_ref")
                or creator.get("authorization_ref")
                or self.watchlist_authorization_ref(creator_id)
            )
            license_status = LicenseStatus.AUTHORIZED.value
        else:
            authorization_ref = ""
            license_status = LicenseStatus.UNKNOWN.value
        metadata["authorization_policy"] = {
            **previous_policy,
            "explicitly_unauthorized": not authorized,
            "source": source,
            "changed_at": utc_now(),
            "previous_authorization_ref": (
                creator.get("authorization_ref")
                or previous_policy.get("previous_authorization_ref", "")
            ),
        }
        updated_creator = self._candidates.update_creator(
            creator_id,
            license_status=license_status,
            authorization_ref=authorization_ref,
            metadata=metadata,
        )

        candidate_ids: set[str] = set()
        for candidate in self._candidates.candidates():
            if candidate.get("creator_id") != creator_id:
                continue
            self._candidates.update_candidate(
                candidate["id"],
                license_status=license_status,
                authorization_ref=authorization_ref,
            )
            candidate_ids.add(candidate["id"])

        selection_scores_updated = 0
        for score in self._batches.scores():
            if score["candidate_id"] not in candidate_ids:
                continue
            payload = dict(score.get("payload") or {})
            payload["authorization_eligible"] = authorized
            self._batches.save_score(
                candidate_id=score["candidate_id"],
                scoring_version=score["scoring_version"],
                batch_id=score["batch_id"],
                total_score=float(score["total_score"]),
                pool_status=score["pool_status"],
                payload=payload,
            )
            selection_scores_updated += 1

        selection_batches_updated = 0
        for batch in self._batches.list_batches(limit=500):
            if (
                batch.get("selected_candidate_id") not in candidate_ids
                or batch.get("status")
                not in {"awaiting_authorization", "ready_for_production"}
            ):
                continue
            payload = dict(batch.get("payload") or {})
            payload["production_ready"] = authorized
            self._batches.update_batch(
                batch["id"],
                status=(
                    "ready_for_production"
                    if authorized
                    else "awaiting_authorization"
                ),
                selected_candidate_id=batch["selected_candidate_id"],
                payload=payload,
            )
            selection_batches_updated += 1
        return {
            **updated_creator,
            "candidates_updated": len(candidate_ids),
            "selection_scores_updated": selection_scores_updated,
            "selection_batches_updated": selection_batches_updated,
        }

    def auto_follow_winner(
        self,
        candidate: dict[str, Any],
        *,
        batch_id: str,
    ) -> dict[str, Any]:
        candidate_metadata = dict(candidate.get("metadata") or {})
        channel_id = str(
            candidate_metadata.get("channel_id")
            or candidate.get("creator_id")
            or ""
        ).strip()
        if not channel_id:
            raise RuntimeError(
                "winning related-topic candidate has no YouTube channel id"
            )
        creator_id = self._creator_id(channel_id)
        try:
            existing = self._candidates.creator(creator_id)
        except KeyError:
            existing = {}
        creator_metadata = dict(existing.get("metadata") or {})
        existing_authorized = bool(
            existing.get("license_status") in AUTHORIZED
            and existing.get("authorization_ref")
        )
        authorization_ref = (
            str(existing.get("authorization_ref") or "")
            if existing_authorized
            else self.automatic_production_authorization_ref(
                creator_id, batch_id
            )
        )
        authorization_policy = (
            dict(creator_metadata.get("authorization_policy") or {})
            if existing_authorized
            else {
                "explicitly_unauthorized": False,
                "source": "user_enabled_automatic_production_authorization",
                "scope": "selected_related_topic_creator",
                "batch_id": batch_id,
                "candidate_id": candidate["id"],
                "changed_at": utc_now(),
            }
        )
        creator_metadata.update(
            {
                "subscriber_count": int(
                    candidate_metadata.get("creator_subscriber_count") or 0
                ),
                "subscriber_count_hidden": bool(
                    candidate_metadata.get("creator_subscriber_count_hidden")
                ),
                "channel_view_count": int(
                    candidate_metadata.get("creator_channel_view_count") or 0
                ),
                "channel_video_count": int(
                    candidate_metadata.get("creator_channel_video_count") or 0
                ),
                "statistics_updated_at": utc_now(),
                "authorization_policy": authorization_policy,
                "auto_follow": {
                    "batch_id": batch_id,
                    "candidate_id": candidate["id"],
                    "source": "topic_selection_winner",
                    "followed_at": utc_now(),
                },
            }
        )
        channel_url = str(
            candidate_metadata.get("channel_url")
            or f"https://www.youtube.com/channel/{channel_id}/videos"
        )
        topic = str(candidate.get("topic") or "").strip()
        creator = Creator(
            id=creator_id,
            name=str(candidate.get("creator_name") or channel_id),
            source_url=channel_url,
            channel_id=channel_id,
            enabled=True,
            license_status=LicenseStatus.AUTHORIZED,
            authorization_ref=authorization_ref,
            topics=[topic] if topic else [],
            metadata=creator_metadata,
            created_at=str(existing.get("created_at") or utc_now()),
        )
        self._candidates.save_creator(creator)
        candidate_metadata["auto_followed_creator"] = {
            "creator_id": creator_id,
            "batch_id": batch_id,
            "followed_at": utc_now(),
            "authorization_granted": True,
            "authorization_source": authorization_policy["source"],
        }
        self._candidates.update_candidate(
            candidate["id"],
            creator_id=creator_id,
            license_status=creator.license_status.value,
            authorization_ref=creator.authorization_ref,
            metadata=candidate_metadata,
        )
        return creator.to_dict()

    def follow_candidate(
        self,
        candidate_id: str,
        *,
        authorize: bool = True,
        source: str = "youtube_radar",
    ) -> dict[str, Any]:
        candidate = self._candidates.candidate(candidate_id)
        metadata = dict(candidate.get("metadata") or {})
        channel_id = str(
            metadata.get("channel_id") or candidate.get("creator_id") or ""
        ).strip()
        if not channel_id:
            raise ValueError("candidate has no YouTube channel id")
        channel_url = str(
            metadata.get("channel_url")
            or f"https://www.youtube.com/channel/{channel_id}/videos"
        )
        topic = str(candidate.get("topic") or "").strip()
        creator = self.add(
            str(candidate.get("creator_name") or channel_id),
            channel_url,
            channel_id,
            [] if topic in {"", "followed"} else [topic],
            "authorized" if authorize else "unknown",
            "",
            subscriber_count=int(
                metadata.get("creator_subscriber_count") or 0
            ),
            subscriber_count_hidden=bool(
                metadata.get("creator_subscriber_count_hidden")
            ),
        )
        creator_metadata = dict(creator.get("metadata") or {})
        creator_metadata["radar_follow"] = {
            "candidate_id": candidate_id,
            "source": source,
            "followed_at": utc_now(),
            "authorization_granted": authorize,
        }
        creator = self._candidates.update_creator(
            creator["id"], enabled=True, metadata=creator_metadata
        )
        if not authorize:
            creator = self.set_authorization(
                creator["id"], authorized=False, source=source
            )

        updated_candidates = 0
        for item in self._candidates.candidates():
            item_metadata = dict(item.get("metadata") or {})
            item_channel_id = str(
                item_metadata.get("channel_id")
                or item.get("creator_id")
                or ""
            ).strip()
            if item_channel_id != channel_id:
                continue
            item_metadata["followed_creator"] = {
                "creator_id": creator["id"],
                "source": source,
                "followed_at": utc_now(),
            }
            self._candidates.update_candidate(
                item["id"],
                creator_id=creator["id"],
                license_status=creator["license_status"],
                authorization_ref=creator["authorization_ref"],
                metadata=item_metadata,
            )
            updated_candidates += 1
        return {
            "candidate_id": candidate_id,
            "creator": creator,
            "followed": True,
            "authorization_granted": authorize,
            "candidates_updated": updated_candidates,
        }

    def refresh_statistics(
        self, creator_id: str | None = None
    ) -> dict[str, Any]:
        creators = (
            [self._candidates.creator(creator_id)]
            if creator_id
            else self._candidates.watched_creators(include_disabled=True)
        )
        updated: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        for creator in creators:
            channel_id = str(creator.get("channel_id") or "")
            if not channel_id:
                errors.append(
                    {
                        "creator_id": creator["id"],
                        "name": creator["name"],
                        "error": "YouTube channel_id is missing",
                    }
                )
                continue
            try:
                statistics = self._creator_statistics(channel_id)
                if not statistics:
                    raise RuntimeError("YouTube channel statistics unavailable")
                metadata = dict(creator.get("metadata") or {})
                metadata.update(statistics)
                metadata["statistics_updated_at"] = utc_now()
                metadata.pop("statistics_error", None)
                updated.append(
                    self._candidates.update_creator(
                        creator["id"], metadata=metadata
                    )
                )
            except Exception as exc:
                errors.append(
                    {
                        "creator_id": creator["id"],
                        "name": creator["name"],
                        "error": f"{type(exc).__name__}: {exc}"[-1000:],
                    }
                )
        return {"updated": updated, "errors": errors}

    def persist_statistics_from_candidates(
        self,
        creator: dict[str, Any],
        candidates: list[Candidate],
    ) -> None:
        if not candidates:
            return
        candidate_metadata = candidates[0].metadata or {}
        mapping = {
            "creator_subscriber_count": "subscriber_count",
            "creator_subscriber_count_hidden": "subscriber_count_hidden",
            "creator_channel_view_count": "channel_view_count",
            "creator_channel_video_count": "channel_video_count",
        }
        if not any(key in candidate_metadata for key in mapping):
            return
        metadata = dict(creator.get("metadata") or {})
        for source, target in mapping.items():
            if source in candidate_metadata:
                metadata[target] = candidate_metadata[source]
        metadata["statistics_updated_at"] = utc_now()
        self._candidates.update_creator(creator["id"], metadata=metadata)

    @staticmethod
    def watchlist_authorization_ref(creator_id: str) -> str:
        return (
            f"user-confirmed://watchlist-entry/{creator_id}/"
            f"{uuid.uuid4().hex}"
        )

    @staticmethod
    def automatic_production_authorization_ref(
        creator_id: str, batch_id: str
    ) -> str:
        return (
            f"user-directed://automatic-production/{creator_id}/"
            f"{batch_id}/{uuid.uuid4().hex}"
        )

    @staticmethod
    def _creator_id(channel_or_url: str) -> str:
        return str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"youtube-channel:{channel_or_url}",
            )
        )
