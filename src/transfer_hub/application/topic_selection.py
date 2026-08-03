from __future__ import annotations

import random
import uuid
from collections.abc import Callable
from typing import Any

from ..config import Settings
from ..core.feedback import StrategyContext, StrategyProfileProvider
from ..models import CandidateState, LicenseStatus, utc_now
from ..repositories import CandidateCreatorRepository, SelectionBatchRepository
from ..selection import (
    SCORING_VERSION,
    SUBJECTIVE_AGENT_VERSION,
    combine_score,
    objective_score,
)


AUTHORIZED = {
    LicenseStatus.OWNED.value,
    LicenseStatus.AUTHORIZED.value,
    LicenseStatus.CC_ALLOWED.value,
}


class TopicSelectionApplication:
    """Freeze, score and commit one recoverable 20+10 selection batch."""

    def __init__(
        self,
        *,
        settings: Settings,
        candidates: CandidateCreatorRepository,
        batches: SelectionBatchRepository,
        discovery: Any | Callable[[], Any],
        strategy_profiles: Any,
        strategy_provider: StrategyProfileProvider,
        topic_editor: Any | Callable[[], Any],
        persist_creator_statistics: Callable[..., Any],
        predict_candidate: Callable[[str], Any],
        discover_related_topics: Callable[..., Any],
        check_duplicate: Callable[[str], Any],
        auto_follow_selected_creator: Callable[..., Any],
    ) -> None:
        self._settings = settings
        self._candidates = candidates
        self._batches = batches
        self._discovery = (
            discovery if callable(discovery) else lambda: discovery
        )
        self._strategy_profiles = strategy_profiles
        self._strategy_provider = strategy_provider
        self._topic_editor = (
            topic_editor if callable(topic_editor) else lambda: topic_editor
        )
        self._persist_creator_statistics = persist_creator_statistics
        self._predict_candidate = predict_candidate
        self._discover_related_topics = discover_related_topics
        self._check_duplicate = check_duplicate
        self._auto_follow_selected_creator = auto_follow_selected_creator

    def create_batch(
        self,
        *,
        excluded_source_ids: set[str] | None = None,
        seed: str | None = None,
        resume: bool = False,
        content_source: Any | None = None,
        performance_model: Any | None = None,
    ) -> dict[str, Any]:
        """Score 20 followed videos plus 10 same-topic YouTube discoveries."""
        if not self._settings.selection_pi_enabled:
            raise RuntimeError("Pi topic-editor selection is disabled")
        creator_count = self._settings.selection_creator_sample_size
        videos_per_creator = self._settings.selection_videos_per_creator
        related_candidate_count = self._settings.selection_related_video_count
        if (
            creator_count != 10
            or videos_per_creator != 2
            or related_candidate_count != 10
        ):
            raise RuntimeError(
                "production selection contract requires exactly 10 creators "
                "x 2 videos plus 10 same-topic YouTube videos"
            )
        excluded = excluded_source_ids or set()
        score_profile = self._strategy_profiles.profile()
        scoring_version = SCORING_VERSION
        if score_profile["version"] != "base-v1":
            scoring_version += f"+{score_profile['version']}"
        seed_value = seed or uuid.uuid4().hex
        rng = random.Random(seed_value)
        resumable_batch = None
        if resume:
            resumable_batch = next(
                (
                    batch
                    for batch in self._batches.list_batches(limit=500)
                    if batch["seed"] == seed_value
                    and batch["scoring_version"] == scoring_version
                    and batch["status"]
                    in {"scoring", "failed", "ready_for_production"}
                ),
                None,
            )
            if (
                resumable_batch is not None
                and resumable_batch["status"] == "ready_for_production"
            ):
                return resumable_batch
        creators = list(self._candidates.watched_creators())
        if len(creators) < creator_count:
            raise RuntimeError(
                f"selection requires {creator_count} enabled followed creators; "
                f"only {len(creators)} are available"
            )
        rng.shuffle(creators)
        unavailable_candidate_ids = {
            score["candidate_id"]
            for score in self._batches.scores()
            if score["pool_status"] in {"selected", "published"}
        }
        eligible_states = {
            CandidateState.DISCOVERED.value,
            CandidateState.PREDICTED.value,
            CandidateState.PREPARED.value,
            CandidateState.APPROVED.value,
        }
        chosen_creators: list[dict[str, Any]] = []
        chosen_candidates: list[dict[str, Any]] = []
        discovery_errors: list[dict[str, str]] = []

        expected_followed_candidates = creator_count * videos_per_creator
        expected_candidates = (
            expected_followed_candidates + related_candidate_count
        )
        related_candidate_ids: set[str] = set()
        related_topics: list[str] = []
        if resumable_batch is not None:
            batch_id = resumable_batch["id"]
            batch_payload = dict(resumable_batch["payload"])
            chosen_creators = [
                self._candidates.creator(creator_id)
                for creator_id in batch_payload.get("creator_ids") or []
            ]
            chosen_candidates = [
                self._candidates.candidate(candidate_id)
                for candidate_id in batch_payload.get("candidate_ids") or []
            ]
            related_candidate_ids = set(
                batch_payload.get("related_candidate_ids") or []
            )
            related_topics = list(batch_payload.get("related_topics") or [])
            if (
                len(chosen_creators) != creator_count
                or len(chosen_candidates) != expected_candidates
                or len(related_candidate_ids) != related_candidate_count
                or not related_candidate_ids.issubset(
                    {candidate["id"] for candidate in chosen_candidates}
                )
                or any(
                    candidate.get("source_id") in excluded
                    or (candidate.get("metadata") or {}).get("bilibili_bvid")
                    for candidate in chosen_candidates
                )
            ):
                raise RuntimeError(
                    "frozen campaign selection batch is no longer eligible"
                )
            previous_error = batch_payload.pop("error", "")
            if previous_error:
                errors = list(batch_payload.get("attempt_errors") or [])
                errors.append(
                    {
                        "error": previous_error,
                        "failed_at": resumable_batch["updated_at"],
                    }
                )
                batch_payload["attempt_errors"] = errors[-20:]
            batch_payload["resume_count"] = (
                int(batch_payload.get("resume_count") or 0) + 1
            )
            batch_payload["resumed_at"] = utc_now()
            self._batches.update_batch(
                batch_id,
                status="scoring",
                payload=batch_payload,
            )
        else:
            for creator in creators:
                try:
                    discovered = self._discovery().discover_creator(
                        creator, include_archive=True
                    )
                    self._persist_creator_statistics(
                        creator, discovered
                    )
                    for item in discovered:
                        self._candidates.save_candidate(item)
                        self._predict_candidate(item.id)
                except Exception as exc:
                    discovery_errors.append(
                        {
                            "creator_id": creator["id"],
                            "creator_name": creator["name"],
                            "error": f"{type(exc).__name__}: {exc}"[-1000:],
                        }
                    )
                inventory = [
                    candidate
                    for candidate in self._candidates.candidates()
                    if (
                        candidate.get("creator_id") == creator["id"]
                        and candidate.get("state") in eligible_states
                        and candidate.get("id") not in unavailable_candidate_ids
                        and candidate.get("source_id") not in excluded
                        and candidate.get("source_id") != "vertical-slice-demo"
                        and not (candidate.get("metadata") or {}).get(
                            "bilibili_bvid"
                        )
                    )
                ]
                if len(inventory) < videos_per_creator:
                    discovery_errors.append(
                        {
                            "creator_id": creator["id"],
                            "creator_name": creator["name"],
                            "error": (
                                "fewer than 2 unselected videos are available "
                                f"({len(inventory)})"
                            ),
                        }
                    )
                    continue
                chosen_creators.append(creator)
                chosen_candidates.extend(
                    rng.sample(inventory, videos_per_creator)
                )
                if len(chosen_creators) == creator_count:
                    break

            if (
                len(chosen_creators) != creator_count
                or len(chosen_candidates) != expected_followed_candidates
            ):
                raise RuntimeError(
                    "could not construct the exact 10x2 followed portion; "
                    f"eligible_creators={len(chosen_creators)}, "
                    f"candidates={len(chosen_candidates)}"
                )

            creator_topics_by_id = {
                creator["id"]: [
                    str(topic).strip()
                    for topic in (creator.get("topics") or [])
                    if str(topic).strip()
                ]
                for creator in chosen_creators
            }
            related_topics = list(
                dict.fromkeys(
                    topic
                    for topics in creator_topics_by_id.values()
                    for topic in topics
                )
            )
            related_topics.extend(
                title
                for title in dict.fromkeys(
                    str(candidate.get("title") or "").strip()[:120]
                    for candidate in chosen_candidates
                    if (
                        not creator_topics_by_id.get(
                            str(candidate.get("creator_id") or "")
                        )
                        and str(candidate.get("title") or "").strip()
                    )
                )
                if title not in related_topics
            )
            if not related_topics:
                raise RuntimeError(
                    "the selected followed videos have neither topic labels "
                    "nor usable titles; same-topic YouTube expansion cannot "
                    "be constructed"
                )

            followed_source_ids = {
                candidate["source_id"] for candidate in chosen_candidates
            }
            known_channel_ids = {
                str(creator.get("channel_id") or "").strip()
                for creator in self._candidates.watched_creators(include_disabled=True)
                if str(creator.get("channel_id") or "").strip()
            }
            discover_related = (
                content_source.discover_related_topics
                if content_source is not None
                else self._discover_related_topics
            )
            related_result = dict(
                discover_related(
                    related_topics,
                    related_candidate_count,
                    seed=f"{seed_value}:related-topics",
                    max_topic_queries=(
                        self._settings.selection_related_topic_query_limit
                    ),
                    excluded_source_ids=(
                        followed_source_ids
                        | excluded
                        | {
                            self._candidates.candidate(candidate_id)["source_id"]
                            for candidate_id in unavailable_candidate_ids
                        }
                    ),
                    excluded_channel_ids=known_channel_ids,
                    performance_model=performance_model,
                )
            )
            related_ids = list(
                dict.fromkeys(related_result.get("candidate_ids") or [])
            )
            if len(related_ids) != related_candidate_count:
                raise RuntimeError(
                    "same-topic YouTube discovery did not return exactly "
                    f"{related_candidate_count} unique videos"
                )
            related_candidates = [
                self._candidates.candidate(candidate_id)
                for candidate_id in related_ids
            ]
            if any(
                candidate.get("source_id") in followed_source_ids
                or (candidate.get("metadata") or {}).get("selection_origin")
                != "youtube_related_topic"
                for candidate in related_candidates
            ):
                raise RuntimeError(
                    "same-topic YouTube discovery violated source separation"
                )
            related_candidate_ids = set(related_ids)
            chosen_candidates.extend(related_candidates)

            batch_id = str(uuid.uuid4())
            batch_payload = {
                "contract": {
                    "creator_sample_size": creator_count,
                    "videos_per_creator": videos_per_creator,
                    "followed_candidate_count": expected_followed_candidates,
                    "related_candidate_count": related_candidate_count,
                    "candidate_count": expected_candidates,
                    "sampling": (
                        "seeded-random-without-replacement-plus-"
                        "same-topic-youtube-expansion"
                    ),
                },
                "creator_ids": [
                    creator["id"] for creator in chosen_creators
                ],
                "candidate_ids": [
                    candidate["id"] for candidate in chosen_candidates
                ],
                "followed_candidate_ids": [
                    candidate["id"]
                    for candidate in chosen_candidates
                    if candidate["id"] not in related_candidate_ids
                ],
                "related_candidate_ids": sorted(related_candidate_ids),
                "related_topics": related_topics,
                "related_discovery": related_result,
                "discovery_errors": discovery_errors,
                "resume_count": 0,
            }
            self._batches.create_batch(
                batch_id=batch_id,
                seed=seed_value,
                scoring_version=scoring_version,
                status="scoring",
                payload=batch_payload,
            )

        creators_by_id = {creator["id"]: creator for creator in chosen_creators}
        cached: dict[str, dict[str, Any]] = {}
        agent_candidates: list[dict[str, Any]] = []
        objective_by_id: dict[str, dict[str, Any]] = {}
        strategy_assignment_by_id: dict[str, dict[str, Any]] = {}
        try:
            for candidate in chosen_candidates:
                candidate_id = candidate["id"]
                previous = self._batches.score(
                    candidate_id, scoring_version
                )
                if previous and previous["pool_status"] == "available":
                    cached[candidate_id] = previous["payload"]
                    cached_subjective = previous["payload"]["subjective"]
                else:
                    cached_subjective = None
                checks = self._batches.duplicate_checks(candidate_id)
                if checks:
                    dedupe = checks[0]
                else:
                    try:
                        dedupe = self._check_duplicate(candidate_id)
                    except Exception as exc:
                        dedupe = {
                            "status": "error",
                            "error": f"{type(exc).__name__}: {exc}"[-1000:],
                        }
                creator = creators_by_id.get(candidate["creator_id"])
                assignment = self._strategy_provider.assignment(
                    StrategyContext.from_candidate(candidate)
                )
                strategy_assignment_by_id[candidate_id] = assignment.to_dict()
                objective = objective_score(
                    candidate,
                    creator,
                    dedupe,
                    weights=assignment["weights"],
                )
                objective_by_id[candidate_id] = objective
                metadata = candidate.get("metadata") or {}
                agent_candidates.append(
                    {
                        "candidate_id": candidate_id,
                        "selection_origin": (
                            "youtube_related_topic"
                            if candidate_id in related_candidate_ids
                            else "followed_creator"
                        ),
                        "source_id": candidate["source_id"],
                        "source_url": candidate["source_url"],
                        "creator_id": candidate["creator_id"],
                        "creator_name": candidate["creator_name"],
                        "title": candidate["title"],
                        "description": metadata.get(
                            "source_description", ""
                        ),
                        "topic": candidate.get("topic", ""),
                        "published_at": candidate.get("published_at", ""),
                        "duration_seconds": candidate.get(
                            "duration_seconds", 0
                        ),
                        "source_metrics": {
                            "views": candidate.get("views", 0),
                            "likes": candidate.get("likes", 0),
                            "comments": candidate.get("comments", 0),
                            "creator_subscriber_count": metadata.get(
                                "creator_subscriber_count", 0
                            ),
                        },
                        "objective": objective,
                        "cached_subjective": cached_subjective,
                    }
                )

            if len(cached) == expected_candidates:
                agent_result = {
                    "protocol": SUBJECTIVE_AGENT_VERSION,
                    "model": "cache",
                    "scores": [
                        cached[item["candidate_id"]]["subjective"]
                        for item in agent_candidates
                    ],
                    "audit_events": [
                        {
                            "event": "full_batch_cache_hit",
                            "candidate_count": expected_candidates,
                        }
                    ],
                    "usage": {},
                }
            else:
                agent_result = self._topic_editor().score_batch(
                    agent_candidates,
                    cached_scores=cached,
                )
        except Exception as exc:
            batch_payload["error"] = f"{type(exc).__name__}: {exc}"[-4000:]
            self._batches.update_batch(
                batch_id,
                status="failed",
                payload=batch_payload,
            )
            raise

        subjective_by_id = {
            score["candidate_id"]: score for score in agent_result["scores"]
        }
        scored: list[dict[str, Any]] = []
        for candidate in chosen_candidates:
            candidate_id = candidate["id"]
            receipt = combine_score(
                objective_by_id[candidate_id],
                subjective_by_id[candidate_id],
                weights=strategy_assignment_by_id[candidate_id]["weights"],
                scoring_version=scoring_version,
                creator_multiplier=strategy_assignment_by_id[candidate_id][
                    "creator_multiplier"
                ],
                topic_multiplier=strategy_assignment_by_id[candidate_id][
                    "topic_multiplier"
                ],
            )
            receipt.update(
                {
                    "candidate_id": candidate_id,
                    "batch_id": batch_id,
                    "cache_reused": candidate_id in cached,
                    "selection_origin": (
                        "youtube_related_topic"
                        if candidate_id in related_candidate_ids
                        else "followed_creator"
                    ),
                    "strategy_assignment": strategy_assignment_by_id[
                        candidate_id
                    ],
                    "candidate_snapshot": {
                        key: candidate.get(key)
                        for key in (
                            "source_id",
                            "source_url",
                            "creator_id",
                            "creator_name",
                            "title",
                            "topic",
                            "published_at",
                            "duration_seconds",
                            "views",
                            "likes",
                            "comments",
                        )
                    },
                }
            )
            receipt["authorization_eligible"] = (
                candidate.get("license_status") in AUTHORIZED
                and bool(candidate.get("authorization_ref"))
            )
            scored.append(receipt)

        eligible = [item for item in scored if not item.get("hard_block")]
        if not eligible:
            batch_payload.update(
                {
                    "scores": scored,
                    "agent": {
                        "model": agent_result.get("model"),
                        "audit_events": agent_result.get("audit_events", []),
                        "usage": agent_result.get("usage", {}),
                    },
                }
            )
            self._batches.update_batch(
                batch_id,
                status="blocked",
                payload=batch_payload,
            )
            raise RuntimeError("all 30 selection candidates were hard-blocked")
        winner = max(
            eligible,
            key=lambda item: (
                float(item["total_score"]),
                item["candidate_id"],
            ),
        )
        selected = self._candidates.candidate(winner["candidate_id"])
        auto_followed_creator = None
        if selected["id"] in related_candidate_ids:
            auto_followed_creator = self._auto_follow_selected_creator(
                selected,
                batch_id=batch_id,
            )
            selected = self._candidates.candidate(selected["id"])
        winner["authorization_eligible"] = bool(
            selected.get("license_status") in AUTHORIZED
            and selected.get("authorization_ref")
        )
        for receipt in scored:
            pool_status = (
                "selected"
                if receipt["candidate_id"] == winner["candidate_id"]
                else "available"
            )
            self._batches.save_score(
                candidate_id=receipt["candidate_id"],
                scoring_version=scoring_version,
                batch_id=batch_id,
                total_score=float(receipt["total_score"]),
                pool_status=pool_status,
                payload=receipt,
            )
        metadata = dict(selected.get("metadata") or {})
        metadata["topic_selection"] = {
            "batch_id": batch_id,
            "scoring_version": scoring_version,
            "total_score": winner["total_score"],
            "selection_origin": winner["selection_origin"],
            "strategy_assignment": winner["strategy_assignment"],
            "selected_at": utc_now(),
        }
        selected = self._candidates.merge_candidate_metadata(
            selected["id"], metadata=metadata
        )
        status = (
            "ready_for_production"
            if winner["authorization_eligible"]
            else "awaiting_authorization"
        )
        batch_payload.update(
            {
                "ranking": [
                    {
                        "rank": index + 1,
                        "candidate_id": item["candidate_id"],
                        "total_score": item["total_score"],
                        "hard_block": item.get("hard_block", False),
                        "authorization_eligible": item[
                            "authorization_eligible"
                        ],
                        "cache_reused": item.get("cache_reused", False),
                        "selection_origin": item["selection_origin"],
                    }
                    for index, item in enumerate(
                        sorted(
                            scored,
                            key=lambda value: (
                                not bool(value.get("hard_block")),
                                float(value["total_score"]),
                            ),
                            reverse=True,
                        )
                    )
                ],
                "selected_candidate_id": selected["id"],
                "selected_origin": winner["selection_origin"],
                "auto_followed_creator": auto_followed_creator,
                "production_ready": winner["authorization_eligible"],
                "agent": {
                    "model": agent_result.get("model"),
                    "audit_events": agent_result.get("audit_events", []),
                    "usage": agent_result.get("usage", {}),
                },
            }
        )
        return self._batches.update_batch(
            batch_id,
            status=status,
            selected_candidate_id=selected["id"],
            payload=batch_payload,
        )
