from __future__ import annotations

from typing import Any

from ..dedupe import (
    candidate_queries,
    classify_candidate_localization,
    match_candidate,
    match_creator,
)
from ..models import CandidateState, utc_now
from ..presets import bilibili_identity_hint
from ..repositories import CandidateCreatorRepository, DuplicateEvidenceRepository


class DuplicateScreeningApplication:
    """Own Bilibili duplicate policy and its durable evidence."""

    def __init__(
        self,
        *,
        candidates: CandidateCreatorRepository,
        evidence: DuplicateEvidenceRepository,
        bilibili_search: Any,
    ) -> None:
        self._candidates = candidates
        self._evidence = evidence
        self.bilibili_search = bilibili_search

    def check_creator_duplicate(self, creator_id: str) -> dict[str, Any]:
        creator = self._resolve_creator(creator_id)
        creator_id = creator["id"]
        try:
            try:
                users = self.bilibili_search.search_users(creator["name"])
                lookup_mode = "user_search"
            except Exception as user_error:
                # Bilibili's user-search route is intermittently more fragile than
                # video search. An exact uploader identity in video results is a
                # useful, independently retried fallback.
                videos = self.bilibili_search.search_videos(creator["name"])
                users_by_mid: dict[str, dict[str, Any]] = {}
                for video in videos:
                    mid = str(video.get("mid") or "")
                    author = str(video.get("author") or "")
                    if mid and author:
                        entry = users_by_mid.setdefault(
                            mid,
                            {
                                "mid": mid,
                                "uname": author,
                                "usign": "",
                                "official_verify": {},
                                "fans": 0,
                                "identity_evidence_count": 0,
                            },
                        )
                        entry["identity_evidence_count"] += 1
                if not users_by_mid:
                    raise RuntimeError(
                        f"user search failed and video fallback found no uploader: "
                        f"{user_error}"
                    ) from user_error
                users = list(users_by_mid.values())
                lookup_mode = "video_uploader_fallback"
            result = match_creator(creator, users)
            result["lookup_mode"] = lookup_mode
        except Exception as exc:
            hint = bilibili_identity_hint(creator)
            if hint:
                result = match_creator(
                    creator,
                    [
                        {
                            "mid": hint["mid"],
                            "uname": hint["name"],
                            "usign": "",
                            "official_verify": {
                                "desc": hint["official_verification"]
                            },
                            "fans": 0,
                        }
                    ],
                )
                result.update(
                    {
                        "lookup_mode": "verified_identity_registry_fallback",
                        "provider": "curated_identity_registry",
                        "live_search_error": str(exc),
                        "evidence_url": hint["evidence_url"],
                        "identity_verified_at": hint["verified_at"],
                    }
                )
            else:
                result = {
                    "entity_type": "creator",
                    "entity_id": creator_id,
                    "status": "error",
                    "confidence": 0.0,
                    "rule": "provider_error",
                    "matches": [],
                    "checked_at": utc_now(),
                    "provider": "bilibili_web_search",
                    "error": str(exc),
                }
        result["action"] = "none"
        metadata = dict(creator.get("metadata") or {})
        metadata["dedupe"] = result
        if result["status"] == "duplicate":
            result["action"] = "creator_disabled"
            self._candidates.update_creator(creator_id, enabled=False, metadata=metadata)
            rejected = 0
            for candidate in self._candidates.candidates():
                if (
                    candidate["creator_id"] == creator_id
                    and candidate["state"]
                    not in {
                        CandidateState.PUBLISHED.value,
                        CandidateState.REJECTED.value,
                    }
                ):
                    candidate_metadata = dict(candidate.get("metadata") or {})
                    candidate_metadata["dedupe"] = {
                        **result,
                        "entity_type": "candidate",
                        "entity_id": candidate["id"],
                        "rule": "creator_has_bilibili_account",
                        "action": "candidate_rejected",
                    }
                    self._candidates.update_candidate(
                        candidate["id"],
                        state=CandidateState.REJECTED.value,
                        metadata=candidate_metadata,
                    )
                    rejected += 1
            result["affected_candidates"] = rejected
        else:
            self._candidates.update_creator(creator_id, metadata=metadata)
        self._evidence.record(result)
        return result

    def check_candidate_duplicate(self, candidate_id: str) -> dict[str, Any]:
        candidate = self._candidates.candidate(candidate_id)
        queries = candidate_queries(candidate)
        results_by_id: dict[str, dict[str, Any]] = {}
        try:
            for query in queries:
                for item in self.bilibili_search.search_videos(query):
                    key = str(item.get("bvid") or item.get("aid") or repr(item))
                    results_by_id[key] = item
            result = match_candidate(candidate, list(results_by_id.values()), queries)
        except Exception as exc:
            previous = next(
                (
                    check
                    for check in self._evidence.checks(
                        "candidate", candidate_id
                    )
                    if check.get("status") != "error" and check.get("matches")
                ),
                None,
            )
            if previous:
                result = classify_candidate_localization(dict(previous))
                result.update(
                    {
                        "checked_at": utc_now(),
                        "provider": "cached_bilibili_evidence",
                        "live_search_error": str(exc),
                    }
                )
            else:
                result = {
                    "entity_type": "candidate",
                    "entity_id": candidate_id,
                    "status": "error",
                    "confidence": 0.0,
                    "rule": "provider_error",
                    "queries": queries,
                    "matches": [],
                    "checked_at": utc_now(),
                    "provider": "bilibili_web_search",
                    "error": str(exc),
                }
        result["action"] = "none"
        metadata = dict(candidate.get("metadata") or {})
        metadata["dedupe"] = result
        metadata["selection_priority"] = result.get("priority", 0)
        if result["status"] == "duplicate":
            result["action"] = "candidate_rejected"
            self._candidates.update_candidate(
                candidate_id,
                state=CandidateState.REJECTED.value,
                metadata=metadata,
            )
        elif result["status"] == "localization_opportunity":
            result["action"] = "candidate_priority_2"
            next_state = candidate["state"]
            prior_dedupe = (candidate.get("metadata") or {}).get("dedupe") or {}
            historically_rejected_by_video_dedupe = any(
                check.get("action") == "candidate_rejected"
                for check in self._evidence.checks(
                    "candidate", candidate_id
                )
            )
            if (
                next_state == CandidateState.REJECTED.value
                and (
                    (
                        prior_dedupe.get("action") == "candidate_rejected"
                        and prior_dedupe.get("entity_type") == "candidate"
                    )
                    or historically_rejected_by_video_dedupe
                )
            ):
                next_state = CandidateState.PREDICTED.value
            self._candidates.update_candidate(
                candidate_id, state=next_state, metadata=metadata
            )
        else:
            self._candidates.update_candidate(candidate_id, metadata=metadata)
        self._evidence.record(result)
        return result

    def dedupe_all(self) -> dict[str, Any]:
        results: list[dict[str, Any]] = []
        for creator in self._candidates.watched_creators():
            results.append(self.check_creator_duplicate(creator["id"]))
        for candidate in self._candidates.candidates():
            if candidate["state"] in {
                CandidateState.PUBLISHED.value,
                CandidateState.REJECTED.value,
                CandidateState.FAILED.value,
            }:
                continue
            try:
                creator = self._candidates.creator(candidate["creator_id"])
            except KeyError:
                creator = None
            if creator is not None and not creator.get("enabled", True):
                continue
            results.append(self.check_candidate_duplicate(candidate["id"]))
        counts: dict[str, int] = {}
        for result in results:
            counts[result["status"]] = counts.get(result["status"], 0) + 1
        return {"checked": len(results), "by_status": counts, "results": results}

    def _resolve_creator(self, reference: str) -> dict[str, Any]:
        try:
            return self._candidates.creator(reference)
        except KeyError:
            pass

        def canonical(value: str) -> str:
            value = value.strip().casefold().rstrip("/")
            if value.endswith("/videos"):
                value = value[:-7].rstrip("/")
            return value

        wanted = canonical(reference)
        for creator in self._candidates.watched_creators(include_disabled=True):
            values = {
                canonical(str(creator.get("source_url") or "")),
                canonical(str(creator.get("channel_id") or "")),
                canonical(str(creator.get("name") or "")),
            }
            if wanted in values:
                return creator
        raise KeyError(f"creator not found: {reference}")
