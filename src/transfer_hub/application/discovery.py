from __future__ import annotations

import hashlib
from typing import Any, Callable

from ..config import Settings
from ..models import utc_now
from ..presets import bilibili_identity_hint, creator_presets
from ..repositories import CandidateCreatorRepository


RADAR_TITLE_TRANSLATION_PROTOCOL = "youtube-radar-title-zh-cn-v1"


class DiscoveryApplication:
    """Own creator/video discovery and radar presentation enrichment."""

    def __init__(
        self,
        *,
        settings: Settings,
        candidates: CandidateCreatorRepository,
        discovery: Any,
        creator_watchlist: Any,
        content_intelligence: Any,
        predict_candidate: Callable[..., dict[str, Any]],
        check_creator_duplicate: Callable[[str], dict[str, Any]],
        check_candidate_duplicate: Callable[[str], dict[str, Any]],
    ) -> None:
        self.settings = settings
        self._candidates = candidates
        self.discovery = discovery
        self.creator_watchlist = creator_watchlist
        self.content_intelligence = content_intelligence
        self.predict_candidate = predict_candidate
        self.check_creator_duplicate = check_creator_duplicate
        self.check_candidate_duplicate = check_candidate_duplicate

    def seed_creator_presets(self) -> dict[str, Any]:
        installed = []
        excluded = []
        for preset in creator_presets():
            creator = self.creator_watchlist.add(
                preset["name"],
                preset["source_url"],
                preset["channel_id"],
                preset["topics"],
                preset["license_status"],
                preset["authorization_ref"],
            )
            identity = bilibili_identity_hint(creator)
            if identity:
                metadata = dict(creator.get("metadata", {}))
                metadata["bilibili_identity"] = identity
                metadata["dedupe_status"] = "official_account_confirmed"
                creator = self._candidates.update_creator(
                    creator["id"], enabled=False, metadata=metadata
                )
                excluded.append(
                    {
                        "creator_id": creator["id"],
                        "name": creator["name"],
                        "reason": "official_bilibili_account_confirmed",
                        "bilibili_mid": identity["mid"],
                    }
                )
            installed.append(creator)
        return {
            "installed": len(installed),
            "creators": installed,
            "excluded": excluded,
            "notice": (
                "All creators entering the watchlist are authorized by policy; "
                "authorization can be revoked explicitly from the dashboard."
            ),
        }

    def discover_followed(
        self,
        limit_per_creator: int | None = None,
        *,
        creator_ids: set[str] | None = None,
        performance_model: Any | None = None,
    ) -> dict[str, Any]:
        inserted = 0
        candidate_ids: list[str] = []
        errors: list[dict[str, str]] = []
        for creator in self._candidates.watched_creators():
            if creator_ids is not None and creator["id"] not in creator_ids:
                continue
            try:
                candidates = self.discovery.discover_creator(creator)
                self.creator_watchlist.persist_statistics_from_candidates(
                    creator, candidates
                )
                if limit_per_creator is not None:
                    candidates = candidates[: max(1, limit_per_creator)]
                for candidate in candidates:
                    self._candidates.save_candidate(candidate)
                    self.predict_candidate(
                        candidate.id,
                        performance_model=performance_model,
                    )
                    inserted += 1
                    candidate_ids.append(candidate.id)
            except Exception as exc:
                errors.append({"creator": creator["name"], "error": str(exc)})
        return {
            "discovered": inserted,
            "candidate_ids": list(dict.fromkeys(candidate_ids)),
            "errors": errors,
        }

    def discover_topic(
        self,
        topic: str,
        limit: int | None = None,
        *,
        performance_model: Any | None = None,
    ) -> dict[str, Any]:
        candidates = self.discovery.discover_topic(topic)
        if limit is not None:
            candidates = sorted(
                candidates, key=lambda item: item.views, reverse=True
            )[: max(1, limit)]
        for candidate in candidates:
            self._candidates.save_candidate(candidate)
            self.predict_candidate(
                candidate.id,
                performance_model=performance_model,
            )
        return {
            "topic": topic,
            "discovered": len(candidates),
            "candidate_ids": [candidate.id for candidate in candidates],
        }

    def discover_related_topics(
        self,
        topics: list[str],
        limit: int = 10,
        *,
        seed: str,
        max_topic_queries: int = 4,
        excluded_source_ids: set[str] | None = None,
        excluded_channel_ids: set[str] | None = None,
        performance_model: Any | None = None,
    ) -> dict[str, Any]:
        candidates = self.discovery.discover_related_topics(
            topics,
            limit=limit,
            seed=seed,
            max_topic_queries=max_topic_queries,
            excluded_source_ids=excluded_source_ids,
            excluded_channel_ids=excluded_channel_ids,
        )
        for candidate in candidates:
            self._candidates.save_candidate(candidate)
            self.predict_candidate(
                candidate.id,
                performance_model=performance_model,
            )
        return {
            "topics": list(
                dict.fromkeys(value.strip() for value in topics if value.strip())
            ),
            "seed": seed,
            "discovered": len(candidates),
            "candidate_ids": [candidate.id for candidate in candidates],
        }

    def youtube_video_radar(
        self,
        categories: list[str],
        *,
        include_followed: bool = True,
        dedupe: bool = True,
        content_source: Any | None = None,
        duplicate_detector: Any | None = None,
        performance_model: Any | None = None,
        title_translator: Callable[[list[dict[str, str]]], Any] | None = None,
    ) -> dict[str, Any]:
        normalized = list(
            dict.fromkeys(
                category.strip() for category in categories if category.strip()
            )
        )
        if not normalized and not include_followed:
            raise ValueError("at least one YouTube category or followed creators is required")
        sources: list[dict[str, Any]] = []
        candidate_ids: list[str] = []
        creator_dedupe: list[dict[str, Any]] = []
        source = content_source
        detect_creator = (
            duplicate_detector.check_creator_duplicate
            if duplicate_detector is not None
            else self.check_creator_duplicate
        )
        detect_candidate = (
            duplicate_detector.check_candidate_duplicate
            if duplicate_detector is not None
            else self.check_candidate_duplicate
        )
        if include_followed:
            if dedupe:
                for creator in self._candidates.watched_creators():
                    creator_dedupe.append(
                        dict(detect_creator(creator["id"]))
                    )
            followed = dict(
                source.discover_followed(
                    self.settings.youtube_radar_per_source_limit,
                    performance_model=performance_model,
                )
                if source is not None
                else self.discover_followed(
                    self.settings.youtube_radar_per_source_limit,
                    performance_model=performance_model,
                )
            )
            sources.append({"source": "followed_creators", **followed})
            candidate_ids.extend(followed["candidate_ids"])
        for category in normalized:
            result = dict(
                source.discover_topic(
                    category,
                    self.settings.youtube_radar_per_source_limit,
                    performance_model=performance_model,
                )
                if source is not None
                else self.discover_topic(
                    category,
                    self.settings.youtube_radar_per_source_limit,
                    performance_model=performance_model,
                )
            )
            sources.append({"source": "popular_category", **result})
            candidate_ids.extend(result["candidate_ids"])
        unique_ids = list(dict.fromkeys(candidate_ids))
        dedupe_results = []
        if dedupe:
            for candidate_id in unique_ids:
                result = dict(detect_candidate(candidate_id))
                dedupe_results.append(
                    {
                        "candidate_id": candidate_id,
                        "status": result["status"],
                        "confidence": result.get("confidence", 0),
                        "action": result.get("action", "none"),
                    }
                )
        title_translation = self.translate_radar_titles(
            unique_ids,
            translator=title_translator,
        )
        return {
            "categories": normalized,
            "include_followed": include_followed,
            "dedupe_enabled": dedupe,
            "discovered": len(unique_ids),
            "candidate_ids": unique_ids,
            "sources": sources,
            "creator_dedupe": creator_dedupe,
            "dedupe": dedupe_results,
            "title_translation": title_translation,
        }

    def generate_radar_title_translations(
        self,
        items: list[dict[str, str]],
    ) -> dict[str, str]:
        """Translate YouTube titles for radar display without changing source titles."""
        return self.content_intelligence.translate_titles(items)

    def translate_radar_titles(
        self,
        candidate_ids: list[str],
        *,
        translator: Callable[[list[dict[str, str]]], Any] | None = None,
    ) -> dict[str, Any]:
        """Persist display-only Chinese radar titles with versioned cache receipts."""
        unique_ids = list(dict.fromkeys(str(value) for value in candidate_ids if value))
        pending: list[tuple[dict[str, Any], str]] = []
        cache_hits = 0
        for candidate_id in unique_ids:
            candidate = self._candidates.candidate(candidate_id)
            source_title = str(candidate.get("title") or "").strip()
            source_hash = hashlib.sha256(source_title.encode("utf-8")).hexdigest()
            receipt = dict(
                (candidate.get("metadata") or {}).get("radar_title_translation")
                or {}
            )
            if (
                receipt.get("status") == "complete"
                and receipt.get("protocol") == RADAR_TITLE_TRANSLATION_PROTOCOL
                and receipt.get("source_title_hash") == source_hash
                and str(receipt.get("title_zh") or "").strip()
            ):
                cache_hits += 1
                continue
            pending.append((candidate, source_hash))
        if not pending:
            return {
                "protocol": RADAR_TITLE_TRANSLATION_PROTOCOL,
                "requested": len(unique_ids),
                "translated": 0,
                "cache_hits": cache_hits,
            }

        translate = translator or self.generate_radar_title_translations
        translated_count = 0
        batch_size = 8
        for offset in range(0, len(pending), batch_size):
            batch = pending[offset : offset + batch_size]
            inputs = [
                {"id": candidate["id"], "source_title": candidate["title"]}
                for candidate, _source_hash in batch
            ]
            try:
                translated = dict(translate(inputs))
                expected = [item["id"] for item in inputs]
                if list(translated) != expected:
                    raise RuntimeError(
                        "radar title translator did not return every id in request order"
                    )
                if any(not str(translated[item]).strip() for item in expected):
                    raise RuntimeError(
                        "radar title translator returned an empty title"
                    )
            except Exception as exc:
                failed_at = utc_now()
                error = f"{type(exc).__name__}: {exc}"[:500]
                for candidate, source_hash in batch:
                    metadata = dict(candidate.get("metadata") or {})
                    metadata["radar_title_translation"] = {
                        "status": "failed",
                        "protocol": RADAR_TITLE_TRANSLATION_PROTOCOL,
                        "source_title_hash": source_hash,
                        "model": self.settings.minimax_model,
                        "failed_at": failed_at,
                        "error": error,
                    }
                    self._candidates.update_candidate(
                        candidate["id"], metadata=metadata
                    )
                raise

            translated_at = utc_now()
            for candidate, source_hash in batch:
                metadata = dict(candidate.get("metadata") or {})
                metadata["radar_title_translation"] = {
                    "status": "complete",
                    "protocol": RADAR_TITLE_TRANSLATION_PROTOCOL,
                    "source_title_hash": source_hash,
                    "title_zh": str(translated[candidate["id"]]).strip(),
                    "model": self.settings.minimax_model,
                    "translated_at": translated_at,
                    "display_scope": "youtube_radar_only",
                }
                self._candidates.update_candidate(
                    candidate["id"], metadata=metadata
                )
                translated_count += 1
        return {
            "protocol": RADAR_TITLE_TRANSLATION_PROTOCOL,
            "requested": len(unique_ids),
            "translated": translated_count,
            "cache_hits": cache_hits,
        }
