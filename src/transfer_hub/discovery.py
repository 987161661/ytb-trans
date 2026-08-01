from __future__ import annotations

import json
import random
import re
import shutil
import subprocess
import sys
import uuid
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from .models import Candidate, LicenseStatus


def parse_youtube_duration(value: str) -> int:
    match = re.fullmatch(
        r"P(?:(?P<days>\d+)D)?T"
        r"(?:(?P<hours>\d+)H)?"
        r"(?:(?P<minutes>\d+)M)?"
        r"(?:(?P<seconds>\d+)S)?",
        str(value or ""),
    )
    if not match:
        return 0
    parts = {name: int(number or 0) for name, number in match.groupdict().items()}
    return (
        parts["days"] * 86400
        + parts["hours"] * 3600
        + parts["minutes"] * 60
        + parts["seconds"]
    )


def ytdlp_published_at(item: dict[str, Any]) -> str:
    timestamp = item.get("timestamp")
    if timestamp is not None:
        try:
            return datetime.fromtimestamp(
                float(timestamp), timezone.utc
            ).isoformat()
        except (TypeError, ValueError, OSError):
            pass
    upload_date = str(item.get("upload_date") or "")
    if re.fullmatch(r"\d{8}", upload_date):
        return datetime.strptime(upload_date, "%Y%m%d").replace(
            tzinfo=timezone.utc
        ).isoformat()
    return ""


class YouTubeDiscovery:
    API_ROOT = "https://www.googleapis.com/youtube/v3"

    def __init__(
        self,
        api_key: str,
        region: str,
        language: str,
        max_results: int = 25,
        lookback_days: int = 30,
    ):
        self.api_key = api_key
        self.region = region
        self.language = language
        self.max_results = max_results
        self.lookback_days = max(1, lookback_days)

    def discover_creator(
        self, creator: dict[str, Any], *, include_archive: bool = False
    ) -> list[Candidate]:
        if creator.get("channel_id") and self.api_key:
            try:
                items = self._search(
                    channel_id=creator["channel_id"],
                    query="",
                    include_archive=include_archive,
                )
                enriched_creator = dict(creator)
                metadata = dict(enriched_creator.get("metadata") or {})
                metadata.update(self._channel_statistics(creator["channel_id"]))
                enriched_creator["metadata"] = metadata
                return self._to_candidates(
                    items, creator=enriched_creator, topic="followed"
                )
            except RuntimeError:
                pass
        return self._discover_with_ytdlp(creator)

    def discover_topic(self, topic: str) -> list[Candidate]:
        if self.api_key:
            try:
                items = self._search(query=topic)
                return self._to_candidates(items, creator=None, topic=topic)
            except RuntimeError:
                pass
        return self._discover_topic_with_ytdlp(topic)

    def discover_related_topics(
        self,
        topics: list[str],
        *,
        limit: int,
        seed: str,
        max_topic_queries: int = 4,
        excluded_source_ids: set[str] | None = None,
        excluded_channel_ids: set[str] | None = None,
    ) -> list[Candidate]:
        """Build a seeded random pool from searches matching this batch's topics."""
        normalized_topics = list(
            dict.fromkeys(
                value.strip()
                for value in topics
                if value and value.strip()
            )
        )
        if not normalized_topics:
            raise ValueError("related YouTube discovery requires at least one topic")
        if limit < 1:
            raise ValueError("related YouTube discovery limit must be positive")

        rng = random.Random(seed)
        rng.shuffle(normalized_topics)
        active_topics = normalized_topics[: max(1, max_topic_queries)]
        blocked_sources = set(excluded_source_ids or set())
        blocked_channels = set(excluded_channel_ids or set())
        pool_by_source: dict[str, Candidate] = {}
        errors: list[str] = []
        for topic in active_topics:
            try:
                candidates = self.discover_topic(topic)
            except Exception as exc:
                errors.append(f"{topic}: {type(exc).__name__}: {exc}"[-1000:])
                continue
            for candidate in candidates:
                channel_id = str(
                    (candidate.metadata or {}).get("channel_id")
                    or candidate.creator_id
                    or ""
                )
                if (
                    not candidate.source_id
                    or not channel_id
                    or candidate.source_id in blocked_sources
                    or channel_id in blocked_channels
                ):
                    continue
                metadata = dict(candidate.metadata or {})
                metadata.update(
                    {
                        "selection_origin": "youtube_related_topic",
                        "selection_matched_topic": topic,
                        "selection_search_topics": active_topics,
                    }
                )
                candidate.metadata = metadata
                pool_by_source.setdefault(candidate.source_id, candidate)

        pool = list(pool_by_source.values())
        if self.api_key and pool:
            statistics = self._channel_statistics_batch(
                list(
                    dict.fromkeys(
                        str((item.metadata or {}).get("channel_id") or item.creator_id)
                        for item in pool
                        if (item.metadata or {}).get("channel_id") or item.creator_id
                    )
                )
            )
            for candidate in pool:
                channel_id = str(
                    (candidate.metadata or {}).get("channel_id")
                    or candidate.creator_id
                    or ""
                )
                channel = statistics.get(channel_id) or {}
                if channel:
                    metadata = dict(candidate.metadata or {})
                    metadata.update(
                        {
                            "creator_subscriber_count": int(
                                channel.get("subscriber_count") or 0
                            ),
                            "creator_subscriber_count_hidden": bool(
                                channel.get("subscriber_count_hidden")
                            ),
                            "creator_channel_view_count": int(
                                channel.get("channel_view_count") or 0
                            ),
                            "creator_channel_video_count": int(
                                channel.get("channel_video_count") or 0
                            ),
                        }
                    )
                    candidate.metadata = metadata

        if len(pool) < limit:
            detail = "; ".join(errors[-4:]) or "no provider errors"
            raise RuntimeError(
                "could not construct the related-topic YouTube pool; "
                f"required={limit}, available={len(pool)}, "
                f"topics={active_topics}, errors={detail}"
            )
        rng.shuffle(pool)
        return pool[:limit]

    def search_creators(self, query: str, limit: int = 8) -> list[dict[str, Any]]:
        normalized = query.strip()
        if not normalized:
            raise ValueError("YouTube creator search query is required")
        limit = max(1, min(limit, 20))
        if self.api_key and not normalized.startswith(("http://", "https://")):
            try:
                payload = self._get_json(
                    "search",
                    {
                        "part": "snippet",
                        "type": "channel",
                        "q": normalized,
                        "maxResults": limit,
                        "regionCode": self.region,
                        "relevanceLanguage": self.language,
                        "key": self.api_key,
                    },
                )
                results = []
                for item in payload.get("items", []):
                    channel_id = item.get("id", {}).get("channelId", "")
                    snippet = item.get("snippet") or {}
                    if not channel_id:
                        continue
                    results.append(
                        {
                            "name": snippet.get("channelTitle") or snippet.get("title") or "",
                            "channel_id": channel_id,
                            "source_url": f"https://www.youtube.com/channel/{channel_id}/videos",
                            "thumbnail_url": (
                                snippet.get("thumbnails", {}).get("high", {}).get("url", "")
                            ),
                            "description": snippet.get("description", ""),
                            "provider": "youtube_data_api",
                        }
                    )
                statistics = self._channel_statistics_batch(
                    [item["channel_id"] for item in results]
                )
                for result in results:
                    result.update(
                        statistics.get(result["channel_id"], {})
                    )
                if results:
                    return results
            except RuntimeError:
                pass
        return self._search_creators_with_ytdlp(normalized, limit)

    def status(self) -> dict[str, Any]:
        return {
            "configured": bool(self.api_key),
            "key_hint": f"••••{self.api_key[-4:]}" if self.api_key else "not configured",
            "region": self.region,
            "language": self.language,
        }

    def probe(self) -> dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("YOUTUBE_DATA_API_KEY is not configured")
        payload = self._get_json(
            "channels",
            {
                "part": "id",
                "id": "UCYO_jab_esuFRV4b17AJtAw",
                "key": self.api_key,
            },
        )
        verified = bool(payload.get("items"))
        if not verified:
            raise RuntimeError("YouTube API returned no channel for the probe")
        return {**self.status(), "api_verified": True}

    def _search(
        self,
        query: str,
        channel_id: str = "",
        *,
        include_archive: bool = False,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "part": "snippet",
            "type": "video",
            "order": "date" if channel_id else "viewCount",
            "maxResults": self.max_results,
            "regionCode": self.region,
            "relevanceLanguage": self.language,
            "key": self.api_key,
        }
        if query:
            params["q"] = query
        if not include_archive:
            params["publishedAfter"] = (
                datetime.now(timezone.utc) - timedelta(days=self.lookback_days)
            ).isoformat().replace("+00:00", "Z")
        if channel_id:
            params["channelId"] = channel_id
        search = self._get_json("search", params)
        ids = [item["id"]["videoId"] for item in search.get("items", [])]
        if not ids:
            return []
        details = self._get_json(
            "videos",
            {"part": "snippet,statistics,contentDetails", "id": ",".join(ids), "key": self.api_key},
        )
        return details.get("items", [])

    def _get_json(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.API_ROOT}/{endpoint}"
        for attempt in range(2):
            try:
                response = httpx.get(url, params=params, timeout=30)
                payload = response.json()
                if response.is_success:
                    return payload
                message = (payload.get("error") or {}).get("message", "")
                if response.status_code >= 500 and attempt == 0:
                    time.sleep(0.35)
                    continue
                raise RuntimeError(
                    f"YouTube API HTTP {response.status_code}: "
                    f"{message or 'request rejected'}"
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt == 0:
                    time.sleep(0.35)
                    continue
                raise RuntimeError(
                    f"YouTube API network error: {type(exc).__name__}"
                ) from exc
            except json.JSONDecodeError as exc:
                raise RuntimeError("YouTube API returned a non-JSON response") from exc
        raise RuntimeError("YouTube API request ended without a response")

    def creator_statistics(self, channel_id: str) -> dict[str, Any]:
        if not channel_id or not self.api_key:
            return {}
        return self._channel_statistics(channel_id)

    def _channel_statistics(self, channel_id: str) -> dict[str, Any]:
        return self._channel_statistics_batch([channel_id]).get(channel_id, {})

    def _channel_statistics_batch(
        self, channel_ids: list[str]
    ) -> dict[str, dict[str, Any]]:
        normalized = list(
            dict.fromkeys(value for value in channel_ids if value)
        )
        if not normalized:
            return {}
        payload = self._get_json(
            "channels",
            {
                "part": "statistics",
                "id": ",".join(normalized[:50]),
                "key": self.api_key,
            },
        )
        output: dict[str, dict[str, Any]] = {}
        for item in payload.get("items") or []:
            statistics = item.get("statistics") or {}
            output[str(item.get("id") or "")] = {
                "subscriber_count": int(
                    statistics.get("subscriberCount") or 0
                ),
                "subscriber_count_hidden": bool(
                    statistics.get("hiddenSubscriberCount")
                ),
                "channel_view_count": int(
                    statistics.get("viewCount") or 0
                ),
                "channel_video_count": int(
                    statistics.get("videoCount") or 0
                ),
            }
        return output

    def _to_candidates(
        self, items: list[dict[str, Any]], creator: dict[str, Any] | None, topic: str
    ) -> list[Candidate]:
        candidates: list[Candidate] = []
        for item in items:
            snippet, stats = item["snippet"], item.get("statistics", {})
            channel_id = snippet.get("channelId", "")
            source_id = item["id"]
            known_creator = creator or {}
            creator_metadata = known_creator.get("metadata") or {}
            metadata = {
                "channel_id": channel_id,
                "discovery": "youtube_data_api",
                "source_description": snippet.get("description", ""),
                "creator_subscriber_count": int(
                    creator_metadata.get("subscriber_count") or 0
                ),
                "creator_subscriber_count_hidden": bool(
                    creator_metadata.get("subscriber_count_hidden")
                ),
                "creator_channel_view_count": int(
                    creator_metadata.get("channel_view_count") or 0
                ),
                "creator_channel_video_count": int(
                    creator_metadata.get("channel_video_count") or 0
                ),
            }
            native_localization = self._native_localization_override(
                known_creator, source_id
            )
            if native_localization:
                metadata["native_localization"] = native_localization
            candidates.append(
                Candidate(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"youtube:{source_id}")),
                    source_id=source_id,
                    source_url=f"https://www.youtube.com/watch?v={source_id}",
                    creator_id=known_creator.get("id", channel_id),
                    creator_name=known_creator.get("name", snippet.get("channelTitle", "")),
                    title=snippet.get("title", ""),
                    topic=topic,
                    published_at=snippet.get("publishedAt", ""),
                    duration_seconds=parse_youtube_duration(
                        (item.get("contentDetails") or {}).get("duration", "")
                    ),
                    views=int(stats.get("viewCount", 0)),
                    likes=int(stats.get("likeCount", 0)),
                    comments=int(stats.get("commentCount", 0)),
                    thumbnail_url=snippet.get("thumbnails", {}).get("high", {}).get("url", ""),
                    license_status=LicenseStatus(known_creator.get("license_status", "unknown")),
                    authorization_ref=known_creator.get("authorization_ref", ""),
                    metadata=metadata,
                )
            )
        return candidates

    def _discover_with_ytdlp(self, creator: dict[str, Any]) -> list[Candidate]:
        executable = shutil.which("yt-dlp")
        command = [
            *([executable] if executable else [sys.executable, "-m", "yt_dlp"]),
            "--flat-playlist",
            "--playlist-end",
            str(self.max_results),
            "--dump-single-json",
            creator["source_url"],
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=120)
        payload = json.loads(result.stdout)
        output: list[Candidate] = []
        for item in payload.get("entries", []):
            source_id = item.get("id", "")
            if not source_id:
                continue
            thumbnails = item.get("thumbnails") or []
            thumbnail = item.get("thumbnail") or (
                thumbnails[-1].get("url", "") if thumbnails else ""
            )
            if not thumbnail:
                thumbnail = f"https://i.ytimg.com/vi/{source_id}/hqdefault.jpg"
            metadata = {
                "discovery": "yt-dlp-flat-playlist",
                "creator_subscriber_count": int(
                    item.get("channel_follower_count")
                    or payload.get("channel_follower_count")
                    or 0
                ),
                "source_description": item.get("description") or "",
            }
            native_localization = self._native_localization_override(
                creator, source_id
            )
            if native_localization:
                metadata["native_localization"] = native_localization
            output.append(
                Candidate(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"youtube:{source_id}")),
                    source_id=source_id,
                    source_url=item.get("url") or f"https://www.youtube.com/watch?v={source_id}",
                    creator_id=creator["id"],
                    creator_name=creator["name"],
                    title=item.get("title", ""),
                    topic=(creator.get("topics") or ["followed"])[0],
                    published_at=ytdlp_published_at(item),
                    duration_seconds=int(item.get("duration") or 0),
                    views=int(item.get("view_count") or 0),
                    thumbnail_url=thumbnail,
                    license_status=LicenseStatus(creator.get("license_status", "unknown")),
                    authorization_ref=creator.get("authorization_ref", ""),
                    metadata=metadata,
                )
            )
        return output

    @staticmethod
    def _native_localization_override(
        creator: dict[str, Any], source_id: str
    ) -> dict[str, Any] | None:
        overrides = (
            creator.get("metadata", {}).get("native_localization_overrides", {})
        )
        value = overrides.get(source_id) if isinstance(overrides, dict) else None
        return dict(value) if isinstance(value, dict) else None

    def _discover_topic_with_ytdlp(self, topic: str) -> list[Candidate]:
        executable = shutil.which("yt-dlp")
        command = [
            *([executable] if executable else [sys.executable, "-m", "yt_dlp"]),
            "--flat-playlist",
            "--playlist-end",
            str(self.max_results),
            "--dump-single-json",
            f"ytsearch{self.max_results}:{topic}",
        ]
        result = subprocess.run(
            command, capture_output=True, text=True, check=True, timeout=120
        )
        payload = json.loads(result.stdout)
        output: list[Candidate] = []
        for item in payload.get("entries", []):
            source_id = item.get("id", "")
            if not source_id:
                continue
            thumbnails = item.get("thumbnails") or []
            thumbnail = item.get("thumbnail") or (
                thumbnails[-1].get("url", "") if thumbnails else ""
            )
            if not thumbnail:
                thumbnail = f"https://i.ytimg.com/vi/{source_id}/hqdefault.jpg"
            channel_id = item.get("channel_id") or item.get("uploader_id") or ""
            output.append(
                Candidate(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"youtube:{source_id}")),
                    source_id=source_id,
                    source_url=item.get("url")
                    or f"https://www.youtube.com/watch?v={source_id}",
                    creator_id=channel_id,
                    creator_name=item.get("channel") or item.get("uploader") or "",
                    title=item.get("title", ""),
                    topic=topic,
                    published_at=ytdlp_published_at(item),
                    duration_seconds=int(item.get("duration") or 0),
                    views=int(item.get("view_count") or 0),
                    thumbnail_url=thumbnail,
                    license_status=LicenseStatus.UNKNOWN,
                    metadata={
                        "channel_id": channel_id,
                        "channel_url": item.get("channel_url")
                        or item.get("uploader_url")
                        or "",
                        "discovery": "yt-dlp-search-fallback",
                        "api_fallback": True,
                        "source_description": item.get("description") or "",
                    },
                )
            )
        return output

    def _search_creators_with_ytdlp(
        self, query: str, limit: int
    ) -> list[dict[str, Any]]:
        executable = shutil.which("yt-dlp")
        target = query if query.startswith(("http://", "https://")) else f"ytsearch{limit}:{query}"
        command = [
            *([executable] if executable else [sys.executable, "-m", "yt_dlp"]),
            "--flat-playlist",
            "--playlist-end",
            str(limit),
            "--dump-single-json",
            target,
        ]
        result = subprocess.run(
            command, capture_output=True, text=True, check=True, timeout=120
        )
        payload = json.loads(result.stdout)
        entries = payload.get("entries") or [payload]
        unique: dict[str, dict[str, Any]] = {}
        for item in entries:
            channel_id = item.get("channel_id") or item.get("uploader_id") or ""
            name = item.get("channel") or item.get("uploader") or payload.get("channel") or ""
            channel_url = (
                item.get("channel_url")
                or item.get("uploader_url")
                or payload.get("channel_url")
                or query
            )
            if not channel_id and not channel_url:
                continue
            key = channel_id or channel_url
            thumbnails = item.get("thumbnails") or []
            unique.setdefault(
                key,
                {
                    "name": name or channel_id or "YouTube Creator",
                    "channel_id": channel_id,
                    "source_url": channel_url.rstrip("/") + "/videos"
                    if channel_url and not channel_url.rstrip("/").endswith("/videos")
                    else channel_url,
                    "thumbnail_url": thumbnails[-1].get("url", "") if thumbnails else "",
                    "description": "",
                    "provider": "yt-dlp",
                    "subscriber_count": int(
                        item.get("channel_follower_count")
                        or payload.get("channel_follower_count")
                        or 0
                    ),
                    "subscriber_count_hidden": False,
                },
            )
        return list(unique.values())[:limit]
