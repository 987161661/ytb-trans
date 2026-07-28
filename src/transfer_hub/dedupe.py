from __future__ import annotations

import html
import re
import time
import unicodedata
import uuid
from difflib import SequenceMatcher
from typing import Any, Callable

import httpx

from .models import utc_now


CHINESE_DUB_MARKERS = (
    "中文配音",
    "中配",
    "国语配音",
    "普通话配音",
    "汉化配音",
    "ai配音",
    "中文解说",
    "国语版",
)


def classify_candidate_localization(result: dict[str, Any]) -> dict[str, Any]:
    matches = result.get("matches") or []
    for item in matches:
        if "localization_level" not in item:
            evidence = clean_text(item.get("title")).casefold()
            item["localization_level"] = (
                "chinese_dub"
                if any(marker in evidence for marker in CHINESE_DUB_MARKERS)
                else "subtitle_or_original_audio"
            )
    strong_matches = [
        item for item in matches if float(item.get("confidence") or 0) >= 0.95
    ]
    if not strong_matches:
        return result
    chinese_dubbed = any(
        item["localization_level"] == "chinese_dub" for item in strong_matches
    )
    status = "duplicate" if chinese_dubbed else "localization_opportunity"
    result.update(
        {
            "status": status,
            "priority": 0 if chinese_dubbed else 2,
            "eligible_for_localization": not chinese_dubbed,
            "localization_evidence": (
                "chinese_dub_detected"
                if chinese_dubbed
                else "no_chinese_dub_detected"
            ),
        }
    )
    return result


BILIBILI_SEARCH_ENDPOINT = "https://api.bilibili.com/x/web-interface/search/type"
_TAG_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")


def clean_text(value: Any) -> str:
    return _SPACE_RE.sub(" ", _TAG_RE.sub("", html.unescape(str(value or "")))).strip()


def normalize_text(value: Any) -> str:
    value = unicodedata.normalize("NFKC", clean_text(value)).casefold()
    return "".join(char for char in value if char.isalnum())


def text_similarity(left: Any, right: Any) -> float:
    a, b = normalize_text(left), normalize_text(right)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    return SequenceMatcher(None, a, b).ratio()


class BilibiliSearch:
    """Small read-only boundary around Bilibili's public web search."""

    def __init__(
        self,
        timeout_seconds: float = 20,
        max_results: int = 20,
        transport: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    ):
        self.timeout_seconds = timeout_seconds
        self.max_results = max(1, min(max_results, 50))
        self.transport = transport or self._request

    def _request(self, search_type: str, params: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 Chrome/127 Safari/537.36"
            ),
            "Referer": "https://search.bilibili.com/",
            "Cookie": f"buvid3={str(uuid.uuid4()).upper()}infoc",
        }
        last_error: Exception | None = None
        for attempt in range(4):
            try:
                response = httpx.get(
                    BILIBILI_SEARCH_ENDPOINT,
                    params={"search_type": search_type, "page": 1, **params},
                    headers=headers,
                    timeout=self.timeout_seconds,
                    follow_redirects=True,
                )
                response.raise_for_status()
                payload = response.json()
                if payload.get("code") != 0:
                    raise RuntimeError(
                        f"Bilibili search error {payload.get('code')}: "
                        f"{payload.get('message', 'unknown error')}"
                    )
                return payload
            except (httpx.HTTPError, ValueError, RuntimeError) as exc:
                last_error = exc
                if attempt < 3:
                    time.sleep(0.25 * (2**attempt))
        raise RuntimeError(f"Bilibili search unavailable: {last_error}") from last_error

    def _search(self, search_type: str, query: str) -> list[dict[str, Any]]:
        payload = self.transport(search_type, {"keyword": query})
        result = (payload.get("data") or {}).get("result") or []
        return [dict(item) for item in result[: self.max_results]]

    def search_users(self, query: str) -> list[dict[str, Any]]:
        return self._search("bili_user", query)

    def search_videos(self, query: str) -> list[dict[str, Any]]:
        return self._search("video", query)

    @staticmethod
    def user_url(item: dict[str, Any]) -> str:
        return f"https://space.bilibili.com/{item.get('mid')}"

    @staticmethod
    def video_url(item: dict[str, Any]) -> str:
        bvid = item.get("bvid")
        return f"https://www.bilibili.com/video/{bvid}" if bvid else clean_text(
            item.get("arcurl")
        )


def match_creator(
    creator: dict[str, Any], results: list[dict[str, Any]]
) -> dict[str, Any]:
    name = clean_text(creator.get("name"))
    name_norm = normalize_text(name)
    matches: list[dict[str, Any]] = []
    for item in results:
        uname = clean_text(item.get("uname"))
        signature = clean_text(item.get("usign"))
        official = clean_text((item.get("official_verify") or {}).get("desc"))
        uname_norm = normalize_text(uname)
        official_norm = normalize_text(official)
        signature_norm = normalize_text(signature)

        confidence, rule = 0.0, ""
        if name_norm and name_norm in official_norm:
            confidence, rule = 0.99, "official_verification_contains_creator_name"
        elif uname_norm == name_norm and int(item.get("identity_evidence_count") or 0) >= 2:
            confidence, rule = 0.95, "exact_uploader_across_multiple_videos"
        elif uname_norm == name_norm:
            confidence, rule = 0.90, "exact_username_requires_review"
        elif (
            name_norm
            and name_norm in uname_norm
            and ("官方" in f"{uname}{signature}{official}" or "official" in signature_norm)
        ):
            confidence, rule = 0.96, "name_contained_with_official_identity_signal"
        else:
            confidence = max(
                text_similarity(name, uname),
                text_similarity(name, official),
                text_similarity(name, signature),
            )
            if confidence >= 0.82:
                rule = "fuzzy_identity_requires_review"

        if rule:
            matches.append(
                {
                    "url": BilibiliSearch.user_url(item),
                    "mid": str(item.get("mid", "")),
                    "name": uname,
                    "signature": signature,
                    "official_verification": official,
                    "fans": int(item.get("fans") or 0),
                    "confidence": round(confidence, 4),
                    "rule": rule,
                }
            )
    matches.sort(key=lambda item: item["confidence"], reverse=True)
    best = matches[0] if matches else None
    duplicate = bool(best and best["confidence"] >= 0.95)
    return {
        "entity_type": "creator",
        "entity_id": creator["id"],
        "status": "duplicate" if duplicate else ("review" if best else "clear"),
        "confidence": best["confidence"] if best else 0.0,
        "rule": best["rule"] if best else "no_identity_match",
        "matches": matches[:5],
        "checked_at": utc_now(),
        "provider": "bilibili_web_search",
    }


def candidate_queries(candidate: dict[str, Any]) -> list[str]:
    intelligence = (candidate.get("metadata") or {}).get("intelligence") or {}
    values = [
        clean_text(candidate.get("source_id")),
        clean_text(candidate.get("title")),
        clean_text(intelligence.get("chinese_title")),
    ]
    result: list[str] = []
    for value in values:
        if value and value not in result:
            result.append(value)
    return result[:3]


def _duration_seconds(value: Any) -> int:
    if isinstance(value, (int, float)):
        return int(value)
    parts = clean_text(value).split(":")
    if not parts or not all(part.isdigit() for part in parts):
        return 0
    total = 0
    for part in parts:
        total = total * 60 + int(part)
    return total


def match_candidate(
    candidate: dict[str, Any],
    results: list[dict[str, Any]],
    queries: list[str],
) -> dict[str, Any]:
    source_id = clean_text(candidate.get("source_id"))
    source_url = clean_text(candidate.get("source_url"))
    creator = clean_text(candidate.get("creator_name"))
    original_title = clean_text(candidate.get("title"))
    intelligence = (candidate.get("metadata") or {}).get("intelligence") or {}
    chinese_title = clean_text(intelligence.get("chinese_title"))
    expected_duration = int(candidate.get("duration_seconds") or 0)
    matches: list[dict[str, Any]] = []

    for item in results:
        title = clean_text(item.get("title"))
        description = clean_text(item.get("description") or item.get("desc"))
        author = clean_text(item.get("author") or item.get("uname"))
        evidence_text = f"{title} {description}"
        title_score = max(
            text_similarity(original_title, title),
            text_similarity(chinese_title, title) if chinese_title else 0.0,
        )
        creator_present = bool(
            normalize_text(creator)
            and normalize_text(creator)
            in normalize_text(f"{author} {title} {description}")
        )
        actual_duration = _duration_seconds(item.get("duration"))
        duration_close = bool(
            expected_duration
            and actual_duration
            and abs(expected_duration - actual_duration) <= max(3, expected_duration * 0.02)
        )

        confidence, rule = 0.0, ""
        if source_id and source_id.casefold() in evidence_text.casefold():
            confidence, rule = 1.0, "youtube_source_id_in_bilibili_metadata"
        elif source_url and source_url.casefold() in evidence_text.casefold():
            confidence, rule = 1.0, "youtube_source_url_in_bilibili_metadata"
        elif title_score >= 0.98:
            confidence, rule = 0.99, "near_exact_title"
        elif title_score >= 0.90 and (creator_present or duration_close):
            confidence, rule = 0.96, "strong_title_with_creator_or_duration"
        elif title_score >= 0.82 and creator_present and duration_close:
            confidence, rule = 0.95, "title_creator_and_duration_combination"
        elif title_score >= 0.78 and (creator_present or duration_close):
            confidence, rule = title_score, "fuzzy_video_requires_review"

        if rule:
            localization_level = (
                "chinese_dub"
                if any(
                    marker in evidence_text.casefold()
                    for marker in CHINESE_DUB_MARKERS
                )
                else "subtitle_or_original_audio"
            )
            matches.append(
                {
                    "url": BilibiliSearch.video_url(item),
                    "bvid": clean_text(item.get("bvid")),
                    "title": title,
                    "author": author,
                    "duration_seconds": actual_duration,
                    "confidence": round(confidence, 4),
                    "rule": rule,
                    "localization_level": localization_level,
                }
            )

    matches.sort(key=lambda item: item["confidence"], reverse=True)
    best = matches[0] if matches else None
    strong_matches = [item for item in matches if item["confidence"] >= 0.95]
    duplicate = bool(strong_matches)
    chinese_dubbed = any(
        item["localization_level"] == "chinese_dub" for item in strong_matches
    )
    if duplicate and not chinese_dubbed:
        status = "localization_opportunity"
    elif duplicate:
        status = "duplicate"
    else:
        status = "review" if best else "clear"
    result = {
        "entity_type": "candidate",
        "entity_id": candidate["id"],
        "status": status,
        "priority": 2 if status == "localization_opportunity" else (1 if status == "clear" else 0),
        "eligible_for_localization": status in {"clear", "localization_opportunity"},
        "localization_evidence": (
            "chinese_dub_detected"
            if chinese_dubbed
            else "no_chinese_dub_detected"
        ),
        "confidence": best["confidence"] if best else 0.0,
        "rule": best["rule"] if best else "no_video_match",
        "queries": queries,
        "matches": matches[:5],
        "checked_at": utc_now(),
        "provider": "bilibili_web_search",
    }
    return classify_candidate_localization(result)
