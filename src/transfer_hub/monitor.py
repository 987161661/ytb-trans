from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests


CREATOR_ANALYTICS_PROTOCOL = "bilibili-creator-analytics-v1"
CREATOR_API = "https://member.bilibili.com/x/h5/data"


class BilibiliMetricsUnavailable(RuntimeError):
    """The publication exists in our ledger but is not publicly observable."""

    def __init__(self, message: str, *, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.visibility = "not_visible"


class BilibiliMetricsRateLimited(RuntimeError):
    """Bilibili asked the durable worker to apply backpressure."""

    def __init__(self, message: str, *, retry_after_seconds: int = 900) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


def _basis_points(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return round(float(value) / 10_000, 6)
    except (TypeError, ValueError):
        return None


def _integer(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _next_day_noon_beijing(published_at: datetime) -> datetime:
    beijing = timezone(timedelta(hours=8))
    local = published_at.astimezone(beijing)
    return (local + timedelta(days=1)).replace(
        hour=12, minute=0, second=0, microsecond=0
    ).astimezone(timezone.utc)


class BilibiliMetrics:
    API = "https://api.bilibili.com/x/web-interface/view"

    def __init__(
        self,
        *,
        account_file: str | Path | None = None,
        https_proxy: str = "",
        http_factory: Callable[[], requests.Session] = requests.Session,
        now_factory: Callable[[], datetime] | None = None,
    ) -> None:
        self.account_file = Path(account_file) if account_file else None
        self.https_proxy = str(https_proxy or "").strip()
        self.http_factory = http_factory
        self.now_factory = now_factory or (lambda: datetime.now(timezone.utc))

    def fetch(self, bvid: str) -> dict[str, Any]:
        public = self._fetch_public(bvid)
        stat = public["stat"]
        metrics: dict[str, Any] = {
            "views": int(stat.get("view", 0)),
            "likes": int(stat.get("like", 0)),
            "comments": int(stat.get("reply", 0)),
            "coins": int(stat.get("coin", 0)),
            "favorites": int(stat.get("favorite", 0)),
            "danmaku": int(stat.get("danmaku", 0)),
            "shares": int(stat.get("share", 0)),
        }
        metrics["creator_analytics"] = self._fetch_creator_analytics(public)
        return metrics

    def _fetch_public(self, bvid: str) -> dict[str, Any]:
        url = f"{self.API}?{urllib.parse.urlencode({'bvid': bvid})}"
        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0",
                "Referer": f"https://www.bilibili.com/video/{bvid}",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                payload: dict[str, Any] = json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                raise BilibiliMetricsRateLimited(
                    "Bilibili public metrics are rate limited",
                    retry_after_seconds=(
                        int(retry_after)
                        if str(retry_after or "").isdigit()
                        else 900
                    ),
                ) from exc
            raise
        if payload.get("code") != 0:
            code = payload.get("code")
            normalized_code = int(code) if isinstance(code, int) else None
            if normalized_code in {-404, 62002, 62004}:
                raise BilibiliMetricsUnavailable(
                    "Bilibili publication is not publicly observable: "
                    f"{payload.get('message')}",
                    code=normalized_code,
                )
            if normalized_code == -429:
                raise BilibiliMetricsRateLimited(
                    "Bilibili public metrics are rate limited"
                )
            raise RuntimeError(
                f"Bilibili metrics failed ({normalized_code}): "
                f"{payload.get('message')}"
            )
        data = payload.get("data")
        if not isinstance(data, dict) or not isinstance(data.get("stat"), dict):
            raise RuntimeError("Bilibili public metrics returned an invalid payload")
        return data

    def _load_credentials(self) -> tuple[dict[str, str], str]:
        if not self.account_file or not self.account_file.exists():
            return {}, ""
        try:
            payload = json.loads(self.account_file.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return {}, ""
        cookies = {
            str(item.get("name")): str(item.get("value"))
            for item in (payload.get("cookie_info") or {}).get("cookies", [])
            if item.get("name") and item.get("value")
        }
        mid = str((payload.get("token_info") or {}).get("mid") or "")
        if not {"SESSDATA", "bili_jct"}.issubset(cookies):
            return {}, ""
        return cookies, mid

    def _fetch_creator_analytics(self, public: Mapping[str, Any]) -> dict[str, Any]:
        now = self.now_factory().astimezone(timezone.utc)
        base: dict[str, Any] = {
            "protocol": CREATOR_ANALYTICS_PROTOCOL,
            "status": "not_configured",
            "observed_at": now.isoformat(),
            "unavailable_metrics": ["raw_impressions", "dislikes"],
        }
        cookies, credential_mid = self._load_credentials()
        if not cookies:
            return base

        aid = _integer(public.get("aid"))
        pages = public.get("pages") or []
        cid = _integer(pages[0].get("cid")) if pages else None
        pubdate = _integer(public.get("pubdate"))
        owner = public.get("owner") or {}
        mid = credential_mid or str(owner.get("mid") or "")
        if not aid or not pubdate:
            return {
                **base,
                "status": "unavailable",
                "error": "public video identity is incomplete",
            }

        published_at = datetime.fromtimestamp(pubdate, tz=timezone.utc)
        age = max((now - published_at).total_seconds(), 0)
        daily_ready_at = _next_day_noon_beijing(published_at)
        maturity = {
            "published_at": published_at.isoformat(),
            "age_seconds": round(age),
            "hourly_metrics_ready": age >= 5 * 3600,
            "daily_metrics_ready": now >= daily_ready_at,
            "daily_metrics_ready_at": daily_ready_at.isoformat(),
        }
        if age < 5 * 3600:
            return {
                **base,
                "status": "scheduled",
                "maturity": maturity,
                "next_collection_reason": "creator analytics begin after 5 hours",
            }

        client = self.http_factory()
        client.headers.update(
            {
                "User-Agent": "Mozilla/5.0",
                "Referer": "https://member.bilibili.com/",
            }
        )
        client.cookies.update(cookies)
        if self.https_proxy:
            client.proxies.update(
                {"http": self.https_proxy, "https": self.https_proxy}
            )

        errors: list[str] = []
        trend = self._creator_get(
            client,
            "/archive_diagnose/trend",
            {"aid": aid, "type": "play"},
            errors,
        )
        play = self._creator_get(
            client,
            "/v2/archive_diagnose/play_analyze",
            {"aid": aid},
            errors,
        )
        follower_stat = self._account_follower_stat(client, mid, errors)

        overview: dict[str, Any] = {}
        graph: dict[str, Any] = {}
        if maturity["daily_metrics_ready"]:
            overview = self._creator_get(
                client,
                "/archive_diagnose/overview",
                {"aid": aid},
                errors,
            )
            if cid:
                graph = self._creator_get(
                    client,
                    "/v2/archive/analyze/graph",
                    {"cid": cid},
                    errors,
                )

        normalized = self._normalize_creator_analytics(
            trend=trend,
            play=play,
            overview=overview,
            graph=graph,
            follower_stat=follower_stat,
            daily_ready=bool(maturity["daily_metrics_ready"]),
        )
        successful = sum(
            bool(item) for item in (trend, play, overview, graph, follower_stat)
        )
        if successful and not errors:
            status = "available"
        elif successful:
            status = "partial"
        elif errors:
            status = "unavailable"
        else:
            status = "pending"
        return {
            **base,
            "status": status,
            "maturity": maturity,
            **normalized,
            "errors": errors,
        }

    @staticmethod
    def _creator_get(
        client: requests.Session,
        path: str,
        params: Mapping[str, Any],
        errors: list[str],
    ) -> dict[str, Any]:
        try:
            response = client.get(f"{CREATOR_API}{path}", params=params, timeout=20)
            response.raise_for_status()
            payload = response.json()
            if payload.get("code") != 0:
                raise RuntimeError(
                    f"platform code {payload.get('code')}: "
                    f"{payload.get('message') or payload.get('msg') or 'unknown'}"
                )
            data = payload.get("data")
            return data if isinstance(data, dict) else {}
        except Exception as exc:
            errors.append(f"{path}: {type(exc).__name__}: {str(exc)[:240]}")
            return {}

    @staticmethod
    def _account_follower_stat(
        client: requests.Session, mid: str, errors: list[str]
    ) -> dict[str, Any]:
        if not mid:
            return {}
        try:
            response = client.get(
                "https://api.bilibili.com/x/relation/stat",
                params={"vmid": mid},
                timeout=20,
            )
            response.raise_for_status()
            payload = response.json()
            if payload.get("code") != 0:
                raise RuntimeError(f"platform code {payload.get('code')}")
            data = payload.get("data")
            return data if isinstance(data, dict) else {}
        except Exception as exc:
            errors.append(
                f"/x/relation/stat: {type(exc).__name__}: {str(exc)[:240]}"
            )
            return {}

    @staticmethod
    def _normalize_creator_analytics(
        *,
        trend: Mapping[str, Any],
        play: Mapping[str, Any],
        overview: Mapping[str, Any],
        graph: Mapping[str, Any],
        follower_stat: Mapping[str, Any],
        daily_ready: bool,
    ) -> dict[str, Any]:
        guest = play.get("guest_interact") or {}
        audience = play.get("arc_audience") or {}
        overview_stat = overview.get("stat") or {}
        quit_info = graph.get("quit_info") or {}
        duration_info = graph.get("duration_info") or {}

        hourly = []
        for item in trend.get("hour_realtime_tendency") or []:
            timestamp = _integer(item.get("date_key"))
            increment = _integer(item.get("total_inc"))
            if timestamp is None or increment is None:
                continue
            hourly.append(
                {
                    "timestamp": timestamp,
                    "increment": increment,
                    "secondary_increment": _integer(item.get("sub_total_inc")),
                }
            )

        retention = []
        for item in (graph.get("viewer_quit") or [])[:240]:
            if not isinstance(item, Mapping):
                continue
            retention.append(
                {
                    key: item.get(key)
                    for key in ("time_key", "index", "type", "value", "total")
                    if item.get(key) is not None
                }
            )

        daily = lambda value: _basis_points(value) if daily_ready else None
        return {
            "account": {
                "followers": _integer(follower_stat.get("follower")),
            },
            "hourly_play_growth": hourly,
            "hourly_growth_updated_at": _integer(trend.get("update_time")),
            "cover_click": {
                "rate": _basis_points(guest.get("tm_rate")),
                "fan_rate": _basis_points(guest.get("tm_fan_rate")),
                "visitor_rate": _basis_points(guest.get("tm_viewer_rate")),
                "peer_percentile": _basis_points(guest.get("tm_pass_rate")),
            },
            "bounce_3s": {
                "rate": daily(guest.get("crash_rate")),
                "fan_rate": daily(guest.get("crash_fan_rate")),
                "visitor_rate": daily(guest.get("crash_viewer_rate")),
                "peer_percentile": daily(guest.get("crash_pass_rate")),
            },
            "interaction": {
                "rate": _basis_points(guest.get("interact_rate")),
                "fan_rate": _basis_points(guest.get("interact_fan_rate")),
                "visitor_rate": _basis_points(guest.get("interact_viewer_rate")),
                "peer_percentile": _basis_points(guest.get("interact_pass_rate")),
            },
            "audience": {
                "fan_play_rate": daily(audience.get("play_fan_rate")),
                "visitor_play_rate": daily(audience.get("play_viewer_rate")),
            },
            "follower_conversion": {
                "play_to_follower_rate": daily(
                    guest.get("play_trans_fan_rate")
                ),
                "followers_gained": (
                    _integer(overview_stat.get("fan")) if daily_ready else None
                ),
                "followers_lost": (
                    _integer(overview_stat.get("unfollow"))
                    if daily_ready
                    else None
                ),
            },
            "playback": {
                "average_progress_seconds": (
                    _integer(quit_info.get("avg_play_progress"))
                    or _integer(duration_info.get("avg_play_time_int"))
                ),
                "average_progress_ratio": _basis_points(
                    quit_info.get("full_play_ratio")
                ),
                "duration_seconds": _integer(quit_info.get("duration")),
                "retention_curve": retention,
                "metric_semantics": "average_progress_not_strict_completion",
            },
        }
