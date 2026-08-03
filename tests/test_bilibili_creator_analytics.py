from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from transfer_hub.feedback import METRIC_WINDOW_MINUTES
from transfer_hub.monitor import BilibiliMetrics
from transfer_hub.plugins.metrics import BilibiliMetricsCollectorPlugin
from transfer_hub.storage import Store


class _Response:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self.payload


class _Session:
    def __init__(self, responses: dict[str, dict[str, Any]]) -> None:
        self.responses = responses
        self.headers: dict[str, str] = {}
        self.cookies: dict[str, str] = {}
        self.proxies: dict[str, str] = {}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(
        self, url: str, *, params: dict[str, Any], timeout: int
    ) -> _Response:
        self.calls.append((url, params))
        for suffix, payload in self.responses.items():
            if url.endswith(suffix):
                return _Response(payload)
        raise AssertionError(f"unexpected analytics endpoint: {url}")


def _credential_file(root: Path) -> Path:
    path = root / "bilibili_creator.json"
    path.write_text(
        json.dumps(
            {
                "cookie_info": {
                    "cookies": [
                        {"name": "SESSDATA", "value": "secret-session"},
                        {"name": "bili_jct", "value": "secret-csrf"},
                    ]
                },
                "token_info": {"mid": 12345},
            }
        ),
        encoding="utf-8",
    )
    return path


def _public_payload(pubdate: int) -> dict[str, Any]:
    return {
        "code": 0,
        "data": {
            "aid": 987654,
            "pubdate": pubdate,
            "owner": {"mid": 12345},
            "pages": [{"cid": 456789}],
            "stat": {
                "view": 320,
                "like": 20,
                "reply": 4,
                "coin": 3,
                "favorite": 8,
                "danmaku": 2,
                "share": 1,
            },
        },
    }


def test_creator_analytics_are_normalized_without_faking_missing_metrics(
    tmp_path: Path, monkeypatch
) -> None:
    published = datetime(2026, 8, 1, 0, tzinfo=timezone.utc)
    now = datetime(2026, 8, 3, 6, tzinfo=timezone.utc)
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *_args, **_kwargs: io.BytesIO(
            json.dumps(_public_payload(int(published.timestamp()))).encode()
        ),
    )
    session = _Session(
        {
            "/archive_diagnose/trend": {
                "code": 0,
                "data": {
                    "update_time": 1785727200,
                    "hour_realtime_tendency": [
                        {
                            "date_key": 1785722400,
                            "total_inc": 2,
                            "sub_total_inc": 0,
                        }
                    ],
                },
            },
            "/v2/archive_diagnose/play_analyze": {
                "code": 0,
                "data": {
                    "guest_interact": {
                        "tm_rate": 385,
                        "tm_fan_rate": 500,
                        "tm_viewer_rate": 350,
                        "tm_pass_rate": 7200,
                        "crash_rate": 2307,
                        "crash_fan_rate": 4000,
                        "crash_viewer_rate": 2000,
                        "interact_rate": 2000,
                        "play_trans_fan_rate": 125,
                    },
                    "arc_audience": {
                        "play_fan_rate": 2000,
                        "play_viewer_rate": 8000,
                    },
                },
            },
            "/archive_diagnose/overview": {
                "code": 0,
                "data": {"stat": {"fan": 3, "unfollow": 1}},
            },
            "/v2/archive/analyze/graph": {
                "code": 0,
                "data": {
                    "quit_info": {
                        "avg_play_progress": 317,
                        "full_play_ratio": 3670,
                        "duration": 865,
                    },
                    "viewer_quit": [
                        {"time_key": 30, "value": 8800, "type": "self"}
                    ],
                },
            },
            "/x/relation/stat": {
                "code": 0,
                "data": {"follower": 66},
            },
        }
    )
    collector = BilibiliMetrics(
        account_file=_credential_file(tmp_path),
        http_factory=lambda: session,
        now_factory=lambda: now,
    )

    result = collector.fetch("BV1234567890")
    analytics = result["creator_analytics"]

    assert result["views"] == 320
    assert analytics["status"] == "available"
    assert analytics["cover_click"]["rate"] == 0.0385
    assert analytics["bounce_3s"]["fan_rate"] == 0.4
    assert analytics["audience"]["visitor_play_rate"] == 0.8
    assert analytics["follower_conversion"]["followers_gained"] == 3
    assert analytics["account"]["followers"] == 66
    assert analytics["playback"]["average_progress_ratio"] == 0.367
    assert analytics["playback"]["metric_semantics"] == (
        "average_progress_not_strict_completion"
    )
    assert analytics["hourly_play_growth"][0]["increment"] == 2
    assert analytics["unavailable_metrics"] == [
        "raw_impressions",
        "dislikes",
    ]
    assert all("secret" not in json.dumps(call) for call in session.calls)


def test_daily_metrics_remain_null_before_next_day_noon(
    tmp_path: Path, monkeypatch
) -> None:
    published = datetime(2026, 8, 2, 2, tzinfo=timezone.utc)
    now = datetime(2026, 8, 2, 9, tzinfo=timezone.utc)
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *_args, **_kwargs: io.BytesIO(
            json.dumps(_public_payload(int(published.timestamp()))).encode()
        ),
    )
    session = _Session(
        {
            "/archive_diagnose/trend": {"code": 0, "data": {}},
            "/v2/archive_diagnose/play_analyze": {
                "code": 0,
                "data": {
                    "guest_interact": {
                        "tm_rate": 500,
                        "crash_rate": 0,
                        "play_trans_fan_rate": 0,
                    },
                    "arc_audience": {"play_viewer_rate": 0},
                },
            },
            "/x/relation/stat": {"code": 0, "data": {"follower": 12}},
        }
    )
    collector = BilibiliMetrics(
        account_file=_credential_file(tmp_path),
        http_factory=lambda: session,
        now_factory=lambda: now,
    )

    analytics = collector.fetch("BV1234567890")["creator_analytics"]

    assert analytics["cover_click"]["rate"] == 0.05
    assert analytics["bounce_3s"]["rate"] is None
    assert analytics["audience"]["visitor_play_rate"] is None
    assert analytics["follower_conversion"]["play_to_follower_rate"] is None
    assert not any(url.endswith("/overview") for url, _ in session.calls)
    assert not any(url.endswith("/graph") for url, _ in session.calls)


def test_metrics_plugin_preserves_creator_analytics_payload() -> None:
    plugin = BilibiliMetricsCollectorPlugin(
        lambda _bvid: {
            "views": 1,
            "likes": 2,
            "comments": 3,
            "creator_analytics": {
                "status": "partial",
                "bounce_3s": {"rate": None},
            },
        }
    )

    result = plugin.collect("BV1234567890")

    assert result["creator_analytics"]["status"] == "partial"
    assert result["creator_analytics"]["bounce_3s"]["rate"] is None


def test_feedback_windows_include_distribution_stage_boundaries() -> None:
    assert METRIC_WINDOW_MINUTES["3h"] == 3 * 60
    assert METRIC_WINDOW_MINUTES["5h"] == 5 * 60
    assert METRIC_WINDOW_MINUTES["6h"] == 6 * 60  # queued-job compatibility
    assert METRIC_WINDOW_MINUTES["7h"] == 7 * 60


def test_creator_analytics_are_persisted_as_typed_strategy_evidence(
    tmp_path: Path,
) -> None:
    store = Store(tmp_path / "feedback.db")
    store.initialize()
    public = {
        "views": 100,
        "likes": 10,
        "comments": 2,
        "coins": 4,
        "favorites": 3,
        "danmaku": 1,
        "shares": 2,
    }
    store.record_metric_snapshot(
        candidate_id="candidate-1",
        bvid="BV1234567890",
        window="7h",
        visibility="visible",
        metrics=public,
        source="test",
        raw_payload=public,
    )
    analytics = {
        "status": "available",
        "observed_at": "2026-08-03T06:00:00+00:00",
        "maturity": {
            "hourly_metrics_ready": True,
            "daily_metrics_ready": True,
        },
        "account": {"followers": 66},
        "cover_click": {"rate": 0.04},
        "bounce_3s": {"rate": 0.2, "fan_rate": 0.3},
        "interaction": {"rate": 0.1},
        "audience": {"fan_play_rate": 0.2, "visitor_play_rate": 0.8},
        "follower_conversion": {
            "play_to_follower_rate": 0.01,
            "followers_gained": 1,
            "followers_lost": 0,
        },
        "playback": {
            "average_progress_seconds": 120,
            "average_progress_ratio": 0.5,
            "duration_seconds": 240,
            "retention_curve": [
                {"time_key": 30, "value": 0.8, "type": "self"}
            ],
        },
        "hourly_play_growth": [
            {"timestamp": 1785722400, "increment": 12}
        ],
        "unavailable_metrics": ["dislikes"],
    }

    saved = store.record_creator_metric_snapshot(
        candidate_id="candidate-1",
        bvid="BV1234567890",
        window="7h",
        analytics=analytics,
        public_metrics=public,
    )

    expected_positive = (
        10 * 0.2
        + 4 * 0.2
        + 3 * 0.2
        + 2 * 0.3
        + 1 * 0.1
        + 2 * 0.2
    )
    assert saved["positive_interaction_score"] == expected_positive
    assert saved["exposure_base_index"] == expected_positive * 0.5
    assert saved["negative_index_complete"] == 0
    assert store.list_hourly_play_growth("candidate-1")[0][
        "play_increment"
    ] == 12
