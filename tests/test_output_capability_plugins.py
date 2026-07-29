from __future__ import annotations

from pathlib import Path

import pytest

from transfer_hub.core.plugins import Capability
from transfer_hub.plugins.metrics import BilibiliMetricsCollectorPlugin
from transfer_hub.plugins.performance import EngagementPerformanceModelPlugin
from transfer_hub.plugins.publishing import BilibiliPublisherPlugin


def test_bilibili_publisher_defaults_to_a_non_mutating_plan(
    tmp_path: Path,
) -> None:
    calls: list[dict[str, object]] = []

    def publish(**kwargs):
        calls.append(kwargs)
        return {"ok": True, "dry_run": kwargs["dry_run"]}

    plugin = BilibiliPublisherPlugin(
        publish,
        readiness=lambda: {"available": True, "session_ready": True},
        plugin_version="biliup-1.2.3",
    )
    video = tmp_path / "final.mp4"
    cover = tmp_path / "cover.png"

    result = plugin.publish(
        video=video,
        title="标题",
        description="简介",
        cover=cover,
        source_url="https://www.youtube.com/watch?v=abcdefghijk",
    )

    assert result == {"ok": True, "dry_run": True}
    assert calls == [
        {
            "video": video,
            "title": "标题",
            "description": "简介",
            "cover": cover,
            "source_url": "https://www.youtube.com/watch?v=abcdefghijk",
            "schedule": None,
            "dry_run": True,
        }
    ]
    assert plugin.descriptor.plugin_id == "bilibili-publisher"
    assert plugin.descriptor.plugin_version == "biliup-1.2.3"
    assert plugin.descriptor.capabilities == (Capability.PUBLISHER,)


def test_publisher_preflight_keeps_external_execution_behind_both_gates() -> None:
    plugin = BilibiliPublisherPlugin(
        lambda **_: {},
        readiness=lambda: {"available": False, "session_ready": False},
    )

    dry_run = plugin.preflight(
        {"execute": False, "publish_enabled": False}
    )
    assert dry_run["ready"] is True
    assert dry_run["dry_run"] is True

    with pytest.raises(PermissionError, match="publish_enabled"):
        plugin.preflight({"execute": True, "publish_enabled": False})

    with pytest.raises(RuntimeError, match="not ready"):
        plugin.preflight({"execute": True, "publish_enabled": True})


def test_publisher_preflight_reports_probe_failure_without_calling_publish() -> None:
    called = False

    def publish(**_):
        nonlocal called
        called = True
        return {}

    def broken_probe():
        raise OSError("session store unavailable")

    plugin = BilibiliPublisherPlugin(publish, readiness=broken_probe)

    assert plugin.health().available is False
    with pytest.raises(RuntimeError, match="OSError"):
        plugin.preflight({})
    assert called is False


def test_bilibili_metrics_plugin_validates_and_normalizes_collection() -> None:
    seen: list[str] = []

    def fetch(bvid: str):
        seen.append(bvid)
        return {"views": "120", "likes": 7, "comments": 3}

    plugin = BilibiliMetricsCollectorPlugin(
        fetch,
        readiness=lambda: {"available": True},
        plugin_version="web-interface-v1",
    )

    assert plugin.collect("BV1234567890") == {
        "views": 120,
        "likes": 7,
        "comments": 3,
    }
    assert seen == ["BV1234567890"]
    assert plugin.descriptor.capabilities == (Capability.METRICS_COLLECTOR,)
    assert plugin.preflight({})["ready"] is True

    with pytest.raises(ValueError, match="BV"):
        plugin.collect("not-a-bvid")


def test_metrics_preflight_surfaces_readiness_failure() -> None:
    def unavailable():
        raise TimeoutError("probe timed out")

    plugin = BilibiliMetricsCollectorPlugin(
        lambda _bvid: {}, readiness=unavailable
    )

    assert plugin.health().available is False
    with pytest.raises(RuntimeError, match="TimeoutError"):
        plugin.preflight({})


def test_performance_model_plugin_delegates_prediction_and_training() -> None:
    predicted: list[dict[str, object]] = []
    trained: list[list[tuple[dict[str, object], tuple[int, int, int]]]] = []
    prediction = object()

    def predict(candidate):
        predicted.append(candidate)
        return prediction

    def train(rows):
        trained.append(rows)
        return {"trained": True, "version": "mlp-v1"}

    plugin = EngagementPerformanceModelPlugin(
        predict,
        train,
        readiness=lambda: {"available": True, "model_loaded": True},
        plugin_version="mlp-v1",
    )
    candidate = {"id": "candidate-1", "views": 100}
    rows = [(candidate, (20, 3, 1))]

    assert plugin.predict(candidate) is prediction
    assert plugin.train(rows) == {"trained": True, "version": "mlp-v1"}
    assert predicted == [candidate]
    assert trained == [rows]
    assert plugin.descriptor.plugin_id == "engagement-performance-model"
    assert plugin.descriptor.capabilities == (Capability.PERFORMANCE_MODEL,)
    assert plugin.preflight({})["ready"] is True


def test_performance_model_preflight_fails_closed_when_probe_is_unhealthy() -> None:
    plugin = EngagementPerformanceModelPlugin(
        lambda _candidate: None,
        lambda _rows: {},
        readiness=lambda: {"available": False, "reason": "model corrupted"},
    )

    assert plugin.health().available is False
    with pytest.raises(RuntimeError, match="not ready"):
        plugin.preflight({})
