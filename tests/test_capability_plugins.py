from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from transfer_hub.composition import TransferHubCompositionRoot
from transfer_hub.config import Settings
from transfer_hub.core.plugins import Capability
from transfer_hub.plugins._adapter import PluginPreflightError
from transfer_hub.plugins.cover import ExistingCoverProducer
from transfer_hub.plugins.dedupe import (
    BilibiliDuplicateDetector,
    LocalDuplicateDetector,
)
from transfer_hub.plugins.discovery import (
    TrendRadarContentSource,
    YouTubeContentSource,
)
from transfer_hub.plugins.intelligence import MiniMaxContentIntelligence
from transfer_hub.plugins.feedback import MiniMaxFeedbackAnalystPlugin
from transfer_hub.runtime.registry import PluginRegistry


def ready() -> dict[str, object]:
    return {
        "available": True,
        "status": "ready",
        "provider": "fake",
        "api-key": "must-not-leak",
    }


def test_youtube_content_source_delegates_existing_discovery_methods() -> None:
    calls: list[tuple[str, object]] = []

    def followed(limit, *, creator_ids):
        calls.append(("followed", (limit, creator_ids)))
        return {"candidate_ids": ["candidate-1"]}

    def topic(value, limit):
        calls.append(("topic", (value, limit)))
        return {"candidate_ids": ["candidate-2"]}

    def related(values, limit, **kwargs):
        calls.append(("related", (values, limit, kwargs)))
        return {"candidate_ids": ["candidate-3"]}

    plugin = YouTubeContentSource(
        followed,
        topic,
        related,
        health_check=ready,
        plugin_version="youtube-v1",
    )

    assert plugin.discover_followed(
        4, creator_ids={"creator-1"}
    ) == {"candidate_ids": ["candidate-1"]}
    assert plugin.discover_topic("science", 8) == {
        "candidate_ids": ["candidate-2"]
    }
    assert plugin.discover_related_topics(
        ["physics"],
        10,
        seed="batch-seed",
        excluded_source_ids={"video-1"},
        excluded_channel_ids={"channel-1"},
    ) == {"candidate_ids": ["candidate-3"]}
    assert calls == [
        ("followed", (4, {"creator-1"})),
        ("topic", ("science", 8)),
        (
            "related",
            (
                ["physics"],
                10,
                {
                    "seed": "batch-seed",
                    "max_topic_queries": 4,
                    "excluded_source_ids": {"video-1"},
                    "excluded_channel_ids": {"channel-1"},
                },
            ),
        ),
    ]
    assert plugin.descriptor.plugin_id == "youtube.content-source"
    assert plugin.descriptor.plugin_version == "youtube-v1"
    assert plugin.descriptor.capabilities == (Capability.CONTENT_SOURCE,)
    assert plugin.preflight({"profile": "default"})["ready"] is True
    assert plugin.health().details["api-key"] == "[REDACTED]"
    registry = PluginRegistry(
        allowed_plugin_ids={plugin.descriptor.plugin_id}
    )
    registry.register(plugin)
    assert (
        registry.resolve(Capability.CONTENT_SOURCE)
        is plugin
    )


def test_trendradar_content_source_delegates_scan() -> None:
    calls: list[tuple[list[str], int]] = []

    def scan(topics: list[str], limit: int):
        calls.append((topics, limit))
        return {"selected": 3}

    plugin = TrendRadarContentSource(scan, health_check=ready)

    assert plugin.scan(["AI", "physics"], 30) == {"selected": 3}
    assert calls == [(["AI", "physics"], 30)]
    assert plugin.descriptor.plugin_id == "trendradar.content-source"
    assert plugin.descriptor.capabilities == (Capability.CONTENT_SOURCE,)


def test_bilibili_and_local_duplicate_detectors_delegate_narrow_methods() -> None:
    calls: list[tuple[str, str]] = []

    def candidate(candidate_id: str):
        calls.append(("candidate", candidate_id))
        return {"status": "clear"}

    def creator(creator_id: str):
        calls.append(("creator", creator_id))
        return {"status": "review"}

    def all_items():
        calls.append(("all", ""))
        return {"checked": 2}

    bilibili = BilibiliDuplicateDetector(
        candidate,
        creator,
        all_items,
        health_check=ready,
    )
    local = LocalDuplicateDetector(candidate, health_check=ready)

    assert bilibili.check_candidate_duplicate("candidate-1") == {
        "status": "clear"
    }
    assert bilibili.check_creator_duplicate("creator-1") == {
        "status": "review"
    }
    assert bilibili.dedupe_all() == {"checked": 2}
    assert local.check_candidate_duplicate("candidate-2") == {
        "status": "clear"
    }
    assert calls == [
        ("candidate", "candidate-1"),
        ("creator", "creator-1"),
        ("all", ""),
        ("candidate", "candidate-2"),
    ]
    assert bilibili.descriptor.capabilities == (
        Capability.DUPLICATE_DETECTOR,
    )
    assert local.descriptor.plugin_id == "local.duplicate-detector"


def test_intelligence_and_cover_delegate_existing_service_methods() -> None:
    calls: list[tuple[str, object]] = []

    def enrich(candidate_id: str):
        calls.append(("intelligence", candidate_id))
        return {"chinese_title": "中文标题"}

    def cover(
        candidate_id: str,
        *,
        prompt: str | None,
        reference_image: str | None,
    ):
        calls.append(
            ("cover", (candidate_id, prompt, reference_image))
        )
        return {"cover": "cover.jpg"}

    def translate_titles(items):
        calls.append(("title_translation", list(items)))
        return {"candidate-1": "中文雷达标题"}

    intelligence = MiniMaxContentIntelligence(
        enrich,
        translate_titles=translate_titles,
        health_check=ready,
    )
    producer = ExistingCoverProducer(cover, health_check=ready)

    assert intelligence.enrich_candidate("candidate-1") == {
        "chinese_title": "中文标题"
    }
    assert intelligence.translate_titles(
        [{"id": "candidate-1", "source_title": "Source title"}]
    ) == {"candidate-1": "中文雷达标题"}
    assert producer.generate_cover(
        "candidate-1",
        prompt="localized",
        reference_image="reference.jpg",
    ) == {"cover": "cover.jpg"}
    assert calls == [
        ("intelligence", "candidate-1"),
        (
            "title_translation",
            [{"id": "candidate-1", "source_title": "Source title"}],
        ),
        (
            "cover",
            ("candidate-1", "localized", "reference.jpg"),
        ),
    ]
    assert intelligence.descriptor.capabilities == (
        Capability.CONTENT_INTELLIGENCE,
    )
    assert producer.descriptor.capabilities == (Capability.COVER_PRODUCER,)


def test_feedback_analyst_is_a_registered_replaceable_plugin() -> None:
    class Client:
        model = "fixture/minimax"

        def analyze(self, evidence):
            return {"received_protocol": evidence["protocol"]}

    plugin = MiniMaxFeedbackAnalystPlugin(
        Client(), health_check=ready, plugin_version="fixture-v1"
    )
    registry = PluginRegistry(
        allowed_plugin_ids={plugin.descriptor.plugin_id}
    )
    registry.register(plugin)

    assert registry.resolve(Capability.FEEDBACK_ANALYST) is plugin
    assert plugin.model == "fixture/minimax"
    assert plugin.preflight({"profile": "bilibili-distribution-v3"})[
        "ready"
    ] is True
    assert plugin.analyze({"protocol": "fixture"}) == {
        "received_protocol": "fixture"
    }


def test_composition_override_reaches_feedback_coordinator(tmp_path: Path) -> None:
    class Client:
        model = "fixture/minimax"

        def analyze(self, _evidence):
            return {}

    plugin = MiniMaxFeedbackAnalystPlugin(Client(), health_check=ready)
    composition = TransferHubCompositionRoot(
        Settings(
            root=tmp_path,
            database=tmp_path / "data.db",
            work_dir=tmp_path / "work",
            model_path=tmp_path / "model.json",
        ),
        plugin_overrides={plugin.descriptor.plugin_id: plugin},
    )

    assert composition.service.feedback_analyst is plugin
    assert composition.service.feedback_analysis.analyst is plugin
    assert composition.registry.resolve(Capability.FEEDBACK_ANALYST) is plugin
    assert composition.registry.resolve(Capability.FEEDBACK_DATA_PROVIDER) is (
        composition.service.feedback_data_provider
    )


@pytest.mark.parametrize(
    "factory",
    [
        lambda health: YouTubeContentSource(
            lambda *_args, **_kwargs: {},
            lambda *_args, **_kwargs: {},
            lambda *_args, **_kwargs: {},
            health_check=health,
        ),
        lambda health: TrendRadarContentSource(
            lambda *_args, **_kwargs: {},
            health_check=health,
        ),
        lambda health: BilibiliDuplicateDetector(
            lambda *_args, **_kwargs: {},
            lambda *_args, **_kwargs: {},
            lambda *_args, **_kwargs: {},
            health_check=health,
        ),
        lambda health: LocalDuplicateDetector(
            lambda *_args, **_kwargs: {},
            health_check=health,
        ),
        lambda health: MiniMaxContentIntelligence(
            lambda *_args, **_kwargs: {},
            health_check=health,
        ),
        lambda health: ExistingCoverProducer(
            lambda *_args, **_kwargs: {},
            health_check=health,
        ),
    ],
)
def test_preflight_rejects_an_unavailable_delegate(
    factory: Callable,
) -> None:
    plugin = factory(
        lambda: {
            "available": False,
            "status": "offline",
            "details": {"reason": "dependency unavailable"},
        }
    )

    assert plugin.health().available is False
    with pytest.raises(PluginPreflightError, match="offline"):
        plugin.preflight({"profile": "default"})


def test_preflight_rejects_an_unadvertised_profile() -> None:
    plugin = TrendRadarContentSource(
        lambda *_args, **_kwargs: {},
        health_check=ready,
        profiles=("production",),
    )

    with pytest.raises(PluginPreflightError, match="profile"):
        plugin.preflight({"profile": "shadow"})
