from __future__ import annotations

from transfer_hub.application.task_catalog import TransferTaskCatalog
from transfer_hub.plugins.audio import AudioSeparatorPlugin
from transfer_hub.plugins.cover import ExistingCoverProducer
from transfer_hub.plugins.dedupe import BilibiliDuplicateDetector
from transfer_hub.plugins.discovery import YouTubeContentSource
from transfer_hub.plugins.intelligence import MiniMaxContentIntelligence
from transfer_hub.plugins.metrics import BilibiliMetricsCollectorPlugin
from transfer_hub.plugins.performance import EngagementPerformanceModelPlugin
from transfer_hub.plugins.translation import SubtitleTranslatorPlugin
from transfer_hub.runtime.registry import PluginRegistry
from transfer_hub.tasks import TaskExecutor


def ready() -> dict[str, object]:
    return {"available": True, "status": "ready"}


def registry_with(*plugins):
    registry = PluginRegistry(
        allowed_plugin_ids={plugin.descriptor.plugin_id for plugin in plugins}
    )
    for plugin in plugins:
        registry.register(plugin)
    return registry


def test_translation_and_audio_jobs_execute_resolved_plugins() -> None:
    calls: list[tuple[str, str]] = []
    translator = SubtitleTranslatorPlugin(
        lambda candidate_id: (
            calls.append(("translation", candidate_id))
            or {"candidate_id": candidate_id, "strategy": "replacement"}
        ),
        health_check=ready,
    )
    separator = AudioSeparatorPlugin(
        lambda candidate_id: (
            calls.append(("audio", candidate_id))
            or {"candidate_id": candidate_id, "background": "bg.wav"}
        ),
        health_check=ready,
    )
    catalog = TransferTaskCatalog(
        object(), registry_with(translator, separator)
    )
    executor = TaskExecutor(catalog.handlers())

    translated = executor.execute(
        {
            "id": "job-translate",
            "kind": "candidate.subtitle_compare",
            "payload": {"candidate_id": "candidate-1"},
        }
    )
    separated = executor.execute(
        {
            "id": "job-audio",
            "kind": "candidate.audio_separate",
            "payload": {"candidate_id": "candidate-1"},
        }
    )

    assert translated["strategy"] == "replacement"
    assert separated["background"] == "bg.wav"
    assert calls == [
        ("translation", "candidate-1"),
        ("audio", "candidate-1"),
    ]


def test_preprocess_receives_plugins_instead_of_concrete_dependencies() -> None:
    calls: list[tuple[str, str]] = []
    dedupe = BilibiliDuplicateDetector(
        lambda candidate_id: (
            calls.append(("dedupe", candidate_id)) or {"status": "clear"}
        ),
        lambda _creator_id: {},
        lambda: {},
        health_check=ready,
    )
    intelligence = MiniMaxContentIntelligence(
        lambda candidate_id: (
            calls.append(("intelligence", candidate_id))
            or {"title": "中文标题"}
        ),
        health_check=ready,
    )
    cover = ExistingCoverProducer(
        lambda candidate_id, **_kwargs: (
            calls.append(("cover", candidate_id))
            or {"cover": "cover.jpg"}
        ),
        health_check=ready,
    )

    class PreprocessUseCase:
        @staticmethod
        def agent_preprocess(candidate_id: str, **dependencies):
            assert dependencies["require_dedupe"] is True
            duplicate = dependencies["duplicate_detector"](candidate_id)
            enriched = dependencies["intelligence_provider"](candidate_id)
            generated = dependencies["cover_producer"](
                candidate_id, prompt=None, reference_image=None
            )
            return {
                "duplicate": duplicate,
                "enriched": enriched,
                "generated": generated,
            }

    catalog = TransferTaskCatalog(
        PreprocessUseCase(), registry_with(dedupe, intelligence, cover)
    )

    result = TaskExecutor(catalog.handlers()).execute(
        {
            "id": "job-preprocess",
            "kind": "candidate.preprocess",
            "payload": {
                "candidate_id": "candidate-1",
                "require_dedupe": True,
            },
        }
    )

    assert result["duplicate"] == {"status": "clear"}
    assert result["generated"] == {"cover": "cover.jpg"}
    assert calls == [
        ("dedupe", "candidate-1"),
        ("intelligence", "candidate-1"),
        ("cover", "candidate-1"),
    ]


def test_monitor_receives_metrics_and_performance_plugins() -> None:
    metrics = BilibiliMetricsCollectorPlugin(
        lambda bvid: {"views": 10, "likes": 2, "comments": 1},
        readiness=ready,
    )
    performance = EngagementPerformanceModelPlugin(
        lambda candidate: candidate,
        lambda rows: {"trained": bool(rows)},
        readiness=ready,
    )

    class MonitorUseCase:
        @staticmethod
        def monitor_once(*, metrics_collector, performance_model):
            return {
                "metrics": metrics_collector.collect("BV1234567890"),
                "training": performance_model.train([{"id": "row-1"}]),
            }

    catalog = TransferTaskCatalog(
        MonitorUseCase(), registry_with(metrics, performance)
    )

    result = TaskExecutor(catalog.handlers()).execute(
        {"id": "job-monitor", "kind": "monitor.once", "payload": {}}
    )

    assert result == {
        "metrics": {"views": 10, "likes": 2, "comments": 1},
        "training": {"trained": True},
    }


def test_selection_batch_receives_content_source_and_performance_plugins() -> None:
    source = YouTubeContentSource(
        lambda *_args, **_kwargs: {},
        lambda *_args, **_kwargs: {},
        lambda *_args, **_kwargs: {},
        health_check=ready,
    )
    performance = EngagementPerformanceModelPlugin(
        lambda candidate: candidate,
        lambda rows: {"trained": bool(rows)},
        readiness=ready,
    )

    class SelectionUseCase:
        @staticmethod
        def create_topic_selection_batch(**kwargs):
            assert kwargs["seed"] == "selection-seed"
            assert kwargs["content_source"] is source
            assert kwargs["performance_model"] is performance
            return {"batch_id": "batch-1"}

    catalog = TransferTaskCatalog(
        SelectionUseCase(), registry_with(source, performance)
    )

    result = TaskExecutor(catalog.handlers()).execute(
        {
            "id": "job-selection",
            "kind": "selection.batch",
            "payload": {"seed": "selection-seed"},
        }
    )

    assert result == {"batch_id": "batch-1"}


def test_youtube_radar_receives_display_only_title_translator_plugin() -> None:
    source = YouTubeContentSource(
        lambda *_args, **_kwargs: {},
        lambda *_args, **_kwargs: {},
        lambda *_args, **_kwargs: {},
        health_check=ready,
    )
    dedupe = BilibiliDuplicateDetector(
        lambda *_args, **_kwargs: {},
        lambda *_args, **_kwargs: {},
        lambda *_args, **_kwargs: {},
        health_check=ready,
    )
    performance = EngagementPerformanceModelPlugin(
        lambda candidate: candidate,
        lambda rows: {"trained": bool(rows)},
        readiness=ready,
    )
    intelligence = MiniMaxContentIntelligence(
        lambda _candidate_id: {},
        translate_titles=lambda items: {
            str(item["id"]): "中文标题" for item in items
        },
        health_check=ready,
    )

    class RadarUseCase:
        @staticmethod
        def youtube_video_radar(categories, **dependencies):
            assert categories == ["physics"]
            translated = dependencies["title_translator"](
                [{"id": "video-1", "source_title": "Physics explained"}]
            )
            return {"translated": translated}

    catalog = TransferTaskCatalog(
        RadarUseCase(),
        registry_with(source, dedupe, performance, intelligence),
    )

    result = TaskExecutor(catalog.handlers()).execute(
        {
            "id": "job-radar",
            "kind": "youtube.radar",
            "payload": {
                "categories": ["physics"],
                "include_followed": False,
                "dedupe": True,
            },
        }
    )

    assert result == {"translated": {"video-1": "中文标题"}}
