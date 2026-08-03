from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from transfer_hub.composition import TransferHubCompositionRoot
from transfer_hub.config import Settings
from transfer_hub.core.plugins import Capability


class FakeStore:
    pass


class FakePublisher:
    def status(self):
        return {
            "available": True,
            "runtime_ready": True,
            "session_ready": True,
        }

    def publish(self, **kwargs):
        return {"ok": True, **kwargs}


class FakeMetrics:
    def fetch(self, bvid: str):
        return {"views": 1, "likes": 2, "comments": 3, "bvid": bvid}


class FakePredictor:
    model = None

    def predict(self, candidate):
        return {"candidate": candidate}

    def train(self, rows):
        return {"trained": bool(rows)}


class FakeAudioSeparator:
    @staticmethod
    def status():
        return {
            "enabled": True,
            "runtime_ready": True,
            "script_ready": True,
            "models_ready": True,
        }


class FakeService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.store = FakeStore()
        self.publisher = FakePublisher()
        self.metrics = FakeMetrics()
        self.predictor = FakePredictor()
        self.krillin = SimpleNamespace(
            audio_separator=FakeAudioSeparator()
        )
        self.initialized = 0
        self.calls: list[tuple[str, object]] = []

    def initialize(self) -> None:
        self.initialized += 1

    def discover_followed(self, limit=None, *, creator_ids=None):
        self.calls.append(("discover_followed", (limit, creator_ids)))
        return {"candidate_ids": ["candidate-1"]}

    def discover_topic(self, topic, limit=None):
        self.calls.append(("discover_topic", (topic, limit)))
        return {"candidate_ids": ["candidate-2"]}

    def discover_related_topics(self, topics, limit, **kwargs):
        self.calls.append(
            ("discover_related_topics", (topics, limit, kwargs))
        )
        return {"candidate_ids": ["candidate-3"]}

    def youtube_status(self):
        return {"configured": False}

    def check_candidate_duplicate(self, candidate_id):
        return {"candidate_id": candidate_id, "status": "clear"}

    def check_creator_duplicate(self, creator_id):
        return {"creator_id": creator_id, "status": "clear"}

    def dedupe_all(self):
        return {"checked": 0}

    def minimax_status(self):
        return {"configured": True, "enabled": True}

    def enrich_candidate(self, candidate_id):
        return {"candidate_id": candidate_id, "chinese_title": "标题"}

    def generate_radar_title_translations(self, items):
        return {str(item["id"]): "中文雷达标题" for item in items}

    def generate_cover(
        self,
        candidate_id,
        *,
        prompt=None,
        reference_image=None,
    ):
        return {
            "candidate_id": candidate_id,
            "prompt": prompt,
            "reference_image": reference_image,
        }

    def translate_subtitles_once(self, candidate_id):
        return {"candidate_id": candidate_id, "translated": True}

    def separate_audio(self, candidate_id):
        return {"candidate_id": candidate_id, "separated": True}


class FakeRadar:
    def __init__(self, service: FakeService) -> None:
        self.service = service
        self.scans: list[tuple[list[str], int]] = []

    def scan(self, topics: list[str], limit: int):
        self.scans.append((topics, limit))
        return {"selected": len(topics)}


def settings(tmp_path: Path) -> Settings:
    return Settings(
        root=tmp_path,
        database=tmp_path / "hub.sqlite",
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
        worker_lease_seconds=45,
    )


def test_composition_root_lazily_builds_singletons_and_initializes_once(
    tmp_path: Path,
) -> None:
    service_instances: list[FakeService] = []
    radar_instances: list[FakeRadar] = []

    def service_factory(config: Settings) -> FakeService:
        created = FakeService(config)
        service_instances.append(created)
        return created

    def radar_factory(service: FakeService, _config: Settings) -> FakeRadar:
        created = FakeRadar(service)
        radar_instances.append(created)
        return created

    root = TransferHubCompositionRoot(
        settings(tmp_path),
        service_factory=service_factory,
        radar_factory=radar_factory,
    )

    assert service_instances == []
    assert root.service is root.service
    assert root.radar is root.radar
    assert root.queue is root.queue
    assert root.registry is root.registry
    assert len(service_instances) == 1
    assert service_instances[0].initialized == 1
    assert len(radar_instances) == 1
    assert radar_instances[0].service is root.service


def test_composition_registers_all_builtin_capability_plugins(
    tmp_path: Path,
) -> None:
    root = TransferHubCompositionRoot(
        settings(tmp_path),
        service_factory=FakeService,
        radar_factory=lambda service, _settings: FakeRadar(service),
    )

    descriptors = {
        descriptor.plugin_id: descriptor
        for descriptor in root.registry.descriptors()
    }

    assert set(descriptors) == {
        "youtube.content-source",
        "trendradar.content-source",
        "bilibili.duplicate-detector",
        "local.duplicate-detector",
        "minimax.content-intelligence",
        "transfer-hub.cover-producer",
        "minimax.subtitle-translator",
        "bs-roformer.audio-separator",
        "bilibili-publisher",
        "bilibili-metrics",
        "engagement-performance-model",
    }
    assert descriptors["youtube.content-source"].capabilities == (
        Capability.CONTENT_SOURCE,
    )
    assert descriptors["bilibili-publisher"].capabilities == (
        Capability.PUBLISHER,
    )
    assert descriptors["minimax.subtitle-translator"].capabilities == (
        Capability.SUBTITLE_TRANSLATOR,
    )
    assert descriptors["bs-roformer.audio-separator"].capabilities == (
        Capability.AUDIO_SEPARATOR,
    )
    youtube = root.registry.resolve(
        Capability.CONTENT_SOURCE,
        plugin_id="youtube.content-source",
    )
    assert youtube.discover_topic("science", 5) == {
        "candidate_ids": ["candidate-2"]
    }
    assert root.service.calls == [
        ("discover_topic", ("science", 5))
    ]
    assert root.registry.resolve(
        Capability.AUDIO_SEPARATOR,
        plugin_id="bs-roformer.audio-separator",
    ).preflight({"profile": "production"})["ready"] is True


def test_worker_uses_the_composed_service_radar_and_store(
    tmp_path: Path,
) -> None:
    root = TransferHubCompositionRoot(
        settings(tmp_path),
        service_factory=FakeService,
        radar_factory=lambda service, _settings: FakeRadar(service),
    )

    worker = root.worker(worker_id="worker-test")
    second_worker = root.worker(worker_id="worker-test-2")

    assert worker.store is root.service.store
    assert worker.executor is second_worker.executor
    assert "candidate.subtitle_compare" in worker.executor.registered_kinds
    assert "candidate.audio_separate" in worker.executor.registered_kinds
    assert worker.worker_id == "worker-test"
    assert worker.lease_seconds == 45


def test_default_composition_builds_the_real_offline_object_graph(
    tmp_path: Path,
) -> None:
    root = TransferHubCompositionRoot(settings(tmp_path))

    assert root.service.store.path == tmp_path / "hub.sqlite"
    assert len(root.registry.descriptors()) == 13
    assert root.registry.resolve(Capability.FEEDBACK_ANALYST) is (
        root.service.feedback_analyst
    )
    assert root.registry.resolve(Capability.FEEDBACK_DATA_PROVIDER) is (
        root.service.feedback_data_provider
    )
    assert root.queue.store is root.service.store
    assert (
        "candidate.production"
        in root.worker(worker_id="offline-smoke").executor.registered_kinds
    )
