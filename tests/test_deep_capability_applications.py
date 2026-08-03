from __future__ import annotations

from pathlib import Path

from PIL import Image

from transfer_hub.application.content_intelligence import (
    CandidateIntelligenceApplication,
)
from transfer_hub.application.cover_production import CoverProductionApplication
from transfer_hub.config import Settings
from transfer_hub.models import Candidate, Creator
from transfer_hub.plugins.cover import ExistingCoverProducer
from transfer_hub.plugins.intelligence import MiniMaxContentIntelligence
from transfer_hub.preprocess import CoverRenderer
from transfer_hub.repositories import (
    StoreArtifactReceiptRepository,
    StoreCandidateCreatorRepository,
)
from transfer_hub.storage import Store


def _repositories(tmp_path: Path):
    store = Store(tmp_path / "state.db")
    store.initialize()
    return (
        store,
        StoreCandidateCreatorRepository(store),
        StoreArtifactReceiptRepository(store),
    )


def test_intelligence_plugin_uses_application_title_translation(
    tmp_path: Path,
) -> None:
    requested: list[dict[str, object]] = []
    _store, candidates, artifacts = _repositories(tmp_path)

    def generate_json_candidate(**kwargs):
        requested.append(kwargs)
        return {"translations": [{"id": "one", "title_zh": "中文标题"}]}, "raw"

    application = CandidateIntelligenceApplication(
        minimax_enabled=True,
        minimax_model="fixture",
        work_dir=tmp_path / "work",
        candidates=candidates,
        artifacts=artifacts,
        download_subtitle=lambda *_args, **_kwargs: (Path("unused.srt"), "fixture"),
        analyze_candidate=lambda *_args, **_kwargs: None,
        generate_json_candidate=generate_json_candidate,
        intelligence_protocol="fixture",
        bypass_protocol="fixture-bypass",
    )

    plugin = MiniMaxContentIntelligence(application)

    assert plugin.translate_titles(
        [{"id": "one", "source_title": "Source title"}]
    ) == {"one": "中文标题"}
    assert requested[0]["temperature"] == 0.1


def test_cover_plugin_uses_application_strategy_aware_request(
    tmp_path: Path,
) -> None:
    store, candidates, artifacts = _repositories(tmp_path)
    candidates.record_discovery(
        creator=Creator(
            id="creator-1",
            name="Creator",
            source_url="https://example.test/creator",
        ),
        candidate=Candidate(
            id="candidate-1",
            source_id="source-1",
            source_url="https://example.test/video",
            creator_id="creator-1",
            creator_name="Creator",
            title="Source title",
            topic="science",
            published_at="2026-08-03T00:00:00+00:00",
            metadata={
                "topic_selection": {
                    "strategy_assignment": {
                        "strategy_version": "fixture-v2",
                        "cover_guidance": ["Keep the face visible"],
                    }
                }
            },
        ),
    )
    instructions: list[str | None] = []

    class Vision:
        def localize_cover(self, _reference, _candidate, *, additional_instruction):
            instructions.append(additional_instruction)
            return {
                "cover_style_summary": "Keep the original composition.",
                "detected_text": [],
            }

    reference = tmp_path / "reference.png"
    Image.new("RGB", (1280, 720), "navy").save(reference)
    settings = Settings(
        root=tmp_path,
        database=tmp_path / "state.db",
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
        cover_ai_enabled=True,
    )

    application = CoverProductionApplication(
        settings=settings,
        candidates=candidates,
        artifacts=artifacts,
        cover_renderer=CoverRenderer(1280, 720, "TEST", "#00E5FF"),
        clean_plate_generator=object(),
        typography_renderer=object(),
        vision=Vision(),
        minimax=object(),
    )
    plugin = ExistingCoverProducer(application)

    result = plugin.generate_cover(
        "candidate-1",
        prompt="Use simplified Chinese",
        reference_image=str(reference),
    )

    assert result["provider"] == "source-cover-preserved"
    assert instructions == ["Use simplified Chinese\nKeep the face visible"]
    assert artifacts.artifact_paths("candidate-1")["cover"] == result["cover"]
    assert store.get_candidate("candidate-1")["state"] == "discovered"
