from __future__ import annotations

from pathlib import Path

from transfer_hub.config import Settings
from transfer_hub.core.plugins import Capability
from transfer_hub.repositories import (
    ArtifactReceiptRepository,
    CandidateCreatorRepository,
    JobResourceRepository,
    PublicationAnalyticsRepository,
    SelectionBatchRepository,
)
from transfer_hub.runtime.dependencies import build_transfer_hub_dependencies
from transfer_hub.service import TransferService


def test_dependency_builder_wires_one_shared_runtime_graph(tmp_path: Path) -> None:
    settings = Settings(
        root=tmp_path,
        database=tmp_path / "hub.sqlite",
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
    )

    dependencies = build_transfer_hub_dependencies(settings)

    assert dependencies.store.path == settings.database
    assert dependencies.strategy_profiles.repository is dependencies.playback
    assert dependencies.feedback_analysis.repository is dependencies.playback
    assert isinstance(dependencies.candidates, CandidateCreatorRepository)
    assert isinstance(dependencies.artifacts, ArtifactReceiptRepository)
    assert isinstance(dependencies.jobs, JobResourceRepository)
    assert isinstance(dependencies.selection, SelectionBatchRepository)
    assert isinstance(
        dependencies.publication_analytics, PublicationAnalyticsRepository
    )
    assert (
        dependencies.feedback_analysis.data_provider
        is dependencies.feedback_data_provider
    )
    assert dependencies.feedback_analysis.analyst is dependencies.feedback_analyst
    assert Capability.FEEDBACK_ANALYST in (
        dependencies.feedback_analyst.descriptor.capabilities
    )
    assert dependencies.krillin.voxcpm_dubbing.spoken_text_planner.minimax is (
        dependencies.minimax
    )


def test_transfer_service_consumes_injected_graph_without_rebuilding(
    tmp_path: Path,
) -> None:
    settings = Settings(
        root=tmp_path,
        database=tmp_path / "hub.sqlite",
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
    )
    dependencies = build_transfer_hub_dependencies(settings)

    service = TransferService(settings, dependencies=dependencies)

    assert service.dependencies is dependencies
    assert service.store is dependencies.store
    assert service.minimax is dependencies.minimax
    assert service.strategy_profiles is dependencies.strategy_profiles
    assert service.playback_repository is dependencies.playback
    assert service.selection_repository is dependencies.selection
    assert (
        service.publication_analytics_repository
        is dependencies.publication_analytics
    )
