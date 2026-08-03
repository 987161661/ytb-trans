from __future__ import annotations

from dataclasses import dataclass

from ..adapters.comfyui_cover import ComfyUICoverClient
from ..adapters.krillinai import KrillinAIAdapter
from ..adapters.minimax import MiniMaxClient
from ..adapters.minimax_vision import MiniMaxVisionClient
from ..adapters.pi_feedback_analyst import PiFeedbackAnalystClient
from ..adapters.pi_topic_editor import PiTopicEditorClient
from ..adapters.social_upload import SocialAutoUploadAdapter
from ..config import Settings
from ..cover_typography import LocalTypographyRenderer
from ..dedupe import BilibiliSearch
from ..discovery import YouTubeDiscovery
from ..dubbing.semantic_speech import FrozenMasterSemanticSpeechPlanner
from ..dubbing.spoken_text import (
    MiniMaxSpeechEquivalenceReviewer,
    MiniMaxSpokenTextPlanner,
)
from ..feedback_analysis import (
    FeedbackAnalysisCoordinator,
    StoreFeedbackDataProvider,
)
from ..monitor import BilibiliMetrics
from ..plugins.feedback import MiniMaxFeedbackAnalystPlugin
from ..predictor import EngagementPredictor
from ..preprocess import CoverRenderer
from ..repositories import (
    ArtifactReceiptRepository,
    CandidateCreatorRepository,
    DuplicateEvidenceRepository,
    JobResourceRepository,
    PlaybackStrategyRepository,
    PublicationAnalyticsRepository,
    SelectionBatchRepository,
    StoreArtifactReceiptRepository,
    StoreCandidateCreatorRepository,
    StoreDuplicateEvidenceRepository,
    StoreJobResourceRepository,
    StorePlaybackStrategyRepository,
    StorePublicationAnalyticsRepository,
    StoreSelectionBatchRepository,
)
from ..storage import Store
from ..strategy_control import StrategyProfileManager


@dataclass(slots=True)
class TransferHubDependencies:
    """Fully constructed object graph consumed by the compatibility facade."""

    store: Store
    candidates: CandidateCreatorRepository
    duplicates: DuplicateEvidenceRepository
    artifacts: ArtifactReceiptRepository
    jobs: JobResourceRepository
    playback: PlaybackStrategyRepository
    selection: SelectionBatchRepository
    publication_analytics: PublicationAnalyticsRepository
    predictor: EngagementPredictor
    strategy_profiles: StrategyProfileManager
    discovery: YouTubeDiscovery
    cover: CoverRenderer
    comfyui_cover: ComfyUICoverClient
    typography_renderer: LocalTypographyRenderer
    krillin: KrillinAIAdapter
    publisher: SocialAutoUploadAdapter
    metrics: BilibiliMetrics
    minimax: MiniMaxClient
    topic_editor: PiTopicEditorClient
    feedback_analyst: MiniMaxFeedbackAnalystPlugin
    feedback_data_provider: StoreFeedbackDataProvider
    feedback_analysis: FeedbackAnalysisCoordinator
    minimax_vision: MiniMaxVisionClient
    bilibili_search: BilibiliSearch


def build_transfer_hub_dependencies(
    settings: Settings,
    *,
    bilibili_search: BilibiliSearch | None = None,
) -> TransferHubDependencies:
    """Construct production adapters in one composition-owned location."""

    store = Store(settings.database)
    candidates = StoreCandidateCreatorRepository(store)
    duplicates = StoreDuplicateEvidenceRepository(store)
    artifacts = StoreArtifactReceiptRepository(store)
    jobs = StoreJobResourceRepository(store)
    playback = StorePlaybackStrategyRepository(store)
    selection = StoreSelectionBatchRepository(store)
    publication_analytics = StorePublicationAnalyticsRepository(store)
    predictor = EngagementPredictor(
        settings.model_path, settings.prediction_min_samples
    )
    strategy_profiles = StrategyProfileManager(playback)
    discovery = YouTubeDiscovery(
        settings.youtube_api_key,
        settings.youtube_region,
        settings.youtube_language,
        settings.youtube_max_results,
        settings.youtube_radar_lookback_days,
    )
    cover = CoverRenderer(
        settings.cover_width,
        settings.cover_height,
        settings.cover_brand,
        settings.cover_accent,
        settings.network_https_proxy,
    )
    comfyui_cover = ComfyUICoverClient(
        base_url=settings.cover_comfyui_url,
        timeout_seconds=settings.cover_comfyui_timeout_seconds,
        unet=settings.cover_comfyui_unet,
        clip=settings.cover_comfyui_clip,
        vae=settings.cover_comfyui_vae,
        steps=settings.cover_comfyui_steps,
    )
    typography_renderer = LocalTypographyRenderer()
    krillin = KrillinAIAdapter(settings)
    publisher = SocialAutoUploadAdapter(settings)
    metrics = BilibiliMetrics(
        account_file=(
            settings.social_repo
            / "cookies"
            / f"bilibili_{settings.bilibili_account}.json"
        ),
        https_proxy=(
            settings.bilibili_https_proxy or settings.network_https_proxy
        ),
    )
    minimax = MiniMaxClient(
        api_key=settings.minimax_api_key,
        region=settings.minimax_region,
        model=settings.minimax_model,
        timeout_seconds=settings.minimax_timeout_seconds,
        https_proxy=settings.network_https_proxy,
        max_transient_attempts=settings.minimax_max_transient_attempts,
    )
    topic_editor = PiTopicEditorClient(
        api_key=settings.minimax_api_key,
        region=settings.minimax_region,
        model=settings.minimax_model,
        node_command=settings.selection_pi_node_command,
        script=settings.selection_pi_script,
        timeout_seconds=settings.selection_pi_timeout_seconds,
    )
    feedback_client = PiFeedbackAnalystClient(
        api_key=settings.minimax_api_key,
        region=settings.minimax_region,
        model=settings.minimax_model,
        node_command=settings.selection_pi_node_command,
        script=settings.selection_pi_script.with_name("feedback.mjs"),
        timeout_seconds=settings.selection_pi_timeout_seconds,
    )
    feedback_analyst = MiniMaxFeedbackAnalystPlugin(
        feedback_client,
        health_check=lambda: {
            **minimax.status(),
            "enabled": settings.minimax_enabled,
            "credential_product": settings.minimax_credential_product,
        },
    )
    feedback_data_provider = StoreFeedbackDataProvider(store)
    feedback_analysis = FeedbackAnalysisCoordinator(
        playback,
        feedback_analyst,
        data_provider=feedback_data_provider,
        strategy_manager=strategy_profiles,
        max_cases=60,
    )
    krillin.voxcpm_dubbing.spoken_text_planner = MiniMaxSpokenTextPlanner(
        minimax
    )
    krillin.voxcpm_dubbing.semantic_speech_planner = (
        FrozenMasterSemanticSpeechPlanner()
    )
    krillin.voxcpm_dubbing.speech_equivalence_reviewer = (
        MiniMaxSpeechEquivalenceReviewer(minimax)
    )
    minimax_vision = MiniMaxVisionClient(
        api_key=settings.minimax_api_key,
        region=settings.minimax_region,
        command=settings.minimax_vision_command,
        package=settings.minimax_vision_package,
        timeout_seconds=settings.minimax_vision_timeout_seconds,
        https_proxy=settings.network_https_proxy,
    )
    duplicate_search = bilibili_search or BilibiliSearch(
        timeout_seconds=settings.dedupe_timeout_seconds,
        max_results=settings.dedupe_max_results,
    )
    return TransferHubDependencies(
        store=store,
        candidates=candidates,
        duplicates=duplicates,
        artifacts=artifacts,
        jobs=jobs,
        playback=playback,
        selection=selection,
        publication_analytics=publication_analytics,
        predictor=predictor,
        strategy_profiles=strategy_profiles,
        discovery=discovery,
        cover=cover,
        comfyui_cover=comfyui_cover,
        typography_renderer=typography_renderer,
        krillin=krillin,
        publisher=publisher,
        metrics=metrics,
        minimax=minimax,
        topic_editor=topic_editor,
        feedback_analyst=feedback_analyst,
        feedback_data_provider=feedback_data_provider,
        feedback_analysis=feedback_analysis,
        minimax_vision=minimax_vision,
        bilibili_search=duplicate_search,
    )
