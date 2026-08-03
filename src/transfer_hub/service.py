from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable

from .application.candidate_preparation import CandidatePreparationApplication
from .application.candidate_queue import CandidateQueueApplication
from .application.candidate_approval import CandidateApprovalApplication
from .application.candidate_scoring import CandidateScoringApplication
from .application.candidate_packaging import CandidatePackagingApplication
from .application.audio_separation import AudioSeparationApplication
from .application.discovery import DiscoveryApplication
from .application.localization_workflow import LocalizationWorkflowApplication
from .application.production_campaign_state import ProductionCampaignApplication
from .application.legacy_production import LegacyProductionCompatibility
from .application.duplicate_screening import DuplicateScreeningApplication
from .application.content_intelligence import CandidateIntelligenceApplication
from .application.cover_production import CoverProductionApplication
from .application.creator_watchlist import CreatorWatchlistApplication
from .application.subtitle_translation import SubtitleTranslationApplication
from .application.topic_selection import TopicSelectionApplication
from .application.publication import PublicationApplication
from .application.quality_assurance import LocalizationQualityApplication
from .application.localization_quality_evidence import (
    LocalizationQualityEvidenceValidator,
)
from .application.module_regression import ModuleRegressionApplication
from .adapters.social_upload import (
    format_bilibili_title,
)
from .config import Settings
from .dedupe import BilibiliSearch
from .models import Candidate
from .feedback_analysis import (
    FeedbackAnalysisCoordinator,
)
from .selection import (
    SCORING_VERSION,
)
from .dubbing.voxcpm import (
    VOXCPM_REFERENCE_PROTOCOL,
    VOXCPM_SERVICE_GENERATION_POLICY,
)
from .dubbing.analysis import LocalAudioAnalysisClient
from .subtitle_translation import PARALLEL_SEMANTIC_PROTOCOL
from .core.feedback import (
    StrategyProfileProvider,
)
from .core.errors import ProductionCampaignCancelled, SourceNotLocalizableError
from .core.plugins import (
    Capability,
)
from .plugins.localization.quality import LocalizationQualityGate
from .runtime.dependencies import (
    TransferHubDependencies,
    build_transfer_hub_dependencies,
)
from .internal_module_manifest import (
    LOCALIZATION_QUALITY_MODULE_ID,
    LOCALIZATION_RUN_CONTROLLER_MODULE_ID,
    YOUTOME_ENGINE_MODULE_ID,
    YOUDUB_ENGINE_MODULE_ID,
    build_internal_module_catalog,
)


FULL_CONTEXT_SUBTITLE_PROTOCOL = PARALLEL_SEMANTIC_PROTOCOL
SUBTITLE_POLICY = "native-source-language-minimax-required"
CANDIDATE_INTELLIGENCE_PROTOCOL = (
    "source-context-intelligence-v5-guan-click-title-tournament"
)
LOCALIZATION_BYPASS_PROTOCOL = "source-video-no-caption-passthrough-v1"
RADAR_TITLE_TRANSLATION_PROTOCOL = "youtube-radar-title-zh-cn-v1"
StageCallback = Callable[[str, str, dict[str, Any]], None]


class TransferService:
    def __init__(
        self,
        settings: Settings,
        bilibili_search: BilibiliSearch | None = None,
        *,
        dependencies: TransferHubDependencies | None = None,
    ):
        self.settings = settings
        if dependencies is not None and bilibili_search is not None:
            if dependencies.bilibili_search is not bilibili_search:
                raise ValueError(
                    "pass either dependencies or bilibili_search, not both"
                )
        runtime = dependencies or build_transfer_hub_dependencies(
            settings, bilibili_search=bilibili_search
        )
        self.dependencies = runtime
        self.module_catalog = build_internal_module_catalog()
        self.store = runtime.store
        self.candidate_repository = runtime.candidates
        self.duplicate_repository = runtime.duplicates
        self.bilibili_search = runtime.bilibili_search
        self.artifact_repository = runtime.artifacts
        self.job_repository = runtime.jobs
        self.playback_repository = runtime.playback
        self.selection_repository = runtime.selection
        self.publication_analytics_repository = runtime.publication_analytics
        self.predictor = runtime.predictor
        self.strategy_profiles = runtime.strategy_profiles
        self.strategy_profile_provider: StrategyProfileProvider = (
            self.strategy_profiles
        )
        self.discovery = runtime.discovery
        self.cover = runtime.cover
        self.comfyui_cover = runtime.comfyui_cover
        self.typography_renderer = runtime.typography_renderer
        self.krillin = runtime.krillin
        self.publisher = runtime.publisher
        self.metrics = runtime.metrics
        self.minimax = runtime.minimax
        self.topic_editor = runtime.topic_editor
        self.feedback_analyst = runtime.feedback_analyst
        self.feedback_data_provider = runtime.feedback_data_provider
        self.feedback_analysis = runtime.feedback_analysis
        self.minimax_vision = runtime.minimax_vision
        self.content_intelligence = CandidateIntelligenceApplication(
            minimax_enabled=self.settings.minimax_enabled,
            minimax_model=self.settings.minimax_model,
            work_dir=self.settings.work_dir,
            candidates=self.candidate_repository,
            artifacts=self.artifact_repository,
            download_subtitle=lambda source_url, workdir, **kwargs: (
                self.krillin.download_english_subtitle(
                    source_url, workdir, **kwargs
                )
            ),
            analyze_candidate=lambda candidate, **kwargs: self.minimax.analyze_candidate(
                candidate, **kwargs
            ),
            generate_json_candidate=lambda **kwargs: self.minimax.generate_json_candidate(
                **kwargs
            ),
            intelligence_protocol=CANDIDATE_INTELLIGENCE_PROTOCOL,
            bypass_protocol=LOCALIZATION_BYPASS_PROTOCOL,
        )
        self.cover_production = CoverProductionApplication(
            settings=self.settings,
            candidates=self.candidate_repository,
            artifacts=self.artifact_repository,
            cover_renderer=self.cover,
            clean_plate_generator=self.comfyui_cover,
            typography_renderer=self.typography_renderer,
            vision=self.minimax_vision,
            minimax=lambda: self.minimax,
        )
        self.candidate_preparation = CandidatePreparationApplication(
            settings=self.settings,
            candidates=self.candidate_repository,
            artifacts=self.artifact_repository,
            cover_renderer=self.cover,
            dedupe=lambda candidate_id: (
                self.duplicate_screening.check_candidate_duplicate(candidate_id)
            ),
            intelligence=lambda candidate_id: (
                self.content_intelligence.enrich_candidate(candidate_id)
            ),
            prepare_artifacts=lambda candidate_id, **kwargs: (
                self.candidate_packaging.prepare(candidate_id, **kwargs)
            ),
            prepare_description=lambda candidate_id, intro: (
                self.candidate_packaging.prepare_description(candidate_id, intro)
            ),
        )
        self.creator_watchlist = CreatorWatchlistApplication(
            candidates=self.candidate_repository,
            batches=self.selection_repository,
            creator_statistics=self.discovery.creator_statistics,
        )
        self.candidate_scoring = CandidateScoringApplication(
            candidates=self.candidate_repository,
            performance_model=self.predictor,
        )
        self.duplicate_screening = DuplicateScreeningApplication(
            candidates=self.candidate_repository,
            evidence=self.duplicate_repository,
            bilibili_search=self.bilibili_search,
        )
        self.discovery_application = DiscoveryApplication(
            settings=self.settings,
            candidates=self.candidate_repository,
            discovery=self.discovery,
            creator_watchlist=self.creator_watchlist,
            content_intelligence=self.content_intelligence,
            predict_candidate=self.candidate_scoring.predict,
            check_creator_duplicate=self.duplicate_screening.check_creator_duplicate,
            check_candidate_duplicate=self.duplicate_screening.check_candidate_duplicate,
        )
        self.candidate_queue = CandidateQueueApplication(
            candidates=self.candidate_repository,
            predict_candidate=self.candidate_scoring.predict,
        )
        self.candidate_approval = CandidateApprovalApplication(
            settings=self.settings,
            candidates=self.candidate_repository,
            artifacts=self.artifact_repository,
            duplicate_evidence=self.selection_repository,
        )
        self.candidate_packaging = CandidatePackagingApplication(
            settings=self.settings,
            candidates=self.candidate_repository,
            artifacts=self.artifact_repository,
            generate_cover=self.cover_production.generate_cover,
            approve=self.candidate_approval.approve,
        )
        self.subtitle_translation = SubtitleTranslationApplication(
            settings=self.settings,
            store=self.store,
            krillin=self.krillin,
            minimax=self.minimax,
            require_approved=self.candidate_approval.require_approved,
        )
        self.audio_separation = AudioSeparationApplication(
            settings=self.settings,
            store=self.store,
            krillin=self.krillin,
            require_approved=self.candidate_approval.require_approved,
        )
        self.localization_workflow = LocalizationWorkflowApplication(
            settings=self.settings,
            store=self.store,
            krillin=self.krillin,
            module_catalog=self.module_catalog,
            subtitle_translation=self.subtitle_translation,
            audio_separation=self.audio_separation,
            candidate_approval=self.candidate_approval,
            acceptance_service=self,
        )
        self.topic_selection = TopicSelectionApplication(
            settings=self.settings,
            candidates=self.candidate_repository,
            batches=self.selection_repository,
            discovery=lambda: self.discovery,
            strategy_profiles=self.strategy_profiles,
            strategy_provider=self.strategy_profile_provider,
            topic_editor=lambda: self.topic_editor,
            persist_creator_statistics=(
                self.creator_watchlist.persist_statistics_from_candidates
            ),
            predict_candidate=self.candidate_scoring.predict,
            discover_related_topics=(
                self.discovery_application.discover_related_topics
            ),
            check_duplicate=lambda candidate_id: (
                self.check_candidate_duplicate(candidate_id)
            ),
            auto_follow_selected_creator=(
                self.creator_watchlist.auto_follow_winner
            ),
        )
        self.production_campaign = ProductionCampaignApplication(
            candidates=self.candidate_repository,
            batches=self.selection_repository,
            create_topic_selection_batch=self.topic_selection.create_batch,
        )
        self.publication = PublicationApplication(
            settings=self.settings,
            candidates=self.candidate_repository,
            artifacts=self.artifact_repository,
            analytics=self.publication_analytics_repository,
            publisher=lambda: self.publisher,
            metrics_collector=lambda: self.metrics,
            performance_model=lambda: self.predictor,
            active_strategy_profile=lambda: self.strategy_profiles.profile(),
        )
        self.localization_quality_evidence = LocalizationQualityEvidenceValidator()
        self.localization_quality = LocalizationQualityApplication(
            candidates=self.candidate_repository,
            artifacts=self.artifact_repository,
            module_catalog=self.module_catalog,
            required_artifacts=(
                self.localization_quality_evidence.required_artifacts
            ),
            validate_bypass=self.localization_quality_evidence.validate_bypass,
            validate_dubbing=self.localization_quality_evidence.validate_dubbing,
        )
        self.legacy_production = LegacyProductionCompatibility(
            settings=self.settings,
            store=self.store,
            topic_selection=self.topic_selection,
            candidate_approval=self.candidate_approval,
            content_intelligence=self.content_intelligence,
            localization_workflow=self.localization_workflow,
            candidate_packaging=self.candidate_packaging,
            publication=self.publication,
            localization_quality=self.localization_quality,
        )
        self.module_regression = ModuleRegressionApplication(self)

    def initialize(self) -> None:
        self.store.initialize()
        self.settings.work_dir.mkdir(parents=True, exist_ok=True)
        self.creator_watchlist.migrate_authorization_policy()

    def internal_modules(self) -> dict[str, object]:
        """Return the installed internal module graph for diagnostics and UI."""

        report = self.module_catalog.report()
        engine_control = self.localization_engine_control()
        selected_engine = str(engine_control["engine_id"])
        for module in report["modules"]:
            provider_id = str(module.get("provider_id") or "")
            if provider_id:
                module["runtime"] = {
                    "selected": provider_id == selected_engine,
                    "provider_id": provider_id,
                }
        report["localization_engines"] = {
            "selected_engine_id": selected_engine,
            "supported_engine_ids": ["youtome", "youdub"],
            "retired_engine_ids": ["native"],
            "control": engine_control,
        }
        return report

    def assert_production_modules_ready(self) -> None:
        """Block production when an exact internal dependency no longer matches."""

        self.module_catalog.assert_compatible(("runtime.task-catalog",))

    def assert_localization_modules_ready(
        self, engine_id: str | None = None
    ) -> None:
        """Validate only the localization and quality subtree."""

        selected_engine = (
            engine_id or self.localization_default_engine()
        ).strip().lower()
        engine_module_id = {
            "youtome": YOUTOME_ENGINE_MODULE_ID,
            "youdub": YOUDUB_ENGINE_MODULE_ID,
        }.get(selected_engine)
        roots = [
            LOCALIZATION_RUN_CONTROLLER_MODULE_ID,
            LOCALIZATION_QUALITY_MODULE_ID,
        ]
        if engine_module_id:
            roots.append(engine_module_id)
        self.module_catalog.assert_compatible(
            tuple(roots)
        )

    def configure_feedback_analyst(self, analyst: Any) -> None:
        """Replace the analyst plugin without changing orchestration or policy."""

        descriptor = getattr(analyst, "descriptor", None)
        capabilities = tuple(getattr(descriptor, "capabilities", ()))
        if Capability.FEEDBACK_ANALYST not in capabilities:
            raise TypeError("feedback analyst plugin lacks feedback_analyst capability")
        self.feedback_analyst = analyst
        self._rebuild_feedback_analysis()

    def configure_feedback_data_provider(self, provider: Any) -> None:
        """Replace evidence acquisition without changing analysis semantics."""

        descriptor = getattr(provider, "descriptor", None)
        capabilities = tuple(getattr(descriptor, "capabilities", ()))
        if Capability.FEEDBACK_DATA_PROVIDER not in capabilities:
            raise TypeError(
                "feedback data plugin lacks feedback_data_provider capability"
            )
        self.feedback_data_provider = provider
        self._rebuild_feedback_analysis()

    def _rebuild_feedback_analysis(self) -> None:
        self.feedback_analysis = FeedbackAnalysisCoordinator(
            self.playback_repository,
            self.feedback_analyst,
            data_provider=self.feedback_data_provider,
            strategy_manager=self.strategy_profiles,
            max_cases=60,
        )

    def add_creator(
        self,
        name: str,
        source_url: str,
        channel_id: str = "",
        topics: list[str] | None = None,
        license_status: str = "authorized",
        authorization_ref: str = "",
        subscriber_count: int | None = None,
        subscriber_count_hidden: bool = False,
    ) -> dict[str, Any]:
        """Compatibility entry point; creator policy belongs to its module."""
        return self.creator_watchlist.add(
            name,
            source_url,
            channel_id,
            topics,
            license_status,
            authorization_ref,
            subscriber_count,
            subscriber_count_hidden,
        )

    def set_creator_authorization(
        self,
        creator_id: str,
        *,
        authorized: bool,
        source: str = "dashboard",
    ) -> dict[str, Any]:
        """Compatibility entry point for older automation clients."""
        return self.creator_watchlist.set_authorization(
            creator_id, authorized=authorized, source=source
        )

    def refresh_creator_statistics(
        self, creator_id: str | None = None
    ) -> dict[str, Any]:
        """Compatibility entry point for older automation clients."""
        return self.creator_watchlist.refresh_statistics(creator_id)

    def seed_creator_presets(self) -> dict[str, Any]:
        return self.discovery_application.seed_creator_presets()

    def discover_followed(
        self,
        limit_per_creator: int | None = None,
        *,
        creator_ids: set[str] | None = None,
        performance_model: Any | None = None,
    ) -> dict[str, Any]:
        return self.discovery_application.discover_followed(
            limit_per_creator,
            creator_ids=creator_ids,
            performance_model=performance_model,
        )

    def discover_topic(
        self,
        topic: str,
        limit: int | None = None,
        *,
        performance_model: Any | None = None,
    ) -> dict[str, Any]:
        return self.discovery_application.discover_topic(
            topic, limit, performance_model=performance_model
        )

    def discover_related_topics(
        self,
        topics: list[str],
        limit: int = 10,
        *,
        seed: str,
        max_topic_queries: int = 4,
        excluded_source_ids: set[str] | None = None,
        excluded_channel_ids: set[str] | None = None,
        performance_model: Any | None = None,
    ) -> dict[str, Any]:
        return self.discovery_application.discover_related_topics(
            topics,
            limit,
            seed=seed,
            max_topic_queries=max_topic_queries,
            excluded_source_ids=excluded_source_ids,
            excluded_channel_ids=excluded_channel_ids,
            performance_model=performance_model,
        )

    def youtube_video_radar(
        self,
        categories: list[str],
        *,
        include_followed: bool = True,
        dedupe: bool = True,
        content_source: Any | None = None,
        duplicate_detector: Any | None = None,
        performance_model: Any | None = None,
        title_translator: Callable[[list[dict[str, str]]], Any] | None = None,
    ) -> dict[str, Any]:
        return self.discovery_application.youtube_video_radar(
            categories,
            include_followed=include_followed,
            dedupe=dedupe,
            content_source=content_source,
            duplicate_detector=duplicate_detector,
            performance_model=performance_model,
            title_translator=title_translator,
        )

    def generate_radar_title_translations(
        self, items: list[dict[str, str]]
    ) -> dict[str, str]:
        return self.discovery_application.generate_radar_title_translations(items)

    def translate_radar_titles(
        self,
        candidate_ids: list[str],
        *,
        translator: Callable[[list[dict[str, str]]], Any] | None = None,
    ) -> dict[str, Any]:
        return self.discovery_application.translate_radar_titles(
            candidate_ids, translator=translator
        )

    def ingest(self, candidate: Candidate) -> dict[str, Any]:
        return self.candidate_queue.ingest(candidate)

    def add_candidate_to_queue(
        self,
        candidate_id: str,
        *,
        source: str = "youtube_radar",
    ) -> dict[str, Any]:
        """Compatibility entry point for older radar clients."""
        return self.candidate_queue.enqueue(candidate_id, source=source)

    def follow_candidate_creator(
        self,
        candidate_id: str,
        *,
        authorize: bool = True,
        source: str = "youtube_radar",
    ) -> dict[str, Any]:
        """Compatibility entry point for older radar clients."""
        return self.creator_watchlist.follow_candidate(
            candidate_id, authorize=authorize, source=source
        )

    def check_creator_duplicate(
        self, creator_id: str
    ) -> dict[str, Any]:
        return self.duplicate_screening.check_creator_duplicate(creator_id)

    def check_candidate_duplicate(
        self, candidate_id: str
    ) -> dict[str, Any]:
        return self.duplicate_screening.check_candidate_duplicate(candidate_id)

    def dedupe_all(self) -> dict[str, Any]:
        return self.duplicate_screening.dedupe_all()

    def _resolve_creator(self, reference: str) -> dict[str, Any]:
        return self.duplicate_screening._resolve_creator(reference)

    def predict_candidate(
        self,
        candidate_id: str,
        *,
        performance_model: Any | None = None,
    ) -> dict[str, Any]:
        return self.candidate_scoring.predict(
            candidate_id, performance_model=performance_model
        )

    def prepare(
        self,
        candidate_id: str,
        short_intro: str | None = None,
        cover_prompt: str | None = None,
        cover_reference: str | None = None,
        *,
        stage_callback: StageCallback | None = None,
        cover_producer: Callable[..., dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return self.candidate_packaging.prepare(
            candidate_id,
            short_intro,
            cover_prompt,
            cover_reference,
            stage_callback=stage_callback,
            cover_producer=cover_producer,
        )

    def prepare_description(
        self, candidate_id: str, short_intro: str | None = None
    ) -> dict[str, Any]:
        return self.candidate_packaging.prepare_description(
            candidate_id, short_intro
        )

    def generate_cover(
        self,
        candidate_id: str,
        *,
        prompt: str | None = None,
        reference_image: str | None = None,
    ) -> dict[str, Any]:
        return dict(
            self.cover_production.generate_cover(
                candidate_id,
                prompt=prompt,
                reference_image=reference_image,
            )
        )

    def agent_preprocess(
        self,
        candidate_id: str,
        *,
        require_dedupe: bool = True,
        stage_callback: StageCallback | None = None,
        duplicate_detector: Callable[[str], dict[str, Any]] | None = None,
        intelligence_provider: Callable[[str], dict[str, Any]] | None = None,
        cover_producer: Callable[..., dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return self.candidate_preparation.preprocess(
            candidate_id,
            require_dedupe=require_dedupe,
            stage_callback=stage_callback,
            duplicate_detector=duplicate_detector,
            intelligence_provider=intelligence_provider,
            cover_producer=cover_producer,
        )

    def preprocess_for_localization_acceptance(
        self, candidate_id: str
    ) -> dict[str, Any]:
        return self.candidate_preparation.prepare_for_localization_acceptance(
            candidate_id
        )

    def minimax_status(self) -> dict[str, Any]:
        return {
            **self.minimax.status(),
            "enabled": self.settings.minimax_enabled,
            "credential_product": self.settings.minimax_credential_product,
        }

    def youtube_status(self) -> dict[str, Any]:
        return self.discovery.status()

    def search_creators(self, query: str, limit: int = 8) -> list[dict[str, Any]]:
        return self.discovery.search_creators(query, limit)

    def publisher_status(self) -> dict[str, Any]:
        return {
            **self.publisher.status(),
            "unattended_mode": self.settings.unattended_mode,
            "embedded_worker": self.settings.embedded_worker,
        }

    def probe_publisher(self) -> dict[str, Any]:
        return self.publisher.probe()

    def audio_tts_status(self) -> dict[str, Any]:
        try:
            voxcpm = dict(self.krillin.voxcpm_dubbing.client.health())
        except Exception as exc:
            voxcpm = {
                "status": "unavailable",
                "error": f"{type(exc).__name__}: {exc}",
                "protocol": VOXCPM_REFERENCE_PROTOCOL,
            }
        try:
            analysis = dict(self.krillin.voxcpm_dubbing.analyzer.health())
        except Exception as exc:
            analysis = {
                "status": "unavailable",
                "error": f"{type(exc).__name__}: {exc}",
            }
        return {
            "available": voxcpm.get("status") == "ok",
            "model_available": voxcpm.get("status") == "ok",
            "provider": "voxcpm",
            "protocol": VOXCPM_REFERENCE_PROTOCOL,
            "expected_generation_policy": VOXCPM_SERVICE_GENERATION_POLICY,
            "runtime_policy_current": (
                voxcpm.get("generation_policy")
                == VOXCPM_SERVICE_GENERATION_POLICY
            ),
            "voxcpm": voxcpm,
            "analysis": analysis,
        }

    def run_feedback_analysis(self, *, force: bool = False) -> dict[str, Any]:
        if not self.settings.minimax_enabled:
            raise RuntimeError(
                "set minimax.enabled=true before running feedback analysis"
            )
        return self._public_feedback_analysis(
            self.feedback_analysis.run(force=force)
        )

    def latest_feedback_analysis(self) -> dict[str, Any]:
        latest = self.store.latest_feedback_analysis()
        if latest:
            return self._public_feedback_analysis(latest)
        return {
            "status": "not_run",
            "protocol": "playback-strategy-analysis-v1",
            "result": {},
            "error": "",
        }

    def feedback_strategy_status(self) -> dict[str, Any]:
        return {
            "active_profile": self.strategy_profiles.profile(),
            "proposals": self.store.list_strategy_proposals(limit=50),
            "automatic_apply": False,
            "operator_review_required": True,
        }

    def approve_feedback_strategy(
        self, proposal_id: str, *, note: str = ""
    ) -> dict[str, Any]:
        return self.strategy_profiles.approve(proposal_id, note=note)

    def reject_feedback_strategy(
        self, proposal_id: str, *, note: str = ""
    ) -> dict[str, Any]:
        return self.strategy_profiles.reject(proposal_id, note=note)

    @staticmethod
    def _public_feedback_analysis(run: dict[str, Any]) -> dict[str, Any]:
        return {
            key: value
            for key, value in run.items()
            if key != "input_payload"
        }

    def probe_audio_tts(self) -> dict[str, Any]:
        return {
            **dict(self.krillin.voxcpm_dubbing.client.health()),
            "probe": "active-provider-health",
        }

    def probe_youtube(self) -> dict[str, Any]:
        return self.discovery.probe()

    def probe_minimax(self) -> dict[str, Any]:
        if not self.settings.minimax_enabled:
            raise RuntimeError("set minimax.enabled=true before a live MiniMax probe")
        return {
            **self.minimax.probe(),
            "credential_product": self.settings.minimax_credential_product,
        }

    def enrich_candidate(self, candidate_id: str) -> dict[str, Any]:
        return self.content_intelligence.enrich_candidate(candidate_id)

    def approve(
        self, candidate_id: str, *, automated: bool = False
    ) -> dict[str, Any]:
        """Compatibility entry point for older automation clients."""
        return self.candidate_approval.approve(
            candidate_id, automated=automated
        )

    def localize_or_bypass_missing_captions(
        self,
        candidate_id: str,
        *,
        engine_id: str | None = None,
        profile: str | None = None,
        job_id: str = "",
        stage_callback: StageCallback | None = None,
        subtitle_translator: Any | None = None,
        audio_separator: Any | None = None,
        resource_manager: Any | None = None,
        resource_owner: str = "",
        allow_legacy_engine: bool = False,
    ) -> dict[str, Any]:
        return self.localization_workflow.localize_or_bypass_missing_captions(
            candidate_id,
            engine_id=engine_id,
            profile=profile,
            job_id=job_id,
            stage_callback=stage_callback,
            subtitle_translator=subtitle_translator,
            audio_separator=audio_separator,
            resource_manager=resource_manager,
            resource_owner=resource_owner,
            allow_legacy_engine=allow_legacy_engine,
        )


    def localize(
        self,
        candidate_id: str,
        dry_run: bool = True,
        *,
        stage_callback: StageCallback | None = None,
        subtitle_translator: Any | None = None,
        audio_separator: Any | None = None,
        resource_manager: Any | None = None,
        resource_owner: str = "",
        _persist_projection: bool = True,
        _allow_audio_rework: bool = False,
        _workspace: Path | None = None,
    ) -> dict[str, Any]:
        self.localization_workflow.translate_subtitles_once = (
            self.translate_subtitles_once
        )
        self.localization_workflow.separate_audio = self.separate_audio
        self.localization_workflow.subtitle_policy = SUBTITLE_POLICY
        self.localization_workflow.subtitle_protocol = (
            FULL_CONTEXT_SUBTITLE_PROTOCOL
        )
        return self.localization_workflow.localize(
            candidate_id,
            dry_run,
            stage_callback=stage_callback,
            subtitle_translator=subtitle_translator,
            audio_separator=audio_separator,
            resource_manager=resource_manager,
            resource_owner=resource_owner,
            _persist_projection=_persist_projection,
            _allow_audio_rework=_allow_audio_rework,
            _workspace=_workspace,
        )

    def localize_with_engine(
        self,
        candidate_id: str,
        *,
        engine_id: str | None = None,
        profile: str | None = None,
        job_id: str = "",
        stage_callback: StageCallback | None = None,
        subtitle_translator: Any | None = None,
        audio_separator: Any | None = None,
        resource_manager: Any | None = None,
        resource_owner: str = "",
        allow_legacy_engine: bool = False,
    ) -> dict[str, Any]:
        self.localization_workflow.quality_gate_factory = LocalizationQualityGate
        overridden_localize = self.__dict__.get("localize")
        if callable(overridden_localize):
            self.localization_workflow.localize = overridden_localize
        return self.localization_workflow.localize_with_engine(
            candidate_id,
            engine_id=engine_id,
            profile=profile,
            job_id=job_id,
            stage_callback=stage_callback,
            subtitle_translator=subtitle_translator,
            audio_separator=audio_separator,
            resource_manager=resource_manager,
            resource_owner=resource_owner,
            allow_legacy_engine=allow_legacy_engine,
        )

    def localization_default_engine(self) -> str:
        return self.localization_workflow.localization_default_engine()

    def localization_engine_control(self) -> dict[str, Any]:
        return self.localization_workflow.localization_engine_control()

    def set_localization_default_engine(
        self, engine_id: str
    ) -> dict[str, Any]:
        return self.localization_workflow.set_localization_default_engine(
            engine_id
        )

    def run_localization_acceptance(
        self,
        *,
        report_path: str | Path = (
            "work/acceptance/localization-acceptance.json"
        ),
    ) -> dict[str, Any]:
        return self.localization_workflow.run_localization_acceptance(
            report_path=report_path
        )

    def credential_fingerprint(self) -> dict[str, Any]:
        return self.localization_workflow.credential_fingerprint()


    def _localization_engine_configuration(
        self, engine_id: str, profile: str
    ) -> dict[str, Any]:
        return self.localization_workflow._localization_engine_configuration(
            engine_id, profile
        )


    def _transcribe_source_english_audio(
        self,
        source_url: str,
        subtitle_dir: Path,
        *,
        source_language: str = "en",
    ) -> tuple[Path, str]:
        """Compatibility entry point for legacy test and automation clients."""
        self.subtitle_translation.audio_analysis_client = LocalAudioAnalysisClient
        return self.subtitle_translation._transcribe_source_english_audio(
            source_url,
            subtitle_dir,
            source_language=source_language,
        )

    def separate_audio(self, candidate_id: str) -> dict[str, Any]:
        """Compatibility entry point for older automation clients."""
        return self.audio_separation.separate_audio(candidate_id)

    def create_topic_selection_batch(
        self,
        *,
        excluded_source_ids: set[str] | None = None,
        seed: str | None = None,
        resume: bool = False,
        content_source: Any | None = None,
        performance_model: Any | None = None,
    ) -> dict[str, Any]:
        return self.topic_selection.create_batch(
            excluded_source_ids=excluded_source_ids,
            seed=seed,
            resume=resume,
            content_source=content_source,
            performance_model=performance_model,
        )

    def production_campaign_candidates(
        self, campaign_id: str
    ) -> list[dict[str, Any]]:
        return self.production_campaign.production_campaign_candidates(
            campaign_id
        )

    def production_campaign_summary(
        self, campaign_id: str, *, target_count: int | None
    ) -> dict[str, Any]:
        return self.production_campaign.production_campaign_summary(
            campaign_id, target_count=target_count
        )

    def select_production_campaign_candidate(
        self,
        campaign_id: str,
        *,
        round_number: int,
        stage_callback: StageCallback | None = None,
    ) -> dict[str, Any]:
        return self.production_campaign.select_production_campaign_candidate(
            campaign_id,
            round_number=round_number,
            stage_callback=stage_callback,
        )

    def reject_production_campaign_candidate(
        self,
        candidate_id: str,
        *,
        campaign_id: str,
        round_number: int,
        error: Exception,
    ) -> dict[str, Any]:
        return self.production_campaign.reject_production_campaign_candidate(
            candidate_id,
            campaign_id=campaign_id,
            round_number=round_number,
            error=error,
        )

    def fail_production_campaign_candidate(
        self,
        candidate_id: str,
        *,
        campaign_id: str,
        round_number: int,
        error: Exception,
    ) -> dict[str, Any]:
        return self.production_campaign.fail_production_campaign_candidate(
            candidate_id,
            campaign_id=campaign_id,
            round_number=round_number,
            error=error,
        )

    def complete_production_campaign_candidate(
        self,
        candidate_id: str,
        *,
        campaign_id: str,
        round_number: int,
        production: dict[str, Any],
    ) -> dict[str, Any]:
        return self.production_campaign.complete_production_campaign_candidate(
            candidate_id,
            campaign_id=campaign_id,
            round_number=round_number,
            production=production,
        )

    def run_production_campaign(
        self,
        campaign_id: str,
        *,
        target_count: int | None = None,
        job_id: str | None = None,
        stage_callback: StageCallback | None = None,
        publisher: Any | None = None,
        subtitle_translator: Any | None = None,
        audio_separator: Any | None = None,
        intelligence_provider: Any | None = None,
        cover_producer: Any | None = None,
    ) -> dict[str, Any]:
        overridden_selection = self.__dict__.get(
            "create_topic_selection_batch"
        )
        if callable(overridden_selection):
            self.legacy_production.create_topic_selection_batch = (
                overridden_selection
            )
        overridden_production = self.__dict__.get("run_production")
        if callable(overridden_production):
            self.legacy_production.run_production = overridden_production
        return self.legacy_production.run_production_campaign(
            campaign_id,
            target_count=target_count,
            job_id=job_id,
            stage_callback=stage_callback,
            publisher=publisher,
            subtitle_translator=subtitle_translator,
            audio_separator=audio_separator,
            intelligence_provider=intelligence_provider,
            cover_producer=cover_producer,
        )

    def run_production(
        self,
        candidate_id: str,
        *,
        execute_publish: bool | None = None,
        stage_callback: StageCallback | None = None,
        publisher: Any | None = None,
        subtitle_translator: Any | None = None,
        audio_separator: Any | None = None,
        intelligence_provider: Any | None = None,
        cover_producer: Any | None = None,
        resource_manager: Any | None = None,
        resource_owner: str = "",
    ) -> dict[str, Any]:
        for name in (
            "approve",
            "enrich_candidate",
            "localize",
            "prepare",
            "publish",
            "quality_gate",
        ):
            override = self.__dict__.get(name)
            if callable(override):
                setattr(self.legacy_production, name, override)
        return self.legacy_production.run_production(
            candidate_id,
            execute_publish=execute_publish,
            stage_callback=stage_callback,
            publisher=publisher,
            subtitle_translator=subtitle_translator,
            audio_separator=audio_separator,
            intelligence_provider=intelligence_provider,
            cover_producer=cover_producer,
            resource_manager=resource_manager,
            resource_owner=resource_owner,
        )

    def quality_gate(self, candidate_id: str) -> dict[str, Any]:
        return self.localization_quality.evaluate(candidate_id)

    def _localized_publish_title(self, candidate: dict[str, Any]) -> str:
        intelligence = (candidate.get("metadata") or {}).get("intelligence") or {}
        raw_title = str(intelligence.get("chinese_title") or "").strip()
        if not raw_title:
            raise PermissionError(
                "publishing requires a generated Chinese title; refusing to use the source title"
            )
        title = format_bilibili_title(raw_title)
        if not re.search(r"[\u4e00-\u9fff]", title):
            raise PermissionError(
                "publishing requires a generated Chinese title; refusing to use the source title"
            )
        return title

    @staticmethod
    def _localized_title_fingerprint(candidate: dict[str, Any]) -> str:
        intelligence = (candidate.get("metadata") or {}).get("intelligence") or {}
        return str(intelligence.get("chinese_title") or "").strip()

    def _quality_gate_input_hash(
        self,
        candidate_id: str,
        artifacts: dict[str, str],
        required: tuple[str, ...],
    ) -> str:
        return self.localization_quality.input_hash(
            candidate_id, artifacts, required
        )

    def _cached_quality_gate(
        self, candidate_id: str
    ) -> dict[str, Any] | None:
        return self.localization_quality.cached(candidate_id)

    def _cached_localization(
        self, candidate_id: str
    ) -> dict[str, Any] | None:
        return self.localization_quality.cached_localization(candidate_id)

    def _quality_gate_required_artifacts(
        self,
        artifacts: dict[str, str],
    ) -> tuple[str, ...]:
        return self.localization_quality_evidence.required_artifacts(
            artifacts
        )

    def _validate_localization_bypass(
        self, artifacts: dict[str, str]
    ) -> dict[str, Any]:
        return self.localization_quality_evidence.validate_bypass(artifacts)

    def _validate_dubbing_artifacts(
        self, artifacts: dict[str, str]
    ) -> dict[str, Any]:
        return self.localization_quality_evidence.validate_dubbing(artifacts)

    def _validate_voxcpm_artifacts(
        self, artifacts: dict[str, str]
    ) -> dict[str, Any]:
        return self.localization_quality_evidence.validate_dubbing(artifacts)

    def translate_subtitles_once(
        self,
        candidate_id: str,
        *,
        reference_language: str | None = None,
    ) -> dict[str, Any]:
        return self._translate_subtitles_once(
            candidate_id, reference_language=reference_language
        )

    def _translate_subtitles_once(
        self,
        candidate_id: str,
        *,
        reference_language: str | None = None,
    ) -> dict[str, Any]:
        """Compatibility entry point for legacy test and automation clients."""
        self.subtitle_translation._transcribe_source_english_audio = (
            self._transcribe_source_english_audio
        )
        return self.subtitle_translation._translate_subtitles_once(
            candidate_id, reference_language=reference_language
        )

    def _translate_subtitles_in_parallel_semantic_batches(
        self,
        prompt_cues: list[dict[str, Any]],
        *,
        target_locale: str,
        workdir: Path,
        input_hash: str,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Compatibility entry point for legacy regression clients."""
        return (
            self.subtitle_translation
            ._translate_subtitles_in_parallel_semantic_batches(
                prompt_cues,
                target_locale=target_locale,
                workdir=workdir,
                input_hash=input_hash,
            )
        )

    def _cached_subtitle_receipt(
        self,
        receipt_path: Path,
        translated_srt: Path,
        english_cues: list[Any],
        english_sha256: str,
        official_chinese_sha256: str | None,
        target_locale: str,
        input_hash: str,
    ) -> dict[str, Any] | None:
        return self.subtitle_translation._cached_subtitle_receipt(
            receipt_path,
            translated_srt,
            english_cues,
            english_sha256,
            official_chinese_sha256,
            target_locale,
            input_hash,
        )

    def publish(
        self,
        candidate_id: str,
        *,
        execute: bool = False,
        schedule: str | None = None,
        publisher: Any | None = None,
    ) -> dict[str, Any]:
        return self.publication.publish(
            candidate_id,
            execute=execute,
            schedule=schedule,
            publisher=publisher,
        )

    def bind_publication(
        self, candidate_id: str, bvid: str, published_at: str | None = None
    ) -> dict[str, Any]:
        return self.publication.bind(candidate_id, bvid, published_at)

    def capture_publication_metrics(
        self,
        candidate_id: str,
        window: str,
        *,
        metrics_collector: Any | None = None,
    ) -> dict[str, Any]:
        return self.publication.capture_metrics(
            candidate_id,
            window,
            metrics_collector=metrics_collector,
        )

    def monitor_once(
        self,
        *,
        metrics_collector: Any | None = None,
        performance_model: Any | None = None,
    ) -> dict[str, Any]:
        return self.publication.monitor(
            metrics_collector=metrics_collector,
            performance_model=performance_model,
        )

    def record_outcome(
        self, candidate_id: str, views: int, likes: int, comments: int
    ) -> dict[str, Any]:
        return self.publication.record_outcome(
            candidate_id, views, likes, comments
        )

    def train(self, *, performance_model: Any | None = None) -> dict[str, Any]:
        return self.publication.train(performance_model=performance_model)

    def status(self) -> dict[str, Any]:
        candidates = self.store.list_candidates()
        by_state: dict[str, int] = {}
        for candidate in candidates:
            by_state[candidate["state"]] = by_state.get(candidate["state"], 0) + 1
        return {
            "creators": len(self.store.list_creators(enabled_only=False)),
            "candidates": len(candidates),
            "by_state": by_state,
            "prediction_accuracy": self.store.prediction_accuracy(
                self.settings.prediction_success_smape
            ),
            "publishing_enabled": self.settings.publish_enabled,
            "unattended_mode": self.settings.unattended_mode,
            "embedded_worker": self.settings.embedded_worker,
            "topic_selection": {
                "contract": "10-followed-creators-x-2-videos",
                "base_scoring_version": SCORING_VERSION,
                "active_weight_profile": self.strategy_profiles.profile(),
                "recent_batches": self.store.list_selection_batches(limit=5),
                "available_scored_candidates": len(
                    self.store.list_selection_scores(
                        pool_status="available"
                    )
                ),
            },
            "minimax": {
                **self.minimax_status(),
                "subtitle_protocol": FULL_CONTEXT_SUBTITLE_PROTOCOL,
            },
            "cover": {
                "enabled": self.settings.cover_ai_enabled,
                "provider": "minimax+comfyui+local-font",
                "prompt_localization": self.minimax_vision.status(),
                "generation": {
                    **self.comfyui_cover.status(),
                    "renderer": self.typography_renderer.protocol,
                },
            },
            "youtube": self.youtube_status(),
            "audio_tts": self.audio_tts_status(),
            "audio_separator": self.krillin.audio_separator.status(),
            "dedupe_checks": len(self.store.list_dedupe_checks()),
        }

    def _require_approved(self, candidate: dict[str, Any]) -> None:
        self.candidate_approval.require_approved(candidate)

    def _require_unattended_dedupe(
        self, candidate_id: str
    ) -> dict[str, Any]:
        return self.candidate_approval.require_unattended_dedupe(candidate_id)

    def _invalidate_approval(self, candidate_id: str) -> None:
        self.candidate_approval.invalidate(candidate_id)

    @staticmethod
    def _notify_stage(
        callback: StageCallback | None,
        stage: str,
        status: str,
        **payload: Any,
    ) -> None:
        if callback is not None:
            callback(stage, status, payload)

    @staticmethod
    def _plugin_identity(value: Any) -> dict[str, str]:
        if value is None:
            return {}
        descriptor = getattr(value, "descriptor", None)
        if descriptor is None:
            owner = getattr(value, "__self__", None)
            descriptor = getattr(owner, "descriptor", None)
        if descriptor is None:
            return {"implementation": type(value).__qualname__}
        return {
            "plugin_id": str(descriptor.plugin_id),
            "plugin_version": str(descriptor.plugin_version),
        }

    @staticmethod
    def _hash(payload: Any) -> str:
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _file_sha256(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @staticmethod
    def _cached_json_receipt(
        receipt_path: Path, input_hash: str
    ) -> dict[str, Any] | None:
        if not receipt_path.is_file():
            return None
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if receipt.get("input_hash") != input_hash:
            return None
        return receipt
