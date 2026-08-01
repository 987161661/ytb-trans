from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
import subprocess
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from .application.acceptance import UnattendedLocalizationAcceptanceRunner
from .application.localization import LocalizationApplication
from .adapters.audio_separator import AudioSeparationError, STAGE_VERSION
from .adapters.comfyui_cover import ComfyUICoverClient
from .adapters.krillinai import KrillinAIAdapter
from .adapters.minimax import (
    FAST_SUBTITLE_PLANNER_MODEL,
    MiniMaxBatchLengthError,
    MiniMaxClient,
)
from .adapters.pi_topic_editor import PiTopicEditorClient
from .adapters.minimax_vision import MiniMaxVisionClient
from .adapters.social_upload import (
    SocialAutoUploadAdapter,
    format_bilibili_title,
)
from .config import Settings
from .credential_safety import (
    build_credential_guard,
    create_verified_snapshot,
)
from .credentials import (
    get_minimax_key,
    get_youtube_key,
)
from .cover_typography import (
    LocalTypographyRenderer,
    primary_title_replacement,
    request_typography_plan,
)
from .dubbing.contracts import (
    PROTOCOL,
    SEMANTIC_SEGMENTATION_VERSION,
    SOURCE_CONTENT_PLAN_VERSION,
)
from .dedupe import (
    BilibiliSearch,
    candidate_queries,
    classify_candidate_localization,
    match_candidate,
    match_creator,
)
from .discovery import YouTubeDiscovery
from .models import Candidate, CandidateState, Creator, LicenseStatus, utc_now
from .monitor import BilibiliMetrics
from .predictor import EngagementPredictor
from .selection import (
    SCORING_VERSION,
    SUBJECTIVE_AGENT_VERSION,
    combine_score,
    objective_score,
)
from .selection_feedback import SelectionWeightCalibrator
from .preprocess import CoverRenderer, build_description
from .presets import bilibili_identity_hint, creator_presets
from .storage import Store
from .dubbing.contracts import normalize_spoken_text
from .dubbing.spoken_text import (
    MASTER_SCRIPT_SPOKEN_TEXT_PROTOCOL,
    MiniMaxSpeechEquivalenceReviewer,
    MiniMaxSpokenTextPlanner,
    SPOKEN_TEXT_PROTOCOL,
)
from .dubbing.master_script import load_chinese_master_script
from .dubbing.semantic_speech import (
    SEMANTIC_SPEECH_PLAN_PROTOCOL,
    MiniMaxSemanticSpeechPlanner,
)
from .dubbing.voxcpm import (
    VOXCPM_GENERATION_POLICY,
    VOXCPM_MEDIA_BOUNDARY_POLICY,
    VOXCPM_REFERENCE_PROTOCOL,
)
from .dubbing.analysis import LocalAudioAnalysisClient
from .dubbing.subtitles import (
    format_srt,
    is_non_speech_caption,
    parse_srt,
    srt_from_transcription,
    subtitle_overlap_count,
)
from .subtitle_compare import (
    resegment_empty_translations,
    write_comparison_markdown,
    write_translated_srt,
)
from .subtitle_translation import (
    PARALLEL_SEMANTIC_PROTOCOL,
    PARALLEL_SEMANTIC_MAX_BATCH_CUES,
    SEMANTIC_BATCH_SUBTITLE_PROTOCOL,
    adjacent_translation_overlap_violations,
    build_deterministic_semantic_plan,
    build_semantic_batches,
    is_truncated_translation_response,
    split_failed_batch_at_cue_boundaries,
    validate_global_plan,
    write_json_atomic,
)
from .core.localization import LocalizationRequest
from .core.translation import SubtitleTranslationRequest
from .core.plugins import (
    Capability,
    PluginDescriptor,
    PluginHealth,
)
from .plugins.localization.native import NativeLocalizationEngine
from .plugins.localization.quality import LocalizationQualityGate
from .plugins.localization.youdub import (
    YouDubLocalizationEngine,
    YouDubMachineClient,
)
from .plugins.translation_engines import (
    TokenSegmentParallelTranslationEngine,
    WholeTranscriptTranslationEngine,
)
from .runtime.registry import (
    PluginRegistry,
    configuration_fingerprint,
)


AUTHORIZED = {
    LicenseStatus.OWNED.value,
    LicenseStatus.AUTHORIZED.value,
    LicenseStatus.CC_ALLOWED.value,
}
FULL_CONTEXT_SUBTITLE_PROTOCOL = SEMANTIC_BATCH_SUBTITLE_PROTOCOL
WHOLE_TRANSCRIPT_TRANSLATION_ATTEMPTS = 3
SUBTITLE_POLICY = "english-source-minimax-required"
CANDIDATE_INTELLIGENCE_PROTOCOL = (
    "full-source-subtitle-intelligence-v4-guan-click-title-tournament"
)
RADAR_TITLE_TRANSLATION_PROTOCOL = "youtube-radar-title-zh-cn-v1"
StageCallback = Callable[[str, str, dict[str, Any]], None]


class SourceNotLocalizableError(RuntimeError):
    """The source has no dialogue-bearing transcript to localize."""


class _LocalizationEnginePlugin:
    """Expose one engine instance through the generic plugin registry."""

    def __init__(self, engine: Any) -> None:
        self.engine = engine
        descriptor = engine.descriptor
        self._descriptor = PluginDescriptor(
            plugin_id=descriptor.engine_id,
            plugin_version=descriptor.engine_version,
            capabilities=(Capability.VIDEO_LOCALIZATION,),
            profiles=tuple(descriptor.profiles),
            configuration_schema_version=(
                descriptor.configuration_schema_version
            ),
            artifact_schema_versions=dict(
                descriptor.artifact_schema_versions
            ),
        )

    @property
    def descriptor(self) -> PluginDescriptor:
        return self._descriptor

    def health(self) -> PluginHealth:
        return PluginHealth(available=True, status="ready")

    def preflight(self, configuration: dict[str, Any]) -> dict[str, Any]:
        return {
            "ready": True,
            "plugin_id": self._descriptor.plugin_id,
            "plugin_version": self._descriptor.plugin_version,
            "configuration_schema_version": (
                self._descriptor.configuration_schema_version
            ),
            "configuration_keys": tuple(sorted(configuration)),
        }


class TransferService:
    def __init__(
        self, settings: Settings, bilibili_search: BilibiliSearch | None = None
    ):
        self.settings = settings
        self.store = Store(settings.database)
        self.predictor = EngagementPredictor(
            settings.model_path, settings.prediction_min_samples
        )
        self.selection_calibrator = SelectionWeightCalibrator(
            settings.selection_model_path,
            settings.selection_feedback_min_samples,
        )
        self.discovery = YouTubeDiscovery(
            settings.youtube_api_key,
            settings.youtube_region,
            settings.youtube_language,
            settings.youtube_max_results,
            settings.youtube_radar_lookback_days,
        )
        self.cover = CoverRenderer(
            settings.cover_width,
            settings.cover_height,
            settings.cover_brand,
            settings.cover_accent,
            settings.network_https_proxy,
        )
        self.comfyui_cover = ComfyUICoverClient(
            base_url=settings.cover_comfyui_url,
            timeout_seconds=settings.cover_comfyui_timeout_seconds,
            unet=settings.cover_comfyui_unet,
            clip=settings.cover_comfyui_clip,
            vae=settings.cover_comfyui_vae,
            steps=settings.cover_comfyui_steps,
        )
        self.typography_renderer = LocalTypographyRenderer()
        self.krillin = KrillinAIAdapter(settings)
        self.publisher = SocialAutoUploadAdapter(settings)
        self.metrics = BilibiliMetrics()
        self.minimax = MiniMaxClient(
            api_key=settings.minimax_api_key,
            region=settings.minimax_region,
            model=settings.minimax_model,
            timeout_seconds=settings.minimax_timeout_seconds,
            https_proxy=settings.network_https_proxy,
            max_transient_attempts=settings.minimax_max_transient_attempts,
        )
        self.subtitle_translation_engines = {
            "whole-transcript": WholeTranscriptTranslationEngine(
                self.minimax
            ),
            "token-segment-parallel": (
                TokenSegmentParallelTranslationEngine(
                    self.minimax,
                    batch_tokens=(
                        settings.subtitle_translation_batch_tokens
                    ),
                    max_parallel=(
                        settings.subtitle_translation_max_parallel
                    ),
                )
            ),
        }
        self.topic_editor = PiTopicEditorClient(
            api_key=settings.minimax_api_key,
            region=settings.minimax_region,
            model=settings.minimax_model,
            node_command=settings.selection_pi_node_command,
            script=settings.selection_pi_script,
            timeout_seconds=settings.selection_pi_timeout_seconds,
        )
        self.krillin.dubbing_v2.speech_equivalence_reviewer = (
            MiniMaxSpeechEquivalenceReviewer(self.minimax)
        )
        self.krillin.voxcpm_dubbing.spoken_text_planner = (
            MiniMaxSpokenTextPlanner(self.minimax)
        )
        self.krillin.voxcpm_dubbing.semantic_speech_planner = (
            MiniMaxSemanticSpeechPlanner(self.minimax)
        )
        self.krillin.voxcpm_dubbing.speech_equivalence_reviewer = (
            MiniMaxSpeechEquivalenceReviewer(self.minimax)
        )
        self.minimax_vision = MiniMaxVisionClient(
            api_key=settings.minimax_api_key,
            region=settings.minimax_region,
            command=settings.minimax_vision_command,
            package=settings.minimax_vision_package,
            timeout_seconds=settings.minimax_vision_timeout_seconds,
            https_proxy=settings.network_https_proxy,
        )
        self.bilibili_search = bilibili_search or BilibiliSearch(
            timeout_seconds=settings.dedupe_timeout_seconds,
            max_results=settings.dedupe_max_results,
        )

    def initialize(self) -> None:
        self.store.initialize()
        self.settings.work_dir.mkdir(parents=True, exist_ok=True)
        self._migrate_followed_creator_authorization_policy()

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
        creator_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"youtube-channel:{channel_id or source_url}",
            )
        )
        try:
            existing = self.store.get_creator(creator_id)
        except KeyError:
            existing = {}
        normalized_status = (
            license_status if license_status in AUTHORIZED else "authorized"
        )
        normalized_ref = authorization_ref.strip() or self._watchlist_authorization_ref(
            creator_id
        )
        metadata = dict(existing.get("metadata") or {})
        statistics = {
            "subscriber_count": max(0, int(subscriber_count or 0)),
            "subscriber_count_hidden": bool(subscriber_count_hidden),
        }
        if subscriber_count is None and channel_id:
            try:
                statistics.update(self.discovery.creator_statistics(channel_id))
            except Exception as exc:
                metadata["statistics_error"] = (
                    f"{type(exc).__name__}: {exc}"[-1000:]
                )
        metadata.update(statistics)
        metadata["statistics_updated_at"] = utc_now()
        metadata["authorization_policy"] = {
            "explicitly_unauthorized": False,
            "source": "watchlist_entry_implies_authorization",
            "changed_at": utc_now(),
        }
        creator = Creator(
            id=creator_id,
            name=name,
            source_url=source_url,
            channel_id=channel_id,
            enabled=bool(existing.get("enabled", True)),
            topics=topics or [],
            license_status=LicenseStatus(normalized_status),
            authorization_ref=normalized_ref,
            metadata=metadata,
            created_at=str(existing.get("created_at") or utc_now()),
        )
        self.store.upsert_creator(creator)
        return creator.to_dict()

    @staticmethod
    def _watchlist_authorization_ref(creator_id: str) -> str:
        return (
            f"user-confirmed://watchlist-entry/{creator_id}/"
            f"{uuid.uuid4().hex}"
        )

    def _migrate_followed_creator_authorization_policy(self) -> None:
        for creator in self.store.list_creators(enabled_only=False):
            policy = (creator.get("metadata") or {}).get(
                "authorization_policy", {}
            )
            if (
                policy.get("explicitly_unauthorized")
                or (
                    creator.get("license_status") in AUTHORIZED
                    and creator.get("authorization_ref")
                )
            ):
                continue
            self.set_creator_authorization(
                creator["id"],
                authorized=True,
                source="watchlist_policy_migration",
            )

    def set_creator_authorization(
        self,
        creator_id: str,
        *,
        authorized: bool,
        source: str = "dashboard",
    ) -> dict[str, Any]:
        creator = self.store.get_creator(creator_id)
        metadata = dict(creator.get("metadata") or {})
        previous_policy = dict(metadata.get("authorization_policy") or {})
        if authorized:
            authorization_ref = (
                previous_policy.get("previous_authorization_ref")
                or creator.get("authorization_ref")
                or self._watchlist_authorization_ref(creator_id)
            )
            license_status = LicenseStatus.AUTHORIZED.value
        else:
            authorization_ref = ""
            license_status = LicenseStatus.UNKNOWN.value
        metadata["authorization_policy"] = {
            **previous_policy,
            "explicitly_unauthorized": not authorized,
            "source": source,
            "changed_at": utc_now(),
            "previous_authorization_ref": (
                creator.get("authorization_ref")
                or previous_policy.get("previous_authorization_ref", "")
            ),
        }
        updated_creator = self.store.update_creator(
            creator_id,
            license_status=license_status,
            authorization_ref=authorization_ref,
            metadata=metadata,
        )

        candidate_ids: set[str] = set()
        for candidate in self.store.list_candidates():
            if candidate.get("creator_id") != creator_id:
                continue
            self.store.update_candidate(
                candidate["id"],
                license_status=license_status,
                authorization_ref=authorization_ref,
            )
            candidate_ids.add(candidate["id"])

        selection_scores_updated = 0
        for score in self.store.list_selection_scores():
            if score["candidate_id"] not in candidate_ids:
                continue
            payload = dict(score.get("payload") or {})
            payload["authorization_eligible"] = authorized
            self.store.save_selection_score(
                candidate_id=score["candidate_id"],
                scoring_version=score["scoring_version"],
                batch_id=score["batch_id"],
                total_score=float(score["total_score"]),
                pool_status=score["pool_status"],
                payload=payload,
            )
            selection_scores_updated += 1

        selection_batches_updated = 0
        for batch in self.store.list_selection_batches(limit=500):
            if (
                batch.get("selected_candidate_id") not in candidate_ids
                or batch.get("status")
                not in {"awaiting_authorization", "ready_for_production"}
            ):
                continue
            payload = dict(batch.get("payload") or {})
            payload["production_ready"] = authorized
            self.store.update_selection_batch(
                batch["id"],
                status=(
                    "ready_for_production"
                    if authorized
                    else "awaiting_authorization"
                ),
                selected_candidate_id=batch["selected_candidate_id"],
                payload=payload,
            )
            selection_batches_updated += 1
        return {
            **updated_creator,
            "candidates_updated": len(candidate_ids),
            "selection_scores_updated": selection_scores_updated,
            "selection_batches_updated": selection_batches_updated,
        }

    def _auto_follow_selected_creator(
        self,
        candidate: dict[str, Any],
        *,
        batch_id: str,
    ) -> dict[str, Any]:
        """Follow a winning exploration channel without granting content rights."""
        candidate_metadata = dict(candidate.get("metadata") or {})
        channel_id = str(
            candidate_metadata.get("channel_id")
            or candidate.get("creator_id")
            or ""
        ).strip()
        if not channel_id:
            raise RuntimeError(
                "winning related-topic candidate has no YouTube channel id"
            )
        creator_id = str(
            uuid.uuid5(uuid.NAMESPACE_URL, f"youtube-channel:{channel_id}")
        )
        try:
            existing = self.store.get_creator(creator_id)
        except KeyError:
            existing = {}
        creator_metadata = dict(existing.get("metadata") or {})
        existing_authorized = bool(
            existing.get("license_status") in AUTHORIZED
            and existing.get("authorization_ref")
        )
        authorization_policy = (
            dict(creator_metadata.get("authorization_policy") or {})
            if existing_authorized
            else {
                "explicitly_unauthorized": True,
                "source": "automatic_related_topic_winner_follow",
                "changed_at": utc_now(),
            }
        )
        creator_metadata.update(
            {
                "subscriber_count": int(
                    candidate_metadata.get("creator_subscriber_count") or 0
                ),
                "subscriber_count_hidden": bool(
                    candidate_metadata.get(
                        "creator_subscriber_count_hidden"
                    )
                ),
                "channel_view_count": int(
                    candidate_metadata.get("creator_channel_view_count") or 0
                ),
                "channel_video_count": int(
                    candidate_metadata.get("creator_channel_video_count") or 0
                ),
                "statistics_updated_at": utc_now(),
                "authorization_policy": authorization_policy,
                "auto_follow": {
                    "batch_id": batch_id,
                    "candidate_id": candidate["id"],
                    "source": "topic_selection_winner",
                    "followed_at": utc_now(),
                },
            }
        )
        channel_url = str(
            candidate_metadata.get("channel_url")
            or f"https://www.youtube.com/channel/{channel_id}/videos"
        )
        creator = Creator(
            id=creator_id,
            name=str(candidate.get("creator_name") or channel_id),
            source_url=channel_url,
            channel_id=channel_id,
            enabled=True,
            license_status=(
                LicenseStatus(str(existing["license_status"]))
                if existing_authorized
                else LicenseStatus.UNKNOWN
            ),
            authorization_ref=(
                str(existing.get("authorization_ref") or "")
                if existing_authorized
                else ""
            ),
            topics=[str(candidate.get("topic") or "").strip()]
            if str(candidate.get("topic") or "").strip()
            else [],
            metadata=creator_metadata,
            created_at=str(existing.get("created_at") or utc_now()),
        )
        self.store.upsert_creator(creator)
        candidate_metadata["auto_followed_creator"] = {
            "creator_id": creator_id,
            "batch_id": batch_id,
            "followed_at": utc_now(),
            "authorization_granted": existing_authorized,
        }
        self.store.update_candidate(
            candidate["id"],
            creator_id=creator_id,
            license_status=creator.license_status.value,
            authorization_ref=creator.authorization_ref,
            metadata=candidate_metadata,
        )
        return creator.to_dict()

    def refresh_creator_statistics(
        self, creator_id: str | None = None
    ) -> dict[str, Any]:
        creators = (
            [self.store.get_creator(creator_id)]
            if creator_id
            else self.store.list_creators(enabled_only=False)
        )
        updated: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        for creator in creators:
            channel_id = str(creator.get("channel_id") or "")
            if not channel_id:
                errors.append(
                    {
                        "creator_id": creator["id"],
                        "name": creator["name"],
                        "error": "YouTube channel_id is missing",
                    }
                )
                continue
            try:
                statistics = self.discovery.creator_statistics(channel_id)
                if not statistics:
                    raise RuntimeError("YouTube channel statistics unavailable")
                metadata = dict(creator.get("metadata") or {})
                metadata.update(statistics)
                metadata["statistics_updated_at"] = utc_now()
                metadata.pop("statistics_error", None)
                updated.append(
                    self.store.update_creator(
                        creator["id"], metadata=metadata
                    )
                )
            except Exception as exc:
                errors.append(
                    {
                        "creator_id": creator["id"],
                        "name": creator["name"],
                        "error": f"{type(exc).__name__}: {exc}"[-1000:],
                    }
                )
        return {"updated": updated, "errors": errors}

    def _persist_creator_statistics_from_candidates(
        self,
        creator: dict[str, Any],
        candidates: list[Candidate],
    ) -> None:
        if not candidates:
            return
        candidate_metadata = candidates[0].metadata or {}
        keys = (
            "creator_subscriber_count",
            "creator_subscriber_count_hidden",
            "creator_channel_view_count",
            "creator_channel_video_count",
        )
        if not any(key in candidate_metadata for key in keys):
            return
        metadata = dict(creator.get("metadata") or {})
        mapping = {
            "creator_subscriber_count": "subscriber_count",
            "creator_subscriber_count_hidden": "subscriber_count_hidden",
            "creator_channel_view_count": "channel_view_count",
            "creator_channel_video_count": "channel_video_count",
        }
        for source, target in mapping.items():
            if source in candidate_metadata:
                metadata[target] = candidate_metadata[source]
        metadata["statistics_updated_at"] = utc_now()
        self.store.update_creator(creator["id"], metadata=metadata)

    def seed_creator_presets(self) -> dict[str, Any]:
        installed = []
        excluded = []
        for preset in creator_presets():
            creator = self.add_creator(
                preset["name"],
                preset["source_url"],
                preset["channel_id"],
                preset["topics"],
                preset["license_status"],
                preset["authorization_ref"],
            )
            identity = bilibili_identity_hint(creator)
            if identity:
                metadata = dict(creator.get("metadata", {}))
                metadata["bilibili_identity"] = identity
                metadata["dedupe_status"] = "official_account_confirmed"
                creator = self.store.update_creator(
                    creator["id"], enabled=False, metadata=metadata
                )
                excluded.append(
                    {
                        "creator_id": creator["id"],
                        "name": creator["name"],
                        "reason": "official_bilibili_account_confirmed",
                        "bilibili_mid": identity["mid"],
                    }
                )
            installed.append(creator)
        return {
            "installed": len(installed),
            "creators": installed,
            "excluded": excluded,
            "notice": (
                "All creators entering the watchlist are authorized by policy; "
                "authorization can be revoked explicitly from the dashboard."
            ),
        }

    def discover_followed(
        self,
        limit_per_creator: int | None = None,
        *,
        creator_ids: set[str] | None = None,
        performance_model: Any | None = None,
    ) -> dict[str, Any]:
        inserted = 0
        candidate_ids: list[str] = []
        errors: list[dict[str, str]] = []
        for creator in self.store.list_creators():
            if creator_ids is not None and creator["id"] not in creator_ids:
                continue
            try:
                candidates = self.discovery.discover_creator(creator)
                self._persist_creator_statistics_from_candidates(
                    creator, candidates
                )
                if limit_per_creator is not None:
                    candidates = candidates[: max(1, limit_per_creator)]
                for candidate in candidates:
                    self.store.upsert_candidate(candidate)
                    self.predict_candidate(
                        candidate.id,
                        performance_model=performance_model,
                    )
                    inserted += 1
                    candidate_ids.append(candidate.id)
            except Exception as exc:
                errors.append({"creator": creator["name"], "error": str(exc)})
        return {
            "discovered": inserted,
            "candidate_ids": list(dict.fromkeys(candidate_ids)),
            "errors": errors,
        }

    def discover_topic(
        self,
        topic: str,
        limit: int | None = None,
        *,
        performance_model: Any | None = None,
    ) -> dict[str, Any]:
        candidates = self.discovery.discover_topic(topic)
        if limit is not None:
            candidates = sorted(
                candidates, key=lambda item: item.views, reverse=True
            )[: max(1, limit)]
        for candidate in candidates:
            self.store.upsert_candidate(candidate)
            self.predict_candidate(
                candidate.id,
                performance_model=performance_model,
            )
        return {
            "topic": topic,
            "discovered": len(candidates),
            "candidate_ids": [candidate.id for candidate in candidates],
        }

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
        candidates = self.discovery.discover_related_topics(
            topics,
            limit=limit,
            seed=seed,
            max_topic_queries=max_topic_queries,
            excluded_source_ids=excluded_source_ids,
            excluded_channel_ids=excluded_channel_ids,
        )
        for candidate in candidates:
            self.store.upsert_candidate(candidate)
            self.predict_candidate(
                candidate.id,
                performance_model=performance_model,
            )
        return {
            "topics": list(
                dict.fromkeys(value.strip() for value in topics if value.strip())
            ),
            "seed": seed,
            "discovered": len(candidates),
            "candidate_ids": [candidate.id for candidate in candidates],
        }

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
        normalized = list(
            dict.fromkeys(
                category.strip() for category in categories if category.strip()
            )
        )
        if not normalized and not include_followed:
            raise ValueError("at least one YouTube category or followed creators is required")
        sources: list[dict[str, Any]] = []
        candidate_ids: list[str] = []
        creator_dedupe: list[dict[str, Any]] = []
        source = content_source
        detect_creator = (
            duplicate_detector.check_creator_duplicate
            if duplicate_detector is not None
            else self.check_creator_duplicate
        )
        detect_candidate = (
            duplicate_detector.check_candidate_duplicate
            if duplicate_detector is not None
            else self.check_candidate_duplicate
        )
        if include_followed:
            if dedupe:
                for creator in self.store.list_creators():
                    creator_dedupe.append(
                        dict(detect_creator(creator["id"]))
                    )
            followed = dict(
                source.discover_followed(
                    self.settings.youtube_radar_per_source_limit,
                    performance_model=performance_model,
                )
                if source is not None
                else self.discover_followed(
                    self.settings.youtube_radar_per_source_limit,
                    performance_model=performance_model,
                )
            )
            sources.append({"source": "followed_creators", **followed})
            candidate_ids.extend(followed["candidate_ids"])
        for category in normalized:
            result = dict(
                source.discover_topic(
                    category,
                    self.settings.youtube_radar_per_source_limit,
                    performance_model=performance_model,
                )
                if source is not None
                else self.discover_topic(
                    category,
                    self.settings.youtube_radar_per_source_limit,
                    performance_model=performance_model,
                )
            )
            sources.append({"source": "popular_category", **result})
            candidate_ids.extend(result["candidate_ids"])
        unique_ids = list(dict.fromkeys(candidate_ids))
        dedupe_results = []
        if dedupe:
            for candidate_id in unique_ids:
                result = dict(detect_candidate(candidate_id))
                dedupe_results.append(
                    {
                        "candidate_id": candidate_id,
                        "status": result["status"],
                        "confidence": result.get("confidence", 0),
                        "action": result.get("action", "none"),
                    }
                )
        title_translation = self.translate_radar_titles(
            unique_ids,
            translator=title_translator,
        )
        return {
            "categories": normalized,
            "include_followed": include_followed,
            "dedupe_enabled": dedupe,
            "discovered": len(unique_ids),
            "candidate_ids": unique_ids,
            "sources": sources,
            "creator_dedupe": creator_dedupe,
            "dedupe": dedupe_results,
            "title_translation": title_translation,
        }

    def generate_radar_title_translations(
        self,
        items: list[dict[str, str]],
    ) -> dict[str, str]:
        """Translate YouTube titles for radar display without changing source titles."""
        normalized = [
            {
                "id": str(item.get("id") or "").strip(),
                "source_title": str(item.get("source_title") or "").strip(),
            }
            for item in items
        ]
        if not normalized:
            return {}
        if any(not item["id"] or not item["source_title"] for item in normalized):
            raise ValueError("radar title translation requires id and source_title")
        expected_ids = [item["id"] for item in normalized]
        if len(set(expected_ids)) != len(expected_ids):
            raise ValueError("radar title translation ids must be unique")
        payload, _raw = self.minimax.generate_json_candidate(
            system=(
                "You translate YouTube video titles into concise, natural Simplified "
                "Chinese for a discovery interface. Preserve the exact meaning, names, "
                "numbers, uncertainty, and tone. Do not add facts, clickbait, commentary, "
                "or localization strategy. Return strict JSON only."
            ),
            prompt=json.dumps(
                {
                    "task": "Translate every source_title into Simplified Chinese.",
                    "output_schema": {
                        "translations": [
                            {"id": "same input id", "title_zh": "non-empty Chinese title"}
                        ]
                    },
                    "requirements": [
                        "Return exactly one translation for every input id.",
                        "Keep the input ids unchanged and in the same order.",
                        "Do not include the original title unless it is a proper name.",
                    ],
                    "items": normalized,
                },
                ensure_ascii=False,
            ),
            max_completion_tokens=max(4096, min(8192, len(normalized) * 160)),
            temperature=0.1,
        )
        translations = payload.get("translations")
        if not isinstance(translations, list):
            raise RuntimeError("MiniMax radar title translation omitted translations")
        output: dict[str, str] = {}
        observed_ids: list[str] = []
        for item in translations:
            if not isinstance(item, dict):
                raise RuntimeError("MiniMax radar title translation item must be an object")
            candidate_id = str(item.get("id") or "").strip()
            title_zh = str(item.get("title_zh") or "").strip()
            if candidate_id in output:
                raise RuntimeError("MiniMax radar title translation repeated an id")
            if not title_zh or len(title_zh) > 240:
                raise RuntimeError("MiniMax radar title translation produced an invalid title")
            observed_ids.append(candidate_id)
            output[candidate_id] = title_zh
        if observed_ids != expected_ids:
            raise RuntimeError(
                "MiniMax radar title translation ids do not match the requested order"
            )
        return output

    def translate_radar_titles(
        self,
        candidate_ids: list[str],
        *,
        translator: Callable[[list[dict[str, str]]], Any] | None = None,
    ) -> dict[str, Any]:
        """Persist display-only Chinese radar titles with versioned cache receipts."""
        unique_ids = list(dict.fromkeys(str(value) for value in candidate_ids if value))
        pending: list[tuple[dict[str, Any], str]] = []
        cache_hits = 0
        for candidate_id in unique_ids:
            candidate = self.store.get_candidate(candidate_id)
            source_title = str(candidate.get("title") or "").strip()
            source_hash = hashlib.sha256(source_title.encode("utf-8")).hexdigest()
            receipt = dict(
                (candidate.get("metadata") or {}).get("radar_title_translation")
                or {}
            )
            if (
                receipt.get("status") == "complete"
                and receipt.get("protocol") == RADAR_TITLE_TRANSLATION_PROTOCOL
                and receipt.get("source_title_hash") == source_hash
                and str(receipt.get("title_zh") or "").strip()
            ):
                cache_hits += 1
                continue
            pending.append((candidate, source_hash))
        if not pending:
            return {
                "protocol": RADAR_TITLE_TRANSLATION_PROTOCOL,
                "requested": len(unique_ids),
                "translated": 0,
                "cache_hits": cache_hits,
            }

        translate = translator or self.generate_radar_title_translations
        translated_count = 0
        batch_size = 8
        for offset in range(0, len(pending), batch_size):
            batch = pending[offset : offset + batch_size]
            inputs = [
                {"id": candidate["id"], "source_title": candidate["title"]}
                for candidate, _source_hash in batch
            ]
            try:
                translated = dict(translate(inputs))
                expected = [item["id"] for item in inputs]
                if list(translated) != expected:
                    raise RuntimeError(
                        "radar title translator did not return every id in request order"
                    )
                if any(not str(translated[item]).strip() for item in expected):
                    raise RuntimeError(
                        "radar title translator returned an empty title"
                    )
            except Exception as exc:
                failed_at = utc_now()
                error = f"{type(exc).__name__}: {exc}"[:500]
                for candidate, source_hash in batch:
                    metadata = dict(candidate.get("metadata") or {})
                    metadata["radar_title_translation"] = {
                        "status": "failed",
                        "protocol": RADAR_TITLE_TRANSLATION_PROTOCOL,
                        "source_title_hash": source_hash,
                        "model": self.settings.minimax_model,
                        "failed_at": failed_at,
                        "error": error,
                    }
                    self.store.update_candidate(
                        candidate["id"], metadata=metadata
                    )
                raise

            translated_at = utc_now()
            for candidate, source_hash in batch:
                metadata = dict(candidate.get("metadata") or {})
                metadata["radar_title_translation"] = {
                    "status": "complete",
                    "protocol": RADAR_TITLE_TRANSLATION_PROTOCOL,
                    "source_title_hash": source_hash,
                    "title_zh": str(translated[candidate["id"]]).strip(),
                    "model": self.settings.minimax_model,
                    "translated_at": translated_at,
                    "display_scope": "youtube_radar_only",
                }
                self.store.update_candidate(
                    candidate["id"], metadata=metadata
                )
                translated_count += 1
        return {
            "protocol": RADAR_TITLE_TRANSLATION_PROTOCOL,
            "requested": len(unique_ids),
            "translated": translated_count,
            "cache_hits": cache_hits,
        }

    def ingest(self, candidate: Candidate) -> dict[str, Any]:
        self.store.upsert_candidate(candidate)
        return self.predict_candidate(candidate.id)

    def add_candidate_to_queue(
        self,
        candidate_id: str,
        *,
        source: str = "youtube_radar",
    ) -> dict[str, Any]:
        candidate = self.store.get_candidate(candidate_id)
        if candidate.get("state") in {
            CandidateState.REJECTED.value,
            CandidateState.PUBLISHED.value,
            CandidateState.FAILED.value,
        }:
            raise ValueError(
                "terminal candidate cannot be added to the production queue"
            )
        metadata = dict(candidate.get("metadata") or {})
        existing = dict(metadata.get("candidate_queue") or {})
        if not existing.get("added_at"):
            metadata["candidate_queue"] = {
                "source": source,
                "added_at": utc_now(),
            }
            candidate = self.store.update_candidate(
                candidate_id,
                metadata=metadata,
            )
        return {
            "candidate_id": candidate_id,
            "queued": True,
            "already_queued": bool(existing.get("added_at")),
            "candidate": candidate,
        }

    def follow_candidate_creator(
        self,
        candidate_id: str,
        *,
        authorize: bool = True,
        source: str = "youtube_radar",
    ) -> dict[str, Any]:
        candidate = self.store.get_candidate(candidate_id)
        metadata = dict(candidate.get("metadata") or {})
        channel_id = str(
            metadata.get("channel_id")
            or candidate.get("creator_id")
            or ""
        ).strip()
        if not channel_id:
            raise ValueError("candidate has no YouTube channel id")
        channel_url = str(
            metadata.get("channel_url")
            or f"https://www.youtube.com/channel/{channel_id}/videos"
        )
        topic = str(candidate.get("topic") or "").strip()
        topics = [] if topic in {"", "followed"} else [topic]
        creator = self.add_creator(
            str(candidate.get("creator_name") or channel_id),
            channel_url,
            channel_id,
            topics,
            "authorized" if authorize else "unknown",
            "",
            subscriber_count=int(
                metadata.get("creator_subscriber_count") or 0
            ),
            subscriber_count_hidden=bool(
                metadata.get("creator_subscriber_count_hidden")
            ),
        )
        creator_metadata = dict(creator.get("metadata") or {})
        creator_metadata["radar_follow"] = {
            "candidate_id": candidate_id,
            "source": source,
            "followed_at": utc_now(),
            "authorization_granted": authorize,
        }
        creator = self.store.update_creator(
            creator["id"],
            enabled=True,
            metadata=creator_metadata,
        )
        if not authorize:
            creator = self.set_creator_authorization(
                creator["id"],
                authorized=False,
                source=source,
            )

        updated_candidates = 0
        for item in self.store.list_candidates():
            item_metadata = dict(item.get("metadata") or {})
            item_channel_id = str(
                item_metadata.get("channel_id")
                or item.get("creator_id")
                or ""
            ).strip()
            if item_channel_id != channel_id:
                continue
            item_metadata["followed_creator"] = {
                "creator_id": creator["id"],
                "source": source,
                "followed_at": utc_now(),
            }
            self.store.update_candidate(
                item["id"],
                creator_id=creator["id"],
                license_status=creator["license_status"],
                authorization_ref=creator["authorization_ref"],
                metadata=item_metadata,
            )
            updated_candidates += 1
        return {
            "candidate_id": candidate_id,
            "creator": creator,
            "followed": True,
            "authorization_granted": authorize,
            "candidates_updated": updated_candidates,
        }

    def check_creator_duplicate(self, creator_id: str) -> dict[str, Any]:
        creator = self._resolve_creator(creator_id)
        creator_id = creator["id"]
        try:
            try:
                users = self.bilibili_search.search_users(creator["name"])
                lookup_mode = "user_search"
            except Exception as user_error:
                # Bilibili's user-search route is intermittently more fragile than
                # video search. An exact uploader identity in video results is a
                # useful, independently retried fallback.
                videos = self.bilibili_search.search_videos(creator["name"])
                users_by_mid: dict[str, dict[str, Any]] = {}
                for video in videos:
                    mid = str(video.get("mid") or "")
                    author = str(video.get("author") or "")
                    if mid and author:
                        entry = users_by_mid.setdefault(
                            mid,
                            {
                                "mid": mid,
                                "uname": author,
                                "usign": "",
                                "official_verify": {},
                                "fans": 0,
                                "identity_evidence_count": 0,
                            },
                        )
                        entry["identity_evidence_count"] += 1
                if not users_by_mid:
                    raise RuntimeError(
                        f"user search failed and video fallback found no uploader: "
                        f"{user_error}"
                    ) from user_error
                users = list(users_by_mid.values())
                lookup_mode = "video_uploader_fallback"
            result = match_creator(creator, users)
            result["lookup_mode"] = lookup_mode
        except Exception as exc:
            hint = bilibili_identity_hint(creator)
            if hint:
                result = match_creator(
                    creator,
                    [
                        {
                            "mid": hint["mid"],
                            "uname": hint["name"],
                            "usign": "",
                            "official_verify": {
                                "desc": hint["official_verification"]
                            },
                            "fans": 0,
                        }
                    ],
                )
                result.update(
                    {
                        "lookup_mode": "verified_identity_registry_fallback",
                        "provider": "curated_identity_registry",
                        "live_search_error": str(exc),
                        "evidence_url": hint["evidence_url"],
                        "identity_verified_at": hint["verified_at"],
                    }
                )
            else:
                result = {
                    "entity_type": "creator",
                    "entity_id": creator_id,
                    "status": "error",
                    "confidence": 0.0,
                    "rule": "provider_error",
                    "matches": [],
                    "checked_at": utc_now(),
                    "provider": "bilibili_web_search",
                    "error": str(exc),
                }
        result["action"] = "none"
        metadata = dict(creator.get("metadata") or {})
        metadata["dedupe"] = result
        if result["status"] == "duplicate":
            result["action"] = "creator_disabled"
            self.store.update_creator(creator_id, enabled=False, metadata=metadata)
            rejected = 0
            for candidate in self.store.list_candidates():
                if (
                    candidate["creator_id"] == creator_id
                    and candidate["state"]
                    not in {
                        CandidateState.PUBLISHED.value,
                        CandidateState.REJECTED.value,
                    }
                ):
                    candidate_metadata = dict(candidate.get("metadata") or {})
                    candidate_metadata["dedupe"] = {
                        **result,
                        "entity_type": "candidate",
                        "entity_id": candidate["id"],
                        "rule": "creator_has_bilibili_account",
                        "action": "candidate_rejected",
                    }
                    self.store.update_candidate(
                        candidate["id"],
                        state=CandidateState.REJECTED.value,
                        metadata=candidate_metadata,
                    )
                    rejected += 1
            result["affected_candidates"] = rejected
        else:
            self.store.update_creator(creator_id, metadata=metadata)
        self.store.add_dedupe_check(result)
        return result

    def check_candidate_duplicate(self, candidate_id: str) -> dict[str, Any]:
        candidate = self.store.get_candidate(candidate_id)
        queries = candidate_queries(candidate)
        results_by_id: dict[str, dict[str, Any]] = {}
        try:
            for query in queries:
                for item in self.bilibili_search.search_videos(query):
                    key = str(item.get("bvid") or item.get("aid") or repr(item))
                    results_by_id[key] = item
            result = match_candidate(candidate, list(results_by_id.values()), queries)
        except Exception as exc:
            previous = next(
                (
                    check
                    for check in self.store.list_dedupe_checks(
                        "candidate", candidate_id
                    )
                    if check.get("status") != "error" and check.get("matches")
                ),
                None,
            )
            if previous:
                result = classify_candidate_localization(dict(previous))
                result.update(
                    {
                        "checked_at": utc_now(),
                        "provider": "cached_bilibili_evidence",
                        "live_search_error": str(exc),
                    }
                )
            else:
                result = {
                    "entity_type": "candidate",
                    "entity_id": candidate_id,
                    "status": "error",
                    "confidence": 0.0,
                    "rule": "provider_error",
                    "queries": queries,
                    "matches": [],
                    "checked_at": utc_now(),
                    "provider": "bilibili_web_search",
                    "error": str(exc),
                }
        result["action"] = "none"
        metadata = dict(candidate.get("metadata") or {})
        metadata["dedupe"] = result
        metadata["selection_priority"] = result.get("priority", 0)
        if result["status"] == "duplicate":
            result["action"] = "candidate_rejected"
            self.store.update_candidate(
                candidate_id,
                state=CandidateState.REJECTED.value,
                metadata=metadata,
            )
        elif result["status"] == "localization_opportunity":
            result["action"] = "candidate_priority_2"
            next_state = candidate["state"]
            prior_dedupe = (candidate.get("metadata") or {}).get("dedupe") or {}
            historically_rejected_by_video_dedupe = any(
                check.get("action") == "candidate_rejected"
                for check in self.store.list_dedupe_checks(
                    "candidate", candidate_id
                )
            )
            if (
                next_state == CandidateState.REJECTED.value
                and (
                    (
                        prior_dedupe.get("action") == "candidate_rejected"
                        and prior_dedupe.get("entity_type") == "candidate"
                    )
                    or historically_rejected_by_video_dedupe
                )
            ):
                next_state = CandidateState.PREDICTED.value
            self.store.update_candidate(
                candidate_id, state=next_state, metadata=metadata
            )
        else:
            self.store.update_candidate(candidate_id, metadata=metadata)
        self.store.add_dedupe_check(result)
        return result

    def dedupe_all(self) -> dict[str, Any]:
        results: list[dict[str, Any]] = []
        for creator in self.store.list_creators():
            results.append(self.check_creator_duplicate(creator["id"]))
        for candidate in self.store.list_candidates():
            if candidate["state"] in {
                CandidateState.PUBLISHED.value,
                CandidateState.REJECTED.value,
                CandidateState.FAILED.value,
            }:
                continue
            try:
                creator = self.store.get_creator(candidate["creator_id"])
            except KeyError:
                creator = None
            if creator is not None and not creator.get("enabled", True):
                continue
            results.append(self.check_candidate_duplicate(candidate["id"]))
        counts: dict[str, int] = {}
        for result in results:
            counts[result["status"]] = counts.get(result["status"], 0) + 1
        return {"checked": len(results), "by_status": counts, "results": results}

    def _resolve_creator(self, reference: str) -> dict[str, Any]:
        try:
            return self.store.get_creator(reference)
        except KeyError:
            pass

        def canonical(value: str) -> str:
            value = value.strip().casefold().rstrip("/")
            if value.endswith("/videos"):
                value = value[:-7].rstrip("/")
            return value

        wanted = canonical(reference)
        for creator in self.store.list_creators(enabled_only=False):
            values = {
                canonical(str(creator.get("source_url") or "")),
                canonical(str(creator.get("channel_id") or "")),
                canonical(str(creator.get("name") or "")),
            }
            if wanted in values:
                return creator
        raise KeyError(f"creator not found: {reference}")

    def predict_candidate(
        self,
        candidate_id: str,
        *,
        performance_model: Any | None = None,
    ) -> dict[str, Any]:
        candidate = self.store.get_candidate(candidate_id)
        model = performance_model or self.predictor
        prediction = model.predict(candidate)
        self.store.add_prediction(prediction)
        if candidate["state"] in {
            CandidateState.DISCOVERED.value,
            CandidateState.PREDICTED.value,
        }:
            self.store.update_candidate(
                candidate_id, state=CandidateState.PREDICTED.value
            )
        return prediction.to_dict()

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
        candidate = self.store.get_candidate(candidate_id)
        workdir = self.settings.work_dir / candidate_id
        workdir.mkdir(parents=True, exist_ok=True)
        intelligence = candidate.get("metadata", {}).get("intelligence", {})
        intro = short_intro or intelligence.get("intro")
        produce_cover = cover_producer or self.generate_cover

        def run_stage(
            stage: str, operation: Callable[[], dict[str, Any]]
        ) -> dict[str, Any]:
            self._notify_stage(stage_callback, stage, "started")
            try:
                result = operation()
            except Exception as exc:
                self._notify_stage(
                    stage_callback,
                    stage,
                    "failed",
                    error=f"{type(exc).__name__}: {exc}",
                )
                raise
            self._notify_stage(stage_callback, stage, "succeeded", result=result)
            return result

        with ThreadPoolExecutor(
            max_workers=2, thread_name_prefix=f"prepare-{candidate_id[:8]}"
        ) as executor:
            futures = {
                executor.submit(
                    run_stage,
                    "cover_generation",
                    lambda: dict(produce_cover(
                        candidate_id,
                        prompt=cover_prompt,
                        reference_image=cover_reference,
                    )),
                ): "cover_generation",
                executor.submit(
                    run_stage,
                    "description_generation",
                    lambda: self.prepare_description(candidate_id, intro),
                ): "description_generation",
            }
            results: dict[str, dict[str, Any]] = {}
            for future in as_completed(futures):
                results[futures[future]] = future.result()

        cover_result = results["cover_generation"]
        cover_path = Path(cover_result["cover"])
        description_result = results["description_generation"]
        description_path = Path(description_result["description"])
        self.store.update_candidate(
            candidate_id, state=CandidateState.PREPARED.value
        )
        result = {
            "candidate_id": candidate_id,
            "cover": str(cover_path),
            "cover_generation": cover_result,
            "description": str(description_path),
            "description_generation": description_result,
            "used_minimax_intelligence": bool(intelligence),
            "parallel": True,
        }
        if self.settings.unattended_mode:
            self._notify_stage(stage_callback, "approval_gate", "started")
            try:
                result["approval"] = self.approve(
                    candidate_id, automated=True
                )
            except Exception as exc:
                self._notify_stage(
                    stage_callback,
                    "approval_gate",
                    "failed",
                    error=f"{type(exc).__name__}: {exc}",
                )
                raise
            self._notify_stage(
                stage_callback,
                "approval_gate",
                "succeeded",
                result={"state": result["approval"]["state"], "mode": "unattended"},
            )
        return result

    def prepare_description(
        self, candidate_id: str, short_intro: str | None = None
    ) -> dict[str, Any]:
        candidate = self.store.get_candidate(candidate_id)
        workdir = self.settings.work_dir / candidate_id
        workdir.mkdir(parents=True, exist_ok=True)
        description_path = workdir / "description.txt"
        started = utc_now()
        input_hash = self._hash(
            {
                "protocol": "authorized-localized-original-description-v2",
                "candidate_id": candidate_id,
                "source_url": candidate.get("source_url"),
                "creator_name": candidate.get("creator_name"),
                "short_intro": short_intro or "",
            }
        )
        try:
            description_path.write_text(
                build_description(candidate, short_intro),
                encoding="utf-8",
            )
            result = {
                "description": str(description_path),
                "input_hash": input_hash,
                "protocol": "authorized-localized-original-description-v2",
            }
            self.store.save_artifact(
                candidate_id, "description", description_path, result
            )
            self.store.add_receipt(
                candidate_id,
                "description_generation",
                "succeeded",
                input_hash,
                result,
                started,
            )
            self._invalidate_approval(candidate_id)
            return result
        except Exception as exc:
            self.store.add_receipt(
                candidate_id,
                "description_generation",
                "failed",
                input_hash,
                {"error": f"{type(exc).__name__}: {exc}"},
                started,
            )
            raise

    def generate_cover(
        self,
        candidate_id: str,
        *,
        prompt: str | None = None,
        reference_image: str | None = None,
    ) -> dict[str, Any]:
        candidate = self.store.get_candidate(candidate_id)
        workdir = self.settings.work_dir / candidate_id
        workdir.mkdir(parents=True, exist_ok=True)
        output = workdir / "cover.jpg"

        if not self.settings.cover_ai_enabled:
            intelligence = candidate.get("metadata", {}).get("intelligence", {})
            template_candidate = dict(candidate)
            template_candidate["title"] = (
                intelligence.get("chinese_title") or candidate["title"]
            )
            cover_path = self.cover.render(template_candidate, output)
            result = {
                "cover": str(cover_path),
                "provider": "template",
                "model": None,
                "cached": False,
            }
            self.store.save_artifact(candidate_id, "cover", cover_path, result)
            self._invalidate_approval(candidate_id)
            return result

        started = utc_now()
        input_hash = ""
        active_stage = "cover_reference"
        try:
            reference_artifact = workdir / "origin_cover.jpg"
            if reference_image:
                if reference_image.startswith(("http://", "https://")):
                    self.cover.download_reference(reference_image, reference_artifact)
                else:
                    source = Path(reference_image).expanduser().resolve()
                    self.cover.import_reference(source, reference_artifact)
            elif candidate.get("thumbnail_url"):
                if reference_artifact.is_file():
                    self.cover.validate_reference(reference_artifact)
                else:
                    self.cover.download_reference(
                        str(candidate["thumbnail_url"]), reference_artifact
                    )
            else:
                raise ValueError(
                    "AI cover localization requires the original thumbnail; "
                    "candidate.thumbnail_url and cover reference are both empty"
                )
            reference_hash = self._file_sha256(reference_artifact)
            self.store.save_artifact(
                candidate_id, "cover_reference", reference_artifact
            )

            active_stage = "cover_prompt_localization"
            plan_input_hash = self._hash(
                {
                    "protocol": "minimax-cover-localization-v2",
                    "reference_sha256": reference_hash,
                    "candidate_title": candidate.get("title"),
                    "candidate_topic": candidate.get("topic"),
                    "candidate_creator": candidate.get("creator_name"),
                    "instruction": prompt or "",
                    "vision_package": self.settings.minimax_vision_package,
                }
            )
            input_hash = plan_input_hash
            plan_path = workdir / "cover_localization_plan.json"
            plan_receipt = self._cached_json_receipt(plan_path, plan_input_hash)
            plan_cached = plan_receipt is not None
            if plan_receipt is None:
                plan = self.minimax_vision.localize_cover(
                    reference_artifact,
                    candidate,
                    additional_instruction=prompt,
                )
                plan_receipt = {
                    "input_hash": plan_input_hash,
                    "provider": "minimax",
                    "tool": "understand_image",
                    "plan": plan,
                }
                plan_path.write_text(
                    json.dumps(plan_receipt, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                self.store.add_receipt(
                    candidate_id,
                    "cover_prompt_localization",
                    "succeeded",
                    plan_input_hash,
                    {
                        **plan_receipt,
                        "plan": {**plan, "raw_response": None},
                    },
                    started,
                )
            plan = plan_receipt["plan"]
            if (
                not (plan.get("detected_text") or [])
                and isinstance(plan.get("raw_response"), str)
            ):
                try:
                    recovered_plan = self.minimax_vision.parse_cover_plan(
                        plan["raw_response"]
                    )
                except Exception:
                    recovered_plan = None
                if recovered_plan and recovered_plan.get("detected_text"):
                    plan = recovered_plan
                    plan_receipt = {
                        **plan_receipt,
                        "plan": plan,
                        "cache_repaired": True,
                    }
                    plan_path.write_text(
                        json.dumps(
                            plan_receipt, ensure_ascii=False, indent=2
                        ),
                        encoding="utf-8",
                    )
            final_prompt = (
                f"{plan['cover_style_summary']}\n"
                "输出保持原封面的横版 16:9 画幅，不裁掉人物、标题或关键视觉元素。"
            )
            prompt_path = workdir / "cover_prompt.final.txt"
            prompt_path.write_text(final_prompt, encoding="utf-8")
            self.store.save_artifact(
                candidate_id, "cover_localization_plan", plan_path
            )
            self.store.save_artifact(candidate_id, "cover_prompt", prompt_path)

            active_stage = "cover_generation"
            return self._generate_typography_cover(
                candidate_id=candidate_id,
                candidate=candidate,
                workdir=workdir,
                reference_artifact=reference_artifact,
                reference_hash=reference_hash,
                localization_plan=plan,
                localization_plan_path=plan_path,
                localization_plan_cached=plan_cached,
            )
        except Exception as exc:
            failed = {
                "stage": active_stage,
                "minimax_vision_tool": "understand_image",
                "cover_provider": "minimax+comfyui+local-font",
                "error": f"{type(exc).__name__}: {exc}",
            }
            self.store.add_receipt(
                candidate_id,
                active_stage,
                "failed",
                input_hash,
                failed,
                started,
            )
            raise

    def _generate_typography_cover(
        self,
        *,
        candidate_id: str,
        candidate: dict[str, Any],
        workdir: Path,
        reference_artifact: Path,
        reference_hash: str,
        localization_plan: dict[str, Any],
        localization_plan_path: Path,
        localization_plan_cached: bool,
    ) -> dict[str, Any]:
        replacement = primary_title_replacement(localization_plan)
        if replacement is None:
            return self._preserve_cover_without_text_localization(
                candidate_id=candidate_id,
                workdir=workdir,
                reference_artifact=reference_artifact,
                reference_hash=reference_hash,
                localization_plan=localization_plan,
                localization_plan_path=localization_plan_path,
                localization_plan_cached=localization_plan_cached,
            )

        clean_plate = workdir / "cover_cleanplate.png"
        clean_receipt_path = workdir / "cover_cleanplate_generation.json"
        clean_input_hash = self._hash(
            {
                "protocol": self.comfyui_cover.protocol,
                "reference_sha256": reference_hash,
                "source_texts": [replacement["source"]],
                "unet": self.settings.cover_comfyui_unet,
                "clip": self.settings.cover_comfyui_clip,
                "vae": self.settings.cover_comfyui_vae,
                "steps": self.settings.cover_comfyui_steps,
                "target_width": self.comfyui_cover.target_width,
                "target_height": self.comfyui_cover.target_height,
            }
        )
        clean_receipt = self._cached_cover_receipt(
            clean_receipt_path, clean_input_hash, clean_plate
        )
        clean_cached = clean_receipt is not None
        if clean_receipt is None:
            clean_started = utc_now()
            clean_generation = self.comfyui_cover.generate_clean_plate(
                reference_artifact,
                clean_plate,
                source_texts=[replacement["source"]],
            )
            clean_receipt = {
                **clean_generation,
                "input_hash": clean_input_hash,
                "cached": False,
            }
            clean_receipt_path.write_text(
                json.dumps(clean_receipt, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            self.store.add_receipt(
                candidate_id,
                "cover_cleanplate_generation",
                "succeeded",
                clean_input_hash,
                clean_receipt,
                clean_started,
            )
        self.store.save_artifact(
            candidate_id, "cover_cleanplate", clean_plate, clean_receipt
        )
        clean_hash = self._file_sha256(clean_plate)

        typography_input_hash = self._hash(
            {
                "protocol": "minimax-m3-local-typography-v2",
                "reference_sha256": reference_hash,
                "cleanplate_sha256": clean_hash,
                "source_title": replacement["source"],
                "chinese_title": replacement["chinese"],
                "candidate_title": candidate.get("title"),
                "candidate_topic": candidate.get("topic"),
                "candidate_creator": candidate.get("creator_name"),
                "intelligence": (candidate.get("metadata") or {}).get(
                    "intelligence", {}
                ),
                "fonts": sorted(self.typography_renderer.font_paths),
            }
        )
        typography_path = workdir / "cover_typography_plan.json"
        typography_receipt = self._cached_json_receipt(
            typography_path, typography_input_hash
        )
        typography_cached = typography_receipt is not None
        if typography_receipt is None:
            typography_started = utc_now()
            typography_plan, raw = request_typography_plan(
                self.minimax,
                reference_artifact,
                candidate=candidate,
                source_title=replacement["source"],
                chinese_title=replacement["chinese"],
                cover_style_summary=str(
                    localization_plan.get("cover_style_summary") or ""
                ),
            )
            typography_receipt = {
                "input_hash": typography_input_hash,
                "provider": "minimax",
                "model": self.settings.minimax_model,
                "tool": "chat_completion",
                "plan": typography_plan,
                "raw_response": raw,
            }
            typography_path.write_text(
                json.dumps(typography_receipt, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            self.store.add_receipt(
                candidate_id,
                "cover_typography_design",
                "succeeded",
                typography_input_hash,
                {
                    **typography_receipt,
                    "raw_response": None,
                },
                typography_started,
            )
        typography_plan = typography_receipt["plan"]
        self.store.save_artifact(
            candidate_id,
            "cover_typography_plan",
            typography_path,
            {
                "selected_id": typography_plan["selected_id"],
                "selection_reason": typography_plan["selection_reason"],
            },
        )

        output = workdir / "cover.png"
        generation_receipt_path = workdir / "cover_generation.json"
        generation_input_hash = self._hash(
            {
                "protocol": self.typography_renderer.protocol,
                "cleanplate_sha256": clean_hash,
                "title": replacement["chinese"],
                "typography_plan": typography_plan,
            }
        )
        cached = self._cached_cover_receipt(
            generation_receipt_path, generation_input_hash, output
        )
        if cached is not None:
            self.store.save_artifact(candidate_id, "cover", output, cached)
            self._invalidate_approval(candidate_id)
            return cached

        generation_started = utc_now()
        render = self.typography_renderer.render(
            clean_plate,
            output,
            title=replacement["chinese"],
            plan=typography_plan,
        )
        image = self.cover.validate_generated(output)
        result = {
            "cover": str(output),
            "provider": "minimax+comfyui+local-font",
            "model": self.settings.cover_comfyui_unet,
            "reference": str(reference_artifact),
            "localization_plan": str(localization_plan_path),
            "typography_plan": str(typography_path),
            "clean_plate": str(clean_plate),
            "detected_text": localization_plan.get("detected_text", []),
            "primary_replacement": replacement,
            "minimax_vision_tool": "understand_image",
            "minimax_plan_cached": localization_plan_cached,
            "typography_plan_cached": typography_cached,
            "clean_plate_cached": clean_cached,
            "selected_typography_id": typography_plan["selected_id"],
            "selected_typography_name": render["selected_name"],
            "selection_reason": typography_plan["selection_reason"],
            "input_hash": generation_input_hash,
            "cached": False,
            "image": image,
            "generation": {
                "clean_plate": clean_receipt,
                "typography": render,
            },
        }
        generation_receipt_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.store.save_artifact(candidate_id, "cover", output, result)
        self.store.save_artifact(candidate_id, "cover_generated", output)
        self.store.add_receipt(
            candidate_id,
            "cover_generation",
            "succeeded",
            generation_input_hash,
            result,
            generation_started,
        )
        self._invalidate_approval(candidate_id)
        return result

    def _preserve_cover_without_text_localization(
        self,
        *,
        candidate_id: str,
        workdir: Path,
        reference_artifact: Path,
        reference_hash: str,
        localization_plan: dict[str, Any],
        localization_plan_path: Path,
        localization_plan_cached: bool,
    ) -> dict[str, Any]:
        output = workdir / "cover.png"
        receipt_path = workdir / "cover_generation.json"
        input_hash = self._hash(
            {
                "protocol": "source-cover-no-text-change-v1",
                "reference_sha256": reference_hash,
                "detected_text": localization_plan.get("detected_text", []),
            }
        )
        cached = self._cached_cover_receipt(receipt_path, input_hash, output)
        if cached is not None:
            self.store.save_artifact(candidate_id, "cover", output, cached)
            self._invalidate_approval(candidate_id)
            return cached

        started = utc_now()
        temporary_output = workdir / "cover.preserved.tmp.png"
        with Image.open(reference_artifact) as source:
            preserved = source.convert("RGB")
            minimum_scale = max(
                1.0,
                1280 / preserved.width,
                720 / preserved.height,
            )
            if minimum_scale > 1.0:
                preserved = preserved.resize(
                    (
                        round(preserved.width * minimum_scale),
                        round(preserved.height * minimum_scale),
                    ),
                    Image.Resampling.LANCZOS,
                )
            preserved.save(temporary_output, format="PNG")
        temporary_output.replace(output)
        image = self.cover.validate_generated(output)
        result = {
            "cover": str(output),
            "provider": "source-cover-preserved",
            "protocol": "source-cover-no-text-change-v1",
            "model": None,
            "reference": str(reference_artifact),
            "localization_plan": str(localization_plan_path),
            "detected_text": localization_plan.get("detected_text", []),
            "primary_replacement": None,
            "localization_required": False,
            "reason": "no_translatable_text",
            "minimax_vision_tool": "understand_image",
            "minimax_plan_cached": localization_plan_cached,
            "input_hash": input_hash,
            "cached": False,
            "image": image,
        }
        receipt_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.store.save_artifact(candidate_id, "cover", output, result)
        self.store.save_artifact(candidate_id, "cover_generated", output)
        self.store.add_receipt(
            candidate_id,
            "cover_generation",
            "succeeded",
            input_hash,
            result,
            started,
        )
        self._invalidate_approval(candidate_id)
        return result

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
        candidate = self.store.get_candidate(candidate_id)
        if candidate["state"] in {
            CandidateState.REJECTED.value,
            CandidateState.PUBLISHED.value,
            CandidateState.FAILED.value,
        }:
            raise ValueError(
                f"candidate cannot be preprocessed from state={candidate['state']}"
            )
        started = utc_now()
        input_hash = self._hash(
            {
                "version": "preprocess-agent-v7-single-cover-path",
                "candidate_id": candidate_id,
                "source_id": candidate["source_id"],
                "title": candidate["title"],
                "minimax_model": self.settings.minimax_model,
                "cover_ai_enabled": self.settings.cover_ai_enabled,
                "cover_model": self.settings.cover_comfyui_unet,
                "cover_protocol": "minimax-vision-comfyui-local-type-v1",
                "require_dedupe": require_dedupe,
                "capability_plugins": {
                    "duplicate_detector": self._plugin_identity(
                        duplicate_detector
                    ),
                    "content_intelligence": self._plugin_identity(
                        intelligence_provider
                    ),
                    "cover_producer": self._plugin_identity(
                        cover_producer
                    ),
                },
            }
        )
        result: dict[str, Any] = {
            "candidate_id": candidate_id,
            "version": "preprocess-agent-v7-single-cover-path",
            "stages": [],
        }
        check_duplicate = duplicate_detector or self.check_candidate_duplicate
        enrich = intelligence_provider or self.enrich_candidate
        try:
            if require_dedupe:
                self._notify_stage(stage_callback, "dedupe", "started")
                try:
                    dedupe = dict(check_duplicate(candidate_id))
                except Exception as exc:
                    self._notify_stage(
                        stage_callback,
                        "dedupe",
                        "failed",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    raise
                self._notify_stage(
                    stage_callback, "dedupe", "succeeded", result=dedupe
                )
                result["stages"].append({"stage": "dedupe", "result": dedupe})
                if dedupe["status"] not in {
                    "clear",
                    "localization_opportunity",
                }:
                    raise ValueError(
                        f"preprocess blocked by dedupe status={dedupe['status']}"
                    )
            self._notify_stage(stage_callback, "semantic_enrichment", "started")
            try:
                intelligence = dict(enrich(candidate_id))
            except Exception as exc:
                self._notify_stage(
                    stage_callback,
                    "semantic_enrichment",
                    "failed",
                    error=f"{type(exc).__name__}: {exc}",
                )
                raise
            self._notify_stage(
                stage_callback,
                "semantic_enrichment",
                "succeeded",
                result=intelligence,
            )
            result["stages"].append(
                {
                    "stage": "semantic_enrichment",
                    "model": self.settings.minimax_model,
                    "result": intelligence,
                }
            )
            prepared = self.prepare(
                candidate_id,
                stage_callback=stage_callback,
                cover_producer=cover_producer,
            )
            result["stages"].append({"stage": "artifact_generation", "result": prepared})
            result["ok"] = True
            self.store.add_receipt(
                candidate_id,
                "agent_preprocess",
                "succeeded",
                input_hash,
                result,
                started,
            )
            return result
        except Exception as exc:
            result.update({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            self.store.add_receipt(
                candidate_id,
                "agent_preprocess",
                "failed",
                input_hash,
                result,
                started,
            )
            raise

    def preprocess_for_localization_acceptance(
        self, candidate_id: str
    ) -> dict[str, Any]:
        """Prepare localization inputs and prove the cover source is usable."""
        candidate = self.store.get_candidate(candidate_id)
        if candidate["state"] in {
            CandidateState.REJECTED.value,
            CandidateState.PUBLISHED.value,
            CandidateState.FAILED.value,
        }:
            raise ValueError(
                "candidate cannot be prepared for localization from "
                f"state={candidate['state']}"
            )
        existing_artifacts = self.store.artifacts(candidate_id)
        required = {
            "cover_reference",
            "source_subtitle",
            "intelligence",
            "description",
        }
        if (
            candidate["state"] == CandidateState.APPROVED.value
            and required <= existing_artifacts.keys()
            and all(
                Path(existing_artifacts[kind]).is_file()
                and Path(existing_artifacts[kind]).stat().st_size > 0
                for kind in required
            )
        ):
            return {
                "candidate_id": candidate_id,
                "state": candidate["state"],
                "cover_source": existing_artifacts["cover_reference"],
                "cached": True,
                "publish_package_generated": False,
            }
        thumbnail_url = str(candidate.get("thumbnail_url") or "").strip()
        if not thumbnail_url:
            raise FileNotFoundError(
                "candidate has no cover source for acceptance preflight"
            )
        workdir = self.settings.work_dir / candidate_id
        workdir.mkdir(parents=True, exist_ok=True)
        cover_reference = workdir / "acceptance_cover_reference.jpg"
        if (
            not cover_reference.is_file()
            or cover_reference.stat().st_size <= 0
        ):
            self.cover.download_reference(thumbnail_url, cover_reference)
        self.store.save_artifact(
            candidate_id,
            "cover_reference",
            cover_reference,
            {"acceptance_preflight": True},
        )
        intelligence = self.enrich_candidate(candidate_id)
        description = self.prepare_description(
            candidate_id,
            str(intelligence.get("intro") or "") or None,
        )
        prepared = self.store.update_candidate(
            candidate_id, state=CandidateState.PREPARED.value
        )
        return {
            "candidate_id": candidate_id,
            "state": prepared["state"],
            "cover_source": str(cover_reference),
            "intelligence": intelligence,
            "description": description,
            "publish_package_generated": False,
        }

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
        if self.settings.dubbing_protocol == VOXCPM_REFERENCE_PROTOCOL:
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
                    "protocol": PROTOCOL,
                }
            return {
                "available": voxcpm.get("status") == "ok",
                "model_available": voxcpm.get("status") == "ok",
                "provider": "voxcpm",
                "protocol": VOXCPM_REFERENCE_PROTOCOL,
                "voxcpm": voxcpm,
                "analysis": analysis,
            }
        if self.settings.dubbing_protocol == PROTOCOL:
            primary = dict(self.krillin.minimax_tts.status())
            fallback = dict(
                self.krillin.index_fallback.preflight(
                    self.settings.dubbing_local_voice_refs
                )
            )
            try:
                analysis = dict(self.krillin.dubbing_v2.analyzer.health())
            except Exception as exc:
                analysis = {
                    "status": "unavailable",
                    "error": f"{type(exc).__name__}: {exc}",
                    "protocol": self.settings.dubbing_protocol,
                }
            return {
                **primary,
                "protocol": self.krillin.active_tts_protocol,
                "primary_provider": self.settings.dubbing_primary_provider,
                "fallback_provider": self.settings.dubbing_fallback_provider,
                "analysis_url": self.settings.dubbing_analysis_url,
                "speaker_limit": self.settings.dubbing_speaker_limit,
                "primary": primary,
                "fallback": fallback,
                "analysis": analysis,
            }
        raise ValueError(
            f"unsupported dubbing protocol: {self.settings.dubbing_protocol}"
        )

    def probe_audio_tts(self) -> dict[str, Any]:
        if self.settings.dubbing_protocol == VOXCPM_REFERENCE_PROTOCOL:
            return {
                **dict(self.krillin.voxcpm_dubbing.client.health()),
                "probe": "active-provider-health",
            }
        if not self.settings.dubbing_primary_provider.casefold().startswith(
            "minimax"
        ):
            raise RuntimeError("the active TTS provider is not MiniMax")
        output = self.settings.work_dir / "_probes" / "minimax_tts_probe.wav"
        return self.krillin.minimax_tts.synthesize(
            "你好，这是 MiniMax 语音合成链路测试。", output
        )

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
        if not self.settings.minimax_enabled:
            raise RuntimeError("set minimax.enabled=true before using MiniMax intelligence")
        candidate = self.store.get_candidate(candidate_id)
        subtitle_dir = (
            self.settings.work_dir / candidate_id / "subtitle-comparison"
        )
        subtitle_path, caption_source = self.krillin.download_english_subtitle(
            candidate["source_url"],
            subtitle_dir,
            stem="english_official",
        )
        subtitle_text = subtitle_path.read_text(encoding="utf-8-sig")
        cues = parse_srt(subtitle_text)
        source_transcript = "\n".join(
            cue.text.strip() for cue in cues if cue.text.strip()
        ).strip()
        if not source_transcript:
            raise ValueError("source subtitle contains no usable transcript")
        subtitle_sha256 = self._file_sha256(subtitle_path)
        input_hash = self._hash(
            {
                "protocol": CANDIDATE_INTELLIGENCE_PROTOCOL,
                "candidate_id": candidate_id,
                "source_title": candidate.get("title"),
                "source_creator": candidate.get("creator_name"),
                "topic": candidate.get("topic"),
                "source_subtitle_sha256": subtitle_sha256,
                "model": self.settings.minimax_model,
            }
        )
        intelligence_path = self.settings.work_dir / candidate_id / "intelligence.json"
        cached = self._cached_json_receipt(intelligence_path, input_hash)
        if cached is not None:
            result = {**cached, "cache_hit": True}
        else:
            analysis = self.minimax.analyze_candidate(
                candidate,
                source_transcript=source_transcript,
            ).to_dict()
            result = {
                **analysis,
                "protocol": CANDIDATE_INTELLIGENCE_PROTOCOL,
                "input_hash": input_hash,
                "cache_hit": False,
                "source_subtitle": {
                    "path": str(subtitle_path),
                    "caption_source": caption_source,
                    "cue_count": len(cues),
                    "characters": len(source_transcript),
                    "sha256": subtitle_sha256,
                },
            }
            intelligence_path.parent.mkdir(parents=True, exist_ok=True)
            intelligence_path.write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        metadata = dict(candidate.get("metadata", {}))
        metadata["intelligence"] = result
        self.store.update_candidate(candidate_id, metadata=metadata)
        self.store.save_artifact(
            candidate_id,
            "source_subtitle",
            subtitle_path,
            {
                "caption_source": caption_source,
                "sha256": subtitle_sha256,
                "cue_count": len(cues),
            },
        )
        self.store.save_artifact(candidate_id, "intelligence", intelligence_path)
        return result

    def approve(
        self, candidate_id: str, *, automated: bool = False
    ) -> dict[str, Any]:
        candidate = self.store.get_candidate(candidate_id)
        if candidate["license_status"] not in AUTHORIZED:
            raise PermissionError("candidate has no acceptable license/authorization status")
        if not candidate.get("authorization_ref"):
            raise PermissionError("authorization_ref is required before approval")
        if automated and not self.settings.unattended_mode:
            raise PermissionError("automated approval requires app.unattended_mode=true")
        if automated:
            self._require_unattended_dedupe(candidate_id)
        if candidate["state"] not in {
            CandidateState.PREDICTED.value,
            CandidateState.PREPARED.value,
            CandidateState.APPROVED.value,
        }:
            raise ValueError(
                "candidate cannot enter the authorization gate from "
                f"state={candidate['state']}"
            )
        started = utc_now()
        result = self.store.update_candidate(
            candidate_id, state=CandidateState.APPROVED.value
        )
        self.store.add_receipt(
            candidate_id,
            "approval_gate",
            "succeeded",
            self._hash(
                {
                    "candidate_id": candidate_id,
                    "mode": "unattended" if automated else "manual",
                    "authorization_ref": candidate["authorization_ref"],
                }
            ),
            {
                "mode": "unattended" if automated else "manual",
                "authorization_ref_present": True,
                "required_artifacts": [],
                "gate_position": "before_render",
            },
            started,
        )
        return result

    def localize(
        self,
        candidate_id: str,
        dry_run: bool = True,
        *,
        stage_callback: StageCallback | None = None,
        subtitle_translator: Any | None = None,
        audio_separator: Any | None = None,
        _persist_projection: bool = True,
    ) -> dict[str, Any]:
        candidate = self.store.get_candidate(candidate_id)
        self._require_approved(candidate)
        workdir = self.settings.work_dir / candidate_id / "localization"
        started = utc_now()
        input_hash = self._hash(
            {
                "url": candidate["source_url"],
                "origin": self.settings.origin_language,
                "target": self.settings.target_language,
                "voice": self.settings.tts_voice,
                "subtitle_policy": SUBTITLE_POLICY,
                "subtitle_protocol": FULL_CONTEXT_SUBTITLE_PROTOCOL,
                "subtitle_model": self.settings.minimax_model,
                "subtitle_translation_strategy": (
                    self.settings.subtitle_translation_strategy
                ),
                "subtitle_translation_batch_tokens": (
                    self.settings.subtitle_translation_batch_tokens
                ),
                "subtitle_translation_max_parallel": (
                    self.settings.subtitle_translation_max_parallel
                ),
                "dubbing_protocol": self.krillin.active_tts_protocol,
                "semantic_segmentation_version": (
                    SEMANTIC_SEGMENTATION_VERSION
                ),
                "spoken_text_protocol": MASTER_SCRIPT_SPOKEN_TEXT_PROTOCOL,
                "dubbing_rollout_mode": self.settings.dubbing_rollout_mode,
                "tts_model": self.settings.minimax_tts_model,
                "tts_cloud_voice_pool": self.settings.dubbing_cloud_voice_pool,
                "tts_local_voice_refs": self.settings.dubbing_local_voice_refs,
                "tts_speaker_limit": self.settings.dubbing_speaker_limit,
                "tts_max_drift_seconds": (
                    self.settings.dubbing_max_drift_seconds
                ),
                "tts_post_tempo_min": self.settings.dubbing_post_tempo_min,
                "tts_post_tempo_max": self.settings.dubbing_post_tempo_max,
                "tts_asr_max_cer": self.settings.dubbing_asr_max_cer,
                "tts_tail_margin_ms": self.settings.dubbing_tail_margin_ms,
                "tts_quality_gate_version": (
                    self.settings.dubbing_quality_gate_version
                ),
                "tts_analysis_models": self.settings.dubbing_analysis_models,
                "tts_primary_provider": (
                    self.settings.dubbing_primary_provider
                ),
                "tts_fallback_provider": (
                    self.settings.dubbing_fallback_provider
                ),
                "audio_separation_stage": STAGE_VERSION,
                "audio_separation_preset": self.settings.audio_separator_preset,
                "capability_plugins": {
                    "subtitle_translator": self._plugin_identity(
                        subtitle_translator
                    ),
                    "audio_separator": self._plugin_identity(
                        audio_separator
                    ),
                },
                "background_mix_volume": self.settings.background_mix_volume,
                "voice_mix_volume": self.settings.voice_mix_volume,
            }
        )
        translate_subtitle = (
            subtitle_translator.translate
            if subtitle_translator is not None
            else self.translate_subtitles_once
        )
        separate_source_audio = (
            audio_separator.separate
            if audio_separator is not None
            else self.separate_audio
        )
        try:
            subtitle_stage = None
            prepared_subtitle = None
            audio_stage = None
            prepared_background = None
            localization_route = self.krillin.resolve_localization_route(
                candidate["source_url"],
                override=candidate.get("metadata", {}).get("native_localization"),
                probe=not dry_run,
            )
            route_mode = localization_route["mode"]
            if route_mode == "native_audio_official_subtitle":
                if dry_run:
                    subtitle_stage = {
                        "protocol": FULL_CONTEXT_SUBTITLE_PROTOCOL,
                        "model": self.settings.minimax_model,
                        "source": (
                            "minimax_full_context_from_english_"
                            "official_comparison"
                        ),
                        "reference_language": localization_route[
                            "subtitle_language"
                        ],
                        "target_locale": self.settings.target_language,
                        "generated": True,
                        "planned": True,
                    }
                else:
                    self._notify_stage(
                        stage_callback, "subtitle_full_context", "started"
                    )
                    subtitle_stage = dict(
                        translate_subtitle(
                            candidate_id,
                            reference_language=localization_route[
                                "subtitle_language"
                            ],
                        )
                    )
                    prepared_subtitle = Path(
                        subtitle_stage["translated_subtitle"]
                    )
                    self._notify_stage(
                        stage_callback,
                        "subtitle_full_context",
                        "succeeded",
                        result=subtitle_stage,
                    )
                audio_stage = {
                    "stage_version": STAGE_VERSION,
                    "planned": False,
                    "bypassed": True,
                    "reason": "native_target_audio",
                }
                if not dry_run:
                    self._notify_stage(
                        stage_callback,
                        "audio_separation",
                        "succeeded",
                        result=audio_stage,
                    )
                    for stage in ("dubbing", "mix"):
                        self._notify_stage(
                            stage_callback,
                            stage,
                            "succeeded",
                            result={
                                "bypassed": True,
                                "reason": "native_target_audio",
                            },
                        )
                result = self.krillin.run_native_localization(
                    candidate["source_url"],
                    workdir,
                    localization_route,
                    prepared_subtitle=prepared_subtitle,
                    dry_run=dry_run,
                    stage_callback=stage_callback if not dry_run else None,
                )
                if prepared_subtitle is not None:
                    result["artifacts"]["minimax_contextual_subtitle"] = str(
                        prepared_subtitle
                    )
            elif route_mode == "native_audio_asr_subtitle" and not dry_run:
                self._notify_stage(
                    stage_callback, "subtitle_full_context", "started"
                )
                origin_video = self.krillin.acquire_native_audio_video(
                    candidate["source_url"], workdir, localization_route
                )
                subtitle_stage = self._transcribe_native_chinese_audio(
                    origin_video, workdir
                )
                self._notify_stage(
                    stage_callback,
                    "subtitle_full_context",
                    "succeeded",
                    result=subtitle_stage,
                )
                audio_stage = {
                    "stage_version": STAGE_VERSION,
                    "planned": False,
                    "bypassed": True,
                    "reason": "native_target_audio",
                }
                self._notify_stage(
                    stage_callback,
                    "audio_separation",
                    "succeeded",
                    result=audio_stage,
                )
                for stage in ("dubbing", "mix"):
                    self._notify_stage(
                        stage_callback,
                        stage,
                        "succeeded",
                        result={
                            "bypassed": True,
                            "reason": "native_target_audio",
                        },
                    )
                result = self.krillin.run_native_localization(
                    candidate["source_url"],
                    workdir,
                    localization_route,
                    prepared_subtitle=Path(
                        subtitle_stage["translated_subtitle"]
                    ),
                    dry_run=False,
                    stage_callback=stage_callback,
                )
                result["artifacts"]["native_audio_transcription_receipt"] = (
                    subtitle_stage["receipt"]
                )
                result["artifacts"]["native_audio_for_asr"] = str(
                    workdir / "native_audio_for_asr.wav"
                )
            elif not dry_run:
                operations: dict[str, Callable[[], dict[str, Any]]] = {
                    "subtitle_full_context": (
                        (
                            lambda: dict(
                                translate_subtitle(
                                    candidate_id,
                                    reference_language=localization_route[
                                        "subtitle_language"
                                    ],
                                )
                            )
                        )
                        if route_mode == "official_subtitle_dubbing"
                        else lambda: dict(
                            translate_subtitle(candidate_id)
                        )
                    )
                }
                if self.settings.audio_separator_enabled:
                    operations["audio_separation"] = lambda: dict(
                        separate_source_audio(candidate_id)
                    )

                def run_stage(
                    stage: str, operation: Callable[[], dict[str, Any]]
                ) -> dict[str, Any]:
                    self._notify_stage(stage_callback, stage, "started")
                    try:
                        stage_result = operation()
                    except Exception as exc:
                        self._notify_stage(
                            stage_callback,
                            stage,
                            "failed",
                            error=f"{type(exc).__name__}: {exc}",
                        )
                        raise
                    self._notify_stage(
                        stage_callback,
                        stage,
                        "succeeded",
                        result=stage_result,
                    )
                    return stage_result

                parallel_results: dict[str, dict[str, Any]] = {}
                if operations:
                    with ThreadPoolExecutor(
                        max_workers=len(operations),
                        thread_name_prefix=f"localize-{candidate_id[:8]}",
                    ) as executor:
                        futures = {
                            executor.submit(
                                run_stage, stage, operation
                            ): stage
                            for stage, operation in operations.items()
                        }
                        for future in as_completed(futures):
                            parallel_results[futures[future]] = future.result()
                subtitle_stage = parallel_results["subtitle_full_context"]
                prepared_subtitle = Path(
                    subtitle_stage["translated_subtitle"]
                )
                if self.settings.audio_separator_enabled:
                    audio_stage = parallel_results["audio_separation"]
                    prepared_background = Path(
                        audio_stage["outputs"]["background_preserved"]["path"]
                    )
                result = self.krillin.run(
                    candidate["source_url"],
                    workdir,
                    dry_run=False,
                    prepared_subtitle=prepared_subtitle,
                    prepared_background=prepared_background,
                    creator_id=str(
                        candidate.get("creator_id")
                        or candidate.get("channel_id")
                        or candidate["source_url"]
                    ),
                    stage_callback=stage_callback,
                )
                if route_mode == "official_subtitle_dubbing":
                    result["artifacts"]["minimax_contextual_subtitle"] = str(
                        prepared_subtitle
                    )
            else:
                result = self.krillin.run(
                    candidate["source_url"],
                    workdir,
                    dry_run=True,
                    prepared_subtitle=None,
                    prepared_background=None,
                    creator_id=str(
                        candidate.get("creator_id")
                        or candidate.get("channel_id")
                        or candidate["source_url"]
                    ),
                    stage_callback=None,
                )
            result["subtitle_stage"] = subtitle_stage or {
                "protocol": FULL_CONTEXT_SUBTITLE_PROTOCOL,
                "model": self.settings.minimax_model,
                "planned": True,
            }
            result["audio_separation_stage"] = audio_stage or {
                "stage_version": STAGE_VERSION,
                "preset": self.settings.audio_separator_preset,
                "planned": self.settings.audio_separator_enabled,
            }
            if _persist_projection:
                for kind, path in result.get("artifacts", {}).items():
                    self.store.save_artifact(candidate_id, kind, Path(path))
                status = "planned" if dry_run else "succeeded"
                self.store.add_receipt(
                    candidate_id, "localize", status, input_hash, result, started
                )
            return result
        except Exception as exc:
            if _persist_projection:
                self.store.add_receipt(
                    candidate_id,
                    "localize",
                    "failed",
                    input_hash,
                    {"error": str(exc)},
                    started,
                )
            raise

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
    ) -> dict[str, Any]:
        """Run one frozen, recoverable end-to-end localization engine."""
        candidate = self.store.get_candidate(candidate_id)
        self._require_approved(candidate)
        selected_engine = (
            engine_id or self.settings.localization_default_engine
        ).strip().lower()
        if selected_engine not in {"native", "youdub"}:
            raise ValueError(f"unsupported localization engine: {selected_engine}")
        selected_profile = (
            profile
            or (
                self.settings.localization_native_profile
                if selected_engine == "native"
                else self.settings.youdub_profile
            )
        ).strip()
        engine_configuration = self._localization_engine_configuration(
            selected_engine, selected_profile
        )
        engine_configuration["capability_plugins"] = {
            "subtitle_translator": self._plugin_identity(
                subtitle_translator
            ),
            "audio_separator": self._plugin_identity(audio_separator),
        }
        engine = self._build_localization_engine(
            selected_engine,
            configuration_fingerprint=configuration_fingerprint(
                engine_configuration
            ),
            stage_callback=stage_callback,
            subtitle_translator=subtitle_translator,
            audio_separator=audio_separator,
        )
        plugin = _LocalizationEnginePlugin(engine)
        registry = PluginRegistry(
            allowed_plugin_ids={"native", "youdub"}
        )
        registry.register(plugin)
        frozen = registry.freeze(
            Capability.VIDEO_LOCALIZATION,
            plugin_id=selected_engine,
            profile=selected_profile,
            configuration=engine_configuration,
            expected_version=plugin.descriptor.plugin_version,
        )
        configuration_fingerprint_value = (
            frozen.configuration_fingerprint
        )
        idempotency_key = (
            "localization-engine:v2:"
            f"{candidate_id}:{frozen.plugin_id}:"
            f"{frozen.plugin_version}:{frozen.profile}:"
            f"{configuration_fingerprint_value}:"
            f"{self.settings.localization_quality_gate_version}"
        )
        run_id = str(uuid.uuid5(uuid.NAMESPACE_URL, idempotency_key))
        workspace = (
            self.settings.work_dir
            / candidate_id
            / "localization"
            / selected_engine
        )
        if selected_engine == "native":
            # The native engine owns the established cache-aware workspace.
            workspace = self.settings.work_dir / candidate_id / "localization"
        workspace.mkdir(parents=True, exist_ok=True)
        effective_job_id = job_id.strip() or f"direct-{run_id}"
        request = LocalizationRequest(
            run_id=run_id,
            job_id=effective_job_id,
            candidate_id=candidate_id,
            source_url=str(candidate["source_url"]),
            source_video=None,
            source_language=self.settings.origin_language,
            target_language=self.settings.target_language,
            workspace=workspace,
            prepared_subtitle=None,
            profile=selected_profile,
            idempotency_key=idempotency_key,
        )
        application = LocalizationApplication(
            self.store,
            engine,
            LocalizationQualityGate(allowed_root=workspace),
            configuration_fingerprint=configuration_fingerprint_value,
            quality_gate_version=self.settings.localization_quality_gate_version,
        )
        result = application.execute(request)
        run = self.store.get_localization_run(run_id)
        return {
            "ok": True,
            "candidate_id": candidate_id,
            "run_id": run_id,
            "engine_id": result.engine_id,
            "engine_version": result.engine_version,
            "profile": result.profile,
            "route": result.route,
            "artifacts": {
                artifact.kind: str(artifact.path)
                for artifact in result.artifacts
            },
            "quality": dict((run.get("result") or {}).get("quality") or {}),
            "published": False,
        }

    def run_localization_acceptance(
        self,
        *,
        report_path: str | Path = (
            "work/acceptance/localization-acceptance.json"
        ),
    ) -> dict[str, Any]:
        """Produce the bounded 2+2 engine acceptance matrix without publishing."""
        destination = Path(report_path)
        if not destination.is_absolute():
            destination = self.settings.root / destination
        runner = UnattendedLocalizationAcceptanceRunner(
            self,
            credential_fingerprint=self.credential_fingerprint,
            seed=self.settings.acceptance_seed,
            per_engine=self.settings.acceptance_per_engine,
            max_attempts=self.settings.acceptance_max_attempts,
            max_duration_seconds=(
                self.settings.acceptance_max_duration_seconds
            ),
        )
        snapshot, _verification = create_verified_snapshot(self.settings)
        guard = build_credential_guard(self.settings)
        try:
            report = runner.run(destination)
        except Exception:
            current = guard.verify_snapshot(snapshot.path)
            if not current.matches_current:
                guard.restore_snapshot(snapshot.path)
            raise
        current = guard.verify_snapshot(snapshot.path)
        if not current.matches_current:
            guard.restore_snapshot(snapshot.path)
            raise RuntimeError(
                "credential guard detected drift after acceptance and "
                "restored the verified snapshot"
            )
        return report.to_dict()

    def credential_fingerprint(self) -> dict[str, Any]:
        """Return only presence and hashes for credential-bearing state."""
        credential_files = {
            "transfer_config": self.settings.root / "config.toml",
            "transfer_dpapi": (
                self.settings.root / "data" / "credentials.dpapi.json"
            ),
            "youdub_env": self.settings.youdub_repo / ".env",
            "bilibili_cookie": (
                self.settings.social_repo
                / "cookies"
                / f"bilibili_{self.settings.bilibili_account}.json"
            ),
        }
        inventory: dict[str, Any] = {
            name: self._credential_file_fingerprint(path)
            for name, path in credential_files.items()
        }
        inventory["youdub_cookies"] = self._credential_directory_fingerprint(
            self.settings.youdub_repo / "data" / "cookies"
        )
        inventory["youdub_settings"] = self._youdub_settings_fingerprint(
            self.settings.youdub_repo / "data" / "youdub.sqlite"
        )
        inventory["effective_credentials"] = {
            name: {
                "present": bool(value),
                "sha256": (
                    hashlib.sha256(value.encode("utf-8")).hexdigest()
                    if value
                    else ""
                ),
            }
            for name, value in {
                "youtube": get_youtube_key(),
                "minimax": get_minimax_key(
                    self.settings.minimax_region,
                    self.settings.minimax_credential_product,
                ),
            }.items()
        }
        return inventory

    def _build_localization_engine(
        self,
        engine_id: str,
        *,
        configuration_fingerprint: str,
        stage_callback: StageCallback | None,
        subtitle_translator: Any | None = None,
        audio_separator: Any | None = None,
    ):
        if engine_id == "native":

            def native_runner(
                request: LocalizationRequest,
                *,
                stage_callback: Callable[[str, str, dict[str, Any]], None],
                checkpoint: dict[str, Any] | None,
            ) -> dict[str, Any]:
                del checkpoint

                def combined_callback(
                    stage: str, status: str, payload: dict[str, Any]
                ) -> None:
                    stage_callback(stage, status, payload)
                    if stage_callback_outer is not None:
                        stage_callback_outer(stage, status, payload)

                stage_callback_outer = stage_callback_for_call
                localization_dependencies: dict[str, Any] = {}
                if subtitle_translator is not None:
                    localization_dependencies["subtitle_translator"] = (
                        subtitle_translator
                    )
                if audio_separator is not None:
                    localization_dependencies["audio_separator"] = (
                        audio_separator
                    )
                return self.localize(
                    request.candidate_id,
                    dry_run=False,
                    stage_callback=combined_callback,
                    _persist_projection=False,
                    **localization_dependencies,
                )

            stage_callback_for_call = stage_callback
            return NativeLocalizationEngine(
                native_runner,
                engine_version=(
                    f"{PROTOCOL}+krillin+{VOXCPM_REFERENCE_PROTOCOL}+"
                    f"{VOXCPM_GENERATION_POLICY}+"
                    f"{SOURCE_CONTENT_PLAN_VERSION}"
                ),
                profiles=(
                    "default",
                    "native-production",
                    self.settings.localization_native_profile,
                ),
                configuration_fingerprint=configuration_fingerprint,
            )
        machine = YouDubMachineClient(
            self.settings.youdub_python,
            self.settings.youdub_repo,
            self.settings.youdub_machine_script,
            command_timeout_seconds=min(
                300, self.settings.youdub_timeout_seconds
            ),
            environment_loader=lambda: {
                "OPENAI_API_KEY": get_minimax_key(
                    self.settings.minimax_region,
                    self.settings.minimax_credential_product,
                ),
                "TRANSFER_HUB_YOUDUB_TRANSLATE_CONCURRENCY": str(
                    self.settings.youdub_translate_concurrency
                ),
            },
        )
        return YouDubLocalizationEngine(
            machine,
            configuration_fingerprint=configuration_fingerprint,
            max_runtime_seconds=self.settings.youdub_timeout_seconds,
        )

    def _localization_engine_configuration(
        self, engine_id: str, profile: str
    ) -> dict[str, Any]:
        common = {
            "engine_id": engine_id,
            "profile": profile,
            "origin_language": self.settings.origin_language,
            "target_language": self.settings.target_language,
        }
        if engine_id == "native":
            return {
                **common,
                "protocol": self.settings.dubbing_protocol,
                "semantic_segmentation_version": (
                    SEMANTIC_SEGMENTATION_VERSION
                ),
                "source_content_plan_version": SOURCE_CONTENT_PLAN_VERSION,
                "spoken_text_protocol": MASTER_SCRIPT_SPOKEN_TEXT_PROTOCOL,
                "subtitle_policy": SUBTITLE_POLICY,
                "subtitle_protocol": FULL_CONTEXT_SUBTITLE_PROTOCOL,
                "subtitle_translation_strategy": (
                    self.settings.subtitle_translation_strategy
                ),
                "subtitle_translation_batch_tokens": (
                    self.settings.subtitle_translation_batch_tokens
                ),
                "subtitle_translation_max_parallel": (
                    self.settings.subtitle_translation_max_parallel
                ),
                "quality_gate": self.settings.dubbing_quality_gate_version,
                "tts_model": self.settings.minimax_tts_model,
                "separator_preset": self.settings.audio_separator_preset,
                "krillin_executable": str(self.settings.krillin_executable),
            }
        return {
            **common,
            "repo": str(self.settings.youdub_repo),
            "python": str(self.settings.youdub_python),
            "machine_interface": str(self.settings.youdub_machine_script),
        }

    @staticmethod
    def _credential_file_fingerprint(path: Path) -> dict[str, Any]:
        if not path.is_file():
            return {"present": False, "sha256": "", "size": 0}
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
                size += len(chunk)
        return {
            "present": True,
            "sha256": digest.hexdigest(),
            "size": size,
        }

    @classmethod
    def _credential_directory_fingerprint(
        cls, path: Path
    ) -> dict[str, Any]:
        if not path.is_dir():
            return {"present": False, "sha256": "", "file_count": 0}
        entries = []
        for item in sorted(
            (candidate for candidate in path.rglob("*") if candidate.is_file()),
            key=lambda candidate: candidate.as_posix(),
        ):
            fingerprint = cls._credential_file_fingerprint(item)
            entries.append(
                {
                    "relative_path": item.relative_to(path).as_posix(),
                    "sha256": fingerprint["sha256"],
                    "size": fingerprint["size"],
                }
            )
        return {
            "present": True,
            "sha256": cls._hash(entries),
            "file_count": len(entries),
        }

    @classmethod
    def _youdub_settings_fingerprint(
        cls, database: Path
    ) -> dict[str, Any]:
        if not database.is_file():
            return {"present": False, "sha256": "", "row_count": 0}
        import sqlite3

        try:
            uri = f"{database.resolve().as_uri()}?mode=ro"
            with sqlite3.connect(uri, uri=True, timeout=5) as connection:
                rows = connection.execute(
                    "SELECT key, value FROM settings ORDER BY key"
                ).fetchall()
        except (OSError, sqlite3.Error):
            return {
                "present": True,
                "sha256": "",
                "row_count": 0,
                "readable": False,
            }
        return {
            "present": True,
            "sha256": cls._hash(
                [
                    {
                        "key": str(key),
                        "value_sha256": hashlib.sha256(
                            str(value).encode("utf-8")
                        ).hexdigest(),
                    }
                    for key, value in rows
                ]
            ),
            "row_count": len(rows),
            "readable": True,
        }

    def _transcribe_native_chinese_audio(
        self,
        origin_video: Path,
        workdir: Path,
    ) -> dict[str, Any]:
        """Transcribe preserved Chinese audio with an auditable local fallback."""

        protocol = "native-chinese-asr-v1"
        audio_path = workdir / "native_audio_for_asr.wav"
        subtitle_path = workdir / "native_audio_transcription.srt"
        receipt_path = workdir / "native_audio_transcription_receipt.json"
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise FileNotFoundError("ffmpeg is required for native audio ASR")
        if not audio_path.is_file():
            extracted = subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-i",
                    str(origin_video),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    str(audio_path),
                ],
                capture_output=True,
                text=True,
                timeout=60 * 30,
            )
            if extracted.returncode != 0:
                raise RuntimeError(
                    "native Chinese audio extraction failed: "
                    f"{extracted.stderr[-1000:]}"
                )
        audio_sha256 = self._file_sha256(audio_path)
        if receipt_path.is_file() and subtitle_path.is_file():
            try:
                cached = json.loads(
                    receipt_path.read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                cached = {}
            cached_cues = parse_srt(
                subtitle_path.read_text(encoding="utf-8-sig")
            )
            if (
                cached.get("protocol") == protocol
                and cached.get("input_audio_sha256") == audio_sha256
                and cached.get("provider") == "local-qwen3-asr-1.7b"
                and cached_cues
                and subtitle_overlap_count(cached_cues) == 0
            ):
                return {
                    "protocol": protocol,
                    "source": "local_qwen3_asr",
                    "generated": True,
                    "cached": True,
                    "translated_subtitle": str(subtitle_path),
                    "receipt": str(receipt_path),
                }

        cloud_capability = {
            "provider": "minimax-token-plan",
            "credential_product": self.settings.minimax_credential_product,
            "credential_configured": bool(self.settings.minimax_api_key),
            "status": "unsupported",
            "reason": "official_api_has_no_general_asr_contract",
        }
        started = time.monotonic()
        client = LocalAudioAnalysisClient(
            self.settings.dubbing_analysis_url,
            timeout_seconds=self.settings.dubbing_analysis_timeout_seconds,
        )
        transcription = dict(client.transcribe(audio_path, language="zh"))
        transcript = str(transcription.get("transcript") or "").strip()
        words = transcription.get("words") or []
        if not isinstance(words, list):
            raise ValueError("local ASR returned an invalid word timestamp list")
        rendered = srt_from_transcription(transcript, words)
        cues = parse_srt(rendered)
        visible = re.sub(r"\s+", "", "".join(cue.text for cue in cues))
        chinese_count = len(re.findall(r"[\u3400-\u9fff]", visible))
        if not visible or chinese_count / len(visible) < 0.35:
            raise ValueError(
                "local ASR did not produce a useful Chinese transcript"
            )
        subtitle_path.write_text(rendered, encoding="utf-8")
        model_versions = {
            str(key): str(value)
            for key, value in (
                transcription.get("model_versions") or {}
            ).items()
        }
        receipt = {
            "protocol": protocol,
            "input_audio_sha256": audio_sha256,
            "provider": "local-qwen3-asr-1.7b",
            "fallback_from": "minimax-token-plan",
            "cloud_capability": cloud_capability,
            "model_versions": model_versions,
            "transcript_sha256": hashlib.sha256(
                transcript.encode("utf-8")
            ).hexdigest(),
            "transcript_char_count": len(visible),
            "chinese_char_ratio": round(chinese_count / len(visible), 4),
            "word_timestamp_count": len(words),
            "cue_count": len(cues),
            "overlap_count": subtitle_overlap_count(cues),
            "transcription_chunk_count": int(
                transcription.get("transcription_chunk_count") or 1
            ),
            "transcription_window_seconds": int(
                transcription.get("transcription_window_seconds") or 0
            ),
            "transcription_overlap_seconds": int(
                transcription.get("transcription_overlap_seconds") or 0
            ),
            "transcription_execution": str(
                transcription.get("transcription_execution") or ""
            ),
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }
        receipt_path.write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return {
            "protocol": protocol,
            "source": "local_qwen3_asr",
            "generated": True,
            "cached": False,
            "translated_subtitle": str(subtitle_path),
            "receipt": str(receipt_path),
        }

    def _transcribe_source_english_audio(
        self,
        source_url: str,
        subtitle_dir: Path,
    ) -> tuple[Path, str]:
        """Create the source transcript when YouTube exposes no captions."""

        protocol = "source-english-asr-v1"
        localization_dir = subtitle_dir.parent / "localization"
        localization_dir.mkdir(parents=True, exist_ok=True)
        subtitle_dir.mkdir(parents=True, exist_ok=True)
        origin_video = self.krillin.ensure_origin_video(
            source_url,
            localization_dir,
        )
        audio_path = localization_dir / "source_audio_for_asr.wav"
        subtitle_path = subtitle_dir / "english_source_asr.en.srt"
        receipt_path = subtitle_dir / "english_source_asr_receipt.json"
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise FileNotFoundError("ffmpeg is required for source audio ASR")
        if not audio_path.is_file():
            extracted = subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-i",
                    str(origin_video),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    str(audio_path),
                ],
                capture_output=True,
                text=True,
                timeout=60 * 30,
            )
            if extracted.returncode != 0:
                raise RuntimeError(
                    "source audio extraction for ASR failed: "
                    f"{extracted.stderr[-1000:]}"
                )
        audio_sha256 = self._file_sha256(audio_path)
        if receipt_path.is_file() and subtitle_path.is_file():
            try:
                cached = json.loads(
                    receipt_path.read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                cached = {}
            cached_cues = parse_srt(
                subtitle_path.read_text(encoding="utf-8-sig")
            )
            if (
                cached.get("protocol") == protocol
                and cached.get("input_audio_sha256") == audio_sha256
                and cached.get("provider") == "local-qwen3-asr-1.7b"
                and cached_cues
                and subtitle_overlap_count(cached_cues) == 0
            ):
                return subtitle_path, "local_qwen3_asr_en"

        started = time.monotonic()
        client = LocalAudioAnalysisClient(
            self.settings.dubbing_analysis_url,
            timeout_seconds=self.settings.dubbing_analysis_timeout_seconds,
        )
        try:
            transcription = dict(
                client.transcribe(audio_path, language="en")
            )
        except Exception as exc:
            response = getattr(exc, "response", None)
            detail = ""
            if response is not None:
                try:
                    body = response.json()
                except (TypeError, ValueError):
                    body = {}
                detail = str(
                    body.get("detail") if isinstance(body, dict) else ""
                )
            if (
                getattr(response, "status_code", None) == 400
                and "empty transcript" in detail.casefold()
            ):
                raise SourceNotLocalizableError(
                    "source has no YouTube captions and local ASR "
                    "found no dialogue"
                ) from exc
            raise
        transcript = str(transcription.get("transcript") or "").strip()
        words = transcription.get("words") or []
        if not isinstance(words, list):
            raise ValueError("local source ASR returned invalid word timestamps")
        rendered = srt_from_transcription(transcript, words)
        cues = parse_srt(rendered)
        visible = re.sub(r"\s+", "", "".join(cue.text for cue in cues))
        latin_count = len(re.findall(r"[A-Za-z]", visible))
        if not visible or latin_count / len(visible) < 0.35:
            raise ValueError(
                "local ASR did not produce a useful English source transcript"
            )
        subtitle_path.write_text(rendered, encoding="utf-8")
        receipt = {
            "protocol": protocol,
            "input_audio_sha256": audio_sha256,
            "provider": "local-qwen3-asr-1.7b",
            "fallback_from": "youtube_caption_track",
            "model_versions": {
                str(key): str(value)
                for key, value in (
                    transcription.get("model_versions") or {}
                ).items()
            },
            "transcript_sha256": hashlib.sha256(
                transcript.encode("utf-8")
            ).hexdigest(),
            "transcript_char_count": len(visible),
            "latin_char_ratio": round(latin_count / len(visible), 4),
            "word_timestamp_count": len(words),
            "cue_count": len(cues),
            "overlap_count": subtitle_overlap_count(cues),
            "transcription_chunk_count": int(
                transcription.get("transcription_chunk_count") or 1
            ),
            "transcription_window_seconds": int(
                transcription.get("transcription_window_seconds") or 0
            ),
            "transcription_overlap_seconds": int(
                transcription.get("transcription_overlap_seconds") or 0
            ),
            "transcription_execution": str(
                transcription.get("transcription_execution") or ""
            ),
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }
        receipt_path.write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return subtitle_path, "local_qwen3_asr_en"

    def separate_audio(self, candidate_id: str) -> dict[str, Any]:
        candidate = self.store.get_candidate(candidate_id)
        self._require_approved(candidate)
        workdir = self.settings.work_dir / candidate_id / "localization"
        origin_video = self.krillin.ensure_origin_video(
            candidate["source_url"], workdir
        )
        output_dir = workdir / "audio_separation"
        started = utc_now()
        input_hash = self.krillin.audio_separator.input_hash(origin_video)
        try:
            result = self.krillin.audio_separator.separate(
                origin_video, output_dir
            )
            outputs = result["outputs"]
            self.store.save_artifact(
                candidate_id,
                "background_audio",
                Path(outputs["background_preserved"]["path"]),
            )
            self.store.save_artifact(
                candidate_id,
                "removed_speech",
                Path(outputs["speech_removed"]["path"]),
            )
            receipt_path = output_dir / "audio_separator_receipt.json"
            self.store.save_artifact(
                candidate_id,
                "audio_separation_receipt",
                receipt_path,
            )
            self.store.add_receipt(
                candidate_id,
                "audio_separate",
                "succeeded",
                input_hash,
                result,
                started,
            )
            return result
        except AudioSeparationError as exc:
            payload = {
                **exc.receipt,
                "error": str(exc),
            }
            self.store.add_receipt(
                candidate_id,
                "audio_separate",
                "failed",
                input_hash,
                payload,
                started,
            )
            raise
        except Exception as exc:
            self.store.add_receipt(
                candidate_id,
                "audio_separate",
                "failed",
                input_hash,
                {
                    "error": f"{type(exc).__name__}: {exc}",
                    "category": "orchestration",
                },
                started,
            )
            raise

    def create_topic_selection_batch(
        self,
        *,
        excluded_source_ids: set[str] | None = None,
        seed: str | None = None,
        resume: bool = False,
        content_source: Any | None = None,
        performance_model: Any | None = None,
    ) -> dict[str, Any]:
        """Score 20 followed videos plus 10 same-topic YouTube discoveries."""
        if not self.settings.selection_pi_enabled:
            raise RuntimeError("Pi topic-editor selection is disabled")
        creator_count = self.settings.selection_creator_sample_size
        videos_per_creator = self.settings.selection_videos_per_creator
        related_candidate_count = self.settings.selection_related_video_count
        if (
            creator_count != 10
            or videos_per_creator != 2
            or related_candidate_count != 10
        ):
            raise RuntimeError(
                "production selection contract requires exactly 10 creators "
                "x 2 videos plus 10 same-topic YouTube videos"
            )
        excluded = excluded_source_ids or set()
        score_profile = self.selection_calibrator.profile()
        scoring_version = SCORING_VERSION
        if score_profile["version"] != "base":
            scoring_version += f"+{score_profile['version']}"
        seed_value = seed or uuid.uuid4().hex
        rng = random.Random(seed_value)
        resumable_batch = None
        if resume:
            resumable_batch = next(
                (
                    batch
                    for batch in self.store.list_selection_batches(limit=500)
                    if batch["seed"] == seed_value
                    and batch["scoring_version"] == scoring_version
                    and batch["status"]
                    in {"scoring", "failed", "ready_for_production"}
                ),
                None,
            )
            if (
                resumable_batch is not None
                and resumable_batch["status"] == "ready_for_production"
            ):
                return resumable_batch
        creators = list(self.store.list_creators())
        if len(creators) < creator_count:
            raise RuntimeError(
                f"selection requires {creator_count} enabled followed creators; "
                f"only {len(creators)} are available"
            )
        rng.shuffle(creators)
        unavailable_candidate_ids = {
            score["candidate_id"]
            for score in self.store.list_selection_scores()
            if score["pool_status"] in {"selected", "published"}
        }
        eligible_states = {
            CandidateState.DISCOVERED.value,
            CandidateState.PREDICTED.value,
            CandidateState.PREPARED.value,
            CandidateState.APPROVED.value,
        }
        chosen_creators: list[dict[str, Any]] = []
        chosen_candidates: list[dict[str, Any]] = []
        discovery_errors: list[dict[str, str]] = []

        expected_followed_candidates = creator_count * videos_per_creator
        expected_candidates = (
            expected_followed_candidates + related_candidate_count
        )
        related_candidate_ids: set[str] = set()
        related_topics: list[str] = []
        if resumable_batch is not None:
            batch_id = resumable_batch["id"]
            batch_payload = dict(resumable_batch["payload"])
            chosen_creators = [
                self.store.get_creator(creator_id)
                for creator_id in batch_payload.get("creator_ids") or []
            ]
            chosen_candidates = [
                self.store.get_candidate(candidate_id)
                for candidate_id in batch_payload.get("candidate_ids") or []
            ]
            related_candidate_ids = set(
                batch_payload.get("related_candidate_ids") or []
            )
            related_topics = list(batch_payload.get("related_topics") or [])
            if (
                len(chosen_creators) != creator_count
                or len(chosen_candidates) != expected_candidates
                or len(related_candidate_ids) != related_candidate_count
                or not related_candidate_ids.issubset(
                    {candidate["id"] for candidate in chosen_candidates}
                )
                or any(
                    candidate.get("source_id") in excluded
                    or (candidate.get("metadata") or {}).get("bilibili_bvid")
                    for candidate in chosen_candidates
                )
            ):
                raise RuntimeError(
                    "frozen campaign selection batch is no longer eligible"
                )
            previous_error = batch_payload.pop("error", "")
            if previous_error:
                errors = list(batch_payload.get("attempt_errors") or [])
                errors.append(
                    {
                        "error": previous_error,
                        "failed_at": resumable_batch["updated_at"],
                    }
                )
                batch_payload["attempt_errors"] = errors[-20:]
            batch_payload["resume_count"] = (
                int(batch_payload.get("resume_count") or 0) + 1
            )
            batch_payload["resumed_at"] = utc_now()
            self.store.update_selection_batch(
                batch_id,
                status="scoring",
                payload=batch_payload,
            )
        else:
            for creator in creators:
                try:
                    discovered = self.discovery.discover_creator(
                        creator, include_archive=True
                    )
                    self._persist_creator_statistics_from_candidates(
                        creator, discovered
                    )
                    for item in discovered:
                        self.store.upsert_candidate(item)
                        self.predict_candidate(item.id)
                except Exception as exc:
                    discovery_errors.append(
                        {
                            "creator_id": creator["id"],
                            "creator_name": creator["name"],
                            "error": f"{type(exc).__name__}: {exc}"[-1000:],
                        }
                    )
                inventory = [
                    candidate
                    for candidate in self.store.list_candidates()
                    if (
                        candidate.get("creator_id") == creator["id"]
                        and candidate.get("state") in eligible_states
                        and candidate.get("id") not in unavailable_candidate_ids
                        and candidate.get("source_id") not in excluded
                        and candidate.get("source_id") != "vertical-slice-demo"
                        and not (candidate.get("metadata") or {}).get(
                            "bilibili_bvid"
                        )
                    )
                ]
                if len(inventory) < videos_per_creator:
                    discovery_errors.append(
                        {
                            "creator_id": creator["id"],
                            "creator_name": creator["name"],
                            "error": (
                                "fewer than 2 unselected videos are available "
                                f"({len(inventory)})"
                            ),
                        }
                    )
                    continue
                chosen_creators.append(creator)
                chosen_candidates.extend(
                    rng.sample(inventory, videos_per_creator)
                )
                if len(chosen_creators) == creator_count:
                    break

            if (
                len(chosen_creators) != creator_count
                or len(chosen_candidates) != expected_followed_candidates
            ):
                raise RuntimeError(
                    "could not construct the exact 10x2 followed portion; "
                    f"eligible_creators={len(chosen_creators)}, "
                    f"candidates={len(chosen_candidates)}"
                )

            creator_topics_by_id = {
                creator["id"]: [
                    str(topic).strip()
                    for topic in (creator.get("topics") or [])
                    if str(topic).strip()
                ]
                for creator in chosen_creators
            }
            related_topics = list(
                dict.fromkeys(
                    topic
                    for topics in creator_topics_by_id.values()
                    for topic in topics
                )
            )
            related_topics.extend(
                title
                for title in dict.fromkeys(
                    str(candidate.get("title") or "").strip()[:120]
                    for candidate in chosen_candidates
                    if (
                        not creator_topics_by_id.get(
                            str(candidate.get("creator_id") or "")
                        )
                        and str(candidate.get("title") or "").strip()
                    )
                )
                if title not in related_topics
            )
            if not related_topics:
                raise RuntimeError(
                    "the selected followed videos have neither topic labels "
                    "nor usable titles; same-topic YouTube expansion cannot "
                    "be constructed"
                )

            followed_source_ids = {
                candidate["source_id"] for candidate in chosen_candidates
            }
            known_channel_ids = {
                str(creator.get("channel_id") or "").strip()
                for creator in self.store.list_creators(enabled_only=False)
                if str(creator.get("channel_id") or "").strip()
            }
            discover_related = (
                content_source.discover_related_topics
                if content_source is not None
                else self.discover_related_topics
            )
            related_result = dict(
                discover_related(
                    related_topics,
                    related_candidate_count,
                    seed=f"{seed_value}:related-topics",
                    max_topic_queries=(
                        self.settings.selection_related_topic_query_limit
                    ),
                    excluded_source_ids=(
                        followed_source_ids
                        | excluded
                        | {
                            self.store.get_candidate(candidate_id)["source_id"]
                            for candidate_id in unavailable_candidate_ids
                        }
                    ),
                    excluded_channel_ids=known_channel_ids,
                    performance_model=performance_model,
                )
            )
            related_ids = list(
                dict.fromkeys(related_result.get("candidate_ids") or [])
            )
            if len(related_ids) != related_candidate_count:
                raise RuntimeError(
                    "same-topic YouTube discovery did not return exactly "
                    f"{related_candidate_count} unique videos"
                )
            related_candidates = [
                self.store.get_candidate(candidate_id)
                for candidate_id in related_ids
            ]
            if any(
                candidate.get("source_id") in followed_source_ids
                or (candidate.get("metadata") or {}).get("selection_origin")
                != "youtube_related_topic"
                for candidate in related_candidates
            ):
                raise RuntimeError(
                    "same-topic YouTube discovery violated source separation"
                )
            related_candidate_ids = set(related_ids)
            chosen_candidates.extend(related_candidates)

            batch_id = str(uuid.uuid4())
            batch_payload = {
                "contract": {
                    "creator_sample_size": creator_count,
                    "videos_per_creator": videos_per_creator,
                    "followed_candidate_count": expected_followed_candidates,
                    "related_candidate_count": related_candidate_count,
                    "candidate_count": expected_candidates,
                    "sampling": (
                        "seeded-random-without-replacement-plus-"
                        "same-topic-youtube-expansion"
                    ),
                },
                "creator_ids": [
                    creator["id"] for creator in chosen_creators
                ],
                "candidate_ids": [
                    candidate["id"] for candidate in chosen_candidates
                ],
                "followed_candidate_ids": [
                    candidate["id"]
                    for candidate in chosen_candidates
                    if candidate["id"] not in related_candidate_ids
                ],
                "related_candidate_ids": sorted(related_candidate_ids),
                "related_topics": related_topics,
                "related_discovery": related_result,
                "discovery_errors": discovery_errors,
                "resume_count": 0,
            }
            self.store.create_selection_batch(
                batch_id=batch_id,
                seed=seed_value,
                scoring_version=scoring_version,
                status="scoring",
                payload=batch_payload,
            )

        creators_by_id = {creator["id"]: creator for creator in chosen_creators}
        cached: dict[str, dict[str, Any]] = {}
        agent_candidates: list[dict[str, Any]] = []
        objective_by_id: dict[str, dict[str, Any]] = {}
        try:
            for candidate in chosen_candidates:
                candidate_id = candidate["id"]
                previous = self.store.get_selection_score(
                    candidate_id, scoring_version
                )
                if previous and previous["pool_status"] == "available":
                    cached[candidate_id] = previous["payload"]
                    cached_subjective = previous["payload"]["subjective"]
                else:
                    cached_subjective = None
                checks = self.store.list_dedupe_checks(
                    "candidate", candidate_id
                )
                if checks:
                    dedupe = checks[0]
                else:
                    try:
                        dedupe = self.check_candidate_duplicate(candidate_id)
                    except Exception as exc:
                        dedupe = {
                            "status": "error",
                            "error": f"{type(exc).__name__}: {exc}"[-1000:],
                        }
                objective = objective_score(
                    candidate,
                    creators_by_id.get(candidate["creator_id"]),
                    dedupe,
                    weights=score_profile["weights"],
                )
                objective_by_id[candidate_id] = objective
                metadata = candidate.get("metadata") or {}
                agent_candidates.append(
                    {
                        "candidate_id": candidate_id,
                        "selection_origin": (
                            "youtube_related_topic"
                            if candidate_id in related_candidate_ids
                            else "followed_creator"
                        ),
                        "source_id": candidate["source_id"],
                        "source_url": candidate["source_url"],
                        "creator_id": candidate["creator_id"],
                        "creator_name": candidate["creator_name"],
                        "title": candidate["title"],
                        "description": metadata.get(
                            "source_description", ""
                        ),
                        "topic": candidate.get("topic", ""),
                        "published_at": candidate.get("published_at", ""),
                        "duration_seconds": candidate.get(
                            "duration_seconds", 0
                        ),
                        "source_metrics": {
                            "views": candidate.get("views", 0),
                            "likes": candidate.get("likes", 0),
                            "comments": candidate.get("comments", 0),
                            "creator_subscriber_count": metadata.get(
                                "creator_subscriber_count", 0
                            ),
                        },
                        "objective": objective,
                        "cached_subjective": cached_subjective,
                    }
                )

            if len(cached) == expected_candidates:
                agent_result = {
                    "protocol": SUBJECTIVE_AGENT_VERSION,
                    "model": "cache",
                    "scores": [
                        cached[item["candidate_id"]]["subjective"]
                        for item in agent_candidates
                    ],
                    "audit_events": [
                        {
                            "event": "full_batch_cache_hit",
                            "candidate_count": expected_candidates,
                        }
                    ],
                    "usage": {},
                }
            else:
                agent_result = self.topic_editor.score_batch(
                    agent_candidates,
                    cached_scores=cached,
                )
        except Exception as exc:
            batch_payload["error"] = f"{type(exc).__name__}: {exc}"[-4000:]
            self.store.update_selection_batch(
                batch_id,
                status="failed",
                payload=batch_payload,
            )
            raise

        subjective_by_id = {
            score["candidate_id"]: score for score in agent_result["scores"]
        }
        scored: list[dict[str, Any]] = []
        for candidate in chosen_candidates:
            candidate_id = candidate["id"]
            receipt = combine_score(
                objective_by_id[candidate_id],
                subjective_by_id[candidate_id],
                weights=score_profile["weights"],
                scoring_version=scoring_version,
            )
            receipt.update(
                {
                    "candidate_id": candidate_id,
                    "batch_id": batch_id,
                    "cache_reused": candidate_id in cached,
                    "selection_origin": (
                        "youtube_related_topic"
                        if candidate_id in related_candidate_ids
                        else "followed_creator"
                    ),
                    "candidate_snapshot": {
                        key: candidate.get(key)
                        for key in (
                            "source_id",
                            "source_url",
                            "creator_id",
                            "creator_name",
                            "title",
                            "topic",
                            "published_at",
                            "duration_seconds",
                            "views",
                            "likes",
                            "comments",
                        )
                    },
                }
            )
            receipt["authorization_eligible"] = (
                candidate.get("license_status") in AUTHORIZED
                and bool(candidate.get("authorization_ref"))
            )
            scored.append(receipt)

        eligible = [item for item in scored if not item.get("hard_block")]
        if not eligible:
            batch_payload.update(
                {
                    "scores": scored,
                    "agent": {
                        "model": agent_result.get("model"),
                        "audit_events": agent_result.get("audit_events", []),
                        "usage": agent_result.get("usage", {}),
                    },
                }
            )
            self.store.update_selection_batch(
                batch_id,
                status="blocked",
                payload=batch_payload,
            )
            raise RuntimeError("all 30 selection candidates were hard-blocked")
        winner = max(
            eligible,
            key=lambda item: (
                float(item["total_score"]),
                item["candidate_id"],
            ),
        )
        for receipt in scored:
            pool_status = (
                "selected"
                if receipt["candidate_id"] == winner["candidate_id"]
                else "available"
            )
            self.store.save_selection_score(
                candidate_id=receipt["candidate_id"],
                scoring_version=scoring_version,
                batch_id=batch_id,
                total_score=float(receipt["total_score"]),
                pool_status=pool_status,
                payload=receipt,
            )
        selected = self.store.get_candidate(winner["candidate_id"])
        auto_followed_creator = None
        if selected["id"] in related_candidate_ids:
            auto_followed_creator = self._auto_follow_selected_creator(
                selected,
                batch_id=batch_id,
            )
            selected = self.store.get_candidate(selected["id"])
        metadata = dict(selected.get("metadata") or {})
        metadata["topic_selection"] = {
            "batch_id": batch_id,
            "scoring_version": scoring_version,
            "total_score": winner["total_score"],
            "selection_origin": winner["selection_origin"],
            "selected_at": utc_now(),
        }
        selected = self.store.update_candidate(
            selected["id"], metadata=metadata
        )
        status = (
            "ready_for_production"
            if winner["authorization_eligible"]
            else "awaiting_authorization"
        )
        batch_payload.update(
            {
                "ranking": [
                    {
                        "rank": index + 1,
                        "candidate_id": item["candidate_id"],
                        "total_score": item["total_score"],
                        "hard_block": item.get("hard_block", False),
                        "authorization_eligible": item[
                            "authorization_eligible"
                        ],
                        "cache_reused": item.get("cache_reused", False),
                        "selection_origin": item["selection_origin"],
                    }
                    for index, item in enumerate(
                        sorted(
                            scored,
                            key=lambda value: (
                                not bool(value.get("hard_block")),
                                float(value["total_score"]),
                            ),
                            reverse=True,
                        )
                    )
                ],
                "selected_candidate_id": selected["id"],
                "selected_origin": winner["selection_origin"],
                "auto_followed_creator": auto_followed_creator,
                "production_ready": winner["authorization_eligible"],
                "agent": {
                    "model": agent_result.get("model"),
                    "audit_events": agent_result.get("audit_events", []),
                    "usage": agent_result.get("usage", {}),
                },
            }
        )
        return self.store.update_selection_batch(
            batch_id,
            status=status,
            selected_candidate_id=selected["id"],
            payload=batch_payload,
        )

    def run_production_campaign(
        self,
        campaign_id: str,
        *,
        target_count: int = 10,
        stage_callback: StageCallback | None = None,
        publisher: Any | None = None,
        subtitle_translator: Any | None = None,
        audio_separator: Any | None = None,
        intelligence_provider: Any | None = None,
        cover_producer: Any | None = None,
    ) -> dict[str, Any]:
        """Publish a recoverable sequence and search again between rounds."""
        if not campaign_id.strip():
            raise ValueError("campaign_id is required")
        if target_count < 1 or target_count > 100:
            raise ValueError("target_count must be between 1 and 100")

        def campaign_candidates() -> list[dict[str, Any]]:
            return [
                candidate
                for candidate in self.store.list_candidates()
                if (
                    (candidate.get("metadata") or {})
                    .get("production_campaign", {})
                    .get("id")
                    == campaign_id
                )
            ]

        existing = campaign_candidates()
        resumed = bool(existing)
        while True:
            current = campaign_candidates()
            published = [
                candidate
                for candidate in current
                if candidate.get("state") == CandidateState.PUBLISHED.value
                and re.fullmatch(
                    r"BV[0-9A-Za-z]{10}",
                    str(
                        (candidate.get("metadata") or {}).get(
                            "bilibili_bvid", ""
                        )
                    ),
                )
            ]
            if len(published) >= target_count:
                published.sort(
                    key=lambda item: int(
                        (
                            (item.get("metadata") or {})
                            .get("production_campaign", {})
                            .get("round")
                            or 0
                        )
                    )
                )
                return {
                    "campaign_id": campaign_id,
                    "target_count": target_count,
                    "published_count": len(published),
                    "resumed": resumed,
                    "publications": [
                        {
                            "round": (
                                (item.get("metadata") or {})
                                .get("production_campaign", {})
                                .get("round")
                            ),
                            "candidate_id": item["id"],
                            "source_id": item["source_id"],
                            "creator_name": item["creator_name"],
                            "bvid": (item.get("metadata") or {}).get(
                                "bilibili_bvid"
                            ),
                        }
                        for item in published[:target_count]
                    ],
                    "feedback_skipped": True,
                }

            pending = [
                candidate
                for candidate in current
                if candidate.get("state")
                not in {
                    CandidateState.PUBLISHED.value,
                    CandidateState.REJECTED.value,
                    CandidateState.FAILED.value,
                }
            ]
            if pending:
                selected = min(
                    pending,
                    key=lambda item: int(
                        (
                            (item.get("metadata") or {})
                            .get("production_campaign", {})
                            .get("round")
                            or target_count + 1
                        )
                    ),
                )
                round_number = int(
                    (
                        (selected.get("metadata") or {})
                        .get("production_campaign", {})
                        .get("round")
                        or len(published) + 1
                    )
                )
            else:
                round_number = len(published) + 1
                selection_attempt = (
                    sum(
                        int(
                            (
                                (item.get("metadata") or {})
                                .get("production_campaign", {})
                                .get("round")
                                or 0
                            )
                        )
                        == round_number
                        for item in current
                    )
                    + 1
                )
                self._notify_stage(
                    stage_callback,
                    "round_selection_batch",
                    "started",
                    campaign_id=campaign_id,
                    round=round_number,
                )
                selection_batch = self.create_topic_selection_batch(
                    excluded_source_ids={
                        item["source_id"] for item in current
                    },
                    seed=(
                        "production-campaign-selection-v1:"
                        f"{campaign_id}:round:{round_number}"
                        + (
                            ""
                            if selection_attempt == 1
                            else f":attempt:{selection_attempt}"
                        )
                    ),
                    resume=True,
                )
                self._notify_stage(
                    stage_callback,
                    "round_selection_batch",
                    "succeeded",
                    campaign_id=campaign_id,
                    round=round_number,
                    result={
                        "batch_id": selection_batch["id"],
                        "status": selection_batch["status"],
                        "selected_candidate_id": selection_batch[
                            "selected_candidate_id"
                        ],
                    },
                )
                selected = self.store.get_candidate(
                    selection_batch["selected_candidate_id"]
                )
                metadata = dict(selected.get("metadata") or {})
                metadata["production_campaign"] = {
                    "id": campaign_id,
                    "round": round_number,
                    "status": selection_batch["status"],
                    "selection_batch_id": selection_batch["id"],
                    "selection_attempt": selection_attempt,
                    "selected_at": utc_now(),
                }
                selected = self.store.update_candidate(
                    selected["id"], metadata=metadata
                )
                self._notify_stage(
                    stage_callback,
                    "round_selection",
                    "succeeded",
                    campaign_id=campaign_id,
                    round=round_number,
                    result={
                        "candidate_id": selected["id"],
                        "source_id": selected["source_id"],
                        "creator_name": selected["creator_name"],
                        "selection_batch_id": selection_batch["id"],
                        "score": (
                            selection_batch["payload"]
                            .get("ranking", [{}])[0]
                            .get("total_score")
                        ),
                    },
                )

            creator = self.store.get_creator(selected["creator_id"])
            if (
                creator.get("license_status") in AUTHORIZED
                and creator.get("authorization_ref")
            ):
                if (
                    selected.get("license_status")
                    != creator.get("license_status")
                    or selected.get("authorization_ref")
                    != creator.get("authorization_ref")
                ):
                    selected = self.store.update_candidate(
                        selected["id"],
                        license_status=creator["license_status"],
                        authorization_ref=creator["authorization_ref"],
                    )
            else:
                metadata = dict(selected.get("metadata") or {})
                campaign = dict(metadata.get("production_campaign") or {})
                campaign["status"] = "awaiting_authorization"
                metadata["production_campaign"] = campaign
                self.store.update_candidate(
                    selected["id"], metadata=metadata
                )
                raise PermissionError(
                    "the highest-scoring topic is awaiting creator "
                    f"authorization: {selected['creator_name']} / "
                    f"{selected['title']}"
                )

            try:
                production = self.run_production(
                    selected["id"],
                    execute_publish=True,
                    stage_callback=stage_callback,
                    publisher=publisher,
                    subtitle_translator=subtitle_translator,
                    audio_separator=audio_separator,
                    intelligence_provider=intelligence_provider,
                    cover_producer=cover_producer,
                )
            except SourceNotLocalizableError as exc:
                rejected = self.store.get_candidate(selected["id"])
                metadata = dict(rejected.get("metadata") or {})
                campaign = dict(metadata.get("production_campaign") or {})
                campaign.update(
                    {
                        "id": campaign_id,
                        "round": round_number,
                        "status": "rejected_not_localizable",
                        "last_error": f"{type(exc).__name__}: {exc}"[-1000:],
                        "rejected_at": utc_now(),
                    }
                )
                metadata["production_campaign"] = campaign
                self.store.update_candidate(
                    selected["id"],
                    state=CandidateState.REJECTED.value,
                    metadata=metadata,
                )
                self.store.mark_selection_pool_status(
                    selected["id"],
                    (
                        (metadata.get("topic_selection") or {}).get(
                            "scoring_version"
                        )
                        or SCORING_VERSION
                    ),
                    "rejected",
                )
                self._notify_stage(
                    stage_callback,
                    "round_source_rejected",
                    "succeeded",
                    campaign_id=campaign_id,
                    round=round_number,
                    candidate_id=selected["id"],
                    source_id=selected["source_id"],
                    reason=str(exc),
                )
                continue
            except Exception as exc:
                failed = self.store.get_candidate(selected["id"])
                metadata = dict(failed.get("metadata") or {})
                campaign = dict(metadata.get("production_campaign") or {})
                campaign.update(
                    {
                        "id": campaign_id,
                        "round": round_number,
                        "status": "production_failed",
                        "last_error": f"{type(exc).__name__}: {exc}"[-1000:],
                        "failed_at": utc_now(),
                    }
                )
                metadata["production_campaign"] = campaign
                self.store.update_candidate(
                    selected["id"], metadata=metadata
                )
                raise
            publication = production.get("publication") or {}
            bvid = str(publication.get("bvid") or "")
            if not production.get("published") or not re.fullmatch(
                r"BV[0-9A-Za-z]{10}", bvid
            ):
                raise RuntimeError(
                    "campaign production did not return a verified Bilibili BV id"
                )
            completed = self.store.get_candidate(selected["id"])
            metadata = dict(completed.get("metadata") or {})
            campaign = dict(metadata.get("production_campaign") or {})
            campaign.update(
                {
                    "id": campaign_id,
                    "round": round_number,
                    "status": "published",
                    "bvid": bvid,
                    "published_at": utc_now(),
                    "feedback_skipped": True,
                }
            )
            metadata["production_campaign"] = campaign
            self.store.update_candidate(
                selected["id"],
                state=CandidateState.PUBLISHED.value,
                metadata=metadata,
            )
            self.store.mark_selection_pool_status(
                selected["id"],
                (
                    (metadata.get("topic_selection") or {}).get(
                        "scoring_version"
                    )
                    or SCORING_VERSION
                ),
                "published",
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
    ) -> dict[str, Any]:
        """Run the authorized candidate through the complete recoverable chain."""
        candidate = self.store.get_candidate(candidate_id)
        if candidate["state"] != CandidateState.APPROVED.value:
            if not self.settings.unattended_mode:
                raise PermissionError(
                    "candidate is waiting for the configured approval gate"
                )
            self._notify_stage(stage_callback, "approval_gate", "started")
            try:
                approval = self.approve(candidate_id, automated=True)
            except Exception as exc:
                self._notify_stage(
                    stage_callback,
                    "approval_gate",
                    "failed",
                    error=f"{type(exc).__name__}: {exc}",
                )
                raise
            self._notify_stage(
                stage_callback,
                "approval_gate",
                "succeeded",
                result={"state": approval["state"], "mode": "unattended"},
            )
            candidate = approval

        if candidate["state"] != CandidateState.APPROVED.value:
            raise PermissionError("candidate did not pass the configured approval gate")

        postproduction = None
        cached_quality = self._cached_quality_gate(candidate_id)
        if cached_quality is not None:
            localization = {
                "ok": True,
                "dry_run": False,
                "cached": True,
                "cache_reason": "quality-gate artifact fingerprint matched",
                "artifacts": self.store.artifacts(candidate_id),
            }
            self._notify_stage(
                stage_callback,
                "subtitle_full_context",
                "succeeded",
                result={"cached": True},
            )
            self._notify_stage(
                stage_callback,
                "audio_separation",
                "succeeded",
                result={"cached": True},
            )
            for stage in ("dubbing", "mix", "render"):
                self._notify_stage(
                    stage_callback,
                    stage,
                    "succeeded",
                    result={"cached": True},
                )
            quality = cached_quality
            self._notify_stage(
                stage_callback,
                "quality_gate",
                "succeeded",
                result=quality,
            )
        else:
            cached_localization = self._cached_localization(candidate_id)
            if cached_localization is not None:
                localization = cached_localization
                self._notify_stage(
                    stage_callback,
                    "subtitle_full_context",
                    "succeeded",
                    result={"cached": True},
                )
                self._notify_stage(
                    stage_callback,
                    "audio_separation",
                    "succeeded",
                    result={"cached": True},
                )
                for stage in ("dubbing", "mix", "render"):
                    self._notify_stage(
                        stage_callback,
                        stage,
                        "succeeded",
                        result={"cached": True},
                    )
            else:
                localization = self.localize(
                    candidate_id,
                    dry_run=False,
                    stage_callback=stage_callback,
                    subtitle_translator=subtitle_translator,
                    audio_separator=audio_separator,
                )
            self._notify_stage(stage_callback, "title_generation", "started")
            try:
                enrich = (
                    intelligence_provider.enrich_candidate
                    if intelligence_provider is not None
                    else self.enrich_candidate
                )
                intelligence = dict(enrich(candidate_id))
            except Exception as exc:
                self._notify_stage(
                    stage_callback,
                    "title_generation",
                    "failed",
                    error=f"{type(exc).__name__}: {exc}",
                )
                raise
            self._notify_stage(
                stage_callback,
                "title_generation",
                "succeeded",
                result=intelligence,
            )
            prepared = self.prepare(
                candidate_id,
                stage_callback=stage_callback,
                cover_producer=(
                    cover_producer.generate_cover
                    if cover_producer is not None
                    else None
                ),
            )
            postproduction = {
                "intelligence": intelligence,
                "publication_artifacts": prepared,
            }
            self._notify_stage(stage_callback, "quality_gate", "started")
            try:
                quality = self.quality_gate(candidate_id)
            except Exception as exc:
                self._notify_stage(
                    stage_callback,
                    "quality_gate",
                    "failed",
                    error=f"{type(exc).__name__}: {exc}",
                )
                raise
            self._notify_stage(
                stage_callback, "quality_gate", "succeeded", result=quality
            )

        should_publish = (
            self.settings.unattended_mode and self.settings.publish_enabled
            if execute_publish is None
            else execute_publish
        )
        publication = None
        if should_publish:
            self._notify_stage(stage_callback, "publish", "started")
            try:
                publication = self.publish(
                    candidate_id,
                    execute=True,
                    publisher=publisher,
                )
            except Exception as exc:
                self._notify_stage(
                    stage_callback,
                    "publish",
                    "failed",
                    error=f"{type(exc).__name__}: {exc}",
                )
                raise
            self._notify_stage(
                stage_callback, "publish", "succeeded", result=publication
            )
        return {
            "candidate_id": candidate_id,
            "unattended": self.settings.unattended_mode,
            "localization": localization,
            "postproduction": postproduction,
            "quality_gate": quality,
            "publication": publication,
            "published": publication is not None,
        }

    def quality_gate(self, candidate_id: str) -> dict[str, Any]:
        candidate = self.store.get_candidate(candidate_id)
        self._require_approved(candidate)
        artifacts = self.store.artifacts(candidate_id)
        required = self._quality_gate_required_artifacts(artifacts)
        missing = [
            kind
            for kind in required
            if kind not in artifacts or not Path(artifacts[kind]).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                "quality gate missing artifacts: " + ", ".join(missing)
            )
        empty = [
            kind
            for kind in required
            if Path(artifacts[kind]).stat().st_size == 0
        ]
        if empty:
            raise ValueError(
                "quality gate found empty artifacts: " + ", ".join(empty)
            )
        dubbing_evidence = (
            self._validate_dubbing_artifacts(artifacts)
            if "dubbing_run_receipt" in required
            else {"mode": "native_target", "dubbing_bypassed": True}
        )
        subtitle_layout = None
        if "native_target_subtitle" in required:
            subtitle_cues = parse_srt(
                Path(artifacts["native_target_subtitle"]).read_text(
                    encoding="utf-8-sig"
                )
            )
            if not subtitle_cues:
                raise ValueError("quality gate found no native subtitle cues")
            overlaps = subtitle_overlap_count(subtitle_cues)
            if overlaps:
                raise ValueError(
                    "quality gate found overlapping native subtitle cues: "
                    f"{overlaps}"
                )
            subtitle_layout = {
                "cue_count": len(subtitle_cues),
                "overlap_count": overlaps,
                "single_track_safe": True,
            }
            if "native_audio_transcription_receipt" in required:
                asr_receipt = json.loads(
                    Path(
                        artifacts["native_audio_transcription_receipt"]
                    ).read_text(encoding="utf-8")
                )
                if (
                    asr_receipt.get("protocol") != "native-chinese-asr-v1"
                    or asr_receipt.get("provider")
                    != "local-qwen3-asr-1.7b"
                    or int(asr_receipt.get("word_timestamp_count") or 0) <= 0
                    or int(asr_receipt.get("overlap_count") or 0) != 0
                ):
                    raise ValueError(
                        "quality gate found invalid native Chinese ASR evidence"
                    )
                if asr_receipt.get(
                    "input_audio_sha256"
                ) != self._file_sha256(
                    Path(artifacts["native_audio_for_asr"])
                ):
                    raise ValueError(
                        "native Chinese ASR receipt does not match its audio"
                    )
                subtitle_layout["asr_evidence"] = {
                    "provider": asr_receipt["provider"],
                    "word_timestamp_count": asr_receipt[
                        "word_timestamp_count"
                    ],
                    "fallback_from": asr_receipt.get("fallback_from"),
                }
        started = utc_now()
        result = {
            "ok": True,
            "dubbing_rollout_mode": (
                self.settings.dubbing_rollout_mode
                if "dubbing_run_receipt" in required
                else "not_applicable"
            ),
            "required_artifacts": list(required),
            "sizes": {
                kind: Path(artifacts[kind]).stat().st_size for kind in required
            },
            "dubbing_evidence": dubbing_evidence,
        }
        if subtitle_layout is not None:
            result["subtitle_layout"] = subtitle_layout
        input_hash = self._quality_gate_input_hash(
            candidate_id, artifacts, required
        )
        self.store.add_receipt(
            candidate_id,
            "quality_gate",
            "succeeded",
            input_hash,
            result,
            started,
        )
        return result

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
        candidate = self.store.get_candidate(candidate_id)
        return self._hash(
            {
                "localized_publish_title": self._localized_title_fingerprint(candidate),
                "artifacts": {
                    kind: self._file_sha256(Path(artifacts[kind]))
                    for kind in required
                },
            }
        )

    def _cached_quality_gate(
        self, candidate_id: str
    ) -> dict[str, Any] | None:
        artifacts = self.store.artifacts(candidate_id)
        required = self._quality_gate_required_artifacts(artifacts)
        if any(
            kind not in artifacts
            or not Path(artifacts[kind]).is_file()
            or Path(artifacts[kind]).stat().st_size == 0
            for kind in required
        ):
            return None
        receipt = self.store.latest_stage_receipt(
            candidate_id, "quality_gate", status="succeeded"
        )
        if receipt is None:
            return None
        try:
            current_input_hash = self._quality_gate_input_hash(
                candidate_id, artifacts, required
            )
        except (PermissionError, ValueError):
            return None
        if receipt["input_hash"] != current_input_hash:
            return None
        payload = dict(receipt["payload"])
        if not payload.get("ok"):
            return None
        return {
            **payload,
            "cached": True,
            "receipt_id": receipt["id"],
            "finished_at": receipt["finished_at"],
        }

    def _cached_localization(
        self, candidate_id: str
    ) -> dict[str, Any] | None:
        artifacts = self.store.artifacts(candidate_id)
        required = tuple(
            kind
            for kind in self._quality_gate_required_artifacts(artifacts)
            if kind not in {"cover", "description"}
        )
        if any(
            kind not in artifacts
            or not Path(artifacts[kind]).is_file()
            or Path(artifacts[kind]).stat().st_size == 0
            for kind in required
        ):
            return None
        if "dubbing_run_receipt" in required:
            self._validate_dubbing_artifacts(artifacts)
        return {
            "ok": True,
            "dry_run": False,
            "cached": True,
            "cache_reason": "validated localization artifacts matched",
            "artifacts": artifacts,
        }

    @staticmethod
    def _quality_gate_required_artifacts(
        artifacts: dict[str, str],
    ) -> tuple[str, ...]:
        if {
            "native_audio_video",
            "native_target_subtitle",
        } <= artifacts.keys():
            required = [
                "cover",
                "description",
                "native_audio_video",
                "native_target_subtitle",
                "final_video",
            ]
            if "native_audio_transcription_receipt" in artifacts:
                required[4:4] = [
                    "native_audio_for_asr",
                    "native_audio_transcription_receipt",
                ]
            return tuple(required)
        if "voxcpm_sentence_plan" in artifacts:
            return (
                "cover",
                "description",
                "minimax_contextual_subtitle",
                "background_audio",
                "chinese_master_script",
                "semantic_speech_plan",
                "voxcpm_sentence_plan",
                "spoken_text_plan",
                "voxcpm_validation",
                "dubbing_subtitle",
                "dubbing_run_receipt",
                "tts_audio",
                "final_video",
            )
        return (
            "cover",
            "description",
            "minimax_contextual_subtitle",
            "background_audio",
            "source_audio_analysis",
            "speaker_cast",
            "chinese_master_script",
            "dubbing_script",
            "spoken_text_plan",
            "dubbing_validation",
            "dubbing_subtitle",
            "dubbing_run_receipt",
            "tts_audio",
            "final_video",
        )

    def _validate_dubbing_artifacts(
        self,
        artifacts: dict[str, str],
    ) -> dict[str, Any]:
        if "voxcpm_sentence_plan" in artifacts:
            return self._validate_voxcpm_artifacts(artifacts)
        try:
            analysis = json.loads(
                Path(artifacts["source_audio_analysis"]).read_text(
                    encoding="utf-8"
                )
            )
            speaker_cast = json.loads(
                Path(artifacts["speaker_cast"]).read_text(encoding="utf-8")
            )
            script = json.loads(
                Path(artifacts["dubbing_script"]).read_text(encoding="utf-8")
            )
            spoken_text_plan = json.loads(
                Path(artifacts["spoken_text_plan"]).read_text(
                    encoding="utf-8"
                )
            )
            master_cues = load_chinese_master_script(
                Path(artifacts["chinese_master_script"])
            )
            validation = json.loads(
                Path(artifacts["dubbing_validation"]).read_text(
                    encoding="utf-8"
                )
            )
            receipt = json.loads(
                Path(artifacts["dubbing_run_receipt"]).read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, ValueError, KeyError) as exc:
            raise ValueError(
                f"quality gate cannot read dubbing V2 evidence: {exc}"
            ) from exc
        protocol = "speaker-aware-elastic-dubbing-v2"
        if any(
            payload.get("protocol") != protocol
            for payload in (
                analysis,
                speaker_cast,
                script,
                validation,
                receipt,
            )
        ):
            raise ValueError("quality gate found a non-V2 dubbing protocol")
        quality_gate_version = self.settings.dubbing_quality_gate_version
        if any(
            payload.get("quality_gate_version") != quality_gate_version
            for payload in (script, validation, receipt)
        ):
            raise ValueError("quality gate version does not match V2 settings")
        if analysis.get("speaker_limit_saturated"):
            raise ValueError("quality gate found saturated speaker analysis")
        turns = analysis.get("turns") or []
        speaker_ids = {
            str(turn.get("speaker_id") or "")
            for turn in turns
            if isinstance(turn, dict) and turn.get("speaker_id")
        }
        if (
            int(analysis.get("speaker_limit") or 0)
            != self.settings.dubbing_speaker_limit
            or len(speaker_ids) > self.settings.dubbing_speaker_limit
        ):
            raise ValueError("quality gate found invalid speaker analysis")
        if speaker_cast.get("biometric_data_persisted") is not False:
            raise ValueError("quality gate found persisted biometric data")
        if not receipt.get("ok") or not receipt.get("text_conserved"):
            raise ValueError("quality gate found non-conserved dubbing text")
        if (
            receipt.get("spoken_text_plan_applied") is not True
            or spoken_text_plan.get("ok") is not True
            or spoken_text_plan.get("protocol")
            != MASTER_SCRIPT_SPOKEN_TEXT_PROTOCOL
            or spoken_text_plan.get("semantic_rewrite") is not False
            or spoken_text_plan.get("reviewed_by_model") is not False
            or spoken_text_plan.get("model_calls") != 0
            or spoken_text_plan.get("source_text_hash")
            != spoken_text_plan.get("output_text_hash")
        ):
            raise ValueError(
                "quality gate found no valid frozen master-script derivation"
            )
        if receipt.get("speech_cropped") is not False:
            raise ValueError("quality gate found cropped speech")
        if receipt.get("source_audio_uploaded") is not False:
            raise ValueError("quality gate found source-audio upload")
        if (
            receipt.get("performance_gate_passed") is not True
            or float(receipt.get("elapsed_seconds") or 0) <= 0
            or float(receipt.get("elapsed_seconds") or 0)
            > float(receipt.get("performance_budget_seconds") or 0)
            or float(receipt.get("performance_budget_seconds") or 0) > 1800
        ):
            raise ValueError(
                "quality gate found dubbing runtime over the 30-minute budget"
            )
        if not validation.get("all_passed"):
            raise ValueError("quality gate found failed speech validation")
        segments = validation.get("segments") or []
        if not segments or any(not item.get("passed") for item in segments):
            raise ValueError("quality gate requires every speech segment to pass")
        def invalid_segment(item: dict[str, Any]) -> bool:
            adjudication = item.get("model_adjudication") or {}
            semantic_approved = (
                adjudication.get("equivalent") is True
                and adjudication.get("model_decision") is True
            )
            return (
                (
                    float(item.get("cer") or 0)
                    > self.settings.dubbing_asr_max_cer
                    and not semantic_approved
                )
                or not item.get("last_character_aligned")
                or int(item.get("tail_margin_ms") or 0)
                < self.settings.dubbing_tail_margin_ms
                or (
                    bool(item.get("missing_protected_terms"))
                    and not semantic_approved
                )
                or bool(item.get("failures"))
            )

        if any(invalid_segment(item) for item in segments):
            raise ValueError("quality gate found invalid per-segment speech evidence")
        assembly = receipt.get("assembly") or {}
        if assembly.get("speech_crop") is not False:
            raise ValueError("quality gate found cropped speech assembly")
        source_events = [
            item
            for item in analysis.get("events") or []
            if isinstance(item, dict)
        ]
        english_events = sum(
            bool(item.get("contains_english")) for item in source_events
        )
        safe_events = len(source_events) - english_events
        if (
            int(assembly.get("source_events_skipped_english") or 0)
            != english_events
            or int(assembly.get("source_events_reinserted") or 0)
            > safe_events
        ):
            raise ValueError("quality gate found unsafe source-event mixing")
        if abs(
            int(assembly.get("duration_ms") or 0)
            - int(receipt.get("video_duration_ms") or 0)
        ) > 100:
            raise ValueError(
                "quality gate found audio/video duration error over 100ms"
            )
        mix = receipt.get("mix") or {}
        if (
            not mix.get("ok")
            or abs(
                int(mix.get("duration_ms") or 0)
                - int(receipt.get("video_duration_ms") or 0)
            )
            > 100
        ):
            raise ValueError(
                "quality gate found final mux duration error over 100ms"
            )
        source_cues = parse_srt(
            Path(artifacts["minimax_contextual_subtitle"]).read_text(
                encoding="utf-8-sig"
            )
        )
        if master_cues != source_cues:
            raise ValueError(
                "quality gate found subtitle divergence from Chinese master "
                "script"
            )
        dubbed_cues = parse_srt(
            Path(artifacts["dubbing_subtitle"]).read_text(
                encoding="utf-8-sig"
            )
        )
        source_text = normalize_spoken_text(
            "".join(cue.text for cue in source_cues)
        )
        script_items = script.get("utterances") or []
        if not script_items:
            raise ValueError("quality gate found an empty dubbing script")
        planned_items = spoken_text_plan.get("utterances") or []
        grouped_script: dict[str, str] = {}
        for item in script_items:
            item_id = str(item.get("utterance_id") or "")
            parent_id = item_id.rsplit("-r1-", 1)[0]
            grouped_script[parent_id] = (
                grouped_script.get(parent_id, "")
                + str(item.get("spoken_text") or "")
            )
        if (
            len(planned_items) != len(grouped_script)
            or [
                (
                    str(item.get("id") or ""),
                    str(item.get("spoken_text") or ""),
                )
                for item in planned_items
            ]
            != list(grouped_script.items())
        ):
            raise ValueError(
                "quality gate found script divergence from frozen master "
                "derivation"
            )
        validation_by_id = {
            str(item.get("utterance_id") or ""): item
            for item in segments
            if isinstance(item, dict)
        }
        if any(
            item.get("status") != "validated"
            or not (item.get("validation") or {}).get("passed")
            or str(item.get("utterance_id") or "") not in validation_by_id
            or int(item.get("retry_count") or 0)
            != int(
                validation_by_id[str(item.get("utterance_id") or "")].get(
                    "retry_count"
                )
                or 0
            )
            for item in script_items
        ):
            raise ValueError(
                "quality gate found incomplete script validation state"
            )
        scripted_spoken_text = normalize_spoken_text(
            "".join(
                str(item.get("spoken_text") or "")
                for item in script_items
            )
        )
        scripted_subtitle_text = normalize_spoken_text(
            "".join(
                str(item.get("subtitle_text") or "")
                for item in script_items
            )
        )
        validated_text = normalize_spoken_text(
            "".join(str(item.get("expected_text") or "") for item in segments)
        )
        dubbed_text = normalize_spoken_text(
            "".join(cue.text for cue in dubbed_cues)
        )
        if (
            not source_text
            or scripted_subtitle_text != scripted_spoken_text
            or scripted_spoken_text != validated_text
            or scripted_subtitle_text != dubbed_text
        ):
            raise ValueError(
                "quality gate found subtitle/script/audio text divergence"
            )
        runs = receipt.get("runs") or []
        run_items = [item for item in runs if isinstance(item, dict)]
        run_ids = [
            str(item.get("provider_run_id") or "")
            for item in run_items
        ]
        successful_runs = [
            item
            for item in run_items
            if item.get("status") == "succeeded"
        ]
        resumed_from_run_id = str(
            receipt.get("resumed_from_provider_run_id") or ""
        )
        final_provider = str(receipt.get("provider") or "")
        final_model = str(receipt.get("model") or "")
        successful_provider_models = {
            (
                str(item.get("provider") or ""),
                str(item.get("model") or final_model),
            )
            for item in successful_runs
        }
        unavailable_runs = [
            item for item in run_items if item.get("status") == "unavailable"
        ]
        recalibration_runs = successful_runs[1:]
        valid_recalibration_sequence = all(
            item.get("reason") == "measured_timeline_recalibration"
            and int(item.get("recalibration_pass") or 0) == index
            for index, item in enumerate(recalibration_runs, start=1)
        )
        if (
            not run_ids
            or len(run_items) != len(runs)
            or any(not value for value in run_ids)
            or len(run_ids) != len(set(run_ids))
            or not successful_runs
            or run_items[-1].get("status") != "succeeded"
            or successful_provider_models
            != {(final_provider, final_model)}
            or any(
                item.get("status") not in {"succeeded", "unavailable"}
                for item in run_items
            )
            or any(
                str(item.get("provider") or "")
                != str(receipt.get("fallback_from") or "")
                for item in unavailable_runs
            )
            or not valid_recalibration_sequence
            or (
                resumed_from_run_id
                and resumed_from_run_id in run_ids
            )
        ):
            raise ValueError("quality gate found mixed or invalid provider runs")
        return {
            "protocol": protocol,
            "quality_gate_version": quality_gate_version,
            "provider": receipt.get("provider"),
            "segment_count": len(segments),
            "retry_count": receipt.get("retry_count", 0),
            "text_conserved": True,
            "speech_cropped": False,
            "source_audio_uploaded": False,
            "duration_error_ms": abs(
                int(mix.get("duration_ms") or 0)
                - int(receipt.get("video_duration_ms") or 0)
            ),
            "elapsed_seconds": float(receipt["elapsed_seconds"]),
            "performance_budget_seconds": float(
                receipt["performance_budget_seconds"]
            ),
        }

    def _validate_voxcpm_artifacts(
        self,
        artifacts: dict[str, str],
    ) -> dict[str, Any]:
        try:
            plan = json.loads(
                Path(artifacts["voxcpm_sentence_plan"]).read_text(
                    encoding="utf-8"
                )
            )
            validation = json.loads(
                Path(artifacts["voxcpm_validation"]).read_text(
                    encoding="utf-8"
                )
            )
            receipt = json.loads(
                Path(artifacts["dubbing_run_receipt"]).read_text(
                    encoding="utf-8"
                )
            )
            pronunciation_plan = json.loads(
                Path(artifacts["spoken_text_plan"]).read_text(
                    encoding="utf-8"
                )
            )
            semantic_plan = json.loads(
                Path(artifacts["semantic_speech_plan"]).read_text(
                    encoding="utf-8"
                )
            )
            master_cues = load_chinese_master_script(
                Path(artifacts["chinese_master_script"])
            )
            target_cues = parse_srt(
                Path(artifacts["minimax_contextual_subtitle"]).read_text(
                    encoding="utf-8-sig"
                )
            )
            dubbed_cues = parse_srt(
                Path(artifacts["dubbing_subtitle"]).read_text(
                    encoding="utf-8-sig"
                )
            )
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"quality gate cannot read VoxCPM evidence: {exc}"
            ) from exc
        if any(
            item.get("protocol") != VOXCPM_REFERENCE_PROTOCOL
            for item in (plan, validation, receipt)
        ):
            raise ValueError("quality gate found a non-VoxCPM protocol")
        if master_cues != target_cues:
            raise ValueError(
                "quality gate found subtitle divergence from Chinese master "
                "script"
            )
        if (
            not plan.get("ok")
            or not receipt.get("ok")
            or not receipt.get("text_conserved")
            or receipt.get("semantic_rewrite") is not False
            or receipt.get("pronunciation_plan_applied") is not True
            or pronunciation_plan.get("ok") is not True
            or pronunciation_plan.get("protocol") != SPOKEN_TEXT_PROTOCOL
            or pronunciation_plan.get("semantic_rewrite") is not False
            or pronunciation_plan.get("pronunciation_only") is not True
            or pronunciation_plan.get("reviewed_by_model") is not True
            or pronunciation_plan.get("single_model_pass") is not True
            or pronunciation_plan.get("semantic_conservation_attested")
            is not True
            or plan.get("media_boundary_policy")
            != VOXCPM_MEDIA_BOUNDARY_POLICY
            or plan.get("semantic_source")
            != SEMANTIC_SPEECH_PLAN_PROTOCOL
            or semantic_plan.get("ok") is not True
            or semantic_plan.get("protocol")
            != SEMANTIC_SPEECH_PLAN_PROTOCOL
            or semantic_plan.get("model_decision") is not True
            or semantic_plan.get("semantic_boundaries_owned_by_model")
            is not True
            or receipt.get("source_audio_uploaded") is not False
            or receipt.get("model_lifecycle")
            != "lazy-loaded-resident-service"
            or receipt.get("prompt_cache") is not True
            or receipt.get("stage_cache") != "content-hash"
        ):
            raise ValueError("quality gate found invalid VoxCPM run evidence")
        for key in (
            "speaker_recognition",
            "person_ids",
            "emotion_recognition",
            "system_voice_assignment",
        ):
            if plan.get(key) is not False or receipt.get(key) is not False:
                raise ValueError(
                    f"quality gate found forbidden VoxCPM stage: {key}"
                )
        sentences = plan.get("sentences") or []
        excluded = {
            int(key): str(value)
            for key, value in (plan.get("excluded_cues") or {}).items()
        }
        if not sentences or any(
            not isinstance(item, dict) for item in sentences
        ):
            raise ValueError("quality gate found an empty VoxCPM plan")
        if any(
            not str(item.get("semantic_sentence_id") or "")
            or not isinstance(item.get("continues_previous"), bool)
            for item in sentences
        ):
            raise ValueError(
                "quality gate found missing semantic sentence ownership"
            )
        semantic_units = semantic_plan.get("units") or []
        expected_semantic_text = "".join(
            cue.text
            for cue in sorted(
                master_cues,
                key=lambda cue: (cue.start_ms, cue.index),
            )
            if cue.index not in excluded
        )
        if (
            not semantic_units
            or any(not isinstance(item, dict) for item in semantic_units)
            or "".join(str(item.get("text") or "") for item in semantic_units)
            != expected_semantic_text
            or "".join(str(item.get("display_text") or "") for item in sentences)
            != expected_semantic_text
        ):
            raise ValueError(
                "quality gate found semantic speech text loss, duplication, "
                "or reordering"
            )
        forbidden = {
            "speaker_id",
            "person_id",
            "role",
            "emotion",
            "voice_id",
            "cloud_voice_id",
            "local_voice_ref",
        }
        if any(
            forbidden.intersection(item)
            for item in sentences
            if isinstance(item, dict)
        ):
            raise ValueError(
                "quality gate found speaker/emotion/voice metadata in VoxCPM "
                "sentence plan"
            )
        planned_ids = [
            int(cue_id)
            for item in sentences
            for cue_id in item.get("cue_ids") or []
        ]
        master_ids = [cue.index for cue in master_cues]
        if (
            sorted(set(planned_ids).union(excluded)) != sorted(master_ids)
            or any(
                value not in {
                    "non_dialogue_credit",
                    "non_speech_event",
                    "outside_media_duration",
                }
                for value in excluded.values()
            )
        ):
            raise ValueError(
                "quality gate found missing VoxCPM cue IDs"
            )
        semantic_units_by_id = {
            str(item.get("id") or ""): item
            for item in semantic_units
            if isinstance(item, dict)
        }
        readings = {
            str(item.get("id") or ""): str(item.get("spoken_text") or "")
            for item in pronunciation_plan.get("utterances") or []
            if isinstance(item, dict)
        }
        frozen_display_hash = hashlib.sha256(
            "".join(
                str(item.get("display_text") or "")
                for item in sentences
            ).encode("utf-8")
        ).hexdigest()
        pronunciation_plan_hash = self._file_sha256(
            Path(artifacts["spoken_text_plan"])
        )
        semantic_plan_hash = self._file_sha256(
            Path(artifacts["semantic_speech_plan"])
        )
        if (
            len(readings) != len(sentences)
            or pronunciation_plan.get("frozen_subtitle_text_sha256")
            != frozen_display_hash
            or plan.get("pronunciation_plan_sha256")
            != pronunciation_plan_hash
            or receipt.get("pronunciation_plan_sha256")
            != pronunciation_plan_hash
            or plan.get("semantic_speech_plan")
            != artifacts["semantic_speech_plan"]
            or receipt.get("semantic_speech_plan_sha256")
            != semantic_plan_hash
        ):
            raise ValueError(
                "quality gate found an unbound VoxCPM pronunciation plan"
            )
        for item in sentences:
            semantic_unit = semantic_units_by_id.get(
                str(item.get("id") or "")
            ) or {}
            if (
                item.get("display_text") != semantic_unit.get("text")
                or item.get("cue_ids") != semantic_unit.get("cue_ids")
                or item.get("spoken_text")
                != readings.get(str(item.get("id") or ""))
                or not item.get("source_text")
                or not item.get("reference_path")
            ):
                raise ValueError(
                    "quality gate found VoxCPM master/reference divergence"
                )
        segments = validation.get("segments") or []
        validation_by_id = {
            str(item.get("sentence_id") or ""): item
            for item in segments
            if isinstance(item, dict)
        }
        if (
            not validation.get("all_passed")
            or validation.get("semantic_continuity_passed") is not True
            or validation.get("semantic_continuity_violations") != []
            or validation.get("timeline_alignment_passed") is not True
            or validation.get("timeline_alignment_violations") != []
            or validation.get("acoustic_continuity_passed") is not True
            or validation.get("acoustic_continuity_violations") != []
            or int(receipt.get("max_timeline_advance_ms") or 0) > 5_000
            or len(validation_by_id) != len(sentences)
            or any(
                not validation_by_id.get(str(item.get("id") or ""), {}).get(
                    "passed"
                )
                or validation_by_id[str(item.get("id") or "")].get(
                    "expected_text"
                )
                != item.get("spoken_text")
                for item in sentences
            )
        ):
            raise ValueError(
                "quality gate found failed or incomplete VoxCPM validation"
            )
        audible_display = normalize_spoken_text(
            "".join(str(item.get("display_text") or "") for item in sentences)
        )
        dubbed_text = normalize_spoken_text(
            "".join(cue.text for cue in dubbed_cues)
        )
        if not audible_display or audible_display != dubbed_text:
            raise ValueError(
                "quality gate found VoxCPM rolling-subtitle text divergence"
            )
        assembly = receipt.get("assembly") or {}
        mix = receipt.get("mix") or {}
        video_duration_ms = int(receipt.get("video_duration_ms") or 0)
        if (
            assembly.get("speech_crop") is not False
            or not mix.get("ok")
            or abs(int(assembly.get("duration_ms") or 0) - video_duration_ms)
            > 100
            or abs(int(mix.get("duration_ms") or 0) - video_duration_ms) > 100
        ):
            raise ValueError(
                "quality gate found VoxCPM audio/video duration failure"
            )
        return {
            "protocol": VOXCPM_REFERENCE_PROTOCOL,
            "segment_count": len(sentences),
            "reference_fallback_count": int(
                receipt.get("reference_fallback_count") or 0
            ),
            "prompt_cache_hits": int(
                receipt.get("prompt_cache_hits") or 0
            ),
            "semantic_sentence_count": int(
                receipt.get("semantic_sentence_count") or 0
            ),
            "max_timeline_advance_ms": int(
                receipt.get("max_timeline_advance_ms") or 0
            ),
            "text_conserved": True,
            "source_audio_uploaded": False,
            "duration_error_ms": abs(
                int(mix.get("duration_ms") or 0) - video_duration_ms
            ),
        }

    def translate_subtitles_once(
        self,
        candidate_id: str,
        *,
        reference_language: str | None = None,
    ) -> dict[str, Any]:
        return self._translate_subtitles_once(
            candidate_id,
            reference_language=reference_language,
        )

    def _translate_subtitles_once(
        self,
        candidate_id: str,
        *,
        reference_language: str | None = None,
    ) -> dict[str, Any]:
        candidate = self.store.get_candidate(candidate_id)
        self._require_approved(candidate)
        workdir = self.settings.work_dir / candidate_id / "subtitle-comparison"
        workdir.mkdir(parents=True, exist_ok=True)
        started = utc_now()
        reference_language = (
            reference_language
            or str(
                (
                    candidate.get("metadata", {}).get(
                        "native_localization", {}
                    )
                    or {}
                ).get("subtitle_language")
                or ""
            )
            or "zh-Hans,zh-CN,zh-TW,zh"
        )
        try:
            english_path, english_caption_source = (
                self.krillin.download_english_subtitle(
                    candidate["source_url"],
                    workdir,
                    stem="english_official",
                )
            )
        except FileNotFoundError:
            english_path, english_caption_source = (
                self._transcribe_source_english_audio(
                    candidate["source_url"],
                    workdir,
                )
            )
        raw_english_path = english_path
        english_path = self.krillin.prepare_in_media_source_subtitle(
            candidate["source_url"],
            workdir,
            english_path,
        )
        official_zh_path = (
            self.settings.work_dir
            / candidate_id
            / "localization"
            / "official_chinese.zh.srt"
        )
        if not official_zh_path.exists():
            try:
                official_zh_path = self.krillin.download_official_subtitle(
                    candidate["source_url"],
                    reference_language,
                    workdir,
                    stem="chinese_official",
                )
            except (FileNotFoundError, RuntimeError):
                official_zh_path = None
        english_cues = parse_srt(
            english_path.read_text(encoding="utf-8-sig")
        )
        excluded_source_cues = [
            cue for cue in english_cues if is_non_speech_caption(cue.text)
        ]
        if excluded_source_cues:
            english_cues = [
                cue
                for cue in english_cues
                if not is_non_speech_caption(cue.text)
            ]
            spoken_source_path = workdir / "english_spoken_in_media.en.srt"
            spoken_source_path.write_text(
                format_srt(english_cues, preserve_indices=True),
                encoding="utf-8",
            )
            english_path = spoken_source_path
        official_cues = (
            parse_srt(
                official_zh_path.read_text(encoding="utf-8-sig")
            )
            if official_zh_path is not None
            else []
        )
        if not english_cues:
            raise SourceNotLocalizableError(
                "source captions contain no dialogue after non-speech "
                "annotations were removed"
            )
        prompt_cues = [
            {
                "id": cue.index,
                "start_ms": cue.start_ms,
                "end_ms": cue.end_ms,
                "duration_ms": cue.end_ms - cue.start_ms,
                "text": cue.text,
            }
            for cue in english_cues
        ]
        expected_ids = [int(cue["id"]) for cue in prompt_cues]
        english_sha256 = hashlib.sha256(english_path.read_bytes()).hexdigest()
        official_chinese_sha256 = (
            hashlib.sha256(official_zh_path.read_bytes()).hexdigest()
            if official_zh_path is not None
            else None
        )
        target_locale = self.settings.target_language
        input_hash = self._hash(
            {
                "source_url": candidate["source_url"],
                "english_sha256": english_sha256,
                "official_chinese_sha256": official_chinese_sha256,
                "reference_language": reference_language,
                "target_locale": target_locale,
                "model": self.settings.minimax_model,
                "subtitle_policy": SUBTITLE_POLICY,
                "protocol": FULL_CONTEXT_SUBTITLE_PROTOCOL,
                "translation_strategy": (
                    self.settings.subtitle_translation_strategy
                ),
                "translation_batch_tokens": (
                    self.settings.subtitle_translation_batch_tokens
                ),
                "translation_max_parallel": (
                    self.settings.subtitle_translation_max_parallel
                ),
            }
        )
        receipt_path = workdir / "translation_receipt.json"
        translated_srt = workdir / "minimax_full_context_zh.srt"
        comparison = workdir / "official_vs_minimax.md"
        cached = self._cached_subtitle_receipt(
            receipt_path,
            translated_srt,
            english_cues,
            english_sha256,
            official_chinese_sha256,
            target_locale,
            input_hash,
        )
        if cached is not None:
            source_protocol = cached.get("protocol")
            cached = {
                **cached,
                "protocol": FULL_CONTEXT_SUBTITLE_PROTOCOL,
                "cache_source_protocol": source_protocol,
                "english_sha256": english_sha256,
                "english_caption_source": english_caption_source,
                "excluded_source_cue_count": len(excluded_source_cues),
                "excluded_source_cues": [
                    {
                        "id": cue.index,
                        "text": cue.text,
                        "reason": "non_speech_event",
                    }
                    for cue in excluded_source_cues
                ],
                "generated": True,
                "source": (
                    "minimax_full_context_from_english_official_comparison"
                    if official_zh_path is not None
                    else "minimax_full_context_from_english"
                ),
                "reference_language": (
                    reference_language if official_zh_path is not None else None
                ),
                "official_chinese_sha256": official_chinese_sha256,
                "target_locale": target_locale,
                "translation_strategy": (
                    self.settings.subtitle_translation_strategy
                ),
                "translation_batch_tokens": (
                    self.settings.subtitle_translation_batch_tokens
                ),
                "translation_max_parallel": (
                    self.settings.subtitle_translation_max_parallel
                ),
                "input_hash": input_hash,
                "cache_hit": True,
                "generation_calls_this_run": 0,
            }
            receipt_path.write_text(
                json.dumps(cached, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            self.store.save_artifact(
                candidate_id, "english_official_subtitle", raw_english_path
            )
            if english_path != raw_english_path:
                self.store.save_artifact(
                    candidate_id, "english_in_media_subtitle", english_path
                )
            self.store.save_artifact(
                candidate_id, "minimax_contextual_subtitle", translated_srt
            )
            if official_zh_path is not None:
                self.store.save_artifact(
                    candidate_id,
                    "official_chinese_reference_subtitle",
                    official_zh_path,
                    {
                        "language": reference_language,
                        "sha256": official_chinese_sha256,
                        "usage": "comparison_only",
                    },
                )
            if comparison.exists():
                self.store.save_artifact(
                    candidate_id, "subtitle_comparison", comparison
                )
            self.store.add_receipt(
                candidate_id,
                "subtitle_compare",
                "succeeded",
                input_hash,
                cached,
                started,
            )
            return cached
        legacy_raw_path = workdir / "minimax_raw_completion.txt"
        try:
            translations = None
            workflow: dict[str, Any] = {}
            whole_transcript_attempts = 0
            whole_transcript_errors: list[str] = []
            selected_strategy = (
                self.settings.subtitle_translation_strategy
            )
            engine_key = (
                "token-segment-parallel"
                if selected_strategy == "token-segment-parallel"
                else "whole-transcript"
            )
            if selected_strategy == "parallel-semantic":
                try:
                    translations, workflow = (
                        self._translate_subtitles_in_parallel_semantic_batches(
                            prompt_cues,
                            target_locale=target_locale,
                            workdir=workdir,
                            input_hash=input_hash,
                        )
                    )
                    workflow = {
                        **workflow,
                        "strategy": "parallel-semantic",
                        "translation_engine_id": "parallel-semantic",
                        "translation_engine_version": (
                            PARALLEL_SEMANTIC_PROTOCOL
                        ),
                        "generation_calls_measured": True,
                        "whole_transcript_attempts": 0,
                        "whole_transcript_errors": [],
                    }
                except Exception as exc:
                    whole_transcript_errors.append(
                        f"{type(exc).__name__}: {exc}"
                    )
            if selected_strategy != "parallel-semantic":
                try:
                    translation_result = self.subtitle_translation_engines[
                        engine_key
                    ].translate(
                        SubtitleTranslationRequest(
                            cues=tuple(prompt_cues),
                            target_locale=target_locale,
                        )
                    )
                    translations = [
                        dict(item)
                        for item in translation_result.translations
                    ]
                    measured_calls = translation_result.generation_calls
                    whole_transcript_attempts = int(measured_calls or 0)
                    translation_segments = [
                        dict(item) for item in translation_result.segments
                    ]
                    workflow = {
                        "strategy": translation_result.engine_id,
                        "translation_engine_id": (
                            translation_result.engine_id
                        ),
                        "translation_engine_version": (
                            translation_result.engine_version
                        ),
                        "translation_segments": translation_segments,
                        "generation_calls": int(measured_calls or 0),
                        "generation_calls_measured": (
                            measured_calls is not None
                        ),
                        "generation_calls_this_run": int(
                            measured_calls or 0
                        ),
                        "global_plan": None,
                        "global_plan_cache_hit": False,
                        "batch_count": len(translation_segments),
                        "batch_cache_hits": 0,
                        "batch_receipts": [],
                        "fallback_batch_count": 0,
                        "fallback_part_cache_hits": 0,
                        "fallback_part_receipts": [],
                        "fallback_reason": None,
                        "whole_transcript_attempts": (
                            whole_transcript_attempts
                        ),
                        "whole_transcript_errors": [],
                    }
                except Exception as exc:
                    whole_transcript_attempts = int(
                        self.minimax.last_translation_generation_calls
                    )
                    whole_transcript_errors.append(
                        f"{type(exc).__name__}: {exc}"
                    )
            if translations is None:
                translations, workflow = (
                    self._translate_subtitles_in_semantic_batches(
                        prompt_cues,
                        target_locale=target_locale,
                        workdir=workdir,
                        input_hash=input_hash,
                        legacy_raw_path=legacy_raw_path,
                    )
                )
                workflow = {
                    **workflow,
                    "strategy": "semantic_batches",
                    "translation_engine_id": "semantic-batches",
                    "translation_engine_version": (
                        FULL_CONTEXT_SUBTITLE_PROTOCOL
                    ),
                    "translation_segments": [],
                    "generation_calls_measured": True,
                    "whole_transcript_attempts": whole_transcript_attempts,
                    "whole_transcript_errors": whole_transcript_errors,
                }
            elif not workflow.get("global_plan"):
                # A successful non-batch engine still needs the semantic
                # sentence map used by the frozen dubbing master script.
                # Generate and cache that compact plan independently.
                plan_path = (
                    workdir / "semantic_batches" / "global_plan.json"
                )
                plan_cache_valid = False
                if plan_path.is_file():
                    try:
                        stored_plan = json.loads(
                            plan_path.read_text(encoding="utf-8")
                        )
                        if (
                            stored_plan.get("ok") is True
                            and stored_plan.get("protocol")
                            == FULL_CONTEXT_SUBTITLE_PROTOCOL
                            and stored_plan.get("model")
                            == self.settings.minimax_model
                            and stored_plan.get("input_hash") == input_hash
                        ):
                            validate_global_plan(
                                stored_plan.get("plan"),
                                expected_ids,
                                require_semantic_sentences=True,
                            )
                            plan_cache_valid = True
                    except (
                        OSError,
                        TypeError,
                        ValueError,
                        json.JSONDecodeError,
                    ):
                        plan_cache_valid = False
                if not plan_cache_valid:
                    global_plan = self.minimax.plan_subtitle_translation(
                        prompt_cues,
                        target_locale=target_locale,
                    )
                    global_plan = validate_global_plan(
                        global_plan,
                        expected_ids,
                        require_semantic_sentences=True,
                    )
                    plan_path.parent.mkdir(parents=True, exist_ok=True)
                    write_json_atomic(
                        plan_path,
                        {
                            "ok": True,
                            "protocol": FULL_CONTEXT_SUBTITLE_PROTOCOL,
                            "model": self.settings.minimax_model,
                            "input_hash": input_hash,
                            "cue_count": len(expected_ids),
                            "generation_calls": int(
                                self.minimax.last_translation_generation_calls
                            ),
                            "plan": global_plan,
                        },
                    )
                    workflow["plan_generation_calls"] = int(
                        self.minimax.last_translation_generation_calls
                    )
                else:
                    workflow["plan_generation_calls"] = 0
                    workflow["global_plan_cache_hit"] = True
            translations, resegmented_ids = resegment_empty_translations(
                english_cues, translations
            )
            translated_srt = write_translated_srt(
                english_cues,
                translations,
                translated_srt,
            )
            translated_srt_sha256 = hashlib.sha256(
                translated_srt.read_bytes()
            ).hexdigest()
            comparison_path = None
            if official_cues:
                comparison_path = write_comparison_markdown(
                    english_cues,
                    official_cues,
                    translations,
                    comparison,
                    title=candidate["title"],
                )
            receipt = {
                "ok": True,
                "model": self.settings.minimax_model,
                "region": self.settings.minimax_region,
                "protocol": FULL_CONTEXT_SUBTITLE_PROTOCOL,
                "subtitle_policy": SUBTITLE_POLICY,
                "strategy": workflow["strategy"],
                "requested_strategy": selected_strategy,
                "translation_batch_tokens": (
                    self.settings.subtitle_translation_batch_tokens
                ),
                "translation_max_parallel": (
                    self.settings.subtitle_translation_max_parallel
                ),
                "translation_engine_id": workflow.get(
                    "translation_engine_id"
                ),
                "translation_engine_version": workflow.get(
                    "translation_engine_version"
                ),
                "translation_segments": workflow.get(
                    "translation_segments", []
                ),
                "whole_transcript_attempts": workflow.get(
                    "whole_transcript_attempts"
                ),
                "whole_transcript_errors": workflow.get(
                    "whole_transcript_errors", []
                ),
                "generation_calls": workflow["generation_calls"],
                "generation_calls_this_run": workflow[
                    "generation_calls_this_run"
                ],
                "generation_calls_measured": workflow.get(
                    "generation_calls_measured", True
                ),
                "recovered_raw_completion": False,
                "global_plan": workflow["global_plan"],
                "global_plan_cache_hit": workflow[
                    "global_plan_cache_hit"
                ],
                "plan_elapsed_seconds": workflow.get(
                    "plan_elapsed_seconds"
                ),
                "planner_fallback_reason": workflow.get(
                    "planner_fallback_reason"
                ),
                "batch_count": workflow["batch_count"],
                "batch_cache_hits": workflow["batch_cache_hits"],
                "batch_receipts": workflow["batch_receipts"],
                "boundary_repair_count": workflow.get(
                    "boundary_repair_count", 0
                ),
                "boundary_repair_cache_hits": workflow.get(
                    "boundary_repair_cache_hits", 0
                ),
                "boundary_repair_receipts": workflow.get(
                    "boundary_repair_receipts", []
                ),
                "fallback_batch_count": workflow[
                    "fallback_batch_count"
                ],
                "fallback_part_cache_hits": workflow[
                    "fallback_part_cache_hits"
                ],
                "fallback_part_receipts": workflow[
                    "fallback_part_receipts"
                ],
                "fallback_reason": workflow["fallback_reason"],
                "cache_hit": False,
                "cue_count": len(english_cues),
                "english_sha256": english_sha256,
                "english_caption_source": english_caption_source,
                "excluded_source_cue_count": len(excluded_source_cues),
                "excluded_source_cues": [
                    {
                        "id": cue.index,
                        "text": cue.text,
                        "reason": "non_speech_event",
                    }
                    for cue in excluded_source_cues
                ],
                "generated": True,
                "source": (
                    "minimax_full_context_from_english_official_comparison"
                    if official_zh_path is not None
                    else "minimax_full_context_from_english"
                ),
                "reference_language": (
                    reference_language if official_zh_path is not None else None
                ),
                "official_chinese_sha256": official_chinese_sha256,
                "target_locale": target_locale,
                "input_hash": input_hash,
                "resegmented_ids": resegmented_ids,
                "english_subtitle": str(english_path),
                "official_chinese_subtitle": (
                    str(official_zh_path) if official_zh_path else None
                ),
                "raw_completion": (
                    str(legacy_raw_path)
                    if legacy_raw_path.is_file()
                    else None
                ),
                "translated_subtitle": str(translated_srt),
                "translated_srt_sha256": translated_srt_sha256,
                "comparison": (
                    str(comparison_path) if comparison_path else None
                ),
            }
            receipt_path.write_text(
                json.dumps(receipt, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            self.store.save_artifact(
                candidate_id,
                "english_official_subtitle",
                raw_english_path,
            )
            if english_path != raw_english_path:
                self.store.save_artifact(
                    candidate_id,
                    "english_in_media_subtitle",
                    english_path,
                    {
                        "excluded_source_cue_count": len(
                            excluded_source_cues
                        ),
                        "exclusion_policy": "explicit_non_speech_events",
                    },
                )
            self.store.save_artifact(
                candidate_id, "minimax_contextual_subtitle", translated_srt
            )
            if official_zh_path is not None:
                self.store.save_artifact(
                    candidate_id,
                    "official_chinese_reference_subtitle",
                    official_zh_path,
                    {
                        "language": reference_language,
                        "sha256": official_chinese_sha256,
                        "usage": "comparison_only",
                    },
                )
            if comparison_path is not None:
                self.store.save_artifact(
                    candidate_id, "subtitle_comparison", comparison_path
                )
            self.store.add_receipt(
                candidate_id,
                "subtitle_compare",
                "succeeded",
                input_hash,
                receipt,
                started,
            )
            return receipt
        except Exception as exc:
            raw_content = self.minimax.last_completion_content
            raw_path = None
            if raw_content:
                raw_path = (
                    workdir
                    / "semantic_batches"
                    / "last_failed_completion.txt"
                )
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                raw_path.write_text(raw_content, encoding="utf-8")
            self.store.add_receipt(
                candidate_id,
                "subtitle_compare",
                "failed",
                input_hash,
                {
                    "error": str(exc),
                    "raw_completion": str(raw_path) if raw_path else "",
                },
                started,
            )
            raise

    def _translate_subtitles_in_parallel_semantic_batches(
        self,
        prompt_cues: list[dict[str, Any]],
        *,
        target_locale: str,
        workdir: Path,
        input_hash: str,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Run the quality-first fast-plan/M3-parallel translation path."""

        expected_ids = [int(cue["id"]) for cue in prompt_cues]
        batch_dir = workdir / "parallel_semantic"
        batch_dir.mkdir(parents=True, exist_ok=True)
        plan_path = batch_dir / "global_plan.json"
        global_plan = None
        plan_cache_hit = False
        plan_generation_calls = 0
        plan_elapsed_seconds = 0.0
        planner_fallback_reason = None
        if plan_path.is_file():
            try:
                stored = json.loads(plan_path.read_text(encoding="utf-8"))
                if (
                    stored.get("ok") is True
                    and stored.get("protocol") == PARALLEL_SEMANTIC_PROTOCOL
                    and stored.get("planner_model")
                    == FAST_SUBTITLE_PLANNER_MODEL
                    and stored.get("input_hash") == input_hash
                ):
                    global_plan = validate_global_plan(
                        stored.get("plan"),
                        expected_ids,
                        require_semantic_sentences=True,
                    )
                    plan_cache_hit = True
                    plan_generation_calls = int(
                        stored.get("generation_calls") or 0
                    )
                    plan_elapsed_seconds = float(
                        stored.get("elapsed_seconds") or 0.0
                    )
                    planner_fallback_reason = stored.get(
                        "planner_fallback_reason"
                    )
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                global_plan = None

        generation_calls_this_run = 0
        if global_plan is None:
            plan_started = time.monotonic()
            try:
                global_plan = self.minimax.plan_subtitle_translation_fast(
                    prompt_cues,
                    target_locale=target_locale,
                )
            except Exception as exc:
                planner_fallback_reason = f"{type(exc).__name__}: {exc}"
                global_plan = build_deterministic_semantic_plan(
                    prompt_cues,
                    summary=(
                        "Translate the complete source transcript faithfully; "
                        "preserve its argument, examples, and chronology."
                    ),
                    terminology=[],
                    speaker_tone="Natural explanatory spoken narration.",
                    style_rules=[
                        "Use concise natural Simplified Chinese.",
                        "Preserve meaning and do not add unsupported claims.",
                        "Keep terminology consistent across this batch.",
                    ],
                    max_section_cues=(
                        PARALLEL_SEMANTIC_MAX_BATCH_CUES
                    ),
                )
            plan_elapsed_seconds = round(
                time.monotonic() - plan_started,
                3,
            )
            global_plan = validate_global_plan(
                global_plan,
                expected_ids,
                require_semantic_sentences=True,
            )
            plan_generation_calls = int(
                self.minimax.last_translation_generation_calls
            )
            generation_calls_this_run += plan_generation_calls
            write_json_atomic(
                plan_path,
                {
                    "ok": True,
                    "protocol": PARALLEL_SEMANTIC_PROTOCOL,
                    "planner_model": FAST_SUBTITLE_PLANNER_MODEL,
                    "translation_model": self.settings.minimax_model,
                    "input_hash": input_hash,
                    "cue_count": len(expected_ids),
                    "generation_calls": plan_generation_calls,
                    "elapsed_seconds": plan_elapsed_seconds,
                    "planner_fallback_reason": planner_fallback_reason,
                    "plan": global_plan,
                },
            )

        translations, batch_metadata = (
            self.minimax.translate_semantic_batches_parallel(
                prompt_cues,
                global_plan=global_plan,
                target_locale=target_locale,
                max_parallel=(
                    self.settings.subtitle_translation_max_parallel
                ),
                receipt_dir=batch_dir,
            )
        )
        batch_calls_this_run = sum(
            int(item.get("generation_calls") or 0)
            for item in batch_metadata
        )
        generation_calls_this_run += batch_calls_this_run
        generation_calls_total = plan_generation_calls + sum(
            int(
                item.get("generation_calls_total")
                or item.get("generation_calls")
                or 0
            )
            for item in batch_metadata
        )
        core_batches = [
            item
            for item in batch_metadata
            if item.get("kind") != "boundary_repair"
        ]
        boundary_repairs = [
            item
            for item in batch_metadata
            if item.get("kind") == "boundary_repair"
        ]
        return translations, {
            "global_plan": str(plan_path),
            "global_plan_cache_hit": plan_cache_hit,
            "planner_fallback_reason": planner_fallback_reason,
            "plan_elapsed_seconds": plan_elapsed_seconds,
            "batch_count": len(core_batches),
            "batch_cache_hits": sum(
                1 for item in core_batches if item.get("cache_hit")
            ),
            "batch_receipts": [
                str(item.get("receipt") or "") for item in core_batches
            ],
            "boundary_repair_count": len(boundary_repairs),
            "boundary_repair_cache_hits": sum(
                1 for item in boundary_repairs if item.get("cache_hit")
            ),
            "boundary_repair_receipts": [
                str(item.get("receipt") or "")
                for item in boundary_repairs
            ],
            "translation_segments": batch_metadata,
            "fallback_batch_count": 0,
            "fallback_part_cache_hits": 0,
            "fallback_part_receipts": [],
            "fallback_reason": None,
            "generation_calls": generation_calls_total,
            "generation_calls_this_run": generation_calls_this_run,
        }

    def _translate_subtitles_in_semantic_batches(
        self,
        prompt_cues: list[dict[str, Any]],
        *,
        target_locale: str,
        workdir: Path,
        input_hash: str,
        legacy_raw_path: Path,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        expected_ids = [int(cue["id"]) for cue in prompt_cues]
        batch_dir = workdir / "semantic_batches"
        batch_dir.mkdir(parents=True, exist_ok=True)
        fallback_reason = None
        if legacy_raw_path.is_file():
            try:
                legacy_raw = legacy_raw_path.read_text(encoding="utf-8")
            except OSError:
                legacy_raw = ""
            if is_truncated_translation_response(legacy_raw, expected_ids):
                fallback_reason = (
                    "legacy_whole_response_truncated_missing_tail"
                )

        plan_path = batch_dir / "global_plan.json"
        plan_cache_hit = False
        plan_generation_calls = 0
        global_plan = None
        if plan_path.is_file():
            try:
                stored_plan = json.loads(
                    plan_path.read_text(encoding="utf-8")
                )
                if (
                    stored_plan.get("ok") is True
                    and stored_plan.get("protocol")
                    == FULL_CONTEXT_SUBTITLE_PROTOCOL
                    and stored_plan.get("input_hash") == input_hash
                    and stored_plan.get("model")
                    == self.settings.minimax_model
                ):
                    global_plan = validate_global_plan(
                        stored_plan.get("plan"),
                        expected_ids,
                        require_semantic_sentences=True,
                    )
                    plan_cache_hit = True
                    plan_generation_calls = int(
                        stored_plan.get("generation_calls") or 0
                    )
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                global_plan = None
        generation_calls_this_run = 0
        if global_plan is None:
            self.minimax.last_translation_generation_calls = 0
            global_plan = self.minimax.plan_subtitle_translation(
                prompt_cues,
                target_locale=target_locale,
            )
            global_plan = validate_global_plan(
                global_plan,
                expected_ids,
                require_semantic_sentences=True,
            )
            plan_generation_calls = int(
                self.minimax.last_translation_generation_calls
            )
            generation_calls_this_run += plan_generation_calls
            write_json_atomic(
                plan_path,
                {
                    "ok": True,
                    "protocol": FULL_CONTEXT_SUBTITLE_PROTOCOL,
                    "model": self.settings.minimax_model,
                    "input_hash": input_hash,
                    "cue_count": len(expected_ids),
                    "generation_calls": plan_generation_calls,
                    "plan": global_plan,
                },
            )

        batches = build_semantic_batches(prompt_cues, global_plan)
        translated_by_id: dict[int, dict[str, Any]] = {}
        batch_cache_hits = 0
        batch_receipts: list[str] = []
        fallback_batch_count = 0
        fallback_part_cache_hits = 0
        fallback_part_receipts: list[str] = []
        cumulative_generation_calls = plan_generation_calls
        for batch in batches:
            batch_index = int(batch["index"])
            core_cues = [dict(cue) for cue in batch["core_cues"]]
            context_before = []
            for cue in batch["context_before"]:
                contextual = dict(cue)
                previous_translation = translated_by_id.get(
                    int(contextual["id"])
                )
                if previous_translation is not None:
                    contextual["translated_text"] = previous_translation[
                        "text"
                    ]
                context_before.append(contextual)
            context_after = [
                dict(cue) for cue in batch["context_after"]
            ]
            core_ids = [int(cue["id"]) for cue in core_cues]
            batch_input_hash = self._hash(
                {
                    "protocol": FULL_CONTEXT_SUBTITLE_PROTOCOL,
                    "model": self.settings.minimax_model,
                    "target_locale": target_locale,
                    "semantic_sentences": (
                        global_plan.get("semantic_sentences") or []
                    ),
                    "context_before": context_before,
                    "core_cues": core_cues,
                    "context_after": context_after,
                }
            )
            legacy_batch_input_hash = self._hash(
                {
                    "protocol": FULL_CONTEXT_SUBTITLE_PROTOCOL,
                    "model": self.settings.minimax_model,
                    "target_locale": target_locale,
                    "global_plan": global_plan,
                    "context_before": context_before,
                    "core_cues": core_cues,
                    "context_after": context_after,
                }
            )
            batch_path = batch_dir / f"batch-{batch_index:03d}.json"
            batch_receipts.append(str(batch_path))
            cached_translations = None
            cached_fallback_receipts: list[str] = []
            previous_generation_calls = 0
            if batch_path.is_file():
                try:
                    stored_batch = json.loads(
                        batch_path.read_text(encoding="utf-8")
                    )
                    if (
                        stored_batch.get("protocol")
                        == FULL_CONTEXT_SUBTITLE_PROTOCOL
                        and (
                            stored_batch.get("input_hash")
                            in {
                                batch_input_hash,
                                legacy_batch_input_hash,
                            }
                            or stored_batch.get("local_input_hash")
                            == batch_input_hash
                        )
                        and stored_batch.get("expected_ids") == core_ids
                    ):
                        previous_generation_calls = int(
                            stored_batch.get("generation_calls_total") or 0
                        )
                        if stored_batch.get("ok") is True:
                            cached_translations = (
                                self.minimax.parse_subtitle_translations(
                                    json.dumps(
                                        {
                                            "translations": stored_batch.get(
                                                "translations"
                                            )
                                        },
                                        ensure_ascii=False,
                                    ),
                                    core_ids,
                                )
                            )
                            if adjacent_translation_overlap_violations(
                                core_cues,
                                cached_translations,
                            ):
                                cached_translations = None
                            if (
                                stored_batch.get("local_input_hash")
                                != batch_input_hash
                            ):
                                stored_batch["local_input_hash"] = (
                                    batch_input_hash
                                )
                                stored_batch["global_plan_hash"] = self._hash(
                                    global_plan
                                )
                                write_json_atomic(
                                    batch_path,
                                    stored_batch,
                                )
                        if (
                            cached_translations is not None
                            and stored_batch.get("fallback_mode")
                        ):
                            cached_fallback_receipts = [
                                str(path)
                                for path in stored_batch.get(
                                    "fallback_part_receipts", []
                                )
                            ]
                except (
                    OSError,
                    TypeError,
                    ValueError,
                    json.JSONDecodeError,
                    RuntimeError,
                ):
                    cached_translations = None
            if cached_translations is not None:
                translations = cached_translations
                batch_cache_hits += 1
                if cached_fallback_receipts:
                    fallback_batch_count += 1
                    fallback_part_cache_hits += len(
                        cached_fallback_receipts
                    )
                    fallback_part_receipts.extend(
                        cached_fallback_receipts
                    )
                cumulative_generation_calls += previous_generation_calls
            else:
                self.minimax.last_translation_generation_calls = 0
                try:
                    translations = self.minimax.translate_subtitle_batch(
                        core_cues,
                        context_before=context_before,
                        context_after=context_after,
                        global_plan=global_plan,
                        target_locale=target_locale,
                    )
                    translations = (
                        self.minimax.parse_subtitle_translations(
                            json.dumps(
                                {"translations": translations},
                                ensure_ascii=False,
                            ),
                            core_ids,
                        )
                    )
                except MiniMaxBatchLengthError as exc:
                    calls = int(
                        self.minimax.last_translation_generation_calls
                    )
                    generation_calls_this_run += calls
                    fallback_batch_count += 1
                    (
                        translations,
                        fallback_calls_this_run,
                        fallback_calls_total,
                        part_receipts,
                        part_cache_hits,
                    ) = self._translate_failed_subtitle_batch(
                        prompt_cues,
                        core_cues=core_cues,
                        translated_by_id=translated_by_id,
                        global_plan=global_plan,
                        target_locale=target_locale,
                        batch_dir=batch_dir,
                        batch_index=batch_index,
                        parent_input_hash=batch_input_hash,
                    )
                    generation_calls_this_run += fallback_calls_this_run
                    fallback_part_cache_hits += part_cache_hits
                    fallback_part_receipts.extend(part_receipts)
                    total_calls = (
                        previous_generation_calls
                        + calls
                        + fallback_calls_total
                    )
                    cumulative_generation_calls += total_calls
                    write_json_atomic(
                        batch_path,
                        {
                            "ok": True,
                            "protocol": FULL_CONTEXT_SUBTITLE_PROTOCOL,
                            "model": self.settings.minimax_model,
                            "input_hash": batch_input_hash,
                            "local_input_hash": batch_input_hash,
                            "global_plan_hash": self._hash(global_plan),
                            "expected_ids": core_ids,
                            "fallback_mode": "semantic_parts_after_16k_length",
                            "fallback_trigger": str(exc),
                            "fallback_part_receipts": part_receipts,
                            "generation_calls_total": total_calls,
                            "translations": translations,
                        },
                    )
                except Exception as exc:
                    calls = int(
                        self.minimax.last_translation_generation_calls
                    )
                    write_json_atomic(
                        batch_path,
                        {
                            "ok": False,
                            "protocol": FULL_CONTEXT_SUBTITLE_PROTOCOL,
                            "model": self.settings.minimax_model,
                            "input_hash": batch_input_hash,
                            "expected_ids": core_ids,
                            "generation_calls_total": (
                                previous_generation_calls + calls
                            ),
                            "error": str(exc),
                        },
                    )
                    raise
                calls = int(
                    self.minimax.last_translation_generation_calls
                )
                generation_calls_this_run += calls
                total_calls = previous_generation_calls + calls
                cumulative_generation_calls += total_calls
                write_json_atomic(
                    batch_path,
                    {
                        "ok": True,
                        "protocol": FULL_CONTEXT_SUBTITLE_PROTOCOL,
                        "model": self.settings.minimax_model,
                        "input_hash": batch_input_hash,
                        "local_input_hash": batch_input_hash,
                        "global_plan_hash": self._hash(global_plan),
                        "expected_ids": core_ids,
                        "context_before_ids": [
                            int(cue["id"]) for cue in context_before
                        ],
                        "context_after_ids": [
                            int(cue["id"]) for cue in context_after
                        ],
                        "generation_calls_total": total_calls,
                        "translations": translations,
                    },
                )
            for translation in translations:
                cue_id = int(translation["id"])
                if cue_id in translated_by_id:
                    raise ValueError(
                        "semantic subtitle batches returned duplicate cue ids"
                    )
                translated_by_id[cue_id] = translation

        if set(translated_by_id) != set(expected_ids):
            missing = sorted(set(expected_ids) - set(translated_by_id))
            extra = sorted(set(translated_by_id) - set(expected_ids))
            raise ValueError(
                "semantic subtitle batch merge did not preserve source ids "
                f"(missing={missing}, extra={extra})"
            )
        translations = [translated_by_id[cue_id] for cue_id in expected_ids]
        if len(translations) != len(expected_ids):
            raise ValueError(
                "semantic subtitle batch merge did not preserve cue count"
            )
        return translations, {
            "global_plan": str(plan_path),
            "global_plan_cache_hit": plan_cache_hit,
            "batch_count": len(batches),
            "batch_cache_hits": batch_cache_hits,
            "batch_receipts": batch_receipts,
            "fallback_batch_count": fallback_batch_count,
            "fallback_part_cache_hits": fallback_part_cache_hits,
            "fallback_part_receipts": fallback_part_receipts,
            "fallback_reason": fallback_reason,
            "generation_calls": cumulative_generation_calls,
            "generation_calls_this_run": generation_calls_this_run,
        }

    def _translate_failed_subtitle_batch(
        self,
        prompt_cues: list[dict[str, Any]],
        *,
        core_cues: list[dict[str, Any]],
        translated_by_id: dict[int, dict[str, Any]],
        global_plan: dict[str, Any],
        target_locale: str,
        batch_dir: Path,
        batch_index: int,
        parent_input_hash: str,
    ) -> tuple[list[dict[str, Any]], int, int, list[str], int]:
        """Translate smaller persisted parts only after a 16K length failure."""
        parts = split_failed_batch_at_cue_boundaries(core_cues)
        position_by_id = {
            int(cue["id"]): position
            for position, cue in enumerate(prompt_cues)
        }
        translated_parts: list[dict[str, Any]] = []
        calls_this_run = 0
        calls_total = 0
        cache_hits = 0
        receipts: list[str] = []
        fallback_dir = (
            batch_dir / f"batch-{batch_index:03d}-fallback"
        )
        for part_index, part_cues in enumerate(parts, start=1):
            part_ids = [int(cue["id"]) for cue in part_cues]
            start = position_by_id[part_ids[0]]
            end = position_by_id[part_ids[-1]]
            context_before = []
            for cue in prompt_cues[max(0, start - 3) : start]:
                contextual = dict(cue)
                prior = translated_by_id.get(int(contextual["id"]))
                if prior is None:
                    prior = next(
                        (
                            item
                            for item in translated_parts
                            if int(item["id"]) == int(contextual["id"])
                        ),
                        None,
                    )
                if prior is not None:
                    contextual["translated_text"] = prior["text"]
                context_before.append(contextual)
            context_after = [
                dict(cue)
                for cue in prompt_cues[end + 1 : end + 4]
            ]
            part_input_hash = self._hash(
                {
                    "protocol": FULL_CONTEXT_SUBTITLE_PROTOCOL,
                    "fallback": "after_16k_length",
                    "parent_input_hash": parent_input_hash,
                    "model": self.settings.minimax_model,
                    "target_locale": target_locale,
                    "global_plan": global_plan,
                    "context_before": context_before,
                    "core_cues": part_cues,
                    "context_after": context_after,
                }
            )
            part_path = fallback_dir / f"part-{part_index:03d}.json"
            receipts.append(str(part_path))
            cached = None
            previous_calls = 0
            if part_path.is_file():
                try:
                    stored = json.loads(part_path.read_text(encoding="utf-8"))
                    if (
                        stored.get("protocol")
                        == FULL_CONTEXT_SUBTITLE_PROTOCOL
                        and stored.get("input_hash") == part_input_hash
                        and stored.get("expected_ids") == part_ids
                    ):
                        previous_calls = int(
                            stored.get("generation_calls_total") or 0
                        )
                        if stored.get("ok") is True:
                            cached = self.minimax.parse_subtitle_translations(
                                json.dumps(
                                    {
                                        "translations": stored.get(
                                            "translations"
                                        )
                                    },
                                    ensure_ascii=False,
                                ),
                                part_ids,
                            )
                except (
                    OSError,
                    TypeError,
                    ValueError,
                    json.JSONDecodeError,
                    RuntimeError,
                ):
                    cached = None
            if cached is not None:
                translations = cached
                cache_hits += 1
                calls_total += previous_calls
            else:
                self.minimax.last_translation_generation_calls = 0
                try:
                    translations = self.minimax.translate_subtitle_batch(
                        part_cues,
                        context_before=context_before,
                        context_after=context_after,
                        global_plan=global_plan,
                        target_locale=target_locale,
                    )
                    translations = self.minimax.parse_subtitle_translations(
                        json.dumps(
                            {"translations": translations},
                            ensure_ascii=False,
                        ),
                        part_ids,
                    )
                except Exception as exc:
                    calls = int(
                        self.minimax.last_translation_generation_calls
                    )
                    write_json_atomic(
                        part_path,
                        {
                            "ok": False,
                            "protocol": FULL_CONTEXT_SUBTITLE_PROTOCOL,
                            "input_hash": part_input_hash,
                            "expected_ids": part_ids,
                            "generation_calls_total": previous_calls + calls,
                            "error": str(exc),
                        },
                    )
                    raise
                calls = int(self.minimax.last_translation_generation_calls)
                calls_this_run += calls
                total = previous_calls + calls
                calls_total += total
                write_json_atomic(
                    part_path,
                    {
                        "ok": True,
                        "protocol": FULL_CONTEXT_SUBTITLE_PROTOCOL,
                        "model": self.settings.minimax_model,
                        "input_hash": part_input_hash,
                        "expected_ids": part_ids,
                        "generation_calls_total": total,
                        "translations": translations,
                    },
                )
            translated_parts.extend(translations)
        expected_ids = [int(cue["id"]) for cue in core_cues]
        validated = self.minimax.parse_subtitle_translations(
            json.dumps(
                {"translations": translated_parts},
                ensure_ascii=False,
            ),
            expected_ids,
        )
        return (
            validated,
            calls_this_run,
            calls_total,
            receipts,
            cache_hits,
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
        if not receipt_path.exists() or not translated_srt.exists():
            return None
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            translated_cues = parse_srt(
                translated_srt.read_text(encoding="utf-8-sig")
            )
        except (json.JSONDecodeError, OSError, ValueError):
            return None
        if not receipt.get("ok") or receipt.get("model") != self.settings.minimax_model:
            return None
        if receipt.get("protocol") != FULL_CONTEXT_SUBTITLE_PROTOCOL:
            return None
        stored_hash = receipt.get("english_sha256")
        if stored_hash != english_sha256:
            return None
        translated_srt_sha256 = hashlib.sha256(
            translated_srt.read_bytes()
        ).hexdigest()
        if (
            receipt.get("official_chinese_sha256")
            != official_chinese_sha256
            or receipt.get("target_locale") != target_locale
            or receipt.get("generated") is not True
            or receipt.get("input_hash") != input_hash
            or receipt.get("subtitle_policy") != SUBTITLE_POLICY
            or receipt.get("translated_srt_sha256")
            != translated_srt_sha256
        ):
            return None
        if len(translated_cues) != len(english_cues):
            return None
        if adjacent_translation_overlap_violations(
            [
                {"id": cue.index, "text": cue.text}
                for cue in english_cues
            ],
            [
                {"id": cue.index, "text": cue.text}
                for cue in translated_cues
            ],
        ):
            return None
        for source, translated in zip(english_cues, translated_cues, strict=True):
            if (
                source.index != translated.index
                or source.start_ms != translated.start_ms
                or source.end_ms != translated.end_ms
                or not translated.text.strip()
            ):
                return None
        return receipt

    def publish(
        self,
        candidate_id: str,
        *,
        execute: bool = False,
        schedule: str | None = None,
        publisher: Any | None = None,
    ) -> dict[str, Any]:
        candidate = self.store.get_candidate(candidate_id)
        self._require_approved(candidate)
        artifacts = self.store.artifacts(candidate_id)
        required = ("final_video", "cover", "description")
        missing = [kind for kind in required if kind not in artifacts]
        if missing:
            raise FileNotFoundError(f"missing publish artifacts: {', '.join(missing)}")
        if execute and not self.settings.publish_enabled:
            raise PermissionError("set app.publish_enabled=true before external publishing")
        if execute:
            dubbing_receipt_path = artifacts.get("dubbing_run_receipt")
            if dubbing_receipt_path and Path(dubbing_receipt_path).is_file():
                try:
                    dubbing_receipt = json.loads(
                        Path(dubbing_receipt_path).read_text(encoding="utf-8")
                    )
                except (OSError, ValueError) as exc:
                    raise PermissionError(
                        "cannot verify the dubbing V2 rollout gate"
                    ) from exc
                if (
                    dubbing_receipt.get("protocol")
                    == "speaker-aware-elastic-dubbing-v2"
                ):
                    if self.settings.dubbing_rollout_mode != "production":
                        raise PermissionError(
                            "dubbing V2 is shadow-only until the shadow comparison "
                            "and authorized blind-listening acceptance pass"
                        )
                    if self._cached_quality_gate(candidate_id) is None:
                        raise PermissionError(
                            "dubbing V2 cannot be published without a current "
                            "successful quality-gate receipt"
                        )
        description = Path(artifacts["description"]).read_text(encoding="utf-8")
        publish_title = self._localized_publish_title(candidate)
        started = utc_now()
        bvid = ""
        publish_adapter = publisher or self.publisher
        try:
            publish_input = {
                "video": Path(artifacts["final_video"]),
                "title": publish_title,
                "description": description,
                "cover": Path(artifacts["cover"]),
                "source_url": candidate["source_url"],
                "schedule": schedule,
            }
            result = dict(
                publish_adapter.publish(
                    **publish_input,
                    execute=execute,
                )
                if publisher is not None
                else publish_adapter.publish(
                    **publish_input,
                    dry_run=not execute,
                )
            )
            if execute:
                bvid_match = re.search(
                    r"\b(BV[0-9A-Za-z]{10})\b", result.get("stdout", "")
                )
                bvid = str(
                    result.get("bvid")
                    or (bvid_match.group(1) if bvid_match else "")
                )
                if not re.fullmatch(r"BV[0-9A-Za-z]{10}", bvid):
                    raise RuntimeError(
                        "Bilibili upload returned no valid BV id; "
                        "refusing to mark the candidate as published"
                    )
                result["bvid"] = bvid
            self.store.add_receipt(
                candidate_id,
                "publish",
                "succeeded" if execute else "planned",
                self._hash(result.get("command", {"candidate": candidate_id})),
                result,
                started,
            )
        except Exception as exc:
            self.store.add_receipt(
                candidate_id,
                "publish",
                "failed",
                self._hash({"candidate": candidate_id, "schedule": schedule}),
                {"error": f"{type(exc).__name__}: {exc}", "execute": execute},
                started,
            )
            raise
        if execute:
            metadata = dict(candidate.get("metadata", {}))
            metadata.update(
                {
                    "bilibili_bvid": bvid,
                    "bilibili_published_at": utc_now(),
                }
            )
            self.store.update_candidate(
                candidate_id,
                state=CandidateState.PUBLISHED.value,
                metadata=metadata,
            )
        return result

    def bind_publication(
        self, candidate_id: str, bvid: str, published_at: str | None = None
    ) -> dict[str, Any]:
        if not re.fullmatch(r"BV[0-9A-Za-z]{10}", bvid):
            raise ValueError("invalid Bilibili BV id")
        candidate = self.store.get_candidate(candidate_id)
        metadata = dict(candidate.get("metadata", {}))
        metadata.update(
            {
                "bilibili_bvid": bvid,
                "bilibili_published_at": published_at or utc_now(),
            }
        )
        return self.store.update_candidate(
            candidate_id, state=CandidateState.PUBLISHED.value, metadata=metadata
        )

    def monitor_once(
        self,
        *,
        metrics_collector: Any | None = None,
        performance_model: Any | None = None,
    ) -> dict[str, Any]:
        captured, pending, errors = 0, 0, []
        collector = metrics_collector or self.metrics
        now = datetime.now(timezone.utc)
        for candidate in self.store.list_candidates(CandidateState.PUBLISHED.value):
            if self.store.has_outcome(candidate["id"]):
                continue
            metadata = candidate.get("metadata", {})
            bvid = metadata.get("bilibili_bvid")
            published_at = metadata.get("bilibili_published_at")
            if not bvid or not published_at:
                pending += 1
                continue
            try:
                published = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
                if (now - published).total_seconds() < 12 * 3600:
                    pending += 1
                    continue
                collect = getattr(collector, "collect", None)
                outcome = (
                    collect(bvid)
                    if callable(collect)
                    else collector.fetch(bvid)
                )
                self.store.record_outcome(
                    candidate["id"],
                    outcome["views"],
                    outcome["likes"],
                    outcome["comments"],
                )
                captured += 1
            except Exception as exc:
                errors.append({"candidate_id": candidate["id"], "error": str(exc)})
        training = (
            self.train(performance_model=performance_model)
            if captured
            else {"trained": False, "reason": "no_new_outcomes"}
        )
        return {
            "captured": captured,
            "pending": pending,
            "errors": errors,
            "accuracy": self.store.prediction_accuracy(
                self.settings.prediction_success_smape
            ),
            "training": training,
        }

    def record_outcome(
        self, candidate_id: str, views: int, likes: int, comments: int
    ) -> dict[str, Any]:
        self.store.record_outcome(candidate_id, views, likes, comments)
        return {
            **self.store.prediction_accuracy(
                self.settings.prediction_success_smape
            ),
            "selection_feedback": self.selection_calibrator.train(
                self.store.selection_feedback_rows()
            ),
        }

    def train(self, *, performance_model: Any | None = None) -> dict[str, Any]:
        model = performance_model or self.predictor
        prediction = model.train(self.store.training_rows())
        return {
            **prediction,
            "selection_feedback": self.selection_calibrator.train(
                self.store.selection_feedback_rows()
            ),
        }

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
                "active_weight_profile": self.selection_calibrator.profile(),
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

    @staticmethod
    def _require_approved(candidate: dict[str, Any]) -> None:
        if candidate["state"] != CandidateState.APPROVED.value:
            raise PermissionError(
                "candidate must pass authorization and the configured approval gate"
            )

    def _require_unattended_dedupe(self, candidate_id: str) -> dict[str, Any]:
        checks = self.store.list_dedupe_checks("candidate", candidate_id)
        if not checks:
            raise PermissionError(
                "unattended approval requires a successful dedupe gate"
            )
        latest = checks[0]
        if latest.get("status") not in {
            "clear",
            "localization_opportunity",
        }:
            raise PermissionError(
                "unattended approval blocked by dedupe "
                f"status={latest.get('status') or 'unknown'}"
            )
        return latest

    def _invalidate_approval(self, candidate_id: str) -> None:
        candidate = self.store.get_candidate(candidate_id)
        if candidate["state"] == CandidateState.APPROVED.value:
            self.store.update_candidate(
                candidate_id, state=CandidateState.PREPARED.value
            )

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
    def _cached_cover_receipt(
        receipt_path: Path,
        input_hash: str,
        output: Path,
    ) -> dict[str, Any] | None:
        if not receipt_path.is_file() or not output.is_file():
            return None
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if receipt.get("input_hash") != input_hash:
            return None
        receipt["cached"] = True
        return receipt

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
