from __future__ import annotations

import hashlib
import json
import re
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .adapters.audio_cpp import AudioCppTTSAdapter
from .adapters.audio_separator import AudioSeparationError, STAGE_VERSION
from .adapters.krillinai import KrillinAIAdapter
from .adapters.minimax import MiniMaxClient
from .adapters.minimax_vision import MiniMaxVisionClient
from .adapters.seedream import SeedreamClient
from .adapters.social_upload import SocialAutoUploadAdapter
from .config import Settings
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
from .preprocess import CoverRenderer, build_description
from .presets import bilibili_identity_hint, creator_presets
from .storage import Store
from .subtitle_compare import (
    resegment_empty_translations,
    write_comparison_markdown,
    write_translated_srt,
)


AUTHORIZED = {
    LicenseStatus.OWNED.value,
    LicenseStatus.AUTHORIZED.value,
    LicenseStatus.CC_ALLOWED.value,
}
FULL_CONTEXT_SUBTITLE_PROTOCOL = "full-context-m3-stream-text-array-v4"
StageCallback = Callable[[str, str, dict[str, Any]], None]


class TransferService:
    def __init__(
        self, settings: Settings, bilibili_search: BilibiliSearch | None = None
    ):
        self.settings = settings
        self.store = Store(settings.database)
        self.predictor = EngagementPredictor(
            settings.model_path, settings.prediction_min_samples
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
        self.seedream = SeedreamClient(
            settings.cover_seedream_api_key,
            region=settings.cover_seedream_region,
            model=settings.cover_seedream_model,
            timeout_seconds=settings.cover_seedream_timeout_seconds,
            watermark=settings.cover_seedream_watermark,
            https_proxy=settings.network_https_proxy,
        )
        self.krillin = KrillinAIAdapter(settings)
        self.publisher = SocialAutoUploadAdapter(settings)
        self.metrics = BilibiliMetrics()
        self.minimax = MiniMaxClient(
            api_key=settings.minimax_api_key,
            region=settings.minimax_region,
            model=settings.minimax_model,
            timeout_seconds=settings.minimax_timeout_seconds,
            https_proxy=settings.network_https_proxy,
        )
        self.minimax_vision = MiniMaxVisionClient(
            api_key=settings.minimax_api_key,
            region=settings.minimax_region,
            command=settings.minimax_vision_command,
            package=settings.minimax_vision_package,
            timeout_seconds=settings.minimax_vision_timeout_seconds,
        )
        self.bilibili_search = bilibili_search or BilibiliSearch(
            timeout_seconds=settings.dedupe_timeout_seconds,
            max_results=settings.dedupe_max_results,
        )

    def initialize(self) -> None:
        self.store.initialize()
        self.settings.work_dir.mkdir(parents=True, exist_ok=True)

    def add_creator(
        self,
        name: str,
        source_url: str,
        channel_id: str = "",
        topics: list[str] | None = None,
        license_status: str = "unknown",
        authorization_ref: str = "",
    ) -> dict[str, Any]:
        creator = Creator(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"youtube-channel:{channel_id or source_url}")),
            name=name,
            source_url=source_url,
            channel_id=channel_id,
            topics=topics or [],
            license_status=LicenseStatus(license_status),
            authorization_ref=authorization_ref,
        )
        self.store.upsert_creator(creator)
        return creator.to_dict()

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
            "notice": "All presets remain license_status=unknown until authorization is recorded.",
        }

    def discover_followed(
        self, limit_per_creator: int | None = None
    ) -> dict[str, Any]:
        inserted = 0
        candidate_ids: list[str] = []
        errors: list[dict[str, str]] = []
        for creator in self.store.list_creators():
            try:
                candidates = self.discovery.discover_creator(creator)
                if limit_per_creator is not None:
                    candidates = candidates[: max(1, limit_per_creator)]
                for candidate in candidates:
                    self.store.upsert_candidate(candidate)
                    self.predict_candidate(candidate.id)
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
        self, topic: str, limit: int | None = None
    ) -> dict[str, Any]:
        candidates = self.discovery.discover_topic(topic)
        if limit is not None:
            candidates = sorted(
                candidates, key=lambda item: item.views, reverse=True
            )[: max(1, limit)]
        for candidate in candidates:
            self.store.upsert_candidate(candidate)
            self.predict_candidate(candidate.id)
        return {
            "topic": topic,
            "discovered": len(candidates),
            "candidate_ids": [candidate.id for candidate in candidates],
        }

    def youtube_video_radar(
        self,
        categories: list[str],
        *,
        include_followed: bool = True,
        dedupe: bool = True,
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
        if include_followed:
            if dedupe:
                for creator in self.store.list_creators():
                    creator_dedupe.append(
                        self.check_creator_duplicate(creator["id"])
                    )
            followed = self.discover_followed(
                self.settings.youtube_radar_per_source_limit
            )
            sources.append({"source": "followed_creators", **followed})
            candidate_ids.extend(followed["candidate_ids"])
        for category in normalized:
            result = self.discover_topic(
                category, self.settings.youtube_radar_per_source_limit
            )
            sources.append({"source": "popular_category", **result})
            candidate_ids.extend(result["candidate_ids"])
        unique_ids = list(dict.fromkeys(candidate_ids))
        dedupe_results = []
        if dedupe:
            for candidate_id in unique_ids:
                result = self.check_candidate_duplicate(candidate_id)
                dedupe_results.append(
                    {
                        "candidate_id": candidate_id,
                        "status": result["status"],
                        "confidence": result.get("confidence", 0),
                        "action": result.get("action", "none"),
                    }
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
        }

    def ingest(self, candidate: Candidate) -> dict[str, Any]:
        self.store.upsert_candidate(candidate)
        return self.predict_candidate(candidate.id)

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

    def predict_candidate(self, candidate_id: str) -> dict[str, Any]:
        candidate = self.store.get_candidate(candidate_id)
        prediction = self.predictor.predict(candidate)
        self.store.add_prediction(prediction)
        self.store.update_candidate(candidate_id, state=CandidateState.PREDICTED.value)
        return prediction.to_dict()

    def prepare(
        self,
        candidate_id: str,
        short_intro: str | None = None,
        cover_prompt: str | None = None,
        cover_reference: str | None = None,
        *,
        stage_callback: StageCallback | None = None,
    ) -> dict[str, Any]:
        candidate = self.store.get_candidate(candidate_id)
        workdir = self.settings.work_dir / candidate_id
        workdir.mkdir(parents=True, exist_ok=True)
        intelligence = candidate.get("metadata", {}).get("intelligence", {})
        intro = short_intro or intelligence.get("intro")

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
                    lambda: self.generate_cover(
                        candidate_id,
                        prompt=cover_prompt,
                        reference_image=cover_reference,
                    ),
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
                "protocol": "authorized-repost-description-v1",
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
                "protocol": "authorized-repost-description-v1",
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
                    "protocol": "minimax-cover-localization-v1",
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
            final_prompt = (
                f"{plan['seedream_prompt']}\n"
                "输出保持原封面的横版 16:9 画幅，不裁掉人物、标题或关键视觉元素。"
            )
            prompt_path = workdir / "cover_prompt.final.txt"
            prompt_path.write_text(final_prompt, encoding="utf-8")
            self.store.save_artifact(
                candidate_id, "cover_localization_plan", plan_path
            )
            self.store.save_artifact(candidate_id, "cover_prompt", prompt_path)

            active_stage = "cover_generation"
            size = self.settings.cover_seedream_size or (
                f"{self.settings.cover_width}x{self.settings.cover_height}"
            )
            input_hash = self._hash(
                {
                    "protocol": "seedream-cover-localization-v2",
                    "model": self.settings.cover_seedream_model,
                    "size": size,
                    "prompt": final_prompt,
                    "reference_sha256": reference_hash,
                    "watermark": self.settings.cover_seedream_watermark,
                }
            )
            generated = workdir / "cover.png"
            receipt_path = workdir / "cover_generation.json"
            cached = self._cached_cover_receipt(
                receipt_path, input_hash, generated
            )
            if cached is not None:
                self.store.save_artifact(candidate_id, "cover", generated, cached)
                self._invalidate_approval(candidate_id)
                return cached

            generation = self.seedream.generate(
                prompt=final_prompt,
                output=generated,
                size=size,
                reference_images=[reference_artifact],
            )
            image = self.cover.validate_generated(generated)
            result = {
                "cover": str(generated),
                "provider": "seedream",
                "model": generation["model"],
                "prompt": str(prompt_path),
                "generated": str(generated),
                "reference": str(reference_artifact),
                "localization_plan": str(plan_path),
                "detected_text": plan.get("detected_text", []),
                "minimax_vision_tool": "understand_image",
                "minimax_plan_cached": plan_cached,
                "input_hash": input_hash,
                "cached": False,
                "image": image,
                "generation": generation,
            }
            receipt_path.write_text(
                json.dumps(result, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            self.store.save_artifact(candidate_id, "cover", generated, result)
            self.store.save_artifact(candidate_id, "cover_generated", generated)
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
        except Exception as exc:
            failed = {
                "stage": active_stage,
                "minimax_vision_tool": "understand_image",
                "seedream_model": self.settings.cover_seedream_model,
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

    def agent_preprocess(
        self,
        candidate_id: str,
        *,
        require_dedupe: bool = True,
        stage_callback: StageCallback | None = None,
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
                "version": "preprocess-agent-v5-full-source-subtitle",
                "candidate_id": candidate_id,
                "source_id": candidate["source_id"],
                "title": candidate["title"],
                "minimax_model": self.settings.minimax_model,
                "cover_ai_enabled": self.settings.cover_ai_enabled,
                "cover_model": self.settings.cover_seedream_model,
                "cover_protocol": "minimax-vision-to-seedream-v1",
                "require_dedupe": require_dedupe,
            }
        )
        result: dict[str, Any] = {
            "candidate_id": candidate_id,
            "version": "preprocess-agent-v5-full-source-subtitle",
            "stages": [],
        }
        try:
            if require_dedupe:
                self._notify_stage(stage_callback, "dedupe", "started")
                try:
                    dedupe = self.check_candidate_duplicate(candidate_id)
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
                intelligence = self.enrich_candidate(candidate_id)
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
                candidate_id, stage_callback=stage_callback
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
        if self.settings.tts_provider.casefold() in {
            "minimax",
            "minimax-tts",
            "speech-2.8",
        }:
            return self.krillin.minimax_tts.status()
        if self.settings.tts_provider.casefold() not in {
            "index-tts2",
            "indextts2",
            "audio.cpp",
            "audio-cpp",
        }:
            return {
                "available": False,
                "model_available": False,
                "enabled": False,
                "provider": self.settings.tts_provider,
                "models": [],
            }
        return self.krillin.audio_cpp.status()

    def probe_audio_tts(self) -> dict[str, Any]:
        if self.settings.tts_provider.casefold() not in {
            "minimax",
            "minimax-tts",
            "speech-2.8",
        }:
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
        cues = AudioCppTTSAdapter.parse_srt(subtitle_text)
        source_transcript = "\n".join(
            cue.text.strip() for cue in cues if cue.text.strip()
        ).strip()
        if not source_transcript:
            raise ValueError("source subtitle contains no usable transcript")
        subtitle_sha256 = self._file_sha256(subtitle_path)
        input_hash = self._hash(
            {
                "protocol": "full-source-subtitle-intelligence-v1",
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
                "protocol": "full-source-subtitle-intelligence-v1",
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
        if candidate["state"] != CandidateState.PREPARED.value:
            raise ValueError(
                "candidate must be prepared with cover and description before "
                f"approval; current state={candidate['state']}"
            )
        artifacts = self._require_preproduction_artifacts(candidate_id)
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
                    "cover_sha256": self._file_sha256(Path(artifacts["cover"])),
                    "description_sha256": self._file_sha256(
                        Path(artifacts["description"])
                    ),
                }
            ),
            {
                "mode": "unattended" if automated else "manual",
                "authorization_ref_present": True,
                "required_artifacts": ["cover", "description"],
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
    ) -> dict[str, Any]:
        candidate = self.store.get_candidate(candidate_id)
        self._require_approved(candidate)
        self._require_preproduction_artifacts(candidate_id)
        workdir = self.settings.work_dir / candidate_id / "localization"
        started = utc_now()
        input_hash = self._hash(
            {
                "url": candidate["source_url"],
                "origin": self.settings.origin_language,
                "target": self.settings.target_language,
                "voice": self.settings.tts_voice,
                "subtitle_protocol": FULL_CONTEXT_SUBTITLE_PROTOCOL,
                "subtitle_model": self.settings.minimax_model,
                "dubbing_protocol": self.krillin.active_tts_protocol,
                "tts_model": self.settings.minimax_tts_model,
                "tts_voice_id": self.settings.minimax_tts_voice_id,
                "tts_chunk_min_seconds": self.settings.tts_chunk_min_seconds,
                "tts_chunk_target_seconds": (
                    self.settings.tts_chunk_target_seconds
                ),
                "tts_chunk_max_seconds": self.settings.tts_chunk_max_seconds,
                "tts_chunk_gap_ms": self.settings.tts_chunk_gap_ms,
                "tts_chunk_max_chars": self.settings.tts_chunk_max_chars,
                "tts_tempo_min": self.settings.tts_tempo_min,
                "tts_tempo_max": self.settings.tts_tempo_max,
                "audio_separation_stage": STAGE_VERSION,
                "audio_separation_preset": self.settings.audio_separator_preset,
                "background_mix_volume": self.settings.background_mix_volume,
                "voice_mix_volume": self.settings.voice_mix_volume,
            }
        )
        try:
            subtitle_stage = None
            prepared_subtitle = None
            audio_stage = None
            prepared_background = None
            if not dry_run:
                operations: dict[str, Callable[[], dict[str, Any]]] = {
                    "subtitle_full_context": lambda: self.translate_subtitles_once(
                        candidate_id
                    )
                }
                if self.settings.audio_separator_enabled:
                    operations["audio_separation"] = lambda: self.separate_audio(
                        candidate_id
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
                with ThreadPoolExecutor(
                    max_workers=len(operations),
                    thread_name_prefix=f"localize-{candidate_id[:8]}",
                ) as executor:
                    futures = {
                        executor.submit(run_stage, stage, operation): stage
                        for stage, operation in operations.items()
                    }
                    for future in as_completed(futures):
                        parallel_results[futures[future]] = future.result()
                subtitle_stage = parallel_results["subtitle_full_context"]
                prepared_subtitle = Path(subtitle_stage["translated_subtitle"])
                if self.settings.audio_separator_enabled:
                    audio_stage = parallel_results["audio_separation"]
                    prepared_background = Path(
                        audio_stage["outputs"]["background_preserved"]["path"]
                    )
            result = self.krillin.run(
                candidate["source_url"],
                workdir,
                dry_run=dry_run,
                prepared_subtitle=prepared_subtitle,
                prepared_background=prepared_background,
                stage_callback=stage_callback if not dry_run else None,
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
            for kind, path in result.get("artifacts", {}).items():
                self.store.save_artifact(candidate_id, kind, Path(path))
            status = "planned" if dry_run else "succeeded"
            self.store.add_receipt(
                candidate_id, "localize", status, input_hash, result, started
            )
            return result
        except Exception as exc:
            self.store.add_receipt(
                candidate_id,
                "localize",
                "failed",
                input_hash,
                {"error": str(exc)},
                started,
            )
            raise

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

    def run_production(
        self,
        candidate_id: str,
        *,
        execute_publish: bool | None = None,
        stage_callback: StageCallback | None = None,
    ) -> dict[str, Any]:
        """Run the authorized candidate through the complete recoverable chain."""
        candidate = self.store.get_candidate(candidate_id)
        artifacts = self.store.artifacts(candidate_id)
        preproduction_ready = all(
            kind in artifacts and Path(artifacts[kind]).is_file()
            for kind in ("cover", "description")
        )
        preprocess_result = None
        if not preproduction_ready:
            preprocess_result = self.agent_preprocess(
                candidate_id,
                require_dedupe=not self.settings.unattended_mode,
                stage_callback=stage_callback,
            )
            candidate = self.store.get_candidate(candidate_id)
        elif candidate["state"] == CandidateState.PREPARED.value:
            if not self.settings.unattended_mode:
                raise PermissionError(
                    "candidate is waiting for the configured approval gate"
                )
            self._notify_stage(stage_callback, "approval_gate", "started")
            approval = self.approve(candidate_id, automated=True)
            self._notify_stage(
                stage_callback,
                "approval_gate",
                "succeeded",
                result={"state": approval["state"], "mode": "unattended"},
            )
            candidate = approval
        elif candidate["state"] != CandidateState.APPROVED.value:
            preprocess_result = self.agent_preprocess(
                candidate_id,
                require_dedupe=not self.settings.unattended_mode,
                stage_callback=stage_callback,
            )
            candidate = self.store.get_candidate(candidate_id)

        if candidate["state"] != CandidateState.APPROVED.value:
            raise PermissionError("candidate did not pass the configured approval gate")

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
            localization = self.localize(
                candidate_id,
                dry_run=False,
                stage_callback=stage_callback,
            )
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
                publication = self.publish(candidate_id, execute=True)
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
            "preprocess": preprocess_result,
            "localization": localization,
            "quality_gate": quality,
            "publication": publication,
            "published": publication is not None,
        }

    def quality_gate(self, candidate_id: str) -> dict[str, Any]:
        candidate = self.store.get_candidate(candidate_id)
        self._require_approved(candidate)
        artifacts = self.store.artifacts(candidate_id)
        required = (
            "cover",
            "description",
            "minimax_contextual_subtitle",
            "background_audio",
            "tts_audio",
            "final_video",
        )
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
        started = utc_now()
        result = {
            "ok": True,
            "required_artifacts": list(required),
            "sizes": {
                kind: Path(artifacts[kind]).stat().st_size for kind in required
            },
        }
        input_hash = self._quality_gate_input_hash(artifacts, required)
        self.store.add_receipt(
            candidate_id,
            "quality_gate",
            "succeeded",
            input_hash,
            result,
            started,
        )
        return result

    def _quality_gate_input_hash(
        self,
        artifacts: dict[str, str],
        required: tuple[str, ...],
    ) -> str:
        return self._hash(
            {
                kind: self._file_sha256(Path(artifacts[kind]))
                for kind in required
            }
        )

    def _cached_quality_gate(
        self, candidate_id: str
    ) -> dict[str, Any] | None:
        artifacts = self.store.artifacts(candidate_id)
        required = (
            "cover",
            "description",
            "minimax_contextual_subtitle",
            "background_audio",
            "tts_audio",
            "final_video",
        )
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
        if receipt["input_hash"] != self._quality_gate_input_hash(
            artifacts, required
        ):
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

    def translate_subtitles_once(self, candidate_id: str) -> dict[str, Any]:
        candidate = self.store.get_candidate(candidate_id)
        self._require_approved(candidate)
        workdir = self.settings.work_dir / candidate_id / "subtitle-comparison"
        started = utc_now()
        english_path, english_caption_source = self.krillin.download_english_subtitle(
            candidate["source_url"], workdir, stem="english_official"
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
                    "zh-Hans,zh-CN,zh",
                    workdir,
                    stem="chinese_official",
                )
            except (FileNotFoundError, RuntimeError):
                official_zh_path = None
        english_cues = AudioCppTTSAdapter.parse_srt(
            english_path.read_text(encoding="utf-8-sig")
        )
        official_cues = (
            AudioCppTTSAdapter.parse_srt(
                official_zh_path.read_text(encoding="utf-8-sig")
            )
            if official_zh_path is not None
            else []
        )
        if not english_cues:
            raise ValueError("downloaded official English subtitle has no usable cues")
        prompt_cues = [
            {
                "id": cue.index,
                "duration_ms": cue.end_ms - cue.start_ms,
                "text": cue.text,
            }
            for cue in english_cues
        ]
        english_sha256 = hashlib.sha256(english_path.read_bytes()).hexdigest()
        input_hash = self._hash(
            {
                "source_url": candidate["source_url"],
                "english_sha256": english_sha256,
                "model": self.settings.minimax_model,
                "protocol": FULL_CONTEXT_SUBTITLE_PROTOCOL,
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
        )
        if cached is not None:
            source_protocol = cached.get("protocol")
            cached = {
                **cached,
                "protocol": FULL_CONTEXT_SUBTITLE_PROTOCOL,
                "cache_source_protocol": source_protocol,
                "english_sha256": english_sha256,
                "english_caption_source": english_caption_source,
                "cache_hit": True,
                "generation_calls_this_run": 0,
            }
            receipt_path.write_text(
                json.dumps(cached, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            self.store.save_artifact(
                candidate_id, "english_official_subtitle", english_path
            )
            self.store.save_artifact(
                candidate_id, "minimax_contextual_subtitle", translated_srt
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
        try:
            self.minimax.last_completion_content = ""
            translations = self.minimax.translate_subtitles_once(prompt_cues)
            raw_path = workdir / "minimax_raw_completion.txt"
            raw_path.write_text(
                self.minimax.last_completion_content,
                encoding="utf-8",
            )
            translations, resegmented_ids = resegment_empty_translations(
                english_cues, translations
            )
            translated_srt = write_translated_srt(
                english_cues,
                translations,
                translated_srt,
            )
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
                "generation_calls": 1,
                "generation_calls_this_run": 1,
                "cache_hit": False,
                "cue_count": len(english_cues),
                "english_sha256": english_sha256,
                "english_caption_source": english_caption_source,
                "resegmented_ids": resegmented_ids,
                "english_subtitle": str(english_path),
                "official_chinese_subtitle": (
                    str(official_zh_path) if official_zh_path else None
                ),
                "raw_completion": str(raw_path),
                "translated_subtitle": str(translated_srt),
                "comparison": (
                    str(comparison_path) if comparison_path else None
                ),
            }
            receipt_path.write_text(
                json.dumps(receipt, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            self.store.save_artifact(
                candidate_id, "english_official_subtitle", english_path
            )
            self.store.save_artifact(
                candidate_id, "minimax_contextual_subtitle", translated_srt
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
                raw_path = workdir / "minimax_raw_completion.txt"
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

    def _cached_subtitle_receipt(
        self,
        receipt_path: Path,
        translated_srt: Path,
        english_cues: list[Any],
        english_sha256: str,
    ) -> dict[str, Any] | None:
        if not receipt_path.exists() or not translated_srt.exists():
            return None
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            translated_cues = AudioCppTTSAdapter.parse_srt(
                translated_srt.read_text(encoding="utf-8-sig")
            )
        except (json.JSONDecodeError, OSError, ValueError):
            return None
        if not receipt.get("ok") or receipt.get("model") != self.settings.minimax_model:
            return None
        if receipt.get("protocol") not in {
            FULL_CONTEXT_SUBTITLE_PROTOCOL,
            "full-context-once-v1",
        }:
            return None
        stored_hash = receipt.get("english_sha256")
        if stored_hash and stored_hash != english_sha256:
            return None
        if len(translated_cues) != len(english_cues):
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
        self, candidate_id: str, *, execute: bool = False, schedule: str | None = None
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
        description = Path(artifacts["description"]).read_text(encoding="utf-8")
        intelligence = candidate.get("metadata", {}).get("intelligence", {})
        publish_title = str(
            intelligence.get("chinese_title") or candidate["title"]
        ).strip()
        started = utc_now()
        bvid = ""
        try:
            result = self.publisher.publish(
                video=Path(artifacts["final_video"]),
                title=publish_title,
                description=description,
                cover=Path(artifacts["cover"]),
                source_url=candidate["source_url"],
                schedule=schedule,
                dry_run=not execute,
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

    def monitor_once(self) -> dict[str, Any]:
        captured, pending, errors = 0, 0, []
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
                outcome = self.metrics.fetch(bvid)
                self.store.record_outcome(
                    candidate["id"],
                    outcome["views"],
                    outcome["likes"],
                    outcome["comments"],
                )
                captured += 1
            except Exception as exc:
                errors.append({"candidate_id": candidate["id"], "error": str(exc)})
        training = self.train() if captured else {"trained": False, "reason": "no_new_outcomes"}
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
        return self.store.prediction_accuracy(self.settings.prediction_success_smape)

    def train(self) -> dict[str, Any]:
        return self.predictor.train(self.store.training_rows())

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
            "minimax": {
                **self.minimax_status(),
                "subtitle_protocol": FULL_CONTEXT_SUBTITLE_PROTOCOL,
            },
            "cover": {
                **self.seedream.status(),
                "enabled": self.settings.cover_ai_enabled,
                "prompt_localization": self.minimax_vision.status(),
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

    def _require_preproduction_artifacts(
        self, candidate_id: str
    ) -> dict[str, str]:
        artifacts = self.store.artifacts(candidate_id)
        required = ("cover", "description")
        missing = [
            kind
            for kind in required
            if kind not in artifacts or not Path(artifacts[kind]).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                "missing preproduction artifacts: " + ", ".join(missing)
            )
        if Path(artifacts["cover"]).stat().st_size == 0:
            raise ValueError("preproduction cover is empty")
        if not Path(artifacts["description"]).read_text(
            encoding="utf-8"
        ).strip():
            raise ValueError("preproduction description is empty")
        return artifacts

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
