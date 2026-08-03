from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Mapping

from PIL import Image

from ..adapters.comfyui_cover import ComfyUICoverClient
from ..adapters.minimax import MiniMaxClient
from ..adapters.minimax_vision import MiniMaxVisionClient
from ..config import Settings
from ..core.feedback import StrategyAssignment
from ..cover_typography import (
    LocalTypographyRenderer,
    primary_title_replacement,
    request_typography_plan,
)
from ..models import utc_now
from ..preprocess import CoverRenderer
from ..repositories import ArtifactReceiptRepository, CandidateCreatorRepository


class CoverProductionApplication:
    """Generate a durable, strategy-aware cover behind one deep interface.

    The module owns reference acquisition, MiniMax localization, ComfyUI clean
    plate generation, typography, cache validation, artifact registration and
    approval invalidation. Callers only choose the candidate and optional human
    guidance.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        candidates: CandidateCreatorRepository,
        artifacts: ArtifactReceiptRepository,
        cover_renderer: CoverRenderer,
        clean_plate_generator: ComfyUICoverClient,
        typography_renderer: LocalTypographyRenderer,
        vision: MiniMaxVisionClient,
        minimax: MiniMaxClient | Callable[[], MiniMaxClient],
    ) -> None:
        self._settings = settings
        self._candidates = candidates
        self._artifacts = artifacts
        self._cover = cover_renderer
        self._clean_plate = clean_plate_generator
        self._typography = typography_renderer
        self._vision = vision
        self._minimax = minimax if callable(minimax) else lambda: minimax

    def generate_cover(
        self,
        candidate_id: str,
        *,
        prompt: str | None = None,
        reference_image: str | None = None,
    ) -> Mapping[str, Any]:
        candidate = self._candidates.candidate(candidate_id)
        strategy_assignment = StrategyAssignment.from_candidate(candidate)
        effective_prompt = "\n".join(
            value
            for value in [prompt or "", *strategy_assignment.cover_guidance]
            if value
        ) or None
        return self._render(
            candidate_id,
            candidate=candidate,
            effective_prompt=effective_prompt,
            strategy_version=strategy_assignment.strategy_version,
            reference_image=reference_image,
        )

    def _render(
        self,
        candidate_id: str,
        *,
        candidate: dict[str, Any],
        effective_prompt: str | None,
        strategy_version: str,
        reference_image: str | None,
    ) -> dict[str, Any]:
        workdir = self._settings.work_dir / candidate_id
        workdir.mkdir(parents=True, exist_ok=True)
        output = workdir / "cover.jpg"

        if not self._settings.cover_ai_enabled:
            intelligence = candidate.get("metadata", {}).get("intelligence", {})
            template_candidate = dict(candidate)
            template_candidate["title"] = (
                intelligence.get("chinese_title") or candidate["title"]
            )
            cover_path = self._cover.render(template_candidate, output)
            result = {
                "cover": str(cover_path),
                "provider": "template",
                "model": None,
                "cached": False,
            }
            self._artifacts.save_artifact(
                candidate_id, "cover", cover_path, result
            )
            self._candidates.invalidate_approval(candidate_id)
            return result

        started = utc_now()
        input_hash = ""
        active_stage = "cover_reference"
        try:
            reference_artifact = workdir / "origin_cover.jpg"
            if reference_image:
                if reference_image.startswith(("http://", "https://")):
                    self._cover.download_reference(
                        reference_image, reference_artifact
                    )
                else:
                    source = Path(reference_image).expanduser().resolve()
                    self._cover.import_reference(source, reference_artifact)
            elif candidate.get("thumbnail_url"):
                if reference_artifact.is_file():
                    self._cover.validate_reference(reference_artifact)
                else:
                    self._cover.download_reference(
                        str(candidate["thumbnail_url"]), reference_artifact
                    )
            else:
                raise ValueError(
                    "AI cover localization requires the original thumbnail; "
                    "candidate.thumbnail_url and cover reference are both empty"
                )
            reference_hash = self._file_sha256(reference_artifact)
            self._artifacts.save_artifact(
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
                    "instruction": effective_prompt or "",
                    "strategy_version": strategy_version,
                    "vision_package": self._settings.minimax_vision_package,
                }
            )
            input_hash = plan_input_hash
            plan_path = workdir / "cover_localization_plan.json"
            plan_receipt = self._cached_json_receipt(
                plan_path, plan_input_hash
            )
            plan_cached = plan_receipt is not None
            if plan_receipt is None:
                plan = self._vision.localize_cover(
                    reference_artifact,
                    candidate,
                    additional_instruction=effective_prompt,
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
                self._artifacts.record_receipt(
                    candidate_id,
                    "cover_prompt_localization",
                    "succeeded",
                    plan_input_hash,
                    {**plan_receipt, "plan": {**plan, "raw_response": None}},
                    started,
                )
            plan = plan_receipt["plan"]
            if (
                not (plan.get("detected_text") or [])
                and isinstance(plan.get("raw_response"), str)
            ):
                try:
                    recovered_plan = self._vision.parse_cover_plan(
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
                        json.dumps(plan_receipt, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
            final_prompt = (
                f"{plan['cover_style_summary']}\n"
                "输出保持原封面的横版 16:9 画幅，不裁掉人物、标题或关键视觉元素。"
            )
            prompt_path = workdir / "cover_prompt.final.txt"
            prompt_path.write_text(final_prompt, encoding="utf-8")
            self._artifacts.save_artifact(
                candidate_id, "cover_localization_plan", plan_path
            )
            self._artifacts.save_artifact(
                candidate_id, "cover_prompt", prompt_path
            )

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
            self._artifacts.record_receipt(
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
                "protocol": self._clean_plate.protocol,
                "reference_sha256": reference_hash,
                "source_texts": [replacement["source"]],
                "unet": self._settings.cover_comfyui_unet,
                "clip": self._settings.cover_comfyui_clip,
                "vae": self._settings.cover_comfyui_vae,
                "steps": self._settings.cover_comfyui_steps,
                "target_width": self._clean_plate.target_width,
                "target_height": self._clean_plate.target_height,
            }
        )
        clean_receipt = self._cached_cover_receipt(
            clean_receipt_path, clean_input_hash, clean_plate
        )
        clean_cached = clean_receipt is not None
        if clean_receipt is None:
            clean_started = utc_now()
            clean_generation = self._clean_plate.generate_clean_plate(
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
            self._artifacts.record_receipt(
                candidate_id,
                "cover_cleanplate_generation",
                "succeeded",
                clean_input_hash,
                clean_receipt,
                clean_started,
            )
        self._artifacts.save_artifact(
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
                "fonts": sorted(self._typography.font_paths),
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
                self._minimax(),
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
                "model": self._settings.minimax_model,
                "tool": "chat_completion",
                "plan": typography_plan,
                "raw_response": raw,
            }
            typography_path.write_text(
                json.dumps(typography_receipt, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            self._artifacts.record_receipt(
                candidate_id,
                "cover_typography_design",
                "succeeded",
                typography_input_hash,
                {**typography_receipt, "raw_response": None},
                typography_started,
            )
        typography_plan = typography_receipt["plan"]
        self._artifacts.save_artifact(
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
                "protocol": self._typography.protocol,
                "cleanplate_sha256": clean_hash,
                "title": replacement["chinese"],
                "typography_plan": typography_plan,
            }
        )
        cached = self._cached_cover_receipt(
            generation_receipt_path, generation_input_hash, output
        )
        if cached is not None:
            self._artifacts.save_artifact(candidate_id, "cover", output, cached)
            self._candidates.invalidate_approval(candidate_id)
            return cached

        generation_started = utc_now()
        render = self._typography.render(
            clean_plate,
            output,
            title=replacement["chinese"],
            plan=typography_plan,
        )
        image = self._cover.validate_generated(output)
        result = {
            "cover": str(output),
            "provider": "minimax+comfyui+local-font",
            "model": self._settings.cover_comfyui_unet,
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
        self._artifacts.save_artifact(candidate_id, "cover", output, result)
        self._artifacts.save_artifact(candidate_id, "cover_generated", output)
        self._artifacts.record_receipt(
            candidate_id,
            "cover_generation",
            "succeeded",
            generation_input_hash,
            result,
            generation_started,
        )
        self._candidates.invalidate_approval(candidate_id)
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
            self._artifacts.save_artifact(candidate_id, "cover", output, cached)
            self._candidates.invalidate_approval(candidate_id)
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
        image = self._cover.validate_generated(output)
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
        self._artifacts.save_artifact(candidate_id, "cover", output, result)
        self._artifacts.save_artifact(candidate_id, "cover_generated", output)
        self._artifacts.record_receipt(
            candidate_id,
            "cover_generation",
            "succeeded",
            input_hash,
            result,
            started,
        )
        self._candidates.invalidate_approval(candidate_id)
        return result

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
