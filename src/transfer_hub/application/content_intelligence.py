from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ..core.feedback import StrategyAssignment
from ..dubbing.subtitles import parse_srt
from ..repositories import ArtifactReceiptRepository, CandidateCreatorRepository


DownloadSubtitle = Callable[..., tuple[Path, str]]
AnalyzeCandidate = Callable[..., Any]
GenerateJsonCandidate = Callable[..., tuple[Mapping[str, Any], str]]


class CandidateIntelligenceApplication:
    """Own candidate enrichment and display-title translation semantics.

    Network clients and durable storage are injected at the boundary so plugin
    adapters can exercise this workflow without depending on ``TransferService``.
    """

    def __init__(
        self,
        *,
        minimax_enabled: bool,
        minimax_model: str,
        work_dir: Path,
        candidates: CandidateCreatorRepository,
        artifacts: ArtifactReceiptRepository,
        download_subtitle: DownloadSubtitle,
        analyze_candidate: AnalyzeCandidate,
        generate_json_candidate: GenerateJsonCandidate,
        intelligence_protocol: str,
        bypass_protocol: str,
    ) -> None:
        self._minimax_enabled = minimax_enabled
        self._minimax_model = minimax_model
        self._work_dir = work_dir
        self._candidates = candidates
        self._artifacts = artifacts
        self._download_subtitle = download_subtitle
        self._analyze_candidate = analyze_candidate
        self._generate_json_candidate = generate_json_candidate
        self._intelligence_protocol = intelligence_protocol
        self._bypass_protocol = bypass_protocol

    def enrich_candidate(self, candidate_id: str) -> dict[str, Any]:
        if not self._minimax_enabled:
            raise RuntimeError(
                "set minimax.enabled=true before using MiniMax intelligence"
            )
        candidate = self._candidates.candidate(candidate_id)
        bypass = dict(
            (candidate.get("metadata") or {}).get("localization_bypass") or {}
        )
        subtitle_dir = self._work_dir / candidate_id / "subtitle-comparison"
        subtitle_path: Path | None = None
        caption_source = ""
        cues: list[Any] = []
        source_transcript = ""
        subtitle_sha256 = ""
        if bypass.get("protocol") == self._bypass_protocol:
            caption_source = "unavailable_source_passthrough"
        else:
            subtitle_path, caption_source = self._download_subtitle(
                candidate["source_url"], subtitle_dir, stem="english_official"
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
                "protocol": self._intelligence_protocol,
                "candidate_id": candidate_id,
                "source_title": candidate.get("title"),
                "source_creator": candidate.get("creator_name"),
                "topic": candidate.get("topic"),
                "source_subtitle_sha256": subtitle_sha256,
                "localization_bypass": bypass,
                "strategy_assignment": StrategyAssignment.from_candidate(
                    candidate
                ).to_dict(),
                "model": self._minimax_model,
            }
        )
        intelligence_path = self._work_dir / candidate_id / "intelligence.json"
        cached = self._cached_json_receipt(intelligence_path, input_hash)
        if cached is not None:
            result = {**cached, "cache_hit": True}
        else:
            analysis_kwargs: dict[str, Any] = {
                "source_transcript": source_transcript
            }
            if bypass:
                analysis_kwargs["transcript_unavailable_reason"] = str(
                    bypass.get("reason") or ""
                )
            strategy_assignment = StrategyAssignment.from_candidate(candidate)
            if strategy_assignment.variant == "challenger":
                analysis_kwargs["strategy_guidance"] = list(
                    strategy_assignment.title_guidance
                )
            analysis = self._analyze_candidate(
                candidate, **analysis_kwargs
            ).to_dict()
            result = {
                **analysis,
                "protocol": self._intelligence_protocol,
                "input_hash": input_hash,
                "cache_hit": False,
                "source_subtitle": {
                    "path": str(subtitle_path) if subtitle_path else None,
                    "caption_source": caption_source,
                    "cue_count": len(cues),
                    "characters": len(source_transcript),
                    "sha256": subtitle_sha256 or None,
                },
            }
            intelligence_path.parent.mkdir(parents=True, exist_ok=True)
            intelligence_path.write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        self._candidates.merge_candidate_metadata(
            candidate_id, {"intelligence": result}
        )
        if subtitle_path is not None:
            self._artifacts.save_artifact(
                candidate_id,
                "source_subtitle",
                subtitle_path,
                {
                    "caption_source": caption_source,
                    "sha256": subtitle_sha256,
                    "cue_count": len(cues),
                },
            )
        self._artifacts.save_artifact(
            candidate_id, "intelligence", intelligence_path
        )
        return result

    def translate_titles(
        self, items: Sequence[Mapping[str, str]]
    ) -> dict[str, str]:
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
        payload, _raw = self._generate_json_candidate(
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
            if not isinstance(item, Mapping):
                raise RuntimeError(
                    "MiniMax radar title translation item must be an object"
                )
            candidate_id = str(item.get("id") or "").strip()
            title_zh = str(item.get("title_zh") or "").strip()
            if candidate_id in output:
                raise RuntimeError("MiniMax radar title translation repeated an id")
            if not title_zh or len(title_zh) > 240:
                raise RuntimeError(
                    "MiniMax radar title translation produced an invalid title"
                )
            observed_ids.append(candidate_id)
            output[candidate_id] = title_zh
        if observed_ids != expected_ids:
            raise RuntimeError(
                "MiniMax radar title translation ids do not match the requested order"
            )
        return output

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
