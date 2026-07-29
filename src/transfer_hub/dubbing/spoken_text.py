from __future__ import annotations

import json
import hashlib
import difflib
import re
import time
import unicodedata
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Protocol

from ..adapters.minimax import MiniMaxClient
from .contracts import DubbingScript, stable_hash


SPOKEN_TEXT_PROTOCOL = (
    "minimax-spoken-text-v8-source-anchor-conservation"
)
LEGACY_DRAFT_PROTOCOL = "minimax-spoken-text-v1"


class SpokenTextPlanner(Protocol):
    def plan(self, script: DubbingScript, workdir: Path) -> DubbingScript: ...


class SpeechEquivalenceReviewer(Protocol):
    def review(
        self,
        expected_text: str,
        transcript: str,
        words: list[str],
    ) -> Mapping[str, Any]: ...


class IdentitySpokenTextPlanner:
    def plan(self, script: DubbingScript, workdir: Path) -> DubbingScript:
        del workdir
        return script


class RejectingSpeechEquivalenceReviewer:
    def review(
        self,
        expected_text: str,
        transcript: str,
        words: list[str],
    ) -> Mapping[str, Any]:
        del expected_text, transcript, words
        return {
            "equivalent": False,
            "reason": "no model reviewer configured",
            "model_decision": False,
        }


class MiniMaxSpeechEquivalenceReviewer:
    """Use MiniMax only to adjudicate semantic ASR mismatches."""

    def __init__(self, minimax: MiniMaxClient) -> None:
        self.minimax = minimax

    def review(
        self,
        expected_text: str,
        transcript: str,
        words: list[str],
    ) -> Mapping[str, Any]:
        request = {
            "expected_spoken_text": expected_text,
            "asr_transcript": transcript,
            "forced_aligned_words": words,
            "rules": [
                "允许数字与中文数词、公式与自然读法、字母与标准名称之间的等价表达",
                "ASR 是有噪声的文字猜测，不是实际发音的绝对真值",
                "必须按普通话可听音节、分词歧义和上下文判断同音识别差异",
                "若字面不同只是同一串读音被 ASR 换字或错误分词，应判为等价",
                "数字、正负、运算、时间方向、否定或事实的可听内容有变化才判否",
                "有漏读、增读、倒置或无法确认时必须判否",
                "forced_aligned_words 只作旁证，不得单独证明等价",
            ],
            "schema": {
                "equivalent": "boolean",
                "reason": "concise Chinese explanation",
                "canonical_heard_text": "what was audibly said",
            },
        }
        payload = self._ask(request)
        review_passes = 1
        if payload["equivalent"] is False:
            payload = self._ask(
                {
                    **request,
                    "task": (
                        "独立复核上一轮否决。先比较两段文字对应的普通话可听"
                        "音节，再判断差异究竟是实际漏读/错读，还是 ASR 的"
                        "同音换字、错误分词。不要服从上一轮结论。"
                    ),
                    "previous_assessment": payload,
                }
            )
            review_passes = 2
        return {
            "equivalent": payload["equivalent"],
            "reason": payload["reason"],
            "canonical_heard_text": payload["canonical_heard_text"],
            "model": self.minimax.model,
            "model_decision": True,
            "review_passes": review_passes,
        }

    def _ask(self, request: Mapping[str, Any]) -> dict[str, Any]:
        last_error: Exception | None = None
        payload: dict[str, Any] | None = None
        prompt = dict(request)
        for attempt in range(4):
            if attempt:
                prompt["correction"] = (
                    "上次结构无效；只返回可由标准解析器读取的单个 JSON 对象。"
                )
                time.sleep(min(2 ** (attempt - 1), 4))
            try:
                candidate, _raw = self.minimax.generate_json_candidate(
                    system=(
                        "你是中文配音质检终审。判断拟定朗读稿与实际 ASR 转写"
                        "在可听语义上是否等价。ASR 可能发生同音换字和错误"
                        "分词，须由你结合普通话读音与上下文判断。只输出严格 JSON。"
                    ),
                    prompt=json.dumps(prompt, ensure_ascii=False),
                    max_completion_tokens=8192,
                    temperature=0.01,
                    timeout_seconds=max(self.minimax.timeout_seconds, 120),
                )
                if set(candidate) != {
                    "equivalent",
                    "reason",
                    "canonical_heard_text",
                }:
                    raise ValueError(
                        "speech-equivalence review has an invalid schema"
                    )
                equivalent = candidate.get("equivalent")
                reason = str(candidate.get("reason") or "").strip()
                canonical = str(
                    candidate.get("canonical_heard_text") or ""
                ).strip()
                if (
                    not isinstance(equivalent, bool)
                    or not reason
                    or not canonical
                ):
                    raise ValueError(
                        "speech-equivalence review is incomplete"
                    )
                payload = {
                    "equivalent": equivalent,
                    "reason": reason,
                    "canonical_heard_text": canonical,
                }
                break
            except (RuntimeError, TypeError, ValueError) as exc:
                last_error = exc
        if payload is None:
            raise RuntimeError(
                f"MiniMax speech-equivalence review failed: {last_error}"
            )
        return payload


class MiniMaxSpokenTextPlanner:
    """Let MiniMax author the TTS-facing reading while subtitles stay exact."""

    def __init__(self, minimax: MiniMaxClient) -> None:
        self.minimax = minimax

    def plan(self, script: DubbingScript, workdir: Path) -> DubbingScript:
        source_semantic_evidence = self._source_semantic_evidence(workdir)
        source = [
            {
                "id": item.utterance_id,
                "subtitle_text": item.subtitle_text,
                "target_duration_ms": max(
                    item.original_end_ms - item.original_start_ms,
                    1,
                ),
            }
            for item in script.utterances
        ]
        frozen_utterances = [
            {
                "id": item.utterance_id,
                "input_hash": item.input_hash,
                "cue_ids": list(item.cue_ids),
                "speaker_id": item.speaker_id,
                "role": item.role,
                "subtitle_text": item.subtitle_text,
                "original_start_ms": item.original_start_ms,
                "original_end_ms": item.original_end_ms,
                "elastic_start_ms": item.elastic_start_ms,
                "elastic_end_ms": item.elastic_end_ms,
                "emotion": item.emotion,
                "speech_rate": item.speech_rate,
                "energy": item.energy,
                "relative_pitch": item.relative_pitch,
                "pause_ms": item.pause_ms,
                "cloud_voice_id": item.cloud_voice_id,
                "local_voice_ref": item.local_voice_ref,
                "sound_tags": list(item.sound_tags),
                "source_overlap": item.source_overlap,
            }
            for item in script.utterances
        ]
        input_hash = stable_hash(
            {
                "protocol": SPOKEN_TEXT_PROTOCOL,
                "model": self.minimax.model,
                "script_protocol": script.protocol,
                "semantic_segmentation_version": (
                    script.semantic_segmentation_version
                ),
                "quality_gate_version": script.quality_gate_version,
                "source_text_sha256": script.source_text_sha256,
                "source_cue_count": script.source_cue_count,
                "speaker_limit": script.speaker_limit,
                "utterances": frozen_utterances,
                "source_semantic_evidence_sha256": hashlib.sha256(
                    source_semantic_evidence.encode("utf-8")
                ).hexdigest(),
            }
        )
        plan_path = workdir / "spoken_text_plan.json"
        raw_path = workdir / "spoken_text_plan.raw.txt"
        cached = self._load_cached(plan_path, input_hash, source)
        if cached is not None:
            return self._canonicalize(self._apply(script, cached))

        draft = self._load_legacy_draft(plan_path, source)
        generation_calls = 0
        if draft is None:
            draft = self._generate_draft(
                source,
                raw_path,
                source_semantic_evidence,
            )
            generation_calls += 1
        reviewed, review_fallback_ids = self._review(
            source,
            draft,
            workdir,
            source_semantic_evidence,
        )
        generation_calls += 1
        canonical_script = self._canonicalize(
            self._apply(script, reviewed)
        )
        canonical_readings = [
            {
                "id": item.utterance_id,
                "spoken_text": item.spoken_text,
            }
            for item in canonical_script.utterances
        ]
        receipt = {
            "ok": True,
            "protocol": SPOKEN_TEXT_PROTOCOL,
            "model": self.minimax.model,
            "input_hash": input_hash,
            "utterance_count": len(canonical_readings),
            "model_decision": True,
            "reviewed_by_model": True,
            "review_fallback_count": len(review_fallback_ids),
            "review_fallback_ids": review_fallback_ids,
            "generation_calls": generation_calls,
            "raw_completion": str(
                workdir / "spoken_text_plan.review.raw.txt"
            ),
            "utterances": canonical_readings,
        }
        plan_path.write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return canonical_script

    def _generate_draft(
        self,
        source: list[dict[str, Any]],
        raw_path: Path,
        source_semantic_evidence: str,
    ) -> list[dict[str, str]]:
        payload, raw = self.minimax.generate_json_candidate(
            system=(
                "You are the canonical Chinese localization editor. "
                "The English source transcript is the semantic authority. "
                "Reconstruct natural complete Chinese sentences across rolling "
                "caption boundaries and punctuate every sentence. "
                "你是中文视频配音总编。你的输出直接交给中文 TTS。"
                "你理解上下文、数学表达式、年份、缩写、希腊字母和专有名词，"
                "自行决定最自然且无歧义的实际朗读方式。只输出严格 JSON。"
            ),
            prompt=json.dumps(
                {
                    "task": (
                        "通读全部字幕后，为每个配音单元写 spoken_text。"
                        "subtitle_text 原样用于屏幕；spoken_text 用于实际朗读。"
                    ),
                    "timing_objective": (
                        "根据每项 target_duration_ms 自主写出能在该时窗内自然说完的"
                        "中文口语。你决定具体措辞，不要机械照抄字幕。"
                    ),
                    "timing_authority": (
                        "可以压缩句式、去掉不影响命题的口头填充和重复表达；"
                        "必须保留人物判断、事实、数字、否定、因果与转折。"
                    ),
                    "rules": [
                        "逐项返回，id、顺序和数量必须与输入完全一致",
                        "只处理朗读层，屏幕字幕保持原样",
                        "把符号、公式、数字、缩写或易误读写法改成自然读法",
                        "不翻译、不增删核心事实、不补解释",
                    ],
                    "semantic_fidelity_contract": (
                        "HIGHEST PRIORITY: use the English source transcript "
                        "to reconstruct clauses obscured by rolling-caption "
                        "boundaries, including moving text between adjacent IDs "
                        "when a rolling boundary split a sentence. Preserve its "
                        "propositions and modifier attachments exactly. Every "
                        "complete sentence must end with Chinese punctuation. "
                        "Never compress or delete meaning."
                    ),
                    "source_english_transcript": source_semantic_evidence,
                    "schema": {
                        "utterances": [
                            {
                                "id": "exact input id",
                                "spoken_text": "TTS-facing reading",
                            }
                        ]
                    },
                    "utterances": source,
                },
                ensure_ascii=False,
            ),
            max_completion_tokens=32768,
            temperature=0.05,
            timeout_seconds=max(self.minimax.timeout_seconds, 300),
        )
        raw_path.write_text(raw, encoding="utf-8")
        return self._validate(payload, source)

    def _review(
        self,
        source: list[dict[str, Any]],
        draft: list[dict[str, str]],
        workdir: Path,
        source_semantic_evidence: str,
    ) -> tuple[list[dict[str, str]], list[str]]:
        draft_by_id = {item["id"]: item["spoken_text"] for item in draft}
        pairs = [
            {
                "id": item["id"],
                "subtitle_text": item["subtitle_text"],
                "target_duration_ms": item["target_duration_ms"],
                "draft_spoken_text": draft_by_id[item["id"]],
            }
            for item in source
        ]
        payload, raw = self.minimax.generate_json_candidate(
            system=(
                "You are the final semantic auditor for canonical Chinese "
                "localization. Compare against the English source, repair "
                "rolling-caption boundary errors, and require natural Chinese "
                "sentence punctuation. "
                "你是中文配音稿终审。逐项比较屏幕字幕与拟定朗读稿，"
                "修复一切语义变化后返回最终可朗读稿。只输出严格 JSON。"
            ),
            prompt=json.dumps(
                {
                    "task": "终审全部拟定朗读稿；正确项原样返回，错误项直接修正。",
                    "timing_review": (
                        "同时复核 draft_spoken_text 能否在 target_duration_ms 内"
                        "自然说完。若偏长，继续用更凝练的等价口语改写；"
                        "屏幕字幕不受影响。"
                    ),
                    "review_checks": [
                        "时间关系：前/后、早/晚、过去/未来不得改变",
                        "逻辑极性：是/否、有/无、增/减、正/负不得改变",
                        "数字、单位、公式结构、变量和运算关系必须等价",
                        "人名、术语、专有名词和核心事实不得增删",
                        "允许压缩不影响命题的口头填充、冗余句式和重复表达",
                        "id、顺序和数量必须与输入完全一致",
                    ],
                    "semantic_fidelity_contract": (
                        "HIGHEST PRIORITY: compare against the English source "
                        "transcript and repair every changed proposition or "
                        "modifier attachment caused by rolling-caption "
                        "boundaries. Move text across adjacent IDs when needed. "
                        "Every complete sentence must have Chinese punctuation. "
                        "Ignore timing pressure."
                    ),
                    "source_english_transcript": source_semantic_evidence,
                    "schema": {
                        "utterances": [
                            {
                                "id": "exact input id",
                                "spoken_text": "reviewed TTS-facing reading",
                            }
                        ]
                    },
                    "pairs": pairs,
                },
                ensure_ascii=False,
            ),
            max_completion_tokens=32768,
            temperature=0.01,
            timeout_seconds=max(self.minimax.timeout_seconds, 300),
        )
        review_path = workdir / "spoken_text_plan.review.raw.txt"
        review_path.write_text(raw, encoding="utf-8")
        return self._merge_review(payload, source, draft)

    @staticmethod
    def _source_semantic_evidence(workdir: Path) -> str:
        comparison_dir = workdir.parent / "subtitle-comparison"
        candidates = sorted(comparison_dir.glob("english_official*.srt"))
        if not candidates:
            candidates = sorted(comparison_dir.glob("*.en.srt"))
        if not candidates:
            raise RuntimeError(
                "canonical spoken-text planning requires the English source SRT"
            )
        return candidates[0].read_text(encoding="utf-8-sig")

    @classmethod
    def _merge_review(
        cls,
        payload: Mapping[str, Any],
        source: list[dict[str, Any]],
        draft: list[dict[str, str]],
    ) -> tuple[list[dict[str, str]], list[str]]:
        values = payload.get("utterances")
        if not isinstance(values, list):
            raise ValueError("spoken-text review has no utterance list")
        expected_ids = [str(item["id"]) for item in source]
        expected = set(expected_ids)
        reviewed_by_id: dict[str, dict[str, str]] = {}
        for value in values:
            if not isinstance(value, Mapping) or set(value) != {
                "id",
                "spoken_text",
            }:
                raise ValueError("spoken-text review has an invalid item schema")
            item_id = str(value.get("id") or "")
            spoken_text = str(value.get("spoken_text") or "").strip()
            if (
                item_id not in expected
                or item_id in reviewed_by_id
                or not spoken_text
                or "\r" in spoken_text
                or "\n" in spoken_text
            ):
                raise ValueError(
                    "spoken-text review changed, duplicated, or emptied an id"
                )
            reviewed_by_id[item_id] = {
                "id": item_id,
                "spoken_text": spoken_text,
            }
        draft_by_id = {item["id"]: item for item in draft}
        missing_ids = [
            item_id for item_id in expected_ids if item_id not in reviewed_by_id
        ]
        source_by_id = {str(item["id"]): item for item in source}
        fallback_ids = list(missing_ids)
        merged: list[dict[str, str]] = []
        for item_id in expected_ids:
            reviewed = reviewed_by_id.get(item_id)
            if reviewed is None:
                merged.append(draft_by_id[item_id])
                continue
            source_text = str(
                source_by_id[item_id].get("subtitle_text") or ""
            )
            if not cls._preserves_complete_source_sentences(
                source_text,
                reviewed["spoken_text"],
            ):
                merged.append(
                    {
                        "id": item_id,
                        "spoken_text": source_text,
                    }
                )
                fallback_ids.append(item_id)
                continue
            merged.append(reviewed)
        return (
            cls._validate({"utterances": merged}, source),
            fallback_ids,
        )

    @classmethod
    def _preserves_complete_source_sentences(
        cls,
        source_text: str,
        reviewed_text: str,
    ) -> bool:
        source_units = cls._complete_sentence_units(source_text)
        if not source_units:
            return True
        reviewed_semantic = cls._semantic_characters(reviewed_text)
        protected_anchors = [
            cls._semantic_characters(match.group(1))
            for match in re.finditer(r"[（(]([^）)]+)[）)]", source_text)
        ]
        if any(
            len(anchor) >= 2 and anchor not in reviewed_semantic
            for anchor in protected_anchors
        ):
            return False
        reviewed_units = cls._complete_sentence_units(reviewed_text)
        if len(reviewed_units) >= len(source_units):
            return True
        candidates = reviewed_units or [reviewed_text]
        for source_unit in source_units:
            source_value = cls._semantic_characters(source_unit)
            if len(source_value) < 4:
                continue
            if not any(
                cls._sentence_similarity(
                    source_value,
                    cls._semantic_characters(candidate),
                )
                >= 0.45
                for candidate in candidates
            ):
                return False
        return True

    @staticmethod
    def _complete_sentence_units(text: str) -> list[str]:
        return [
            match.group(0)
            for match in re.finditer(r"[^。！？!?]+[。！？!?]+", text)
            if match.group(0).strip()
        ]

    @staticmethod
    def _semantic_characters(text: str) -> str:
        normalized = unicodedata.normalize("NFKC", text)
        return "".join(character for character in normalized if character.isalnum())

    @staticmethod
    def _sentence_similarity(source: str, candidate: str) -> float:
        if not source or not candidate:
            return 0.0
        sequence_ratio = difflib.SequenceMatcher(
            None,
            source,
            candidate,
        ).ratio()
        if len(source) < 2:
            return sequence_ratio
        source_bigrams = {
            source[index : index + 2]
            for index in range(len(source) - 1)
        }
        candidate_bigrams = {
            candidate[index : index + 2]
            for index in range(max(len(candidate) - 1, 0))
        }
        bigram_recall = (
            len(source_bigrams & candidate_bigrams) / len(source_bigrams)
        )
        return max(sequence_ratio, bigram_recall)

    @classmethod
    def _load_cached(
        cls,
        path: Path,
        input_hash: str,
        source: list[dict[str, Any]],
    ) -> list[dict[str, str]] | None:
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if (
                payload.get("ok") is not True
                or payload.get("protocol") != SPOKEN_TEXT_PROTOCOL
                or payload.get("input_hash") != input_hash
                or payload.get("model_decision") is not True
            ):
                return None
            return cls._validate(payload, source)
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            return None

    @classmethod
    def _load_legacy_draft(
        cls,
        path: Path,
        source: list[dict[str, Any]],
    ) -> list[dict[str, str]] | None:
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("protocol") != LEGACY_DRAFT_PROTOCOL:
                return None
            return cls._validate(payload, source)
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            return None

    @staticmethod
    def _validate(
        payload: Mapping[str, Any],
        source: list[dict[str, Any]],
    ) -> list[dict[str, str]]:
        values = payload.get("utterances")
        if not isinstance(values, list) or len(values) != len(source):
            raise ValueError("spoken-text plan did not preserve utterance count")
        expected_ids = [item["id"] for item in source]
        readings: list[dict[str, str]] = []
        for expected_id, value in zip(expected_ids, values, strict=True):
            if not isinstance(value, Mapping) or set(value) != {
                "id",
                "spoken_text",
            }:
                raise ValueError("spoken-text plan has an invalid item schema")
            item_id = str(value.get("id") or "")
            spoken_text = str(value.get("spoken_text") or "").strip()
            if (
                item_id != expected_id
                or not spoken_text
                or "\r" in spoken_text
                or "\n" in spoken_text
            ):
                raise ValueError("spoken-text plan changed an id or returned empty text")
            readings.append({"id": item_id, "spoken_text": spoken_text})
        return readings

    @staticmethod
    def _apply(
        script: DubbingScript,
        readings: list[dict[str, str]],
    ) -> DubbingScript:
        by_id = {item["id"]: item["spoken_text"] for item in readings}
        utterances = []
        for item in script.utterances:
            spoken_text = by_id[item.utterance_id]
            utterances.append(
                replace(
                    item,
                    spoken_text=spoken_text,
                    input_hash=stable_hash(
                        {
                            "protocol": SPOKEN_TEXT_PROTOCOL,
                            "source_input_hash": item.input_hash,
                            "spoken_text": spoken_text,
                            "subtitle_text": item.subtitle_text,
                        }
                    ),
                )
            )
        return replace(script, utterances=tuple(utterances))

    @classmethod
    def _canonicalize(cls, script: DubbingScript) -> DubbingScript:
        """Make display text and TTS share sentence-safe semantic units."""
        output: list[DubbingUtterance] = []
        start = 0
        utterances = script.utterances
        while start < len(utterances):
            end = start + 1
            while (
                end < len(utterances)
                and utterances[end].speaker_id
                == utterances[start].speaker_id
                and utterances[end].source_overlap
                == utterances[start].source_overlap
            ):
                end += 1
            run = utterances[start:end]
            text = "".join(item.spoken_text for item in run)
            units = cls._bounded_semantic_units(text)
            if len(units) == 1 and len(text) > 80:
                raise ValueError(
                    "canonical semantic script contains no usable sentence "
                    "or clause punctuation"
                )
            run_start_ms = run[0].original_start_ms
            run_end_ms = run[-1].original_end_ms
            run_duration_ms = max(run_end_ms - run_start_ms, len(units))
            weights = [max(len(unit), 1) for unit in units]
            total_weight = sum(weights)
            consumed = 0
            for canonical_text, weight in zip(
                units,
                weights,
                strict=True,
            ):
                item_start_ms = run_start_ms + round(
                    run_duration_ms * consumed / total_weight
                )
                midpoint = consumed + weight / 2
                source_index = min(
                    int(midpoint * len(run) / total_weight),
                    len(run) - 1,
                )
                item = run[source_index]
                consumed += weight
                item_end_ms = run_start_ms + round(
                    run_duration_ms * consumed / total_weight
                )
                item_id = f"utt-{len(output) + 1:05d}"
                output.append(
                    replace(
                        item,
                        utterance_id=item_id,
                        spoken_text=canonical_text,
                        subtitle_text=canonical_text,
                        original_start_ms=item_start_ms,
                        original_end_ms=max(item_end_ms, item_start_ms + 1),
                        elastic_start_ms=item_start_ms,
                        elastic_end_ms=max(item_end_ms, item_start_ms + 1),
                        input_hash=stable_hash(
                            {
                                "protocol": SPOKEN_TEXT_PROTOCOL,
                                "source_input_hash": item.input_hash,
                                "canonical_text": canonical_text,
                            }
                        ),
                    )
                )
            start = end
        return replace(script, utterances=tuple(output))

    @classmethod
    def _bounded_semantic_units(cls, text: str) -> list[str]:
        pending = cls._semantic_units(text)
        output: list[str] = []
        while pending:
            item = pending.pop(0)
            if len(item) <= 80:
                output.append(item)
                continue
            parts = cls._safe_clause_split(item)
            if parts is None:
                output.append(item)
                continue
            pending[0:0] = list(parts)
        return output

    @staticmethod
    def _semantic_units(text: str) -> list[str]:
        units = [
            match.group(0)
            for match in re.finditer(
                r"[^。！？!?]+[。！？!?]+(?:[”’」』）)]*)|[^。！？!?]+$",
                text,
            )
            if match.group(0)
        ]
        return units or [text]

    @classmethod
    def _fit_unit_count(
        cls,
        units: list[str],
        target_count: int,
    ) -> list[str]:
        result = list(units)
        while len(result) > target_count:
            index = min(
                range(len(result) - 1),
                key=lambda value: len(result[value]) + len(result[value + 1]),
            )
            result[index : index + 2] = [
                result[index] + result[index + 1]
            ]
        while len(result) < target_count:
            candidates = [
                (len(item), index, cls._safe_clause_split(item))
                for index, item in enumerate(result)
            ]
            candidates = [
                candidate
                for candidate in candidates
                if candidate[2] is not None
            ]
            if not candidates:
                raise ValueError(
                    "canonical semantic script has fewer safe boundaries "
                    "than frozen TTS units"
                )
            _length, index, parts = max(candidates)
            assert parts is not None
            result[index : index + 1] = list(parts)
        return result

    @staticmethod
    def _safe_clause_split(text: str) -> tuple[str, str] | None:
        boundaries = [
            match.end()
            for match in re.finditer(r"[，；;：:]", text)
            if 4 <= match.end() <= len(text) - 4
        ]
        if not boundaries:
            return None
        boundary = min(
            boundaries,
            key=lambda value: abs(value - len(text) / 2),
        )
        return text[:boundary], text[boundary:]
