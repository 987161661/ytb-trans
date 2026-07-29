from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Protocol

from ..adapters.minimax import MiniMaxClient
from .contracts import DubbingScript, stable_hash


SPOKEN_TEXT_PROTOCOL = "minimax-spoken-text-v3-timing-aware-reviewed"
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
                payload, _raw = self.minimax.generate_json_candidate(
                    system=(
                        "你是中文配音质检终审。判断拟定朗读稿与实际 ASR 转写"
                        "在可听语义上是否等价。ASR 可能发生同音换字和错误"
                        "分词，须由你结合普通话读音与上下文判断。只输出严格 JSON。"
                    ),
                    prompt=json.dumps(prompt, ensure_ascii=False),
                    max_completion_tokens=2048,
                    temperature=0.01,
                    timeout_seconds=max(self.minimax.timeout_seconds, 120),
                )
                break
            except (RuntimeError, TypeError, ValueError) as exc:
                last_error = exc
        if payload is None:
            raise RuntimeError(
                f"MiniMax speech-equivalence review failed: {last_error}"
            )
        if set(payload) != {
            "equivalent",
            "reason",
            "canonical_heard_text",
        }:
            raise ValueError("speech-equivalence review has an invalid schema")
        equivalent = payload.get("equivalent")
        reason = str(payload.get("reason") or "").strip()
        canonical = str(payload.get("canonical_heard_text") or "").strip()
        if not isinstance(equivalent, bool) or not reason or not canonical:
            raise ValueError("speech-equivalence review is incomplete")
        return {
            "equivalent": equivalent,
            "reason": reason,
            "canonical_heard_text": canonical,
        }


class MiniMaxSpokenTextPlanner:
    """Let MiniMax author the TTS-facing reading while subtitles stay exact."""

    def __init__(self, minimax: MiniMaxClient) -> None:
        self.minimax = minimax

    def plan(self, script: DubbingScript, workdir: Path) -> DubbingScript:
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
        input_hash = stable_hash(
            {
                "protocol": SPOKEN_TEXT_PROTOCOL,
                "model": self.minimax.model,
                "quality_gate_version": script.quality_gate_version,
                "utterances": source,
            }
        )
        plan_path = workdir / "spoken_text_plan.json"
        raw_path = workdir / "spoken_text_plan.raw.txt"
        cached = self._load_cached(plan_path, input_hash, source)
        if cached is not None:
            return self._apply(script, cached)

        draft = self._load_legacy_draft(plan_path, source)
        generation_calls = 0
        if draft is None:
            draft = self._generate_draft(source, raw_path)
            generation_calls += 1
        reviewed = self._review(source, draft, workdir)
        generation_calls += 1
        receipt = {
            "ok": True,
            "protocol": SPOKEN_TEXT_PROTOCOL,
            "model": self.minimax.model,
            "input_hash": input_hash,
            "utterance_count": len(reviewed),
            "model_decision": True,
            "reviewed_by_model": True,
            "generation_calls": generation_calls,
            "raw_completion": str(
                workdir / "spoken_text_plan.review.raw.txt"
            ),
            "utterances": reviewed,
        }
        plan_path.write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return self._apply(script, reviewed)

    def _generate_draft(
        self,
        source: list[dict[str, Any]],
        raw_path: Path,
    ) -> list[dict[str, str]]:
        payload, raw = self.minimax.generate_json_candidate(
            system=(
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
    ) -> list[dict[str, str]]:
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
        return self._validate(payload, source)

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
