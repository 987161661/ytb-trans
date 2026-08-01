from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx


ENDPOINTS = {
    "cn": "https://api.minimaxi.com/v1/chat/completions",
    "global": "https://api.minimax.io/v1/chat/completions",
}

# Streaming is a request mode of the same OpenAI-compatible chat-completions
# API, so probes and production deliberately share one endpoint map.
STREAM_ENDPOINTS = ENDPOINTS

FULL_CONTEXT_MAX_COMPLETION_TOKENS = 16384
WHOLE_TRANSCRIPT_MAX_ATTEMPTS = 3
FAST_SUBTITLE_PLANNER_MODEL = "MiniMax-M2.7-highspeed"


class MiniMaxBatchLengthError(RuntimeError):
    """A semantic subtitle batch needs smaller cue-boundary fallback parts."""


def _translation_quality_errors(
    translations: list[dict[str, Any]],
    expected_ids: list[int],
    source_cues: list[dict[str, Any]],
) -> list[str]:
    """Return machine-checkable translation quality gate failures."""

    from ..subtitle_translation import adjacent_translation_overlap_violations

    errors: list[str] = []
    returned = [int(item["id"]) for item in translations]
    if returned != expected_ids:
        missing = sorted(set(expected_ids) - set(returned))
        extra = sorted(set(returned) - set(expected_ids))
        duplicates = sorted(
            {
                cue_id
                for cue_id in returned
                if returned.count(cue_id) > 1
            }
        )
        errors.append(
            "id contract failed "
            f"(missing={missing}, extra={extra}, duplicates={duplicates})"
        )
    empty = [
        int(item["id"])
        for item in translations
        if not str(item.get("text") or "").strip()
    ]
    if empty:
        errors.append(f"empty translations for ids={empty}")
    overlap = adjacent_translation_overlap_violations(
        source_cues,
        translations,
    )
    if overlap:
        errors.append(f"adjacent translation overlap={overlap}")
    unsafe = sorted(
        {
            character
            for item in translations
            for character in _tts_unsafe_han(str(item.get("text") or ""))
        }
    )
    if unsafe:
        errors.append("TTS-unsafe rare Han characters: " + " ".join(unsafe))
    return errors


def endpoint_for(region: str) -> str:
    try:
        return ENDPOINTS[region]
    except KeyError as exc:
        raise ValueError("MiniMax region must be 'cn' or 'global'") from exc


def stream_endpoint_for(region: str) -> str:
    try:
        return STREAM_ENDPOINTS[region]
    except KeyError as exc:
        raise ValueError("MiniMax region must be 'cn' or 'global'") from exc


def parse_json_completion(content: str) -> Any:
    """Parse strict JSON plus one narrowly recoverable object-close error.

    MiniMax occasionally closes the top-level object immediately before its
    final named field, producing ``{...},"field":...}``.  Recover only that
    exact shape, require both halves to be objects with disjoint keys, and
    leave all semantic validation to the caller.
    """

    cleaned = strip_thinking(content)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        first, end = json.JSONDecoder().raw_decode(cleaned)
        tail = cleaned[end:].strip()
        if not (
            isinstance(first, dict)
            and tail.startswith(",")
            and tail.endswith("}")
        ):
            raise
        remainder = json.loads("{" + tail[1:])
        if not isinstance(remainder, dict) or set(first) & set(remainder):
            raise
        return {**first, **remainder}


def strip_thinking(value: str) -> str:
    cleaned = re.sub(r"<think>[\s\S]*?</think>\s*", "", value, flags=re.I)
    if re.search(r"<think>", cleaned, flags=re.I):
        # A length-limited MiniMax response can omit ``</think>`` even after
        # emitting a complete fenced JSON answer. Recover only a fully closed
        # JSON code fence; an unfinished fence remains invalid.
        fenced = list(
            re.finditer(
                r"```(?:json)?\s*([\[{][\s\S]*?)\s*```",
                cleaned,
                flags=re.I,
            )
        )
        if not fenced:
            return ""
        cleaned = fenced[-1].group(1)
    cleaned = cleaned.strip()
    cleaned = re.sub(
        r"^(?:```(?:json)?|json)\s*(?=[{\[])",
        "",
        cleaned,
        flags=re.I,
    )
    cleaned = re.sub(r"\s*```$", "", cleaned, flags=re.I)
    return cleaned.strip()


@dataclass(frozen=True)
class CandidateIntelligence:
    topic_fit: int
    selection_reason: str
    chinese_title: str
    intro: str
    tags: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "topic_fit": self.topic_fit,
            "selection_reason": self.selection_reason,
            "chinese_title": self.chinese_title,
            "intro": self.intro,
            "tags": self.tags,
        }


Transport = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


class MiniMaxTransientError(RuntimeError):
    pass


class MiniMaxClient:
    def __init__(
        self,
        *,
        api_key: str,
        region: str,
        model: str = "MiniMax-M3",
        timeout_seconds: float = 60,
        https_proxy: str = "",
        max_transient_attempts: int = 6,
        transport: Transport | None = None,
    ):
        if max_transient_attempts < 1:
            raise ValueError("max_transient_attempts must be at least 1")
        self.api_key = api_key.strip()
        self.region = region
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.https_proxy = https_proxy.strip()
        self.max_transient_attempts = max_transient_attempts
        self.endpoint = endpoint_for(region)
        self.stream_endpoint = stream_endpoint_for(region)
        self._uses_default_transport = transport is None
        self.transport = transport or self._http_transport
        self.last_completion_content = ""
        self.last_translation_generation_calls = 0
        self._completion_local = threading.local()
        self._translation_local = threading.local()

    def status(self) -> dict[str, Any]:
        return {
            "configured": bool(self.api_key),
            "key_hint": f"••••{self.api_key[-4:]}" if self.api_key else "not configured",
            "region": self.region,
            "endpoint_host": urllib.parse.urlparse(self.endpoint).hostname,
            "model": self.model,
        }

    def probe(self) -> dict[str, Any]:
        content = self._complete(
            [
                {
                    "role": "user",
                    "content": "Reply only with OK.",
                }
            ],
            max_completion_tokens=256,
            temperature=0.01,
        )
        passed = strip_thinking(content).strip().upper().rstrip(".!") == "OK"
        if not passed:
            raise RuntimeError("MiniMax probe returned content that did not satisfy the OK contract")
        return {**self.status(), "generation_verified": True}

    def generate_json_candidate(
        self,
        *,
        system: str,
        prompt: str,
        max_completion_tokens: int = FULL_CONTEXT_MAX_COMPLETION_TOKENS,
        temperature: float = 0.3,
        timeout_seconds: float | None = None,
        reasoning_split: bool = False,
    ) -> tuple[dict[str, Any], str]:
        """Return an untrusted JSON object plus raw content for domain validation."""
        parsed, content = self.generate_json_value_candidate(
            system=system,
            prompt=prompt,
            max_completion_tokens=max_completion_tokens,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
            reasoning_split=reasoning_split,
        )
        if not isinstance(parsed, dict):
            raise RuntimeError(
                "MiniMax structured generation must return a JSON object"
            )
        return parsed, content

    def generate_json_value_candidate(
        self,
        *,
        system: str,
        prompt: str,
        max_completion_tokens: int = FULL_CONTEXT_MAX_COMPLETION_TOKENS,
        temperature: float = 0.3,
        timeout_seconds: float | None = None,
        reasoning_split: bool = False,
    ) -> tuple[Any, str]:
        """Return an untrusted JSON value plus raw content for domain validation."""
        content = self._complete(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            max_completion_tokens=max_completion_tokens,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
            stream=self._uses_default_transport,
            reasoning_split=reasoning_split,
        )
        cleaned = strip_thinking(content)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            repaired = repair_unescaped_json_string_quotes(cleaned)
            if repaired == cleaned:
                raise RuntimeError(
                    "MiniMax structured generation returned invalid JSON"
                ) from exc
            try:
                parsed = json.loads(repaired)
            except json.JSONDecodeError as repaired_exc:
                raise RuntimeError(
                    "MiniMax structured generation returned invalid JSON"
                ) from repaired_exc
        return parsed, content

    def analyze_candidate(
        self,
        candidate: dict[str, Any],
        *,
        source_transcript: str = "",
    ) -> CandidateIntelligence:
        facts = {
            "source_title": candidate.get("title", ""),
            "source_creator": candidate.get("creator_name", ""),
            "topic": candidate.get("topic", ""),
            "source_description": candidate.get("metadata", {}).get(
                "source_description", ""
            ),
            "views": candidate.get("views", 0),
            "likes": candidate.get("likes", 0),
            "comments": candidate.get("comments", 0),
            "duration_seconds": candidate.get("duration_seconds", 0),
            "source_transcript": source_transcript.strip(),
        }
        system = (
            "你是熟悉 B 站知识区观众、内容生态与标题表达方式的资深视频策划和中文编辑。"
            "本项目的核心目标观众是“关总”；你要像真正了解这位观众的内容主编一样，"
            "判断他在 B 站信息流里是否会停下来并点进视频。"
            "只能依据给定 facts，不能虚构视频内容、作者立场或实验结论。"
            "输出严格 JSON，不要输出 Markdown。"
        )
        prompt = {
            "task": (
                "评估视频与主题的相关性，并为本地化成片生成适合 B 站发布的中文标题主体、"
                "简介和标签"
            ),
            "facts": facts,
            "schema": {
                "topic_fit": "integer 0..100",
                "selection_reason": "20..240 Chinese characters",
                "chinese_title": "6..40 Chinese characters",
                "intro": "20..160 Chinese characters",
                "tags": "3..8 unique short strings",
            },
            "rules": [
                "简介只概括输入明确支持的信息",
                (
                    "完整字幕是标题创作的第一依据，必须先通读 source_transcript 的全部内容，"
                    "再决定标题；source_title 只作为背景参考。"
                ),
                (
                    "chinese_title 不是对 source_title 的简单翻译，也不是对视频内容的平铺概括。"
                    "唯一首要目标是：让关总在 B 站信息流中看到后产生明确的点击理由并愿意点进去，"
                    "同时符合 B 站调性，并准确兑现视频实际内容。"
                ),
                (
                    "请根据完整字幕自行判断最值得传播的具体观点、反差、问题或观看收益；"
                    "不要为了覆盖全部内容而牺牲标题的点击动机。"
                ),
                (
                    "在内部构思至少 5 个方向明显不同的候选标题，比较它们对 B 站目标观众的点击吸引力、"
                    "尤其是对关总的点击吸引力、内容兑现度和记忆点，只输出胜出的一个 chinese_title，"
                    "不要输出候选列表或评选过程。"
                ),
                "标题不得虚构、夸张或使用输入无法证实的绝对化和结果性承诺",
                "chinese_title 只输出标题主体，不要添加【中译】或其他翻译前缀",
                "不得省略来源作者；来源声明由系统另行拼接",
            ],
        }
        last_error: Exception | None = None
        previous_output: Any = None
        for attempt in range(3):
            request = prompt
            if attempt:
                request = {
                    "task": "Repair the previous metadata JSON.",
                    "facts": facts,
                    "schema": prompt["schema"],
                    "previous_output": previous_output,
                    "validation_error": str(last_error),
                    "rules": [
                        "Return the complete JSON object, not a patch.",
                        "Correct only fields that violate the stated schema.",
                        "Preserve already valid fields and all factual meaning.",
                        "Do not add claims unsupported by facts.",
                    ],
                }
            user = json.dumps(request, ensure_ascii=False)
            try:
                content = self._complete(
                    [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    max_completion_tokens=FULL_CONTEXT_MAX_COMPLETION_TOKENS,
                    temperature=0.1,
                    timeout_seconds=max(self.timeout_seconds, 300),
                    stream=self._uses_default_transport,
                )
                parsed = parse_json_completion(content)
                previous_output = parsed
                validated = validate_candidate_intelligence(
                    normalize_candidate_payload(parsed, facts)
                )
                return constrain_to_available_facts(validated, facts)
            except (ValueError, TypeError, json.JSONDecodeError, RuntimeError) as exc:
                last_error = exc
                if previous_output is None:
                    previous_output = locals().get("content", "")
        raise RuntimeError(f"MiniMax returned no contract-valid candidate analysis: {last_error}")

    def translate_subtitles_once(
        self,
        cues: list[dict[str, Any]],
        *,
        target_locale: str = "zh_cn",
        context_before: list[dict[str, Any]] | None = None,
        context_after: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_completion_tokens: int = 131_072,
        max_attempts: int = WHOLE_TRANSCRIPT_MAX_ATTEMPTS,
        transport_max_attempts: int | None = None,
        timeout_seconds: float | None = None,
        regenerate_on_contract_error: bool = True,
        recover_missing_entries: bool = True,
        recovery_depth: int = 2,
    ) -> list[dict[str, Any]]:
        """Translate one complete transcript; rework in place on gate failure.

        A single streamed generation translates the whole transcript, then the
        machine-checkable quality gate runs (id contract, empty texts, adjacent
        overlap, TTS-unsafe Han).  On failure the previous translation is *not*
        discarded: the model receives it together with the gate errors and
        returns a sparse repair patch, which is merged back and re-checked.
        After WHOLE_TRANSCRIPT_MAX_ATTEMPTS generations (one fresh + rework
        attempts) the caller falls back to semantic batches.
        """

        if not cues:
            raise ValueError("subtitle cues are empty")
        if not target_locale.strip():
            raise ValueError("subtitle target locale is empty")
        if max_completion_tokens < 1:
            raise ValueError("subtitle max_completion_tokens must be positive")
        if max_attempts < 1:
            raise ValueError("subtitle max_attempts must be at least 1")
        if recovery_depth < 0:
            raise ValueError("subtitle recovery_depth cannot be negative")
        expected_ids = [int(cue["id"]) for cue in cues]
        # Translation only needs id + text: dropping timing fields roughly
        # halves the prompt and reduces MiniMax-M3 reasoning overhead.
        compact_cues = [
            {"id": cue_id, "text": str(cue.get("text") or "")}
            for cue, cue_id in zip(cues, expected_ids)
        ]
        payload = {
            "task": (
                "逐 cue 对齐翻译英文字幕。其他 cue 只用于消歧、统一术语和理解指代，"
                "不得用于重组句子。每个 text 只翻译同一 id 的英文片段；允许译文是半句"
                "或短语。严禁合并、拆分、前移、后移或重排 cue 的语义内容。"
            ),
            "rules": [
                "忠实表达原意，不增加原文没有的事实",
                (
                    "在不移动任何 cue 语义内容的前提下尽量采用自然中文；"
                    "若自然语序与时间对齐冲突，必须以时间对齐为准"
                ),
                (
                    "自动字幕的行切分不一定是句子边界：可以参考完整句来消歧，但"
                    "上下文仅用于消歧和术语；每个 text 仍只翻译同一 id 的英文片段；"
                    "允许输出半句或短语，但不得把后续 cue 的内容提前到当前 id，"
                    "也不得把当前 cue 的内容延后到相邻 id"
                ),
                "统一数学术语、人名和专有名词",
                "修复自动字幕中明显的大小写与标点问题",
                "translations 中每项必须只包含输入 cue 的原始整数 id 和对应中文 text",
                "每个输入 id 必须恰好出现一次，不得遗漏、重复、增加或改号",
                "每个 text 只放该时间片应显示的中文，不含序号、时间码或解释",
                "每个 text 必须非空；承接上句的短片段也必须分配对应中文",
                (
                    "字幕正文中的引用、强调和术语一律使用中文全角引号“”或书名号《》，"
                    "严禁在字幕正文中使用 ASCII 双引号 U+0022"
                ),
                (
                    "输出必须是可由标准 JSON 解析器直接读取的单个对象；"
                    "不得输出 Markdown、代码围栏、注释或解释"
                ),
            ],
            "schema": {"translations": ["Chinese subtitle for cue 1", "..."]},
            "valid_example": {"translations": ["一座“复杂性孤岛”", "下一条字幕"]},
            "target_locale": target_locale,
            "cues": compact_cues,
        }
        payload["schema"] = {
            "translations": [
                {"id": "exact integer cue id from input", "text": "Chinese subtitle"}
            ]
        }
        payload["contract"] = {
            "expected_ids": expected_ids,
            "rules": [
                "Return every expected id exactly once.",
                "Do not add, omit, merge, split, or renumber cue ids.",
                "Array order is not significant; id is the mapping key.",
            ],
        }
        payload["valid_example"] = {
            "translations": [
                {"id": 1, "text": "第一条字幕。"},
                {"id": 2, "text": "下一条字幕。"},
            ]
        }
        if context_before or context_after:
            payload["context"] = {
                "before": [
                    {
                        "id": int(cue["id"]),
                        "text": str(cue.get("text") or ""),
                    }
                    for cue in (context_before or [])
                ],
                "after": [
                    {
                        "id": int(cue["id"]),
                        "text": str(cue.get("text") or ""),
                    }
                    for cue in (context_after or [])
                ],
                "rule": (
                    "These cues are context only. Translate and return only "
                    "the ids listed in contract.expected_ids."
                ),
            }
        self.last_translation_generation_calls = 0
        self._translation_local.generation_calls = 0
        previous_translations: list[dict[str, Any]] | None = None
        last_error = ""
        generation_calls = 0
        for attempt in range(1, max_attempts + 1):
            candidate: list[dict[str, Any]] | None = None
            if previous_translations is not None:
                from ..subtitle_translation import (
                    validate_translation_repairs,
                )

                rework_payload = {
                    **payload,
                    "rework": {
                        "previous_translations": previous_translations,
                        "quality_issues": last_error,
                    },
                    "contract": {
                        "expected_ids": expected_ids,
                        "rules": [
                            "只返回需要修改的条目，未列出的条目保持上次译文不变",
                            "repairs 中每个 id 恰好出现一次，且必须是 expected id",
                            "修复后的同一语义句整体必须完整通顺",
                            "只输出严格 JSON",
                        ],
                    },
                    "schema": {
                        "repairs": [
                            {"id": "cue id", "text": "修正后的简体中文字幕"}
                        ]
                    },
                }
                try:
                    content = self._complete(
                        [
                            {
                                "role": "system",
                                "content": (
                                    "你是中文视频字幕总编。基于上次译文修正质量门禁"
                                    "指出的问题，只输出需要修改的字幕条目。"
                                ),
                            },
                            {
                                "role": "user",
                                "content": json.dumps(
                                    rework_payload,
                                    ensure_ascii=False,
                                ),
                            },
                        ],
                        max_completion_tokens=8192,
                        temperature=0.0,
                        timeout_seconds=(
                            timeout_seconds
                            if timeout_seconds is not None
                            else max(self.timeout_seconds, 300)
                        ),
                        stream=True,
                        max_attempts=transport_max_attempts,
                        model=model,
                    )
                except RuntimeError as exc:
                    if "response has no usable content" not in str(exc):
                        raise
                    last_error = str(exc)
                    continue
                generation_calls += 1
                self.last_translation_generation_calls = generation_calls
                self._translation_local.generation_calls = generation_calls
                try:
                    parsed = parse_json_completion(content)
                    if (
                        isinstance(parsed, dict)
                        and set(parsed) == {"translations"}
                    ):
                        candidate = self.parse_subtitle_translations(
                            content,
                            expected_ids,
                        )
                    else:
                        raw_repairs = (
                            parsed.get("repairs")
                            if isinstance(parsed, dict)
                            else None
                        )
                        repairs = validate_translation_repairs(
                            raw_repairs or [],
                            expected_ids,
                        )
                        merged = {
                            int(item["id"]): dict(item)
                            for item in previous_translations
                        }
                        for repair in repairs:
                            merged[int(repair["id"])]["text"] = repair["text"]
                        candidate = [
                            merged[cue_id] for cue_id in expected_ids
                        ]
                except (
                    json.JSONDecodeError,
                    RuntimeError,
                    TypeError,
                    ValueError,
                ) as exc:
                    last_error = str(exc)
                    continue
            else:
                attempt_payload = dict(payload)
                if attempt > 1:
                    attempt_payload["contract_repair"] = {
                        "reason": last_error,
                        "expected_count": len(expected_ids),
                        "expected_ids": expected_ids,
                        "instruction": (
                            "Regenerate the complete translation. Return every "
                            "expected id exactly once."
                        ),
                    }
                try:
                    content = self._complete(
                        [
                            {
                                "role": "system",
                                "content": (
                                    "你是中文知识科普字幕总编。你会先理解全文，再完成"
                                    "上下文一致的专业翻译与字幕节奏回切。输出会被标准"
                                    "JSON 解析器直接读取。text 字段正文绝不能包含 "
                                    "ASCII 双引号 U+0022；引用必须改用中文全角引号“”。"
                                    "不要输出任何推理或思考过程，直接给出严格 JSON 对象。"
                                ),
                            },
                            {
                                "role": "user",
                                "content": json.dumps(
                                    attempt_payload,
                                    ensure_ascii=False,
                                ),
                            },
                        ],
                        max_completion_tokens=max_completion_tokens,
                        temperature=0.05,
                        timeout_seconds=(
                            timeout_seconds
                            if timeout_seconds is not None
                            else max(self.timeout_seconds, 300)
                        ),
                        stream=True,
                        max_attempts=transport_max_attempts,
                        model=model,
                    )
                except RuntimeError as exc:
                    if (
                        "response has no usable content" not in str(exc)
                        or not regenerate_on_contract_error
                    ):
                        raise
                    last_error = str(exc)
                    continue
                generation_calls += 1
                self.last_translation_generation_calls = generation_calls
                self._translation_local.generation_calls = generation_calls
                try:
                    candidate = self.parse_subtitle_translations(
                        content,
                        expected_ids,
                    )
                except RuntimeError as exc:
                    last_error = str(exc)
                    reusable = self.parse_reusable_subtitle_translations(
                        content,
                        expected_ids,
                    )
                    if (
                        reusable
                        and recover_missing_entries
                        and recovery_depth > 0
                    ):
                        reusable_by_id = {
                            int(item["id"]): item for item in reusable
                        }
                        missing_cues = [
                            cue
                            for cue in cues
                            if int(cue["id"]) not in reusable_by_id
                        ]
                        if not missing_cues:
                            candidate = [
                                reusable_by_id[cue_id]
                                for cue_id in expected_ids
                            ]
                        else:
                            recovered = self.translate_subtitles_once(
                                missing_cues,
                                target_locale=target_locale,
                                model=model,
                                max_completion_tokens=max_completion_tokens,
                                max_attempts=2,
                                transport_max_attempts=transport_max_attempts,
                                timeout_seconds=timeout_seconds,
                                regenerate_on_contract_error=False,
                                recover_missing_entries=True,
                                recovery_depth=recovery_depth - 1,
                            )
                            tail_calls = int(
                                getattr(
                                    self._translation_local,
                                    "generation_calls",
                                    0,
                                )
                            )
                            generation_calls += tail_calls
                            self.last_translation_generation_calls = (
                                generation_calls
                            )
                            self._translation_local.generation_calls = (
                                generation_calls
                            )
                            recovered_by_id = {
                                int(item["id"]): item for item in recovered
                            }
                            candidate = [
                                reusable_by_id.get(cue_id)
                                or recovered_by_id[cue_id]
                                for cue_id in expected_ids
                            ]
                    elif regenerate_on_contract_error:
                        continue
                    else:
                        break
            errors = _translation_quality_errors(
                candidate,
                expected_ids,
                cues,
            )
            if not errors:
                return candidate
            previous_translations = candidate
            last_error = "; ".join(errors)
        raise RuntimeError(
            "MiniMax whole-transcript translation failed after "
            f"{max_attempts} attempts (including in-place "
            f"rework): {last_error}"
        )

    def plan_translation_segments(
        self,
        cues: list[dict[str, Any]],
        *,
        target_locale: str = "zh_cn",
        batch_tokens: int = 1_800,
        tolerance_ratio: float = 0.2,
        max_segment_cues: int = 24,
    ) -> list[dict[str, Any]]:
        """Deterministically split a transcript near sentence boundaries.

        Segment planning is intentionally local and model-free.  The model is
        reserved for the semantic translation itself, while deterministic code
        owns coverage, ordering and the token budget.
        """

        if not cues:
            raise ValueError("subtitle cues are empty")
        if not target_locale.strip():
            raise ValueError("subtitle target locale is empty")
        if batch_tokens < 500:
            raise ValueError("segment batch_tokens must be at least 500")
        if not 0 <= tolerance_ratio <= 0.5:
            raise ValueError("segment tolerance_ratio must be between 0 and 0.5")
        if max_segment_cues < 1:
            raise ValueError("max_segment_cues must be positive")
        expected_ids = [int(cue["id"]) for cue in cues]
        compact_cues = [
            {"id": int(cue["id"]), "text": str(cue.get("text") or "")}
            for cue in cues
        ]
        per_cue_tokens = [
            max(1, len(json.dumps(compact, ensure_ascii=False)) // 4)
            for compact in compact_cues
        ]
        total_tokens = sum(per_cue_tokens)
        segment_count = max(
            1,
            (total_tokens + batch_tokens - 1) // batch_tokens,
            (len(cues) + max_segment_cues - 1) // max_segment_cues,
        )
        segment_count = min(segment_count, len(cues))
        cumulative_tokens: list[int] = []
        cumulative = 0
        for token_count in per_cue_tokens:
            cumulative += token_count
            cumulative_tokens.append(cumulative)

        sentence_end = re.compile(r'[.!?。！？]["”’\')\]]*\s*$')
        end_positions: list[int] = []
        previous_end = -1
        tolerance = max(1, round(batch_tokens * tolerance_ratio))
        for ordinal in range(1, segment_count):
            target = round(total_tokens * ordinal / segment_count)
            remaining_segments = segment_count - ordinal
            first_allowed = max(
                previous_end + 1,
                len(cues) - remaining_segments * max_segment_cues - 1,
            )
            last_allowed = min(
                len(cues) - remaining_segments - 1,
                previous_end + max_segment_cues,
            )
            positions = range(first_allowed, last_allowed + 1)
            nearby = [
                position
                for position in positions
                if abs(cumulative_tokens[position] - target) <= tolerance
            ]
            candidates = nearby or list(positions)
            semantic = [
                position
                for position in candidates
                if sentence_end.search(compact_cues[position]["text"])
            ]
            pool = semantic or candidates
            end_position = min(
                pool,
                key=lambda position: (
                    abs(cumulative_tokens[position] - target),
                    position,
                ),
            )
            end_positions.append(end_position)
            previous_end = end_position
        end_positions.append(len(cues) - 1)

        segments: list[dict[str, Any]] = []
        start_position = 0
        for index, end_position in enumerate(end_positions, start=1):
            span = expected_ids[start_position: end_position + 1]
            span_tokens = sum(
                per_cue_tokens[start_position: end_position + 1]
            )
            segments.append(
                {
                    "index": index,
                    "start_id": span[0],
                    "end_id": span[-1],
                    "cue_count": len(span),
                    "estimated_tokens": span_tokens,
                }
            )
            start_position = end_position + 1
        if start_position != len(expected_ids):
            raise ValueError(
                "translation segments do not cover every cue exactly once"
            )
        return segments

    def translate_subtitle_segments(
        self,
        cues: list[dict[str, Any]],
        *,
        target_locale: str = "zh_cn",
        batch_tokens: int = 1_800,
        max_segment_cues: int = 24,
        max_parallel: int = 4,
        translation_model: str | None = None,
        segment_completion_tokens: int = 16_384,
        segment_max_attempts: int = 1,
        segment_timeout_seconds: float = 600,
        transport_max_attempts: int = 1,
        context_cues: int = 3,
        receipt_dir: Path | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Translate bounded local segments concurrently and recoverably."""

        if max_parallel < 1:
            raise ValueError("max_parallel must be at least 1")
        if segment_completion_tokens < 1:
            raise ValueError("segment_completion_tokens must be positive")
        if segment_max_attempts < 1:
            raise ValueError("segment_max_attempts must be at least 1")
        if transport_max_attempts < 1:
            raise ValueError("transport_max_attempts must be at least 1")
        if context_cues < 0:
            raise ValueError("context_cues cannot be negative")
        expected_ids = [int(cue["id"]) for cue in cues]
        positions = {
            cue_id: position
            for position, cue_id in enumerate(expected_ids)
        }
        segments = self.plan_translation_segments(
            cues,
            target_locale=target_locale,
            batch_tokens=batch_tokens,
            max_segment_cues=max_segment_cues,
        )
        selected_model = (translation_model or self.model).strip()
        protocol = "parallel-token-segments-v6-cue-locked"
        receipt_root = Path(receipt_dir) if receipt_dir is not None else None
        if receipt_root is not None:
            receipt_root.mkdir(parents=True, exist_ok=True)

        def write_receipt(path: Path, payload: dict[str, Any]) -> None:
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temporary.replace(path)

        def translate_segment(
            segment: dict[str, Any],
        ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
            start = positions[int(segment["start_id"])]
            end = positions[int(segment["end_id"])]
            segment_cues = cues[start : end + 1]
            before = cues[max(0, start - context_cues):start]
            after = cues[end + 1:end + 1 + context_cues]
            segment_ids = [int(cue["id"]) for cue in segment_cues]
            material = {
                "protocol": protocol,
                "model": selected_model,
                "target_locale": target_locale,
                "segment_completion_tokens": segment_completion_tokens,
                "core": segment_cues,
                "context_before": before,
                "context_after": after,
            }
            input_hash = hashlib.sha256(
                json.dumps(
                    material,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            receipt_path = (
                receipt_root / f"segment-{int(segment['index']):03d}.json"
                if receipt_root is not None
                else None
            )
            if receipt_path is not None and receipt_path.is_file():
                try:
                    stored = json.loads(receipt_path.read_text(encoding="utf-8"))
                    if (
                        stored.get("ok") is True
                        and stored.get("protocol") == protocol
                        and stored.get("input_hash") == input_hash
                        and stored.get("expected_ids") == segment_ids
                    ):
                        cached = self.parse_subtitle_translations(
                            json.dumps(
                                {"translations": stored.get("translations")},
                                ensure_ascii=False,
                            ),
                            segment_ids,
                        )
                        return cached, {
                            **segment,
                            "status": "succeeded",
                            "cache_hit": True,
                            "elapsed_seconds": 0.0,
                            "generation_calls": 0,
                            "generation_calls_total": int(
                                stored.get("generation_calls") or 0
                            ),
                            "model": selected_model,
                            "input_hash": input_hash,
                            "receipt": str(receipt_path),
                        }
                except (OSError, ValueError, TypeError, json.JSONDecodeError):
                    pass

            started = time.monotonic()
            self._completion_local.content = ""
            try:
                translated = self.translate_subtitles_once(
                    segment_cues,
                    target_locale=target_locale,
                    context_before=before,
                    context_after=after,
                    model=selected_model,
                    max_completion_tokens=segment_completion_tokens,
                    max_attempts=segment_max_attempts,
                    transport_max_attempts=transport_max_attempts,
                    timeout_seconds=segment_timeout_seconds,
                    regenerate_on_contract_error=True,
                )
            except Exception as exc:
                elapsed = round(time.monotonic() - started, 3)
                raw_content = str(
                    getattr(self._completion_local, "content", "") or ""
                )
                raw_path = (
                    receipt_path.with_suffix(".raw.txt")
                    if receipt_path is not None and raw_content
                    else None
                )
                if raw_path is not None:
                    raw_path.write_text(raw_content, encoding="utf-8")
                if receipt_path is not None:
                    write_receipt(
                        receipt_path,
                        {
                            "ok": False,
                            "protocol": protocol,
                            "input_hash": input_hash,
                            "expected_ids": segment_ids,
                            "model": selected_model,
                            "elapsed_seconds": elapsed,
                            "error": f"{type(exc).__name__}: {exc}"[-2000:],
                            "raw_completion": str(raw_path) if raw_path else "",
                        },
                    )
                raise
            elapsed = round(time.monotonic() - started, 3)
            generation_calls = int(
                getattr(self._translation_local, "generation_calls", 0)
            )
            if receipt_path is not None:
                write_receipt(
                    receipt_path,
                    {
                        "ok": True,
                        "protocol": protocol,
                        "input_hash": input_hash,
                        "expected_ids": segment_ids,
                        "model": selected_model,
                        "elapsed_seconds": elapsed,
                        "generation_calls": generation_calls,
                        "translations": translated,
                    },
                )
            return translated, {
                **segment,
                "status": "succeeded",
                "cache_hit": False,
                "elapsed_seconds": elapsed,
                "generation_calls": generation_calls,
                "generation_calls_total": generation_calls,
                "model": selected_model,
                "input_hash": input_hash,
                "receipt": str(receipt_path) if receipt_path else "",
            }

        with ThreadPoolExecutor(max_workers=max_parallel) as executor:
            futures = [
                executor.submit(translate_segment, segment)
                for segment in segments
            ]
            results = [future.result() for future in futures]

        merged: dict[int, dict[str, Any]] = {}
        completed_segments: list[dict[str, Any]] = []
        for result, metadata in results:
            completed_segments.append(metadata)
            for item in result:
                cue_id = int(item["id"])
                if cue_id in merged:
                    raise ValueError(
                        f"segment translations returned duplicate cue id {cue_id}"
                    )
                merged[cue_id] = item
        if set(merged) != set(expected_ids):
            missing = sorted(set(expected_ids) - set(merged))
            extra = sorted(set(merged) - set(expected_ids))
            raise ValueError(
                f"segment merge failed (missing={missing}, extra={extra})"
            )
        ordered = [merged[cue_id] for cue_id in expected_ids]
        errors = _translation_quality_errors(
            ordered,
            expected_ids,
            cues,
        )
        if errors:
            raise RuntimeError(
                "parallel translation failed global quality gate: "
                + "; ".join(errors)
            )
        return ordered, completed_segments

    def translate_semantic_batches_parallel(
        self,
        cues: list[dict[str, Any]],
        *,
        global_plan: dict[str, Any],
        target_locale: str = "zh_cn",
        max_parallel: int = 4,
        receipt_dir: Path | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Translate M3 semantic batches concurrently with durable receipts."""

        from ..subtitle_translation import (
            PARALLEL_SEMANTIC_MAX_BATCH_CUES,
            PARALLEL_SEMANTIC_PROTOCOL,
            adjacent_translation_overlap_violations,
            build_semantic_batches,
            validate_global_plan,
        )

        if max_parallel < 1:
            raise ValueError("max_parallel must be at least 1")
        expected_ids = [int(cue["id"]) for cue in cues]
        plan = validate_global_plan(
            global_plan,
            expected_ids,
            require_semantic_sentences=True,
        )
        batches = build_semantic_batches(
            cues,
            plan,
            max_batch_cues=PARALLEL_SEMANTIC_MAX_BATCH_CUES,
        )
        receipt_root = Path(receipt_dir) if receipt_dir is not None else None
        if receipt_root is not None:
            receipt_root.mkdir(parents=True, exist_ok=True)

        def write_receipt(path: Path, value: dict[str, Any]) -> None:
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(
                json.dumps(value, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temporary.replace(path)

        def translate_batch(
            batch: dict[str, Any],
        ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
            batch_index = int(batch["index"])
            core_cues = [dict(cue) for cue in batch["core_cues"]]
            context_before = [
                dict(cue) for cue in batch["context_before"]
            ]
            context_after = [dict(cue) for cue in batch["context_after"]]
            core_ids = [int(cue["id"]) for cue in core_cues]
            material = {
                "protocol": PARALLEL_SEMANTIC_PROTOCOL,
                "model": self.model,
                "target_locale": target_locale,
                "global_plan": plan,
                "context_before": context_before,
                "core_cues": core_cues,
                "context_after": context_after,
            }
            input_hash = hashlib.sha256(
                json.dumps(
                    material,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            receipt_path = (
                receipt_root / f"batch-{batch_index:03d}.json"
                if receipt_root is not None
                else None
            )
            if receipt_path is not None and receipt_path.is_file():
                try:
                    stored = json.loads(
                        receipt_path.read_text(encoding="utf-8")
                    )
                    if (
                        stored.get("ok") is True
                        and stored.get("protocol")
                        == PARALLEL_SEMANTIC_PROTOCOL
                        and stored.get("input_hash") == input_hash
                        and stored.get("expected_ids") == core_ids
                    ):
                        cached = self.parse_subtitle_translations(
                            json.dumps(
                                {"translations": stored.get("translations")},
                                ensure_ascii=False,
                            ),
                            core_ids,
                        )
                        return cached, {
                            "index": batch_index,
                            "start_id": core_ids[0],
                            "end_id": core_ids[-1],
                            "cue_count": len(core_ids),
                            "status": "succeeded",
                            "cache_hit": True,
                            "elapsed_seconds": 0.0,
                            "generation_calls": 0,
                            "model": self.model,
                            "input_hash": input_hash,
                            "receipt": str(receipt_path),
                        }
                except (OSError, TypeError, ValueError, json.JSONDecodeError):
                    pass

            started = time.monotonic()
            self._translation_local.generation_calls = 0
            self._completion_local.content = ""
            try:
                translated = self.translate_subtitle_batch(
                    core_cues,
                    context_before=context_before,
                    context_after=context_after,
                    global_plan=plan,
                    target_locale=target_locale,
                )
                translated = self.parse_subtitle_translations(
                    json.dumps(
                        {"translations": translated},
                        ensure_ascii=False,
                    ),
                    core_ids,
                )
            except Exception as exc:
                elapsed = round(time.monotonic() - started, 3)
                if receipt_path is not None:
                    raw_content = str(
                        getattr(self._completion_local, "content", "") or ""
                    )
                    raw_path = (
                        receipt_path.with_suffix(".raw.txt")
                        if raw_content
                        else None
                    )
                    if raw_path is not None:
                        raw_path.write_text(raw_content, encoding="utf-8")
                    write_receipt(
                        receipt_path,
                        {
                            "ok": False,
                            "protocol": PARALLEL_SEMANTIC_PROTOCOL,
                            "input_hash": input_hash,
                            "expected_ids": core_ids,
                            "model": self.model,
                            "elapsed_seconds": elapsed,
                            "error": f"{type(exc).__name__}: {exc}"[-2000:],
                            "raw_completion": str(raw_path) if raw_path else "",
                        },
                    )
                raise
            elapsed = round(time.monotonic() - started, 3)
            generation_calls = int(
                getattr(self._translation_local, "generation_calls", 0)
            )
            if receipt_path is not None:
                write_receipt(
                    receipt_path,
                    {
                        "ok": True,
                        "protocol": PARALLEL_SEMANTIC_PROTOCOL,
                        "input_hash": input_hash,
                        "expected_ids": core_ids,
                        "model": self.model,
                        "elapsed_seconds": elapsed,
                        "generation_calls": generation_calls,
                        "translations": translated,
                    },
                )
            return translated, {
                "index": batch_index,
                "start_id": core_ids[0],
                "end_id": core_ids[-1],
                "cue_count": len(core_ids),
                "status": "succeeded",
                "cache_hit": False,
                "elapsed_seconds": elapsed,
                "generation_calls": generation_calls,
                "model": self.model,
                "input_hash": input_hash,
                "receipt": str(receipt_path) if receipt_path else "",
            }

        with ThreadPoolExecutor(max_workers=max_parallel) as executor:
            futures = [
                executor.submit(translate_batch, batch) for batch in batches
            ]
            results = [future.result() for future in futures]

        translated_by_id: dict[int, dict[str, Any]] = {}
        metadata: list[dict[str, Any]] = []
        for translated, batch_metadata in results:
            metadata.append(batch_metadata)
            for item in translated:
                cue_id = int(item["id"])
                if cue_id in translated_by_id:
                    raise ValueError(
                        "parallel semantic batches returned duplicate cue ids"
                    )
                translated_by_id[cue_id] = item
        if set(translated_by_id) != set(expected_ids):
            missing = sorted(set(expected_ids) - set(translated_by_id))
            extra = sorted(set(translated_by_id) - set(expected_ids))
            raise ValueError(
                "parallel semantic batch merge failed "
                f"(missing={missing}, extra={extra})"
            )
        ordered = [translated_by_id[cue_id] for cue_id in expected_ids]
        boundary_violations = adjacent_translation_overlap_violations(
            cues,
            ordered,
        )
        position_by_id = {
            int(cue["id"]): position for position, cue in enumerate(cues)
        }
        for violation in boundary_violations:
            left_id = int(violation["left_id"])
            right_id = int(violation["right_id"])
            left_position = position_by_id[left_id]
            right_position = position_by_id[right_id]
            if right_position != left_position + 1:
                raise ValueError("translation boundary repair is not adjacent")
            repair_cues = [
                dict(cue) for cue in cues[left_position : right_position + 1]
            ]
            repair_ids = [left_id, right_id]
            context_before = [
                dict(cue)
                for cue in cues[max(0, left_position - 3) : left_position]
            ]
            context_after = [
                dict(cue)
                for cue in cues[right_position + 1 : right_position + 4]
            ]
            repair_material = {
                "protocol": PARALLEL_SEMANTIC_PROTOCOL,
                "kind": "adjacent-overlap-boundary-repair",
                "model": self.model,
                "target_locale": target_locale,
                "global_plan": plan,
                "violation": violation,
                "previous_translations": [
                    translated_by_id[left_id],
                    translated_by_id[right_id],
                ],
                "context_before": context_before,
                "core_cues": repair_cues,
                "context_after": context_after,
            }
            repair_hash = hashlib.sha256(
                json.dumps(
                    repair_material,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            repair_path = (
                receipt_root / f"boundary-repair-{left_id}-{right_id}.json"
                if receipt_root is not None
                else None
            )
            repaired = None
            repair_cache_hit = False
            repair_calls = 0
            repair_elapsed = 0.0
            if repair_path is not None and repair_path.is_file():
                try:
                    stored = json.loads(
                        repair_path.read_text(encoding="utf-8")
                    )
                    if (
                        stored.get("ok") is True
                        and stored.get("protocol")
                        == PARALLEL_SEMANTIC_PROTOCOL
                        and stored.get("input_hash") == repair_hash
                        and stored.get("expected_ids") == repair_ids
                    ):
                        repaired = self.parse_subtitle_translations(
                            json.dumps(
                                {"translations": stored.get("translations")},
                                ensure_ascii=False,
                            ),
                            repair_ids,
                        )
                        repair_cache_hit = True
                except (OSError, TypeError, ValueError, json.JSONDecodeError):
                    repaired = None
            if repaired is None:
                repair_started = time.monotonic()
                self._translation_local.generation_calls = 0
                repaired = self.translate_subtitle_batch(
                    repair_cues,
                    context_before=context_before,
                    context_after=context_after,
                    global_plan=plan,
                    target_locale=target_locale,
                )
                repaired = self.parse_subtitle_translations(
                    json.dumps(
                        {"translations": repaired}, ensure_ascii=False
                    ),
                    repair_ids,
                )
                repair_elapsed = round(
                    time.monotonic() - repair_started,
                    3,
                )
                repair_calls = int(
                    getattr(self._translation_local, "generation_calls", 0)
                )
                if repair_path is not None:
                    write_receipt(
                        repair_path,
                        {
                            "ok": True,
                            "protocol": PARALLEL_SEMANTIC_PROTOCOL,
                            "kind": "adjacent-overlap-boundary-repair",
                            "input_hash": repair_hash,
                            "expected_ids": repair_ids,
                            "model": self.model,
                            "elapsed_seconds": repair_elapsed,
                            "generation_calls": repair_calls,
                            "translations": repaired,
                        },
                    )
            for item in repaired:
                translated_by_id[int(item["id"])] = item
            metadata.append(
                {
                    "index": f"repair-{left_id}-{right_id}",
                    "start_id": left_id,
                    "end_id": right_id,
                    "cue_count": 2,
                    "status": "succeeded",
                    "cache_hit": repair_cache_hit,
                    "elapsed_seconds": repair_elapsed,
                    "generation_calls": repair_calls,
                    "generation_calls_total": repair_calls,
                    "model": self.model,
                    "input_hash": repair_hash,
                    "receipt": str(repair_path) if repair_path else "",
                    "kind": "boundary_repair",
                }
            )
        ordered = [translated_by_id[cue_id] for cue_id in expected_ids]
        errors = _translation_quality_errors(ordered, expected_ids, cues)
        if errors:
            raise RuntimeError(
                "parallel semantic translation failed global quality gate: "
                + "; ".join(errors)
            )
        return ordered, metadata

    def plan_subtitle_translation_fast(
        self,
        cues: list[dict[str, Any]],
        *,
        target_locale: str = "zh_cn",
        planner_model: str = FAST_SUBTITLE_PLANNER_MODEL,
    ) -> dict[str, Any]:
        """Create a compact editorial plan in one fast-model generation.

        The model supplies only global editorial guidance from an evenly
        sampled transcript. Deterministic code owns sentence boundaries,
        coverage, and all sentence/section size limits.
        """

        from ..subtitle_translation import (
            PARALLEL_SEMANTIC_MAX_BATCH_CUES,
            build_deterministic_semantic_plan,
        )

        if not cues:
            raise ValueError("subtitle cues are empty")
        sample_count = min(80, len(cues))
        sample_positions = sorted(
            {
                round(index * (len(cues) - 1) / max(1, sample_count - 1))
                for index in range(sample_count)
            }
        )
        sampled_cues = [
            {
                "id": int(cues[position]["id"]),
                "text": str(cues[position].get("text") or ""),
            }
            for position in sample_positions
        ]
        term_candidates: list[str] = []
        seen_terms: set[str] = set()
        for cue in cues:
            text = str(cue.get("text") or "")
            candidates = re.findall(
                r"\b(?:[A-Z]{2,}|[A-Z][A-Za-z0-9'-]+"
                r"(?:\s+[A-Z][A-Za-z0-9'-]+){0,3})\b",
                text,
            )
            for candidate in candidates:
                normalized = candidate.casefold()
                if normalized in seen_terms:
                    continue
                seen_terms.add(normalized)
                term_candidates.append(candidate)
                if len(term_candidates) >= 48:
                    break
            if len(term_candidates) >= 48:
                break
        payload = {
            "task": (
                "Read this evenly sampled English subtitle transcript and return "
                "only a compact Chinese translation style and terminology plan."
            ),
            "target_locale": target_locale,
            "sampled_cues": sampled_cues,
            "term_candidates": term_candidates,
            "contract": {
                "rules": [
                    "Return one strict JSON object and nothing else.",
                    "Keep summary, tone, terminology, and style concise.",
                    "Do not translate individual subtitle cues.",
                    "Do not classify sentence boundaries.",
                ]
            },
            "schema": {
                "summary": "brief whole-video argument or narrative",
                "terminology": [
                    {"source": "English term", "target": "Simplified Chinese term"}
                ],
                "speaker_tone": "brief voice and narrative tone",
                "style_rules": ["brief shared translation rule"],
            },
        }
        self.last_translation_generation_calls = 0
        last_error: Exception | None = None
        for attempt in range(1):
            self.last_translation_generation_calls = attempt + 1
            try:
                content = self._complete(
                    [
                        {
                            "role": "system",
                            "content": (
                                "You are a Chinese knowledge-video subtitle "
                                "editor. Return compact strict JSON."
                            ),
                        },
                        {
                            "role": "user",
                            "content": json.dumps(payload, ensure_ascii=False),
                        },
                    ],
                    max_completion_tokens=8192,
                    temperature=0.0,
                    timeout_seconds=max(self.timeout_seconds, 180),
                    stream=True,
                    max_attempts=2,
                    model=planner_model,
                )
                parsed = parse_json_completion(content)
                required = {
                    "summary",
                    "terminology",
                    "speaker_tone",
                    "style_rules",
                }
                if not isinstance(parsed, dict) or set(parsed) != required:
                    raise ValueError("fast subtitle plan has an invalid root schema")
                return build_deterministic_semantic_plan(
                    cues,
                    summary=parsed["summary"],
                    terminology=parsed["terminology"],
                    speaker_tone=parsed["speaker_tone"],
                    style_rules=parsed["style_rules"],
                    max_section_cues=PARALLEL_SEMANTIC_MAX_BATCH_CUES,
                )
            except (json.JSONDecodeError, TypeError, ValueError, RuntimeError) as exc:
                last_error = exc
        raise RuntimeError(
            "MiniMax fast subtitle plan failed in its single bounded call: "
            f"{last_error}"
        )

    def plan_subtitle_translation(
        self,
        cues: list[dict[str, Any]],
        *,
        target_locale: str = "zh_cn",
    ) -> dict[str, Any]:
        """Read the whole transcript and return a compact global semantic plan."""
        if not cues:
            raise ValueError("subtitle cues are empty")
        cue_ids = [int(cue["id"]) for cue in cues]
        from ..subtitle_translation import validate_global_plan

        payload = {
            "task": (
                "通读完整英文字幕，只生成供后续分批翻译共享的全局语义规划。"
                "不要翻译每条字幕，不要输出长篇逐句内容。"
            ),
            "target_locale": target_locale,
            "rules": [
                "summary 概括全文论证和叙事走向。",
                "terminology 统一关键术语的英文原词和简体中文译法。",
                "speaker_tone 描述人物语气、节奏和叙述风格。",
                "style_rules 给出后续所有批次共同遵守的中文表达规则。",
                (
                    "这份译文是字幕与配音共同使用的唯一中文母稿；优先选择自然、"
                    "常用、可稳定朗读的口语中文。生僻专名应在不损失语义的前提下"
                    "采用通俗准确的中文表达，后续配音阶段不得再改写语义。"
                ),
                (
                    "semantic_sections 必须按语义转折划分，连续覆盖所有 cue id，"
                    "不得遗漏、重叠或改号；每个 section 最多 48 个 cue。"
                ),
                (
                    "semantic_sentences 必须按真实完整语句划分，连续覆盖所有 cue id；"
                    "每项只包含 start_id 和 end_id。不能把字幕块直接当句子，也不能"
                    "因为原字幕缺少标点而把多句话合并；每句最多 12 个 cue。这个映射"
                    "会被冻结并直接约束中文配音时间轴。"
                ),
                "只返回一个严格 JSON 对象。",
            ],
            "schema": {
                "summary": "whole-video semantic summary",
                "terminology": [
                    {"source": "English term", "target": "简体中文术语"}
                ],
                "speaker_tone": "speaker voice and narrative tone",
                "style_rules": ["shared translation rule"],
                "semantic_sections": [
                    {
                        "start_id": "first source cue id",
                        "end_id": "last source cue id",
                        "summary": "section meaning",
                    }
                ],
                "semantic_sentences": [
                    {
                        "start_id": "first cue id in one complete sentence",
                        "end_id": "last cue id in that sentence",
                    }
                ],
            },
            "expected_ids": cue_ids,
            "cues": cues,
        }
        self.last_translation_generation_calls = 0
        last_error: Exception | None = None
        for attempt in range(2):
            if attempt:
                payload["contract_repair"] = {
                    "reason": str(last_error),
                    "instruction": (
                        "重新生成短小的全局规划。semantic_sections 必须从首个 "
                        "cue 到末个 cue 连续覆盖，每段不超过 48 个 cue；"
                        "semantic_sentences 也必须连续覆盖所有 cue，每句不超过 "
                        "12 个 cue，且必须依据语义而不是字幕块或标点机械划分。"
                    ),
                }
            try:
                content = self._complete(
                    [
                        {
                            "role": "system",
                            "content": (
                                "你是中文知识视频字幕总编。先理解全文，再输出短小、"
                                "严格、可由 JSON 解析器直接读取的全局翻译规划。"
                            ),
                        },
                        {
                            "role": "user",
                            "content": json.dumps(payload, ensure_ascii=False),
                        },
                    ],
                    max_completion_tokens=16384,
                    temperature=0.05,
                    timeout_seconds=max(self.timeout_seconds, 300),
                    stream=True,
                )
            except RuntimeError as exc:
                if attempt == 0 and "finish_reason=length" in str(exc):
                    last_error = exc
                    continue
                if attempt == 1 and "finish_reason=length" in str(exc):
                    self.last_translation_generation_calls = 2
                    return self._plan_subtitle_translation_in_boundary_batches(
                        cues,
                        target_locale=target_locale,
                        generation_calls=2,
                    )
                raise
            self.last_translation_generation_calls = attempt + 1
            try:
                parsed = parse_json_completion(content)
                validated = validate_global_plan(
                    parsed,
                    cue_ids,
                    require_semantic_sentences=True,
                )
                if self._semantic_sentence_map_needs_refinement(
                    validated,
                    cues,
                ):
                    return self._plan_subtitle_translation_in_boundary_batches(
                        cues,
                        target_locale=target_locale,
                        generation_calls=attempt + 1,
                        global_plan=validated,
                    )
                return validated
            except (json.JSONDecodeError, ValueError, TypeError) as exc:
                last_error = exc
        self.last_translation_generation_calls = 2
        return self._plan_subtitle_translation_in_boundary_batches(
            cues,
            target_locale=target_locale,
            generation_calls=2,
        )

    def _plan_subtitle_translation_in_boundary_batches(
        self,
        cues: list[dict[str, Any]],
        *,
        target_locale: str,
        generation_calls: int,
        global_plan: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Recover a long global plan without asking for another long response."""
        from ..subtitle_translation import validate_global_plan

        cue_ids = [int(cue["id"]) for cue in cues]
        compact_payload = {
            "task": (
                "Read the complete transcript once and return only a compact "
                "global translation plan. Do not translate individual cues and "
                "do not return sentence-boundary data."
            ),
            "target_locale": target_locale,
            "expected_ids": cue_ids,
            "cues": cues,
            "contract": {
                "rules": [
                    "Return one strict JSON object and nothing else.",
                    "Keep summary, tone, terminology, and style concise.",
                    (
                        "semantic_sections must continuously cover every expected "
                        "cue id, with at most 48 cues per section."
                    ),
                    "Do not include semantic_sentences in this response.",
                ]
            },
            "schema": {
                "summary": "brief whole-video meaning and narrative",
                "terminology": [
                    {"source": "English term", "target": "Simplified Chinese term"}
                ],
                "speaker_tone": "brief voice and narrative tone",
                "style_rules": ["brief shared translation rule"],
                "semantic_sections": [
                    {
                        "start_id": "first cue id",
                        "end_id": "last cue id",
                        "summary": "brief section meaning",
                    }
                ],
            },
        }
        last_error: Exception | None = None
        if global_plan is None:
            for attempt in range(2):
                if attempt:
                    compact_payload["contract_repair"] = {
                        "reason": str(last_error),
                        "instruction": (
                            "Return the same compact schema. Cover every expected "
                            "id continuously and omit semantic_sentences."
                        ),
                    }
                generation_calls += 1
                self.last_translation_generation_calls = generation_calls
                try:
                    content = self._complete(
                        [
                            {
                                "role": "system",
                                "content": (
                                    "You are the Chinese subtitle editor for a "
                                    "complete video. Return compact strict JSON."
                                ),
                            },
                            {
                                "role": "user",
                                "content": json.dumps(
                                    compact_payload, ensure_ascii=False
                                ),
                            },
                        ],
                        max_completion_tokens=FULL_CONTEXT_MAX_COMPLETION_TOKENS,
                        temperature=0.05,
                        timeout_seconds=max(self.timeout_seconds, 300),
                        stream=True,
                    )
                    parsed = parse_json_completion(content)
                    global_plan = validate_global_plan(parsed, cue_ids)
                    break
                except (
                    json.JSONDecodeError,
                    ValueError,
                    TypeError,
                    RuntimeError,
                ) as exc:
                    last_error = exc
        if global_plan is None:
            raise RuntimeError(
                "MiniMax compact global plan failed after one repair: "
                f"{last_error}"
            )

        continuation_by_id: dict[int, bool] = {}
        # MiniMax-M3 may spend most of the completion budget reasoning about
        # boundary decisions. Production evidence shows 48-cue responses can
        # still truncate before the JSON is complete; 32-cue responses finish.
        batch_size = 32
        overlap = 4
        for start in range(0, len(cues), batch_size):
            core = cues[start : start + batch_size]
            before = cues[max(0, start - overlap) : start]
            after = cues[
                start + len(core) : start + len(core) + overlap
            ]
            expected_ids = [int(cue["id"]) for cue in core]
            boundary_payload = {
                "task": (
                    "Classify semantic sentence boundaries for core_cues only. "
                    "This is boundary detection, not translation or rewriting."
                ),
                "global_plan": global_plan,
                "context_before": before,
                "core_cues": core,
                "context_after": after,
                "contract": {
                    "expected_ids": expected_ids,
                    "rules": [
                        "Return every expected id exactly once and no context ids.",
                        (
                            "continues_previous is true only when this cue continues "
                            "unfinished grammar from the preceding cue. Sharing a "
                            "topic, paragraph, argument, speaker, or narrative "
                            "section is not enough."
                        ),
                        (
                            "Use meaning, not caption punctuation or caption block "
                            "boundaries. If the preceding cue already completes one "
                            "or more spoken sentences and this cue starts another, "
                            "continues_previous must be false. A semantic sentence "
                            "may contain at most 12 cues."
                        ),
                        "Return strict JSON only.",
                    ],
                },
                "schema": {
                    "boundaries": [
                        {
                            "id": "source cue id",
                            "continues_previous": False,
                        }
                    ]
                },
            }
            parsed_boundaries: list[dict[str, Any]] | None = None
            batch_error: Exception | None = None
            for attempt in range(2):
                if attempt:
                    boundary_payload["contract_repair"] = {
                        "reason": str(batch_error),
                        "instruction": (
                            "Retry only this core batch. Return each expected id "
                            "exactly once with a JSON boolean."
                        ),
                    }
                generation_calls += 1
                self.last_translation_generation_calls = generation_calls
                try:
                    content = self._complete(
                        [
                            {
                                "role": "system",
                                "content": (
                                    "Detect spoken semantic sentence boundaries. "
                                    "Do not translate or rewrite text."
                                ),
                            },
                            {
                                "role": "user",
                                "content": json.dumps(
                                    boundary_payload, ensure_ascii=False
                                ),
                            },
                        ],
                        max_completion_tokens=(
                            FULL_CONTEXT_MAX_COMPLETION_TOKENS
                        ),
                        temperature=0.0,
                        timeout_seconds=max(self.timeout_seconds, 300),
                        stream=True,
                    )
                    parsed = parse_json_completion(content)
                    values = (
                        parsed.get("boundaries")
                        if isinstance(parsed, dict)
                        else parsed if isinstance(parsed, list) else None
                    )
                    if not isinstance(values, list):
                        raise ValueError(
                            "semantic boundary batch has no boundaries array"
                        )
                    ids = [
                        int(item.get("id"))
                        for item in values
                        if isinstance(item, dict)
                    ]
                    if ids != expected_ids or len(values) != len(expected_ids):
                        raise ValueError(
                            "semantic boundary batch ids are incomplete or reordered"
                        )
                    for item in values:
                        if (
                            set(item) != {"id", "continues_previous"}
                            or not isinstance(
                                item["continues_previous"], bool
                            )
                        ):
                            raise ValueError(
                                "semantic boundary batch has an invalid item"
                            )
                    if start == 0 and values[0]["continues_previous"]:
                        raise ValueError(
                            "the first transcript cue cannot continue a prior cue"
                        )
                    run_length = 0
                    for previous_id in reversed(cue_ids[:start]):
                        run_length += 1
                        if not continuation_by_id[previous_id]:
                            break
                    for item in values:
                        if item["continues_previous"]:
                            run_length += 1
                        else:
                            run_length = 1
                        if run_length > 12:
                            # The response is structurally complete; enforce the
                            # hard downstream window at this existing cue boundary.
                            # Translation retains overlap context, so this changes
                            # no source text and does not warrant another model call.
                            item["continues_previous"] = False
                            run_length = 1
                    terminal_conflicts: list[dict[str, Any]] = []
                    for offset, item in enumerate(values):
                        if not item["continues_previous"]:
                            continue
                        previous_position = start + offset - 1
                        if previous_position < 0:
                            continue
                        previous_text = str(
                            cues[previous_position].get("text") or ""
                        ).strip()
                        if re.search(
                            r"[.!?](?:[\"'”’)]*)\s*$",
                            previous_text,
                        ):
                            terminal_conflicts.append(
                                {
                                    "id": int(item["id"]),
                                    "previous": cues[previous_position],
                                    "current": cues[start + offset],
                                }
                            )
                    if terminal_conflicts:
                        conflict_ids = {
                            int(conflict["id"])
                            for conflict in terminal_conflicts
                        }
                        for item in values:
                            cue_id = int(item["id"])
                            if cue_id in conflict_ids:
                                # Explicit terminal punctuation is already a
                                # deterministic boundary signal. Correct the
                                # boolean locally instead of asking the model
                                # to repeat or adjudicate the same cue pair.
                                item["continues_previous"] = False
                    parsed_boundaries = values
                    break
                except (
                    json.JSONDecodeError,
                    ValueError,
                    TypeError,
                    RuntimeError,
                ) as exc:
                    batch_error = exc
            if parsed_boundaries is None:
                raise RuntimeError(
                    "MiniMax semantic boundary batch failed after one repair: "
                    f"{batch_error}"
                )
            for item in parsed_boundaries:
                continuation_by_id[int(item["id"])] = bool(
                    item["continues_previous"]
                )

        continuation_by_id[cue_ids[0]] = False
        semantic_sentences: list[dict[str, int]] = []
        sentence_start = cue_ids[0]
        for previous_id, cue_id in zip(cue_ids, cue_ids[1:]):
            continues = continuation_by_id[cue_id]
            if continues:
                continue
            semantic_sentences.append(
                {"start_id": sentence_start, "end_id": previous_id}
            )
            sentence_start = cue_id
        semantic_sentences.append(
            {"start_id": sentence_start, "end_id": cue_ids[-1]}
        )
        global_plan["semantic_sentences"] = semantic_sentences
        return validate_global_plan(
            global_plan,
            cue_ids,
            require_semantic_sentences=True,
        )

    @staticmethod
    def _semantic_sentence_map_needs_refinement(
        global_plan: dict[str, Any],
        cues: list[dict[str, Any]],
    ) -> bool:
        """Detect paragraph-like ranges without deciding the final boundary."""
        positions = {int(cue["id"]): index for index, cue in enumerate(cues)}
        for item in global_plan.get("semantic_sentences") or []:
            start = positions[int(item["start_id"])]
            end = positions[int(item["end_id"])]
            if end <= start:
                continue
            for position in range(start, end):
                previous_text = str(cues[position].get("text") or "").strip()
                if re.search(r"[.!?](?:[\"'”’)]*)\s*$", previous_text):
                    return True
        return False

    def _adjudicate_boundary_conflicts(
        self,
        conflicts: list[dict[str, Any]],
        *,
        global_plan: dict[str, Any],
        target_locale: str,
    ) -> dict[int, bool]:
        expected_ids = [int(item["id"]) for item in conflicts]
        payload = {
            "task": (
                "Adjudicate only these disputed spoken-sentence boundaries. "
                "Punctuation may be author-provided or automatic, so decide from "
                "the local grammar, speaker turn, and whole-video context."
            ),
            "target_locale": target_locale,
            "global_plan": global_plan,
            "conflicts": conflicts,
            "contract": {
                "expected_ids": expected_ids,
                "rules": [
                    "Return every expected id exactly once and no other ids.",
                    (
                        "continues_previous is true only if current completes "
                        "unfinished grammar from previous; repeated reactions, a "
                        "new complete sentence, or a new speaker turn are false."
                    ),
                    "Do not translate or rewrite either cue.",
                    "Return strict JSON only.",
                ],
            },
            "schema": {
                "decisions": [
                    {"id": "current cue id", "continues_previous": False}
                ]
            },
        }
        content = self._complete(
            [
                {
                    "role": "system",
                    "content": (
                        "You adjudicate disputed spoken sentence boundaries from "
                        "meaning and grammar. Return strict JSON."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(payload, ensure_ascii=False),
                },
            ],
            max_completion_tokens=FULL_CONTEXT_MAX_COMPLETION_TOKENS,
            temperature=0.0,
            timeout_seconds=max(self.timeout_seconds, 300),
            stream=True,
        )
        parsed = parse_json_completion(content)
        values = parsed.get("decisions") if isinstance(parsed, dict) else None
        if not isinstance(values, list) or len(values) != len(expected_ids):
            raise ValueError(
                "semantic boundary adjudication returned an invalid decision set"
            )
        ids = [
            int(item.get("id"))
            for item in values
            if isinstance(item, dict)
        ]
        if ids != expected_ids:
            raise ValueError(
                "semantic boundary adjudication ids are incomplete or reordered"
            )
        decisions: dict[int, bool] = {}
        for item in values:
            if (
                set(item) != {"id", "continues_previous"}
                or not isinstance(item["continues_previous"], bool)
            ):
                raise ValueError(
                    "semantic boundary adjudication has an invalid item"
                )
            decisions[int(item["id"])] = item["continues_previous"]
        return decisions

    def translate_subtitle_batch(
        self,
        core_cues: list[dict[str, Any]],
        *,
        context_before: list[dict[str, Any]],
        context_after: list[dict[str, Any]],
        global_plan: dict[str, Any],
        target_locale: str = "zh_cn",
    ) -> list[dict[str, Any]]:
        """Translate one semantic batch while treating overlap cues as context only."""
        from ..subtitle_translation import (
            adjacent_translation_overlap_violations,
        )

        if not core_cues:
            raise ValueError("subtitle semantic batch is empty")
        expected_ids = [int(cue["id"]) for cue in core_cues]
        core_min = min(expected_ids)
        core_max = max(expected_ids)
        relevant_sentences = [
            sentence
            for sentence in (global_plan.get("semantic_sentences") or [])
            if int(sentence["start_id"]) <= core_max
            and int(sentence["end_id"]) >= core_min
        ]
        payload = {
            "task": (
                "根据全局语义规划翻译 core_cues。context_before 和 "
                "context_after 只用于理解承接关系，不得出现在 translations 中。"
            ),
            "target_locale": target_locale,
            "global_plan": global_plan,
            "semantic_sentences": relevant_sentences,
            "context_before": context_before,
            "core_cues": core_cues,
            "context_after": context_after,
            "contract": {
                "expected_ids": expected_ids,
                "rules": [
                    "每个 expected id 恰好返回一次。",
                    "不得返回重叠上下文的 id。",
                    "不得遗漏、重复、增加、合并、拆分或重编号。",
                    (
                        "semantic_sentences 是同一完整语义句跨越的字幕块。"
                        "同一语义句内的全部译文拼接后必须是完整、通顺的中文句子，"
                        "句末字幕块必须承载该句的收尾语义（谓语、宾语、补语等）；"
                        "前面的字幕块可以是未完片段，但整句不得缺漏、重复或改变语义。"
                    ),
                    (
                        "允许为保持句子完整而把跨块的句法成分分配到正确的字幕块"
                        "（例如英文句子的谓语位于后续块时，中文可提前补全到前一块），"
                        "每个 id 仍恰好返回一条译文，且相邻块不得重复同一段中文。"
                    ),
                    "术语、人物语气和中文风格必须服从 global_plan。",
                    (
                        "译文将直接作为字幕和配音的唯一母稿；使用自然、常用、"
                        "可稳定朗读的口语中文，避免不必要的生僻字，且不得损失语义。"
                    ),
                    "只返回严格 JSON，不要 Markdown 或解释。",
                ],
            },
            "schema": {
                "translations": [
                    {"id": "source cue id", "text": "简体中文字幕"}
                ]
            },
        }
        self.last_translation_generation_calls = 0
        self._translation_local.generation_calls = 0
        last_error: Exception | None = None
        length_failures = 0
        last_response_missing_tail = False
        for attempt in range(2):
            content = ""
            if attempt:
                repair_instruction = (
                    "只重新生成这个 core batch，逐一返回 expected_ids；"
                    "不要返回上下文 id。"
                )
                if "TTS-unsafe rare Han characters" in str(last_error):
                    repair_instruction += (
                        " 上次译文含有模型无法稳定朗读的生僻汉字；必须把错误中"
                        "列出的每个字改成语义等价、自然常用、可直接朗读的中文"
                        "说法，且不得再次返回这些字。"
                    )
                if "adjacent translation overlap" in str(last_error):
                    repair_instruction += (
                        " 上次把同一段中文重复放进了相邻字幕块；请根据英文承接"
                        "关系重新分配译文，每个语义片段只出现一次。"
                    )
                payload["contract_repair"] = {
                    "reason": str(last_error),
                    "instruction": repair_instruction,
                }
            self.last_translation_generation_calls = attempt + 1
            self._translation_local.generation_calls = attempt + 1
            try:
                content = self._complete(
                    [
                        {
                            "role": "system",
                            "content": (
                                "你是中文知识视频字幕编辑。保持全局术语和人物语气，"
                                "只翻译指定核心语义批次，并返回严格 JSON。字幕正文"
                                "不得使用 ASCII 双引号 U+0022。"
                            ),
                        },
                        {
                            "role": "user",
                            "content": json.dumps(payload, ensure_ascii=False),
                        },
                    ],
                    max_completion_tokens=16384,
                    temperature=0.05,
                    timeout_seconds=max(self.timeout_seconds, 300),
                    stream=True,
                )
                translations = self.parse_subtitle_translations(
                    content, expected_ids
                )
                overlap_violations = (
                    adjacent_translation_overlap_violations(
                        core_cues,
                        translations,
                    )
                )
                if overlap_violations:
                    raise RuntimeError(
                        "unjustified adjacent translation overlap: "
                        f"{overlap_violations}"
                    )
                unsafe = sorted(
                    {
                        character
                        for item in translations
                        for character in _tts_unsafe_han(item["text"])
                    }
                )
                if unsafe:
                    raise RuntimeError(
                        "TTS-unsafe rare Han characters: "
                        + " ".join(unsafe)
                    )
                return translations
            except RuntimeError as exc:
                last_error = exc
                last_response_missing_tail = (
                    self._is_strict_translation_prefix(
                        content,
                        expected_ids,
                    )
                )
                if "finish_reason=length" in str(exc):
                    length_failures += 1
        if length_failures == 2 or last_response_missing_tail:
            raise MiniMaxBatchLengthError(
                "MiniMax subtitle semantic batch remained incomplete at "
                "max_completion_tokens=16384 after one retry; activate "
                f"semantic fallback batching for ids {expected_ids}"
            ) from last_error
        raise RuntimeError(
            "MiniMax subtitle semantic batch failed its id contract after one "
            f"repair: {last_error}"
        )

    @staticmethod
    def _is_strict_translation_prefix(
        content: str,
        expected_ids: list[int],
    ) -> bool:
        """Detect a closed JSON response that silently drops only tail IDs."""

        try:
            parsed = parse_json_completion(content)
        except (json.JSONDecodeError, TypeError):
            return False
        if not isinstance(parsed, dict) or set(parsed) != {"translations"}:
            return False
        translations = parsed["translations"]
        if not isinstance(translations, list) or not translations:
            return False
        returned_ids: list[int] = []
        for item in translations:
            if not isinstance(item, dict) or set(item) != {"id", "text"}:
                return False
            cue_id = item["id"]
            if (
                isinstance(cue_id, str)
                and re.fullmatch(r"[1-9]\d*", cue_id.strip())
            ):
                cue_id = int(cue_id.strip())
            if isinstance(cue_id, bool) or not isinstance(cue_id, int):
                return False
            returned_ids.append(cue_id)
        return (
            len(returned_ids) < len(expected_ids)
            and returned_ids == expected_ids[: len(returned_ids)]
        )

    @staticmethod
    def parse_reusable_subtitle_translations(
        content: str,
        expected_ids: list[int],
    ) -> list[dict[str, Any]]:
        """Extract contract-valid non-empty entries from an incomplete result."""

        parsed_candidates: list[Any] = []
        try:
            parsed_candidates.append(parse_json_completion(content))
        except (json.JSONDecodeError, TypeError, ValueError):
            cleaned = strip_thinking(content)
            decoder = json.JSONDecoder()
            cursor = 0
            while cursor < len(cleaned):
                start = cleaned.find("{", cursor)
                if start < 0:
                    break
                try:
                    candidate, end = decoder.raw_decode(cleaned, start)
                except json.JSONDecodeError:
                    cursor = start + 1
                    continue
                parsed_candidates.append(candidate)
                cursor = end

        expected = set(expected_ids)
        best: dict[int, dict[str, Any]] = {}
        for parsed in parsed_candidates:
            if not isinstance(parsed, dict) or set(parsed) != {"translations"}:
                continue
            translations = parsed.get("translations")
            if not isinstance(translations, list) or not translations:
                continue
            reusable: dict[int, dict[str, Any]] = {}
            valid = True
            for item in translations:
                if not isinstance(item, dict) or set(item) != {"id", "text"}:
                    valid = False
                    break
                cue_id = item["id"]
                if (
                    isinstance(cue_id, str)
                    and re.fullmatch(r"[1-9]\d*", cue_id.strip())
                ):
                    cue_id = int(cue_id.strip())
                if (
                    isinstance(cue_id, bool)
                    or not isinstance(cue_id, int)
                    or cue_id not in expected
                    or cue_id in reusable
                ):
                    valid = False
                    break
                text = item["text"]
                if not isinstance(text, str):
                    valid = False
                    break
                normalized = text.strip()
                if normalized and '"' not in normalized:
                    reusable[cue_id] = {"id": cue_id, "text": normalized}
            if valid and len(reusable) > len(best):
                best = reusable
        return [best[cue_id] for cue_id in expected_ids if cue_id in best]

    @staticmethod
    def parse_partial_subtitle_translations(
        content: str,
        expected_ids: list[int],
    ) -> list[dict[str, Any]]:
        """Return a valid strict prefix, or an empty list if none is reusable."""

        reusable = MiniMaxClient.parse_reusable_subtitle_translations(
            content,
            expected_ids,
        )
        returned_ids = [int(item["id"]) for item in reusable]
        if (
            not returned_ids
            or
            len(returned_ids) >= len(expected_ids)
            or returned_ids != expected_ids[: len(returned_ids)]
        ):
            return []
        return reusable

    @staticmethod
    def parse_subtitle_translations(
        content: str, expected_ids: list[int]
    ) -> list[dict[str, Any]]:
        cleaned = strip_thinking(content)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            repaired = repair_unescaped_json_string_quotes(cleaned)
            if repaired == cleaned:
                raise RuntimeError(
                    "MiniMax subtitle translation returned invalid JSON"
                ) from exc
            try:
                parsed = json.loads(repaired)
            except json.JSONDecodeError as repaired_exc:
                raise RuntimeError(
                    "MiniMax subtitle translation returned invalid JSON"
                ) from repaired_exc
        if not isinstance(parsed, dict) or set(parsed) != {"translations"}:
            raise RuntimeError(
                "MiniMax subtitle translation has an invalid root schema"
            )
        translations = parsed.get("translations") if isinstance(parsed, dict) else None
        if not isinstance(translations, list):
            raise RuntimeError("MiniMax subtitle translation has no translations array")
        if all(isinstance(item, str) for item in translations):
            if len(translations) != len(expected_ids):
                raise RuntimeError(
                    "MiniMax subtitle translation did not preserve cue count"
                )
            id_to_text = dict(zip(expected_ids, translations, strict=True))
        elif all(isinstance(item, dict) for item in translations):
            id_to_text: dict[int, Any] = {}
            for item in translations:
                if set(item) != {"id", "text"}:
                    raise RuntimeError(
                        "MiniMax subtitle translation has an invalid item schema"
                    )
                cue_id = item["id"]
                if (
                    isinstance(cue_id, str)
                    and re.fullmatch(r"[1-9]\d*", cue_id.strip())
                ):
                    cue_id = int(cue_id.strip())
                if isinstance(cue_id, bool) or not isinstance(cue_id, int):
                    raise RuntimeError(
                        "MiniMax subtitle translation has an invalid cue id"
                    )
                if cue_id in id_to_text:
                    raise RuntimeError(
                        "MiniMax subtitle translation has duplicate cue ids"
                    )
                id_to_text[cue_id] = item["text"]
            if set(id_to_text) != set(expected_ids):
                raise RuntimeError(
                    "MiniMax subtitle translation did not preserve cue ids"
                )
        else:
            raise RuntimeError(
                "MiniMax subtitle translation mixes incompatible item types"
            )

        normalized: list[dict[str, Any]] = []
        for cue_id in expected_ids:
            text_value = id_to_text[cue_id]
            if not isinstance(text_value, str):
                raise RuntimeError("MiniMax subtitle translation has invalid text")
            text = text_value.strip()
            if not text:
                raise RuntimeError("MiniMax subtitle translation has empty text")
            if '"' in text:
                raise RuntimeError(
                    "MiniMax subtitle translation contains ASCII quotes in text"
                )
            normalized.append({"id": cue_id, "text": text})
        return normalized

    def _complete(
        self,
        messages: list[dict[str, str]],
        *,
        max_completion_tokens: int,
        temperature: float,
        timeout_seconds: float | None = None,
        stream: bool = False,
        max_attempts: int | None = None,
        reasoning_split: bool = False,
        model: str | None = None,
    ) -> str:
        if not self.api_key:
            raise RuntimeError("MINIMAX_API_KEY is not configured")
        payload = {
            "model": model or self.model,
            "messages": messages,
            "reasoning_split": reasoning_split,
            "max_completion_tokens": max_completion_tokens,
            "temperature": temperature,
        }
        if stream:
            payload["stream"] = True
        transport = (
            self._http_stream_transport
            if stream and self._uses_default_transport
            else self.transport
        )
        endpoint = self.stream_endpoint if stream else self.endpoint
        response = None
        attempt_limit = max_attempts or self.max_transient_attempts
        for attempt in range(attempt_limit):
            try:
                response = transport(
                    endpoint,
                    {
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    payload,
                    timeout_seconds or self.timeout_seconds,
                )
                break
            except MiniMaxTransientError:
                if attempt + 1 >= attempt_limit:
                    raise
                time.sleep(min(5.0 * (2**attempt), 60.0))
        if response is None:
            raise RuntimeError("MiniMax request ended without a response")
        base_resp = response.get("base_resp") or {}
        if int(base_resp.get("status_code", 0)) != 0:
            raise RuntimeError(
                f"MiniMax provider error: {base_resp.get('status_msg', 'unknown error')}"
            )
        try:
            content = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("MiniMax response has no choices[0].message.content") from exc
        if not isinstance(content, str) or not strip_thinking(content):
            choice = (
                response.get("choices", [{}])[0]
                if isinstance(response.get("choices"), list)
                and response.get("choices")
                else {}
            )
            finish_reason = choice.get("finish_reason") or "unknown"
            usage = response.get("usage") or {}
            completion_tokens = usage.get("completion_tokens")
            raise RuntimeError(
                "MiniMax response has no usable content "
                f"(finish_reason={finish_reason}, "
                f"completion_tokens={completion_tokens})"
            )
        self.last_completion_content = content
        self._completion_local.content = content
        return content

    def _http_transport(
        self,
        endpoint: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: float,
    ) -> dict[str, Any]:
        try:
            with httpx.Client(
                proxy=self.https_proxy or None,
                timeout=httpx.Timeout(timeout, connect=min(timeout, 30)),
            ) as client:
                response = client.post(endpoint, headers=headers, json=payload)
            parsed = response.json()
            if response.is_success:
                return parsed
            message = (parsed.get("base_resp") or {}).get("status_msg", "")
            error_type = (
                MiniMaxTransientError if response.status_code >= 500 else RuntimeError
            )
            raise error_type(
                f"MiniMax HTTP {response.status_code}: {message or 'request rejected'}"
            )
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise MiniMaxTransientError(
                f"MiniMax transient network error: {type(exc).__name__}: {exc}"
            ) from exc
        except json.JSONDecodeError as exc:
            raise RuntimeError("MiniMax returned a non-JSON response") from exc

    def _http_stream_transport(
        self,
        endpoint: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: float,
    ) -> dict[str, Any]:
        curl_failed_locally = False
        if sys.platform == "win32" and shutil.which("curl.exe"):
            try:
                return self._curl_stream_transport(
                    endpoint, headers, payload, timeout
                )
            except MiniMaxTransientError as exc:
                if not any(
                    marker in str(exc)
                    for marker in (
                        "SEC_E_NO_CREDENTIALS",
                        "AcquireCredentialsHandle failed",
                    )
                ):
                    raise
                curl_failed_locally = True
        try:
            with httpx.Client(
                proxy=self.https_proxy or None,
                timeout=httpx.Timeout(timeout, connect=min(timeout, 30)),
            ) as client, client.stream(
                "POST",
                endpoint,
                headers=headers,
                json=payload,
            ) as response:
                if not response.is_success:
                    raw = response.read()
                    try:
                        parsed = json.loads(raw)
                    except json.JSONDecodeError:
                        parsed = {}
                    message = (parsed.get("base_resp") or {}).get("status_msg", "")
                    error_type = (
                        MiniMaxTransientError
                        if response.status_code >= 500
                        else RuntimeError
                    )
                    raise error_type(
                        f"MiniMax HTTP {response.status_code}: "
                        f"{message or 'request rejected'}"
                    )
                return self._stream_response_from_lines(response.iter_lines())
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            if (
                not curl_failed_locally
                and sys.platform == "win32"
                and shutil.which("curl.exe")
            ):
                return self._curl_stream_transport(
                    endpoint, headers, payload, timeout
                )
            raise MiniMaxTransientError(
                f"MiniMax transient stream error: {type(exc).__name__}: {exc}"
            ) from exc

    @staticmethod
    def _stream_response_from_lines(lines) -> dict[str, Any]:
        content_text = ""
        base_resp: dict[str, Any] = {}
        saw_terminal_event = False
        finish_reason = ""
        for line in lines:
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data:
                continue
            if data == "[DONE]":
                saw_terminal_event = True
                continue
            try:
                event = json.loads(data)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    "MiniMax stream returned an invalid JSON event"
                ) from exc
            base_resp = event.get("base_resp") or base_resp
            choices = event.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            reason = choice.get("finish_reason")
            if reason:
                finish_reason = str(reason)
                saw_terminal_event = True
            delta = choice.get("delta")
            is_delta = isinstance(delta, dict)
            message = delta if is_delta else choice.get("message") or {}
            content = message.get("content")
            if isinstance(content, str):
                if is_delta:
                    content_text += content
                elif not content_text or content.startswith(content_text):
                    content_text = content
                elif not content_text.endswith(content):
                    content_text += content
        if not content_text:
            raise MiniMaxTransientError("MiniMax stream returned no content")
        if not saw_terminal_event:
            raise MiniMaxTransientError(
                "MiniMax stream ended before a terminal event; partial "
                "content was discarded"
            )
        if finish_reason and finish_reason.casefold() not in {"stop", "completed"}:
            # MiniMax can report ``length`` after it has already emitted a
            # complete JSON answer because hidden reasoning consumed the token
            # budget.  Let downstream contract validation decide whether a
            # syntactically complete JSON value is usable; still reject truly
            # truncated output here.
            try:
                parse_json_completion(content_text)
            except (json.JSONDecodeError, TypeError):
                pass
            else:
                return {
                    "choices": [
                        {
                            "message": {"content": content_text},
                            "finish_reason": finish_reason,
                        }
                    ],
                    "base_resp": base_resp,
                }
            raise RuntimeError(
                "MiniMax stream terminated without completing the response "
                f"(finish_reason={finish_reason})"
            )
        return {
            "choices": [
                {
                    "message": {"content": content_text},
                    "finish_reason": finish_reason or "stop",
                }
            ],
            "base_resp": base_resp,
        }

    def _curl_stream_transport(
        self,
        endpoint: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: float,
    ) -> dict[str, Any]:
        curl = shutil.which("curl.exe")
        if not curl:
            raise MiniMaxTransientError("curl.exe is unavailable")
        status_marker = "__MINIMAX_HTTP_STATUS__:"
        config_lines = [
            "silent",
            "show-error",
            "no-buffer",
            'request = "POST"',
            f'url = "{endpoint}"',
            f'connect-timeout = "{max(1, min(int(timeout), 30))}"',
            f'max-time = "{max(1, int(timeout))}"',
            f'write-out = "\\n{status_marker}%{{http_code}}"',
        ]
        for name, value in headers.items():
            config_lines.append(f'header = "{name}: {value}"')
        if self.https_proxy:
            config_lines.append(f'proxy = "{self.https_proxy}"')
        config_path = ""
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                prefix="minimax-curl-",
                suffix=".conf",
                delete=False,
            ) as handle:
                handle.write("\n".join(config_lines))
                config_path = handle.name
            creationflags = (
                subprocess.CREATE_NO_WINDOW
                if sys.platform == "win32"
                and hasattr(subprocess, "CREATE_NO_WINDOW")
                else 0
            )
            result = subprocess.run(
                [curl, "--config", config_path, "--data-binary", "@-"],
                input=json.dumps(payload, ensure_ascii=False),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=max(1, timeout + 10),
                creationflags=creationflags,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise MiniMaxTransientError(
                f"MiniMax curl transport failed: {type(exc).__name__}: {exc}"
            ) from exc
        finally:
            if config_path:
                try:
                    os.unlink(config_path)
                except OSError:
                    pass
        if result.returncode != 0:
            raise MiniMaxTransientError(
                f"MiniMax curl transport exited {result.returncode}: "
                f"{result.stderr[-500:]}"
            )
        marker_index = result.stdout.rfind(status_marker)
        if marker_index < 0:
            raise MiniMaxTransientError(
                "MiniMax curl transport returned no HTTP status"
            )
        body = result.stdout[:marker_index].rstrip()
        try:
            status_code = int(
                result.stdout[marker_index + len(status_marker) :].strip()
            )
        except ValueError as exc:
            raise MiniMaxTransientError(
                "MiniMax curl transport returned an invalid HTTP status"
            ) from exc
        if not 200 <= status_code < 300:
            try:
                parsed = json.loads(body)
            except json.JSONDecodeError:
                parsed = {}
            message = (parsed.get("base_resp") or {}).get("status_msg", "")
            error_type = (
                MiniMaxTransientError if status_code >= 500 else RuntimeError
            )
            raise error_type(
                f"MiniMax HTTP {status_code}: {message or 'request rejected'}"
            )
        return self._stream_response_from_lines(body.splitlines())


def _tts_unsafe_han(text: str) -> tuple[str, ...]:
    """Return rare Han glyphs outside the common GB2312 reading inventory."""
    unsafe: list[str] = []
    for character in text:
        if not "\u4e00" <= character <= "\u9fff":
            continue
        try:
            character.encode("gb2312")
        except UnicodeEncodeError:
            unsafe.append(character)
    return tuple(unsafe)


def repair_unescaped_json_string_quotes(value: str) -> str:
    """Repair only quote characters that cannot close the active JSON string."""
    output: list[str] = []
    in_string = False
    escaped = False
    inner_quote_open = True
    replacements = 0
    length = len(value)
    for index, character in enumerate(value):
        if not in_string:
            output.append(character)
            if character == '"':
                in_string = True
                escaped = False
                inner_quote_open = True
            continue
        if escaped:
            output.append(character)
            escaped = False
            continue
        if character == "\\":
            output.append(character)
            escaped = True
            continue
        if character != '"':
            output.append(character)
            continue
        next_index = index + 1
        while next_index < length and value[next_index].isspace():
            next_index += 1
        next_character = value[next_index] if next_index < length else ""
        if next_character in {",", "]", "}", ":"} or not next_character:
            output.append(character)
            in_string = False
            continue
        output.append("“" if inner_quote_open else "”")
        inner_quote_open = not inner_quote_open
        replacements += 1
    if in_string or replacements == 0:
        return value
    return "".join(output)


def validate_candidate_intelligence(value: Any) -> CandidateIntelligence:
    if not isinstance(value, dict):
        raise ValueError("candidate intelligence must be an object")
    topic_fit = value.get("topic_fit")
    if not isinstance(topic_fit, int) or not 0 <= topic_fit <= 100:
        raise ValueError("topic_fit must be an integer from 0 to 100")

    def bounded_text(name: str, minimum: int, maximum: int) -> str:
        text = value.get(name)
        if not isinstance(text, str):
            raise ValueError(f"{name} must be text")
        text = text.strip()
        if not minimum <= len(text) <= maximum:
            raise ValueError(f"{name} length must be {minimum}..{maximum}")
        return text

    tags = value.get("tags")
    if (
        not isinstance(tags, list)
        or not 3 <= len(tags) <= 8
        or not all(isinstance(tag, str) and 1 <= len(tag.strip()) <= 16 for tag in tags)
    ):
        raise ValueError("tags must contain 3..8 short strings")
    normalized_tags = list(dict.fromkeys(tag.strip() for tag in tags))
    if len(normalized_tags) < 3:
        raise ValueError("tags must contain at least 3 unique values")
    return CandidateIntelligence(
        topic_fit=topic_fit,
        selection_reason=bounded_text("selection_reason", 20, 240),
        chinese_title=bounded_text("chinese_title", 6, 40),
        intro=bounded_text("intro", 20, 160),
        tags=normalized_tags,
    )


def normalize_candidate_payload(
    value: Any, facts: dict[str, Any]
) -> Any:
    """Repair harmless tag-shape drift without inventing content claims."""
    if not isinstance(value, dict):
        return value
    normalized = dict(value)
    raw_tags = normalized.get("tags")
    if isinstance(raw_tags, str):
        raw_tags = re.split(r"[,，、/|\s]+", raw_tags)
    if not isinstance(raw_tags, list):
        raw_tags = []
    tags = [
        str(tag).strip()[:16]
        for tag in raw_tags
        if isinstance(tag, (str, int, float)) and str(tag).strip()
    ]
    topic = str(facts.get("topic") or "")
    topic_tags = [
        item.strip()[:16]
        for item in re.split(r"[,，、/|\s]+", topic)
        if item.strip()
    ]
    for fallback in [*topic_tags, "知识科普", "中文字幕", "中文配音"]:
        if len(tags) >= 3:
            break
        if fallback and fallback not in tags:
            tags.append(fallback)
    normalized["tags"] = list(dict.fromkeys(tags))[:8]
    return normalized


def constrain_to_available_facts(
    result: CandidateIntelligence, facts: dict[str, Any]
) -> CandidateIntelligence:
    """Prevent title-only candidates from acquiring invented content details."""
    if (
        str(facts.get("source_description", "")).strip()
        or str(facts.get("source_transcript", "")).strip()
    ):
        return result
    source_title = str(facts.get("source_title", "")).strip()
    topic = str(facts.get("topic", "")).strip() or "知识科普"
    views = max(int(facts.get("views", 0) or 0), 0)
    likes = max(int(facts.get("likes", 0) or 0), 0)
    comments = max(int(facts.get("comments", 0) or 0), 0)
    reason = (
        f"标题与“{topic}”主题相关；源站当前记录为{views}次播放、"
        f"{likes}次点赞和{comments}条评论。尚未取得视频简介或字幕，"
        "本轮只作为候选，不能据此判断视频的具体结论。"
    )
    intro = (
        f"本视频围绕“{source_title}”展开。当前仅根据标题和公开互动数据生成候选，"
        "具体内容、论据与结论将在取得字幕后复核。"
    )
    topic_tokens = [
        item
        for item in re.split(r"[\s,，/]+", topic)
        if 1 <= len(item.strip()) <= 16
    ]
    tags = list(dict.fromkeys([*topic_tokens, "知识科普", "待字幕复核"]))
    while len(tags) < 3:
        tags.append(f"候选标签{len(tags) + 1}")
    return CandidateIntelligence(
        topic_fit=result.topic_fit,
        selection_reason=reason[:240],
        chinese_title=result.chinese_title,
        intro=intro[:160],
        tags=tags[:8],
    )
