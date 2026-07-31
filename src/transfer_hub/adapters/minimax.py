from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
from dataclasses import dataclass
from typing import Any, Callable

import httpx


ENDPOINTS = {
    "cn": "https://api.minimaxi.com/v1/chat/completions",
    "global": "https://api.minimax.io/v1/chat/completions",
}

STREAM_ENDPOINTS = {
    "cn": "https://api.minimaxi.com/v1/text/chatcompletion_v2",
    "global": "https://api.minimax.io/v1/text/chatcompletion_v2",
}

FULL_CONTEXT_MAX_COMPLETION_TOKENS = 16384


class MiniMaxBatchLengthError(RuntimeError):
    """A semantic subtitle batch needs smaller cue-boundary fallback parts."""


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


def strip_thinking(value: str) -> str:
    cleaned = re.sub(r"<think>[\s\S]*?</think>\s*", "", value, flags=re.I)
    if re.search(r"<think>", cleaned, flags=re.I):
        return ""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned.strip(), flags=re.I)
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
    ) -> tuple[dict[str, Any], str]:
        """Return an untrusted JSON object plus raw content for domain validation."""
        content = self._complete(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            max_completion_tokens=max_completion_tokens,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
            stream=self._uses_default_transport,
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
        if not isinstance(parsed, dict):
            raise RuntimeError(
                "MiniMax structured generation must return a JSON object"
            )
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
                parsed = json.loads(strip_thinking(content))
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
    ) -> list[dict[str, Any]]:
        """Translate one complete subtitle transcript in one streamed generation."""
        if not cues:
            raise ValueError("subtitle cues are empty")
        if not target_locale.strip():
            raise ValueError("subtitle target locale is empty")
        expected_ids = [int(cue["id"]) for cue in cues]
        payload = {
            "task": (
                "先通读完整英文字幕、理解上下文和术语，再译成自然、符合中文语法的简体中文。"
                "这是一次完整视频字幕翻译，不要逐条孤立直译。最后按输入 cue 顺序回切；"
                "允许相邻片段共同组成一句自然中文。"
            ),
            "rules": [
                "忠实表达原意，不增加原文没有的事实",
                "优先采用自然中文语序，避免英语句法和生硬直译",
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
            "cues": cues,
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
        self.last_translation_generation_calls = 0
        content = self._complete(
            [
                {
                    "role": "system",
                    "content": (
                        "你是中文知识科普字幕总编。你会先理解全文，再完成上下文一致的"
                        "专业翻译与字幕节奏回切。输出会被标准 JSON 解析器直接读取。"
                        "text 字段正文绝不能包含 ASCII 双引号 U+0022；引用必须改用"
                        "中文全角引号“”。只输出一个严格 JSON 对象。"
                    ),
                },
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            max_completion_tokens=32768,
            temperature=0.05,
            timeout_seconds=max(self.timeout_seconds, 300),
            stream=True,
        )
        self.last_translation_generation_calls = 1
        try:
            return self.parse_subtitle_translations(content, expected_ids)
        except RuntimeError as contract_error:
            payload["contract_repair"] = {
                "reason": str(contract_error),
                "expected_count": len(expected_ids),
                "expected_ids": expected_ids,
                "instruction": (
                    "Regenerate the complete translation. Return every expected id "
                    "exactly once, with no missing, duplicate, or extra ids."
                ),
            }
        content = self._complete(
            [
                {
                    "role": "system",
                    "content": (
                        "Return one strict JSON object matching the requested schema. "
                        "Preserve every input cue id exactly once."
                    ),
                },
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            max_completion_tokens=32768,
            temperature=0.05,
            timeout_seconds=max(self.timeout_seconds, 300),
            stream=True,
        )
        self.last_translation_generation_calls = 2
        try:
            return self.parse_subtitle_translations(content, expected_ids)
        except RuntimeError as exc:
            raise RuntimeError(
                "MiniMax subtitle translation failed its id contract after one repair: "
                f"{exc}"
            ) from exc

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
                parsed = json.loads(strip_thinking(content))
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
                    parsed = json.loads(strip_thinking(content))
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
        batch_size = 48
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
                    parsed = json.loads(strip_thinking(content))
                    values = (
                        parsed.get("boundaries")
                        if isinstance(parsed, dict)
                        else None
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
                            raise ValueError(
                                "semantic boundary batch produced a sentence "
                                "longer than 12 cues"
                            )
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
                        if attempt == 0:
                            raise ValueError(
                                "semantic boundary marked continuation after "
                                "an explicitly completed source sentence"
                            )
                        decisions = self._adjudicate_boundary_conflicts(
                            terminal_conflicts,
                            global_plan=global_plan,
                            target_locale=target_locale,
                        )
                        generation_calls += 1
                        self.last_translation_generation_calls = (
                            generation_calls
                        )
                        for item in values:
                            cue_id = int(item["id"])
                            if cue_id in decisions:
                                item["continues_previous"] = decisions[cue_id]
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
        parsed = json.loads(strip_thinking(content))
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
        payload = {
            "task": (
                "根据全局语义规划翻译 core_cues。context_before 和 "
                "context_after 只用于理解承接关系，不得出现在 translations 中。"
            ),
            "target_locale": target_locale,
            "global_plan": global_plan,
            "context_before": context_before,
            "core_cues": core_cues,
            "context_after": context_after,
            "contract": {
                "expected_ids": expected_ids,
                "rules": [
                    "每个 expected id 恰好返回一次。",
                    "不得返回重叠上下文的 id。",
                    "不得遗漏、重复、增加、合并、拆分或重编号。",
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
            parsed = json.loads(strip_thinking(content))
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
    ) -> str:
        if not self.api_key:
            raise RuntimeError("MINIMAX_API_KEY is not configured")
        payload = {
            "model": self.model,
            "messages": messages,
            "reasoning_split": False,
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
        if sys.platform == "win32" and shutil.which("curl.exe"):
            return self._curl_stream_transport(
                endpoint, headers, payload, timeout
            )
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
            if sys.platform == "win32" and shutil.which("curl.exe"):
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
