from __future__ import annotations

import json
import re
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
        max_completion_tokens: int = 8192,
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
                "chinese_title 只输出标题主体，不要添加【中译】；该前缀由发布系统统一添加",
                "不得省略来源作者；来源声明由系统另行拼接",
            ],
        }
        last_error: Exception | None = None
        for attempt in range(2):
            user = json.dumps(prompt, ensure_ascii=False)
            if attempt:
                user += "\n上次输出未通过结构校验。只返回一个满足 schema 的 JSON 对象。"
            try:
                content = self._complete(
                    [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    max_completion_tokens=4096 if self.model == "MiniMax-M3" else 2048,
                    temperature=0.1,
                )
                parsed = json.loads(strip_thinking(content))
                validated = validate_candidate_intelligence(
                    normalize_candidate_payload(parsed, facts)
                )
                return constrain_to_available_facts(validated, facts)
            except (ValueError, TypeError, json.JSONDecodeError, RuntimeError) as exc:
                last_error = exc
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
        content_text = ""
        base_resp: dict[str, Any] = {}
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
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if not data or data == "[DONE]":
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
                    delta = choices[0].get("delta")
                    is_delta = isinstance(delta, dict)
                    message = delta if is_delta else choices[0].get("message") or {}
                    content = message.get("content")
                    if isinstance(content, str):
                        if is_delta:
                            content_text += content
                        elif not content_text or content.startswith(content_text):
                            content_text = content
                        elif not content_text.endswith(content):
                            content_text += content
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise MiniMaxTransientError(
                f"MiniMax transient stream error: {type(exc).__name__}: {exc}"
            ) from exc
        if not content_text:
            raise MiniMaxTransientError("MiniMax stream returned no content")
        return {
            "choices": [{"message": {"content": content_text}}],
            "base_resp": base_resp,
        }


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
