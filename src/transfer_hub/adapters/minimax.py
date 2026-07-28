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
        transport: Transport | None = None,
    ):
        self.api_key = api_key.strip()
        self.region = region
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.https_proxy = https_proxy.strip()
        self.endpoint = endpoint_for(region)
        self.stream_endpoint = stream_endpoint_for(region)
        self._uses_default_transport = transport is None
        self.transport = transport or self._http_transport
        self.last_completion_content = ""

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
            "你是知识科普视频的选题与中文编辑智能体。只能依据给定 facts，不能虚构视频内容、"
            "作者立场或实验结论。输出严格 JSON，不要输出 Markdown。"
        )
        prompt = {
            "task": "评估视频与主题的相关性，并生成忠实、克制的中文预加工文案",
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
                "标题与封面不得使用无法证实的绝对化或结果性承诺",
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
        self, cues: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Translate one complete subtitle transcript in one streamed generation."""
        if not cues:
            raise ValueError("subtitle cues are empty")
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
                "translations 数组第 N 个字符串必须对应输入 cues 第 N 项",
                "translations 条数必须与 cues 条数完全一致，不要输出 id 或其他字段",
                "每个字符串只放该时间片应显示的中文，不含序号、时间码或解释",
                "每个字符串必须非空；承接上句的短片段也必须分配对应中文",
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
            "cues": cues,
        }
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
            max_attempts=3,
        )
        return self.parse_subtitle_translations(content, expected_ids)

    def shorten_dubbing_text(
        self, text: str, *, target_ratio: float
    ) -> str:
        """Regenerate one local rewrite only when its output violates the contract."""
        last_error: RuntimeError | None = None
        for _contract_attempt in range(2):
            try:
                return self._shorten_dubbing_text_once(
                    text,
                    target_ratio=target_ratio,
                )
            except MiniMaxTransientError:
                raise
            except RuntimeError as exc:
                last_error = exc
        raise last_error or RuntimeError(
            "MiniMax dubbing rewrite failed structural validation"
        )

    def _shorten_dubbing_text_once(
        self, text: str, *, target_ratio: float
    ) -> str:
        """Shorten one Chinese dubbing chunk without changing its claims."""
        source = " ".join(text.split()).strip()
        if not source:
            raise ValueError("dubbing text is empty")
        ratio = min(0.98, max(0.45, float(target_ratio)))
        target_characters = max(1, round(len(source) * ratio))
        payload = {
            "task": "压缩中文配音文案，使其能在更短时间内自然说完。",
            "source_text": source,
            "target_characters": target_characters,
            "rules": [
                "忠实保留原意，不增加新事实",
                "不得删除或改变数字、专有名词、否定关系和因果关系",
                "优先删除重复修饰、口水词和可省略的句式",
                "使用自然、可朗读的简体中文",
                "只返回严格 JSON，不要 Markdown",
            ],
            "schema": {"text": "shortened Chinese dubbing text"},
        }
        content = self._complete(
            [
                {
                    "role": "system",
                    "content": (
                        "你是知识科普视频的中文配音编辑。"
                        "只做等义压缩，不能改变事实或论证方向。"
                    ),
                },
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            max_completion_tokens=8192,
            temperature=0.05,
            timeout_seconds=max(self.timeout_seconds, 300),
            stream=True,
            max_attempts=8,
        )
        try:
            parsed = json.loads(strip_thinking(content))
        except json.JSONDecodeError as exc:
            raise RuntimeError("MiniMax dubbing rewrite returned invalid JSON") from exc
        rewritten = (
            str(parsed.get("text") or "").strip()
            if isinstance(parsed, dict)
            else ""
        )
        if not rewritten or len(rewritten) >= len(source):
            raise RuntimeError("MiniMax dubbing rewrite did not shorten the text")
        protected = re.findall(r"[A-Za-z][A-Za-z0-9._+-]*|\d+(?:\.\d+)?", source)
        missing = [token for token in protected if token not in rewritten]
        if missing:
            raise RuntimeError(
                "MiniMax dubbing rewrite removed protected terms: "
                + ", ".join(missing[:8])
            )
        return rewritten

    @staticmethod
    def parse_subtitle_translations(
        content: str, expected_ids: list[int]
    ) -> list[dict[str, Any]]:
        cleaned = strip_thinking(content)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "MiniMax subtitle translation returned invalid JSON"
            ) from exc
        if not isinstance(parsed, dict) or set(parsed) != {"translations"}:
            raise RuntimeError(
                "MiniMax subtitle translation has an invalid root schema"
            )
        translations = parsed.get("translations") if isinstance(parsed, dict) else None
        if not isinstance(translations, list):
            raise RuntimeError("MiniMax subtitle translation has no translations array")
        if len(translations) != len(expected_ids):
            raise RuntimeError(
                "MiniMax subtitle translation did not preserve cue count"
            )
        normalized: list[dict[str, Any]] = []
        for cue_id, text_value in zip(expected_ids, translations, strict=True):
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
        max_attempts: int = 2,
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
        for attempt in range(max_attempts):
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
                if attempt + 1 >= max_attempts:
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
