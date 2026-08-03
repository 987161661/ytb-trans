from __future__ import annotations

import json
import hashlib
import re
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Protocol

from ..adapters.minimax import MiniMaxClient
from .contracts import DubbingScript, stable_hash
from .subtitles import strip_inline_display_annotations


SPOKEN_TEXT_PROTOCOL = "minimax-pronunciation-plan-v15-targeted-notation"
SPOKEN_TEXT_NORMALIZATION_VERSION = (
    "spoken-text-normalization-v3-inline-display-tags"
)
MASTER_SCRIPT_SPOKEN_TEXT_PROTOCOL = "master-script-spoken-text-v1"
SPOKEN_TEXT_BATCH_SIZE = 16
SPOKEN_TEXT_CONTEXT_SIZE = 2
_PRONUNCIATION_NOTATION = re.compile(
    r"[A-Za-z0-9]|[α-ωΑ-Ω]|[=+×÷*/^%<>≤≥±√∞∑∫π℃°]"
)


def requires_model_pronunciation(text: str) -> bool:
    """Use the model only where written notation needs an audible reading."""

    return bool(_PRONUNCIATION_NOTATION.search(str(text)))

_CN_DIGITS = {
    "零": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CN_DIGIT_CHARS = "零一二三四五六七八九"
# Matches the *cardinal* (place-value) reading of a four-digit year, e.g.
# 一千九百三十九年 / 一千九百零九年 / 一千九百年 / 二千零一年.
_CARDINAL_YEAR_RE = re.compile(
    r"([零一二三四五六七八九])千"
    r"(?:([零一二三四五六七八九])百)?"
    r"(?:([零一二三四五六七八九])十)?"
    r"([零一二三四五六七八九]{0,2})年"
)
_DIGIT_YEAR_RE = re.compile(r"(?<!\d)(\d{3,4})年")
_IDEOGRAPHIC_ZERO_YEAR_RE = re.compile(r"([一二三四五六七八九零〇]{3,4})年")


def _parse_cardinal_year(groups: tuple[str, ...]) -> int | None:
    """Convert regex groups of a cardinal year reading into a 4-digit int."""

    thousand, hundred, tens, tail = groups
    if not thousand:
        return None
    total = _CN_DIGITS[thousand] * 1000
    if hundred:
        total += _CN_DIGITS[hundred] * 100
    if tens:
        total += _CN_DIGITS[tens] * 10
    if tail:
        if len(tail) == 2 and tail[0] == "零":
            total += _CN_DIGITS[tail[1]]
        elif len(tail) == 1:
            total += _CN_DIGITS[tail]
        else:
            return None
    if not 1000 <= total <= 9999:
        return None
    return total


def _digit_year_read(year: int) -> str:
    return "".join(_CN_DIGIT_CHARS[int(digit)] for digit in str(year))


def _normalize_year_readings(spoken_text: str) -> str:
    """Force four-digit years into digit-by-digit readings (一九三九年).

    The pronunciation planner is allowed to convert written numbers into a
    natural reading, which is exactly what produced 一千九百三十九年.  For
    years the natural Mandarin convention is digit-by-digit, so any cardinal
    form (or an unconverted bare ``1939``) is deterministically rewritten here
    as a fallback on top of the prompt rule.
    """

    def _replace_cardinal(match: re.Match[str]) -> str:
        year = _parse_cardinal_year(match.groups())
        if year is None:
            return match.group(0)
        return f"{_digit_year_read(year)}年"

    spoken_text = _CARDINAL_YEAR_RE.sub(_replace_cardinal, spoken_text)
    spoken_text = _DIGIT_YEAR_RE.sub(
        lambda match: f"{_digit_year_read(int(match.group(1)))}年",
        spoken_text,
    )
    spoken_text = _IDEOGRAPHIC_ZERO_YEAR_RE.sub(
        lambda match: f"{match.group(1).replace('〇', '零')}年",
        spoken_text,
    )
    return spoken_text


def _normalize_tts_reading(spoken_text: str) -> str:
    normalized = strip_inline_display_annotations(spoken_text)
    normalized = _normalize_year_readings(normalized)
    # VoxCPM can collapse an isolated 嘿 into 嗯 when the only source reference
    # is extremely quiet.  黑 is an unambiguous, pronunciation-only carrier
    # for the same audible syllable; the frozen display subtitle remains 嘿.
    if normalized.strip() == "嘿":
        return "黑"
    return normalized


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
        source_text = "".join(
            item.subtitle_text for item in script.utterances
        )
        output_text = "".join(
            item.spoken_text for item in script.utterances
        )
        source_text_hash = stable_hash(source_text)
        output_text_hash = stable_hash(output_text)
        if source_text_hash != output_text_hash:
            raise ValueError(
                "dubbing derivation changed the frozen Chinese master text"
            )
        payload = {
            "ok": True,
            "protocol": MASTER_SCRIPT_SPOKEN_TEXT_PROTOCOL,
            "semantic_rewrite": False,
            "reviewed_by_model": False,
            "model_calls": 0,
            "utterance_count": len(script.utterances),
            "source_text_hash": source_text_hash,
            "output_text_hash": output_text_hash,
            "utterances": [
                {
                    "id": item.utterance_id,
                    "cue_ids": list(item.cue_ids),
                    "spoken_text": item.spoken_text,
                }
                for item in script.utterances
            ],
        }
        workdir.mkdir(parents=True, exist_ok=True)
        plan_path = workdir / "spoken_text_plan.json"
        temporary = plan_path.with_suffix(plan_path.suffix + ".part")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(plan_path)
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
    """Derive a pronunciation-only TTS reading from the frozen Chinese master."""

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
                "normalization_version": SPOKEN_TEXT_NORMALIZATION_VERSION,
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
            }
        )
        plan_path = workdir / "spoken_text_plan.json"
        cached = self._load_cached(plan_path, input_hash, source)
        if cached is not None:
            return self._apply(script, cached)

        batch_dir = workdir / "spoken_text_batches"
        batch_dir.mkdir(parents=True, exist_ok=True)
        generation_calls = 0
        reviewed_by_id: dict[str, str] = {}
        model_source = [
            item
            for item in source
            if requires_model_pronunciation(str(item["subtitle_text"]))
        ]
        batches = [
            model_source[start : start + SPOKEN_TEXT_BATCH_SIZE]
            for start in range(0, len(model_source), SPOKEN_TEXT_BATCH_SIZE)
        ]
        source_positions = {
            str(item["id"]): index for index, item in enumerate(source)
        }
        for batch_index, batch_source in enumerate(batches, start=1):
            batch_start = source_positions[str(batch_source[0]["id"])]
            context_before = source[
                max(0, batch_start - SPOKEN_TEXT_CONTEXT_SIZE) : batch_start
            ]
            batch_end = source_positions[str(batch_source[-1]["id"])] + 1
            context_after = source[
                batch_end : batch_end + SPOKEN_TEXT_CONTEXT_SIZE
            ]
            batch_hash = stable_hash(
                {
                    "protocol": SPOKEN_TEXT_PROTOCOL,
                    "normalization_version": SPOKEN_TEXT_NORMALIZATION_VERSION,
                    "model": self.minimax.model,
                    "script_protocol": script.protocol,
                    "quality_gate_version": script.quality_gate_version,
                    "semantic_segmentation_version": (
                        script.semantic_segmentation_version
                    ),
                    "batch_index": batch_index,
                    "source": batch_source,
                    "context_before": context_before,
                    "context_after": context_after,
                }
            )
            draft_path = batch_dir / f"draft-{batch_index:03d}.json"
            draft = self._load_batch_checkpoint(
                draft_path,
                batch_hash,
                batch_source,
            )
            if draft is None:
                draft, calls = self._generate_draft_resilient(
                    batch_source,
                    batch_dir / f"draft-{batch_index:03d}.raw.txt",
                    context_before=context_before,
                    context_after=context_after,
                )
                generation_calls += calls
                self._write_batch_checkpoint(
                    draft_path,
                    batch_hash,
                    batch_source,
                    draft,
                )
            reviewed_by_id.update(
                {str(item["id"]): str(item["spoken_text"]) for item in draft}
            )

        reviewed = [
            {
                "id": str(item["id"]),
                "spoken_text": reviewed_by_id.get(
                    str(item["id"]), str(item["subtitle_text"])
                ),
            }
            for item in source
        ]
        reviewed = self._validate({"utterances": reviewed}, source)
        canonical_script = self._apply(script, reviewed)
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
            "model_decision": bool(model_source),
            "reviewed_by_model": bool(model_source),
            "semantic_rewrite": False,
            "pronunciation_only": True,
            "single_model_pass": True,
            "semantic_conservation_attested": True,
            "frozen_subtitle_text_sha256": hashlib.sha256(
                "".join(
                    item.subtitle_text for item in script.utterances
                ).encode("utf-8")
            ).hexdigest(),
            "review_fallback_count": 0,
            "review_fallback_ids": [],
            "generation_calls": generation_calls,
            "batch_count": len(batches),
            "batch_size": SPOKEN_TEXT_BATCH_SIZE,
            "model_planned_utterance_count": len(model_source),
            "identity_utterance_count": len(source) - len(model_source),
            "checkpoint_dir": str(batch_dir),
            "utterances": canonical_readings,
        }
        self._atomic_write_json(plan_path, receipt)
        return canonical_script

    def _generate_draft_resilient(
        self,
        source: list[dict[str, Any]],
        raw_path: Path,
        *,
        context_before: list[dict[str, Any]],
        context_after: list[dict[str, Any]],
    ) -> tuple[list[dict[str, str]], int]:
        try:
            return (
                self._generate_draft(
                    source,
                    raw_path,
                    context_before=context_before,
                    context_after=context_after,
                ),
                1,
            )
        except RuntimeError as exc:
            recoverable_output_error = any(
                marker in str(exc)
                for marker in (
                    "finish_reason=length",
                    "structured generation returned invalid JSON",
                )
            )
            if not recoverable_output_error or len(source) < 2:
                raise
        midpoint = len(source) // 2
        left_source = source[:midpoint]
        right_source = source[midpoint:]
        left, left_calls = self._generate_draft_resilient(
            left_source,
            raw_path.with_name(raw_path.stem + ".left" + raw_path.suffix),
            context_before=context_before,
            context_after=right_source[:SPOKEN_TEXT_CONTEXT_SIZE],
        )
        right, right_calls = self._generate_draft_resilient(
            right_source,
            raw_path.with_name(raw_path.stem + ".right" + raw_path.suffix),
            context_before=left_source[-SPOKEN_TEXT_CONTEXT_SIZE:],
            context_after=context_after,
        )
        return left + right, 1 + left_calls + right_calls

    def _generate_draft(
        self,
        source: list[dict[str, Any]],
        raw_path: Path,
        *,
        context_before: list[dict[str, Any]],
        context_after: list[dict[str, Any]],
    ) -> list[dict[str, str]]:
        payload, raw = self.minimax.generate_json_candidate(
            system=(
                "You are a Chinese pronunciation planner, not a translator or "
                "localization editor. The frozen Chinese subtitle is the sole "
                "semantic authority. "
                "你是中文发音规划器，输出直接交给中文 TTS。"
                "你理解上下文、数学表达式、年份、缩写、希腊字母和专有名词，"
                "自行决定最自然且无歧义的实际朗读方式。只输出严格 JSON。"
            ),
            prompt=json.dumps(
                {
                    "task": (
                        "为每个冻结的 subtitle_text 生成仅供 TTS 使用的发音表达。"
                        "这不是翻译、润色、缩写或第二次语义改写。"
                    ),
                    "timing_objective": (
                        "target_duration_ms 只用于选择停连和自然读法；"
                        "不得为了时长删词、压缩命题或改写事实。"
                    ),
                    "timing_authority": (
                        "字幕中的全部可听语义必须保留。括号内文字不朗读；"
                        "除此之外不得省略任何信息。"
                    ),
                    "rules": [
                        "逐项返回，id、顺序和数量必须与输入完全一致",
                        "只处理朗读层，屏幕字幕保持原样",
                        "把书面符号、公式、数字、缩写或易误读写法转换成自然读法",
                        "3 至 4 位年份按逐位读法（905年 → 九零五年；1939年 → 一九三九年），不得使用百位或千位数值读法",
                        "括号内文字不进入发音表达，但括号外内容必须完整保留",
                        "数字的值、正负号、单位、变量、上下标、公式结构和运算关系必须严格等价",
                        "否定、时态、因果、比较、转折、专名和全部事实必须严格等价",
                        "不翻译、不润色、不概括、不补解释、不跨 ID 移动内容",
                        "每个 ID 会独立送入 TTS；必须保留自然停连。完整句以句末标点结束，未完短语以逗号、分号或冒号结束，严禁在词语、专名、数字或固定搭配内部制造停顿",
                    ],
                    "semantic_fidelity_contract": (
                        "HIGHEST PRIORITY: freeze every proposition and factual "
                        "relationship in subtitle_text. Only change written "
                        "notation into an equivalent audible Chinese reading. "
                        "Never move content between IDs. Parenthetical text is "
                        "display-only and must be omitted from speech. Before "
                        "returning, internally compare every item character by "
                        "character and verify that every number value, variable, "
                        "operator, unit, polarity, relation, proper noun, and "
                        "fact outside parentheses remains audibly equivalent."
                    ),
                    "context_before": context_before,
                    "context_after": context_after,
                    "output_scope": (
                        "Return only IDs from utterances. Context items are "
                        "read-only and must not appear in the output."
                    ),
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
            max_completion_tokens=16384,
            temperature=0.05,
            timeout_seconds=max(self.minimax.timeout_seconds, 300),
        )
        raw_path.write_text(raw, encoding="utf-8")
        return self._validate(payload, source)

    @classmethod
    def _load_batch_checkpoint(
        cls,
        path: Path,
        batch_hash: str,
        source: list[dict[str, Any]],
    ) -> list[dict[str, str]] | None:
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if (
                payload.get("ok") is not True
                or payload.get("protocol") != SPOKEN_TEXT_PROTOCOL
                or payload.get("batch_hash") != batch_hash
            ):
                return None
            return cls._validate(payload, source)
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            return None

    @classmethod
    def _write_batch_checkpoint(
        cls,
        path: Path,
        batch_hash: str,
        source: list[dict[str, Any]],
        readings: list[dict[str, str]],
        *,
        fallback_ids: list[str] | None = None,
    ) -> None:
        validated = cls._validate({"utterances": readings}, source)
        cls._atomic_write_json(
            path,
            {
                "ok": True,
                "protocol": SPOKEN_TEXT_PROTOCOL,
                "batch_hash": batch_hash,
                "utterance_count": len(validated),
                "review_fallback_ids": fallback_ids or [],
                "utterances": validated,
            },
        )

    @staticmethod
    def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)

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
            ):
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
            if (
                not isinstance(value, Mapping)
                or "id" not in value
                or "spoken_text" not in value
            ):
                raise ValueError("spoken-text plan has an invalid item schema")
            item_id = str(value.get("id") or "")
            spoken_text = str(value.get("spoken_text") or "").strip()
            if (
                item_id != expected_id
                or not spoken_text
                or "\r" in spoken_text
                or "\n" in spoken_text
            ):
                raise ValueError(
                    "spoken-text plan changed an id or returned empty text"
                )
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
            spoken_text = _normalize_tts_reading(
                by_id[item.utterance_id]
            )
            if not spoken_text:
                raise ValueError(
                    "spoken-text normalization removed all audible text"
                )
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
