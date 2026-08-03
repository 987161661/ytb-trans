from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from .contracts import SubtitleCue, stable_hash


# Bump this internal module version whenever semantic boundary behavior or its
# output contract changes. Quality modules keep an exact expected version and
# will block until their rules are reviewed and released against the new plan.
SEMANTIC_SEGMENTATION_MODULE_VERSION = "1.0.0"
SEMANTIC_SPEECH_PLAN_PROTOCOL = (
    "semantic-speech-plan-v7-frozen-master-sentence-boundaries"
)
SEMANTIC_SPEECH_MAX_UNIT_CHARACTERS = 72
SEMANTIC_SPEECH_MAX_UNIT_TIMELINE_MS = 12_000
SEMANTIC_SPEECH_MERGED_MAX_UNIT_TIMELINE_MS = 16_000
SEMANTIC_SPEECH_MAX_ATTEMPTS = 2
SEMANTIC_SPEECH_MIN_TIMEOUT_SECONDS = 600.0
SEMANTIC_SPEECH_MAX_COMPLETION_TOKENS = 16_384
SEMANTIC_SPEECH_GLOBAL_MAX_CHARACTERS = 8_000
SEMANTIC_SPEECH_WINDOW_CHARACTERS = 180
SEMANTIC_SPEECH_MAX_CONTINUATION_GAP_MS = 1_200
SEMANTIC_SPEECH_BOUNDARY_COMPILER = "safe-cue-or-punctuation-v2"

_SAFE_BOUNDARY_PUNCTUATION = frozenset(
    "，。！？；：、,.!?;:…—-)]}）】》」』”’\n\r\t "
)

SENTENCE_FINAL_PUNCTUATION = frozenset("。！？!?.")
_CLOSING_BRACKETS = frozenset("」』\"'）)】〕》〉")
_TRAILING_EVENT_ANNOTATION_RE = re.compile(
    r"(?:\[[^\]]*\]|（[^）]*）|\([^)]*\))\s*$"
)


def _is_sentence_final(text: str) -> bool:
    """Return True when *text* ends at a complete sentence boundary.

    Trailing closing quotes/brackets are skipped before checking the final
    punctuation, so ``"……。"`` and ``（……。）`` are sentence final while
    ``"……"`` and ``[音乐]`` are treated as incomplete (the next unit
    continues).  Ellipsis is intentionally *not* sentence final because an
    interrupted or trailing thought reads more naturally when the following
    unit stays tightly connected.
    """

    stripped = _TRAILING_EVENT_ANNOTATION_RE.sub("", text).rstrip()
    if not stripped:
        return True
    cursor = len(stripped) - 1
    while cursor >= 0 and stripped[cursor] in _CLOSING_BRACKETS:
        cursor -= 1
    if cursor < 0:
        return True
    return stripped[cursor] in SENTENCE_FINAL_PUNCTUATION


def is_sentence_final(text: str) -> bool:
    """Public sentence-boundary predicate shared by speech compilation gates."""

    return _is_sentence_final(text)


class SemanticSpeechMiniMax(Protocol):
    model: str
    timeout_seconds: float

    def generate_json_candidate(self, **kwargs: Any) -> tuple[dict[str, Any], str]: ...


class SemanticSpeechPlanner(Protocol):
    def plan(
        self,
        source_cues: Sequence[SubtitleCue],
        master_cues: Sequence[SubtitleCue],
        workdir: Path,
    ) -> Mapping[str, Any]: ...


@dataclass(frozen=True)
class SemanticSpeechToken:
    token_id: int
    cue_id: int
    cue_offset: int
    text: str
    start_ms: int
    end_ms: int


def build_semantic_speech_tokens(
    master_cues: Sequence[SubtitleCue],
) -> list[SemanticSpeechToken]:
    """Give every frozen master-script character a stable timeline token."""

    ordered = sorted(master_cues, key=lambda cue: (cue.start_ms, cue.index))
    tokens: list[SemanticSpeechToken] = []
    for cue in ordered:
        if not cue.text:
            raise ValueError("semantic speech plan contains an empty cue")
        duration_ms = cue.end_ms - cue.start_ms
        if duration_ms <= 0:
            raise ValueError("semantic speech plan contains an invalid cue time")
        length = len(cue.text)
        # Some auto-caption tracks keep a one-character interjection on screen
        # across a long silence (for example, “啊” for 14.56 seconds). That
        # display lifetime is not a 14.56-second spoken unit. Bound only the
        # tokenized speech span; the frozen subtitle cue itself is untouched.
        speech_duration_ms = min(
            duration_ms,
            length * SEMANTIC_SPEECH_MAX_UNIT_TIMELINE_MS,
        )
        for offset, character in enumerate(cue.text):
            tokens.append(
                SemanticSpeechToken(
                    token_id=len(tokens) + 1,
                    cue_id=cue.index,
                    cue_offset=offset,
                    text=character,
                    start_ms=cue.start_ms
                    + round(speech_duration_ms * offset / length),
                    end_ms=cue.start_ms
                    + round(speech_duration_ms * (offset + 1) / length),
                )
            )
    if not tokens:
        raise ValueError("semantic speech plan contains no text")
    return tokens


def build_reference_sentences_from_model_boundaries(
    source_cues: Sequence[SubtitleCue],
    master_cues: Sequence[SubtitleCue],
    end_token_ids: Sequence[int],
    *,
    max_continuation_gap_ms: int = SEMANTIC_SPEECH_MAX_CONTINUATION_GAP_MS,
):
    """Compile model-selected semantic boundaries without adding new ones.

    MiniMax owns every semantic choice, including boundaries inside a subtitle
    cue.  This compiler checks only ordering and exact frozen-text coverage.
    """

    # Imported lazily so voxcpm.py can use this compiler without a module cycle.
    from .voxcpm import ReferenceSentence

    source_by_id = {cue.index: cue for cue in source_cues}
    master_by_id = {cue.index: cue for cue in master_cues}
    if set(source_by_id) != set(master_by_id):
        raise ValueError("semantic speech source/master cue IDs differ")
    tokens = build_semantic_speech_tokens(master_cues)
    normalized = [int(token_id) for token_id in end_token_ids]
    if (
        not normalized
        or normalized != sorted(set(normalized))
        or normalized[-1] != tokens[-1].token_id
        or normalized[0] <= 0
        or normalized[-1] > len(tokens)
    ):
        raise ValueError(
            "semantic speech boundaries must be ordered, unique, and cover "
            "the final token"
        )

    sentences = []
    start_position = 0
    previous_text: str | None = None
    for unit_index, end_token_id in enumerate(normalized, start=1):
        end_position = end_token_id
        unit_tokens = tokens[start_position:end_position]
        if not unit_tokens:
            raise ValueError("semantic speech plan contains an empty unit")
        cue_ids = tuple(dict.fromkeys(token.cue_id for token in unit_tokens))
        source_text = " ".join(source_by_id[cue_id].text for cue_id in cue_ids)
        display_text = "".join(token.text for token in unit_tokens)
        unit_id = f"semantic-unit-{unit_index:04d}"
        sentences.append(
            ReferenceSentence(
                sentence_id=unit_id,
                semantic_sentence_id=unit_id,
                continues_previous=(
                    previous_text is not None
                    and not _is_sentence_final(previous_text)
                    and unit_tokens[0].start_ms - sentences[-1].end_ms
                    <= max_continuation_gap_ms
                ),
                cue_ids=cue_ids,
                start_ms=unit_tokens[0].start_ms,
                end_ms=unit_tokens[-1].end_ms,
                source_text=source_text,
                display_text=display_text,
                spoken_text=display_text,
            )
        )
        start_position = end_position
        previous_text = display_text
    if start_position != len(tokens):
        raise ValueError("semantic speech plan omitted frozen master text")
    if "".join(item.display_text for item in sentences) != "".join(
        cue.text
        for cue in sorted(
            master_cues, key=lambda cue: (cue.start_ms, cue.index)
        )
    ):
        raise AssertionError("semantic speech compiler changed frozen text")
    return merge_incomplete_semantic_units(
        sentences,
        max_unit_characters=SEMANTIC_SPEECH_MAX_UNIT_CHARACTERS,
        max_unit_timeline_ms=SEMANTIC_SPEECH_MAX_UNIT_TIMELINE_MS,
        max_continuation_gap_ms=max_continuation_gap_ms,
    )


def merge_incomplete_semantic_units(
    sentences: Sequence["ReferenceSentence"],
    *,
    max_unit_characters: int = SEMANTIC_SPEECH_MAX_UNIT_CHARACTERS,
    max_unit_timeline_ms: int = SEMANTIC_SPEECH_MERGED_MAX_UNIT_TIMELINE_MS,
    max_continuation_gap_ms: int = SEMANTIC_SPEECH_MAX_CONTINUATION_GAP_MS,
) -> list["ReferenceSentence"]:
    """Merge incomplete semantic fragments into whole sentences.

    The model owns every *semantic* boundary, but a boundary that ends a unit
    in the middle of a sentence (``…恒星的图像`` / ``…必然会彻底``) makes the
    TTS read a fragment and stop, which is heard as a hard cut.  This compiler
    deterministically glues such fragments until the merged unit ends at a
    sentence-final boundary, without changing a single frozen character.
    Capacity limits are honoured; a fragment that cannot be merged is kept as
    the model produced it (continuity scheduling still tightens its gap).
    """

    from .voxcpm import ReferenceSentence

    merged: list[ReferenceSentence] = []
    buffer: ReferenceSentence | None = None
    for sentence in sentences:
        if buffer is None:
            buffer = sentence
            continue
        if _is_sentence_final(buffer.display_text):
            merged.append(buffer)
            buffer = sentence
            continue
        combined_text = buffer.display_text + sentence.display_text
        next_source = sentence.source_text.strip()
        if next_source and next_source in buffer.source_text:
            combined_source = buffer.source_text
        else:
            combined_source = (
                buffer.source_text + " " + next_source
            ).strip()
        combined_span_ms = sentence.end_ms - buffer.start_ms
        combined_cues = tuple(
            dict.fromkeys(buffer.cue_ids + sentence.cue_ids)
        )
        if (
            len(combined_text) > max_unit_characters
            or combined_span_ms > max_unit_timeline_ms
        ):
            merged.append(buffer)
            buffer = sentence
            continue
        buffer = ReferenceSentence(
            sentence_id=buffer.sentence_id,
            semantic_sentence_id=buffer.semantic_sentence_id,
            continues_previous=buffer.continues_previous,
            cue_ids=combined_cues,
            start_ms=buffer.start_ms,
            end_ms=sentence.end_ms,
            source_text=combined_source,
            display_text=combined_text,
            spoken_text=combined_text,
        )
    if buffer is not None:
        merged.append(buffer)
    for index, sentence in enumerate(merged):
        if index == 0:
            continue
        merged[index] = replace(
            sentence,
            continues_previous=(
                not _is_sentence_final(merged[index - 1].display_text)
                and sentence.start_ms - merged[index - 1].end_ms
                <= max_continuation_gap_ms
            ),
        )
    return merged


class MiniMaxSemanticSpeechPlanner:
    """Let MiniMax propose semantic boundaries, then compile them safely.

    MiniMax owns semantic grouping. Deterministic code freezes text, rejects
    word-internal cuts, and inserts only punctuation or cue-edge boundaries
    when provider capacity requires one.
    """

    def __init__(
        self,
        minimax: SemanticSpeechMiniMax,
        *,
        max_unit_characters: int = SEMANTIC_SPEECH_MAX_UNIT_CHARACTERS,
        max_unit_timeline_ms: int = SEMANTIC_SPEECH_MAX_UNIT_TIMELINE_MS,
        max_attempts: int = SEMANTIC_SPEECH_MAX_ATTEMPTS,
        global_max_characters: int = (
            SEMANTIC_SPEECH_GLOBAL_MAX_CHARACTERS
        ),
    ) -> None:
        if (
            max_unit_characters < 1
            or max_unit_timeline_ms < 1
            or global_max_characters < 1
        ):
            raise ValueError("semantic speech capacity limits must be positive")
        if max_attempts < 1:
            raise ValueError("semantic speech max_attempts must be positive")
        self.minimax = minimax
        self.max_unit_characters = max_unit_characters
        self.max_unit_timeline_ms = max_unit_timeline_ms
        self.max_attempts = max_attempts
        self.global_max_characters = global_max_characters

    def plan(
        self,
        source_cues: Sequence[SubtitleCue],
        master_cues: Sequence[SubtitleCue],
        workdir: Path,
    ) -> dict[str, Any]:
        ordered_source = sorted(source_cues, key=lambda cue: (cue.start_ms, cue.index))
        ordered_master = sorted(master_cues, key=lambda cue: (cue.start_ms, cue.index))
        if [cue.index for cue in ordered_source] != [cue.index for cue in ordered_master]:
            raise ValueError("semantic speech source/master cue IDs differ")
        tokens = build_semantic_speech_tokens(ordered_master)
        frozen_text = "".join(cue.text for cue in ordered_master)
        input_payload = {
            "protocol": SEMANTIC_SPEECH_PLAN_PROTOCOL,
            "model": self.minimax.model,
            "planning": {
                "global_max_characters": (
                    self.global_max_characters
                ),
                "max_attempts": self.max_attempts,
                "boundary_compiler": SEMANTIC_SPEECH_BOUNDARY_COMPILER,
            },
            "capacity": {
                "max_unit_characters": self.max_unit_characters,
                "max_unit_timeline_ms": self.max_unit_timeline_ms,
            },
            "source_cues": [self._cue_payload(cue) for cue in ordered_source],
            "master_cues": [self._cue_payload(cue) for cue in ordered_master],
            "frozen_text": frozen_text,
        }
        input_hash = stable_hash(input_payload)
        plan_path = workdir / "semantic_speech_plan.json"
        cached = self._load_cached(plan_path, input_hash, frozen_text, tokens)
        if cached is not None:
            return cached
        planning_started = time.monotonic()

        request = {
            "task": (
                "把冻结的中文全文划分为自然、完整、连贯的配音语义单元。"
                "你拥有全部语义边界的决定权，也可以在任一字幕 cue 内划分。"
                "每个单元会独立送入 TTS；严禁在词语、专名、数字或固定搭配内部断开。"
                "必须优先在句末或自然短语停顿处收束单元。"
            ),
            "source_context": [self._cue_payload(cue) for cue in ordered_source],
            "frozen_chinese": [
                {
                    "cue_id": cue.index,
                    "start_ms": cue.start_ms,
                    "end_ms": cue.end_ms,
                    "character_count": len(cue.text),
                    "text": cue.text,
                }
                for cue in ordered_master
            ],
            "mechanical_capacity": {
                "max_unit_characters": self.max_unit_characters,
                "max_unit_timeline_ms": self.max_unit_timeline_ms,
            },
            "boundary_contract": {
                "allowed": (
                    "Prefer an existing cue boundary. A boundary inside one "
                    "cue is allowed only immediately after punctuation."
                ),
                "forbidden": (
                    "Never split a word, proper noun, number, formula, fixed "
                    "phrase, or two adjacent Chinese characters inside one cue."
                ),
                "continuity": (
                    "If a natural sentence crosses subtitle cues, keep the "
                    "fragments in one semantic unit when capacity permits."
                ),
            },
            "output": {
                "boundaries": [
                    {
                        "cue_id": "整数：该语义单元最后一个字所在的 cue",
                        "end_offset": (
                            "整数：该字在该 cue 的 text 中从 1 开始的字符位置"
                        ),
                    }
                ]
            },
        }
        if len(frozen_text) > self.global_max_characters:
            result = self._plan_windowed(
                request=request,
                source_cues=ordered_source,
                master_cues=ordered_master,
                tokens=tokens,
                input_payload=input_payload,
                input_hash=input_hash,
                frozen_text=frozen_text,
                progress_path=workdir / "semantic_speech_plan.progress.json",
                planning_started=planning_started,
            )
            self._atomic_write_json(plan_path, result)
            return result
        last_error = ""
        for attempt in range(1, self.max_attempts + 1):
            prompt_payload = dict(request)
            if last_error:
                prompt_payload["previous_result_error"] = last_error
                prompt_payload["instruction"] = (
                    "重新独立规划全部边界；只修正结构或容量问题，冻结文字不可改动。"
                )
            generator = getattr(
                self.minimax,
                "generate_json_value_candidate",
                self.minimax.generate_json_candidate,
            )
            candidate, _raw = generator(
                system=(
                    "你是中文配音导演。根据全文意义和听感直接决定所有配音语义"
                    "单元。字幕 cue 不是语义边界。无需深度分析或解释，只输出严格 JSON。"
                ),
                prompt=json.dumps(prompt_payload, ensure_ascii=False),
                max_completion_tokens=SEMANTIC_SPEECH_MAX_COMPLETION_TOKENS,
                temperature=0.2,
                timeout_seconds=max(
                    self.minimax.timeout_seconds,
                    SEMANTIC_SPEECH_MIN_TIMEOUT_SECONDS,
                ),
                reasoning_split=True,
            )
            if isinstance(candidate, list):
                key = "units" if all(isinstance(item, str) for item in candidate) else "end_token_ids"
                candidate = {key: candidate}
            try:
                if "boundaries" in candidate:
                    proposed_boundaries = self._boundaries_from_cue_offsets(
                        candidate.get("boundaries"),
                        tokens,
                    )
                elif "units" in candidate:
                    proposed_boundaries = self._boundaries_from_units(
                        candidate.get("units"),
                        frozen_text,
                    )
                else:
                    proposed_boundaries = self._validate_boundary_ids(
                        candidate,
                        tokens,
                    )
                end_token_ids, compiler = self._compile_model_boundaries(
                    tokens,
                    proposed_boundaries,
                )
            except (TypeError, ValueError) as exc:
                last_error = str(exc)
                continue
            units = self._compile_units(tokens, end_token_ids)
            result = {
                "ok": True,
                "protocol": SEMANTIC_SPEECH_PLAN_PROTOCOL,
                "model": self.minimax.model,
                "input_hash": input_hash,
                "frozen_text_sha256": stable_hash({"text": frozen_text}),
                "model_decision": True,
                "semantic_boundaries_owned_by_model": not bool(
                    compiler["unsafe_boundaries_removed"]
                    or compiler["capacity_boundaries_inserted"]
                ),
                "generation_attempts": attempt,
                "planning_mode": "single-global-request",
                "input_character_count": len(frozen_text),
                "elapsed_seconds": round(
                    time.monotonic() - planning_started,
                    3,
                ),
                "boundary_compiler": compiler,
                "capacity_repair": bool(
                    compiler["capacity_boundaries_inserted"]
                ),
                "capacity_repair_count": len(
                    compiler["capacity_boundaries_inserted"]
                ),
                "capacity": input_payload["capacity"],
                "end_token_ids": end_token_ids,
                "units": units,
            }
            self._atomic_write_json(plan_path, result)
            return result
        raise RuntimeError(
            "MiniMax global semantic boundary plan failed after "
            f"{self.max_attempts} bounded attempts: {last_error}"
        )

    def _plan_windowed(
        self,
        *,
        request: Mapping[str, Any],
        source_cues: Sequence[SubtitleCue],
        master_cues: Sequence[SubtitleCue],
        tokens: Sequence[SemanticSpeechToken],
        input_payload: Mapping[str, Any],
        input_hash: str,
        frozen_text: str,
        progress_path: Path,
        planning_started: float,
    ) -> dict[str, Any]:
        """Obtain model-owned boundaries in bounded contextual windows.

        Window size is solely a transport budget.  The model decides the
        terminal boundary it can safely commit inside every window, including
        whether that boundary falls within a cue.
        """

        source_by_id = {cue.index: cue for cue in source_cues}
        master_by_id = {cue.index: cue for cue in master_cues}
        all_boundaries: list[int] = []
        cursor = 0
        generation_attempts = 0
        capacity_repair_count = 0
        frozen_text_sha256 = stable_hash({"text": frozen_text})
        if progress_path.is_file():
            try:
                checkpoint = json.loads(progress_path.read_text(encoding="utf-8"))
                restored = [int(value) for value in checkpoint.get("end_token_ids") or []]
                if (
                    checkpoint.get("ok") is True
                    and checkpoint.get("protocol") == SEMANTIC_SPEECH_PLAN_PROTOCOL
                    and checkpoint.get("input_hash") == input_hash
                    and checkpoint.get("frozen_text_sha256") == frozen_text_sha256
                    and restored == sorted(set(restored))
                    and restored
                    and restored[-1] < len(tokens)
                ):
                    self._validate_prefix_capacity(tokens, 0, restored)
                    all_boundaries = restored
                    cursor = restored[-1]
                    generation_attempts = int(checkpoint.get("generation_attempts") or 0)
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                all_boundaries = []
                cursor = 0
                generation_attempts = 0
        while cursor < len(tokens):
            window_end = min(
                len(tokens), cursor + SEMANTIC_SPEECH_WINDOW_CHARACTERS
            )
            window_tokens = tokens[cursor:window_end]
            cue_ids = list(dict.fromkeys(token.cue_id for token in window_tokens))
            context_ids = cue_ids + [
                cue.index
                for cue in master_cues
                if cue.index not in cue_ids
                and cue.start_ms >= master_by_id[cue_ids[-1]].start_ms
            ][:2]
            window_cues = []
            for cue_id in cue_ids:
                cue_tokens = [token for token in window_tokens if token.cue_id == cue_id]
                window_cues.append(
                    {
                        "cue_id": cue_id,
                        "start_offset": cue_tokens[0].cue_offset + 1,
                        "end_offset": cue_tokens[-1].cue_offset + 1,
                        "text": "".join(token.text for token in cue_tokens),
                    }
                )
            window_request = {
                "task": request["task"],
                "window_contract": (
                    "只规划 current_window 内从第一个未提交字符开始的文本。"
                    "你决定本窗口可安全提交的最后一个自然语义边界；"
                    "每个单元会独立送入 TTS，严禁在词语、专名、数字或"
                    "固定搭配内部断开；"
                    "不得输出窗口之外的边界，也不得省略或改写文字。"
                ),
                "source_context": [
                    self._cue_payload(source_by_id[cue_id])
                    for cue_id in context_ids
                ],
                "current_window": window_cues,
                "lookahead_cues": [
                    self._cue_payload(master_by_id[cue_id])
                    for cue_id in context_ids[len(cue_ids) :]
                ],
                "mechanical_capacity": request["mechanical_capacity"],
                "output": request["output"],
            }
            last_error = ""
            accepted: list[int] | None = None
            for _attempt in range(self.max_attempts):
                prompt_payload = dict(window_request)
                if last_error:
                    prompt_payload["previous_result_error"] = last_error
                generator = getattr(
                    self.minimax,
                    "generate_json_value_candidate",
                    self.minimax.generate_json_candidate,
                )
                generation_attempts += 1
                try:
                    candidate, _raw = generator(
                        system=(
                            "你是中文配音导演。语义边界只由你决定。"
                            "无需深度分析或解释，只输出严格 JSON。"
                        ),
                        prompt=json.dumps(prompt_payload, ensure_ascii=False),
                        max_completion_tokens=(
                            SEMANTIC_SPEECH_MAX_COMPLETION_TOKENS
                        ),
                        temperature=0.2,
                        timeout_seconds=max(
                            self.minimax.timeout_seconds,
                            SEMANTIC_SPEECH_MIN_TIMEOUT_SECONDS,
                        ),
                        reasoning_split=True,
                    )
                except RuntimeError as exc:
                    if "finish_reason=length" not in str(exc):
                        raise
                    last_error = str(exc)
                    continue
                if isinstance(candidate, list):
                    candidate = {"boundaries": candidate}
                try:
                    boundaries = self._boundaries_from_cue_offsets(
                        candidate.get("boundaries"),
                        tokens,
                        require_final_token=False,
                    )
                    if (
                        not boundaries
                        or boundaries[0] <= cursor
                        or boundaries[-1] > window_end
                    ):
                        raise ValueError(
                            "window boundaries must advance and stay inside the window"
                        )
                    self._validate_prefix_capacity(
                        tokens,
                        cursor,
                        boundaries,
                    )
                    accepted = boundaries
                    break
                except (AttributeError, TypeError, ValueError) as exc:
                    last_error = str(exc)
            if accepted is None:
                accepted = self._capacity_safe_boundaries(
                    tokens,
                    start=cursor,
                    limit=window_end,
                )
                capacity_repair_count += 1
            all_boundaries.extend(accepted)
            cursor = accepted[-1]
            self._atomic_write_json(
                progress_path,
                {
                    "ok": True,
                    "protocol": SEMANTIC_SPEECH_PLAN_PROTOCOL,
                    "model": self.minimax.model,
                    "input_hash": input_hash,
                    "frozen_text_sha256": frozen_text_sha256,
                    "generation_attempts": generation_attempts,
                    "capacity_repair_count": capacity_repair_count,
                    "planning_mode": "model-owned-windowed-checkpoint",
                    "completed_token_count": cursor,
                    "total_token_count": len(tokens),
                    "end_token_ids": all_boundaries,
                },
            )
        compiled_boundaries, compiler = self._compile_model_boundaries(
            tokens,
            all_boundaries,
        )
        units = self._compile_units(tokens, compiled_boundaries)
        inserted_count = len(compiler["capacity_boundaries_inserted"])
        return {
            "ok": True,
            "protocol": SEMANTIC_SPEECH_PLAN_PROTOCOL,
            "model": self.minimax.model,
            "input_hash": input_hash,
            "frozen_text_sha256": frozen_text_sha256,
            "model_decision": True,
            "semantic_boundaries_owned_by_model": (
                capacity_repair_count == 0
                and not compiler["unsafe_boundaries_removed"]
                and inserted_count == 0
            ),
            "generation_attempts": generation_attempts,
            "planning_mode": "model-owned-windowed",
            "input_character_count": len(frozen_text),
            "elapsed_seconds": round(
                time.monotonic() - planning_started,
                3,
            ),
            "boundary_compiler": compiler,
            "capacity_repair": (
                capacity_repair_count > 0 or inserted_count > 0
            ),
            "capacity_repair_count": (
                capacity_repair_count + inserted_count
            ),
            "capacity": input_payload["capacity"],
            "end_token_ids": compiled_boundaries,
            "units": units,
        }

    def _capacity_safe_boundaries(
        self,
        tokens: Sequence[SemanticSpeechToken],
        *,
        start: int = 0,
        limit: int | None = None,
    ) -> list[int]:
        """Insert mechanical boundaries only after model capacity failure.

        Frozen text and ordering stay untouched. Sentence punctuation is
        preferred, then softer punctuation or an existing cue edge, with a
        hard character boundary used only as the final safe option.
        """

        stop = len(tokens) if limit is None else min(int(limit), len(tokens))
        cursor = max(int(start), 0)
        boundaries: list[int] = []
        sentence_ends = frozenset("。！？!?．.")
        soft_ends = frozenset("，、；：,;:")
        while cursor < stop:
            hard_end = cursor
            upper = min(stop, cursor + self.max_unit_characters)
            for position in range(cursor + 1, upper + 1):
                unit_tokens = tokens[cursor:position]
                timeline_ms = (
                    unit_tokens[-1].end_ms - unit_tokens[0].start_ms
                )
                if timeline_ms > self.max_unit_timeline_ms:
                    break
                hard_end = position
            if hard_end <= cursor:
                raise ValueError(
                    "one semantic speech token exceeds provider capacity"
                )
            sentence_candidates = [
                position
                for position in range(cursor + 1, hard_end + 1)
                if tokens[position - 1].text in sentence_ends
            ]
            soft_candidates = [
                position
                for position in range(cursor + 1, hard_end + 1)
                if tokens[position - 1].text in soft_ends
            ]
            cue_candidates = [
                position
                for position in range(cursor + 1, hard_end)
                if tokens[position - 1].cue_id != tokens[position].cue_id
            ]
            boundary = (
                sentence_candidates[-1]
                if sentence_candidates
                else (
                    soft_candidates[-1]
                    if soft_candidates
                    else (
                        cue_candidates[-1]
                        if cue_candidates
                        else hard_end
                    )
                )
            )
            boundaries.append(boundary)
            cursor = boundary
        return boundaries

    def _validate_prefix_capacity(
        self,
        tokens: Sequence[SemanticSpeechToken],
        cursor: int,
        boundaries: Sequence[int],
    ) -> None:
        start = cursor
        for boundary in boundaries:
            unit_tokens = tokens[start:boundary]
            if not unit_tokens:
                raise ValueError("semantic speech plan contains an empty unit")
            if len(unit_tokens) > self.max_unit_characters:
                raise ValueError("unit exceeds provider character capacity")
            if (
                unit_tokens[-1].end_ms - unit_tokens[0].start_ms
                > self.max_unit_timeline_ms
            ):
                raise ValueError("unit exceeds provider timeline capacity")
            start = boundary

    @staticmethod
    def _boundaries_from_units(
        raw_units: Any,
        frozen_text: str,
    ) -> list[int]:
        if (
            not isinstance(raw_units, list)
            or not raw_units
            or any(not isinstance(item, str) or not item for item in raw_units)
        ):
            raise TypeError("units must be a non-empty array of non-empty strings")
        if "".join(raw_units) != frozen_text:
            raise ValueError(
                "semantic speech units must reproduce frozen text exactly"
            )
        boundaries: list[int] = []
        cursor = 0
        for unit in raw_units:
            cursor += len(unit)
            boundaries.append(cursor)
        return boundaries

    @staticmethod
    def _boundaries_from_cue_offsets(
        raw_boundaries: Any,
        tokens: Sequence[SemanticSpeechToken],
        *,
        require_final_token: bool = True,
    ) -> list[int]:
        if not isinstance(raw_boundaries, list) or not raw_boundaries:
            raise TypeError("boundaries must be a non-empty JSON array")
        lookup = {
            (token.cue_id, token.cue_offset + 1): token.token_id
            for token in tokens
        }
        result: list[int] = []
        for boundary in raw_boundaries:
            if not isinstance(boundary, Mapping):
                raise TypeError("every boundary must be an object")
            cue_id = boundary.get("cue_id")
            end_offset = boundary.get("end_offset")
            if (
                isinstance(cue_id, bool)
                or not isinstance(cue_id, int)
                or isinstance(end_offset, bool)
                or not isinstance(end_offset, int)
            ):
                raise TypeError("boundary cue_id and end_offset must be integers")
            token_id = lookup.get((cue_id, end_offset))
            if token_id is None:
                raise ValueError("boundary points outside frozen cue text")
            result.append(token_id)
        if result != sorted(set(result)) or (
            require_final_token and result[-1] != tokens[-1].token_id
        ):
            raise ValueError(
                "boundaries must be ordered, unique, and cover the final token"
            )
        return result

    @staticmethod
    def _cue_payload(cue: SubtitleCue) -> dict[str, Any]:
        return {
            "id": cue.index,
            "start_ms": cue.start_ms,
            "end_ms": cue.end_ms,
            "text": cue.text,
        }

    def _validate_boundary_ids(
        self,
        candidate: Mapping[str, Any],
        tokens: Sequence[SemanticSpeechToken],
    ) -> list[int]:
        raw_boundaries = candidate.get("end_token_ids")
        if not isinstance(raw_boundaries, list) or not raw_boundaries:
            raise ValueError("end_token_ids must be a non-empty JSON array")
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in raw_boundaries
        ):
            raise TypeError("every end_token_id must be an integer")
        boundaries = list(raw_boundaries)
        if boundaries != sorted(set(boundaries)):
            raise ValueError(
                "end_token_ids must be strictly increasing and unique"
            )
        if boundaries[-1] != tokens[-1].token_id:
            raise ValueError(
                "the final boundary must cover the final frozen token"
            )
        if boundaries[0] < 1 or boundaries[-1] > len(tokens):
            raise ValueError("semantic boundary is outside frozen text")
        return boundaries

    @staticmethod
    def _is_safe_boundary(
        tokens: Sequence[SemanticSpeechToken],
        boundary: int,
    ) -> bool:
        if boundary >= len(tokens):
            return True
        if boundary <= 0:
            return False
        left = tokens[boundary - 1]
        right = tokens[boundary]
        if left.cue_id != right.cue_id:
            # Auto captions can split a single mixed-language term across
            # cues (for example ``M`` / ``理论`` or ``AI`` / ``模型``).  A cue
            # edge is not a safe TTS edge when either touching character is an
            # ASCII word character and neither side carries punctuation.
            # Keeping the term atomic prevents a fresh acoustic start in the
            # middle of its pronunciation even when the subtitle cues have a
            # long display gap.
            if (
                left.text not in _SAFE_BOUNDARY_PUNCTUATION
                and right.text not in _SAFE_BOUNDARY_PUNCTUATION
                and (
                    (left.text.isascii() and left.text.isalnum())
                    or (right.text.isascii() and right.text.isalnum())
                )
            ):
                return False
            return True
        return left.text in _SAFE_BOUNDARY_PUNCTUATION

    def _fits_capacity(
        self,
        tokens: Sequence[SemanticSpeechToken],
        start: int,
        boundary: int,
    ) -> bool:
        unit_tokens = tokens[start:boundary]
        return bool(
            unit_tokens
            and len(unit_tokens) <= self.max_unit_characters
            and (
                unit_tokens[-1].end_ms - unit_tokens[0].start_ms
                <= self.max_unit_timeline_ms
            )
        )

    def _compile_model_boundaries(
        self,
        tokens: Sequence[SemanticSpeechToken],
        proposed_boundaries: Sequence[int],
    ) -> tuple[list[int], dict[str, Any]]:
        """Compile model choices into safe, capacity-bounded boundaries.

        Text and ordering are immutable.  A model boundary inside a cue is
        accepted only after punctuation; otherwise it is removed so the two
        fragments remain one spoken unit.  Mechanical capacity boundaries may
        be inserted only at punctuation or an existing cue edge.
        """

        proposed = list(proposed_boundaries)
        if not proposed or proposed != sorted(set(proposed)):
            raise ValueError("model boundaries must be ordered and unique")
        if proposed[-1] != len(tokens):
            raise ValueError("model boundaries must cover all frozen text")
        unsafe_removed = [
            boundary
            for boundary in proposed[:-1]
            if not self._is_safe_boundary(tokens, boundary)
        ]
        filtered = [
            boundary
            for boundary in proposed
            if self._is_safe_boundary(tokens, boundary)
        ]
        compiled: list[int] = []
        inserted: list[int] = []
        cursor = 0
        for target in filtered:
            while not self._fits_capacity(tokens, cursor, target):
                upper = min(
                    target,
                    cursor + self.max_unit_characters,
                )
                candidates = [
                    boundary
                    for boundary in range(cursor + 1, upper + 1)
                    if self._is_safe_boundary(tokens, boundary)
                    and self._fits_capacity(tokens, cursor, boundary)
                ]
                if not candidates:
                    raise ValueError(
                        "no safe punctuation or cue-edge boundary fits "
                        "provider capacity"
                    )
                boundary = candidates[-1]
                compiled.append(boundary)
                inserted.append(boundary)
                cursor = boundary
            if target > cursor:
                compiled.append(target)
                cursor = target
        if cursor != len(tokens):
            raise ValueError("compiled boundaries omitted frozen text")
        return compiled, {
            "protocol": SEMANTIC_SPEECH_BOUNDARY_COMPILER,
            "proposed_boundary_count": len(proposed),
            "compiled_boundary_count": len(compiled),
            "unsafe_boundaries_removed": unsafe_removed,
            "capacity_boundaries_inserted": inserted,
            "word_internal_boundaries_allowed": False,
        }

    def _validate_candidate(
        self,
        candidate: Mapping[str, Any],
        tokens: Sequence[SemanticSpeechToken],
    ) -> list[int]:
        boundaries = self._validate_boundary_ids(candidate, tokens)
        self._compile_units(tokens, boundaries)
        return boundaries

    def _compile_units(
        self,
        tokens: Sequence[SemanticSpeechToken],
        boundaries: Sequence[int],
    ) -> list[dict[str, Any]]:
        units: list[dict[str, Any]] = []
        start_position = 0
        for index, boundary in enumerate(boundaries, start=1):
            if boundary <= start_position or boundary > len(tokens):
                raise ValueError("semantic speech boundary is outside frozen text")
            unit_tokens = tokens[start_position:boundary]
            character_count = len(unit_tokens)
            timeline_ms = unit_tokens[-1].end_ms - unit_tokens[0].start_ms
            if character_count > self.max_unit_characters:
                raise ValueError(
                    f"unit {index} exceeds provider character capacity: "
                    f"{character_count}>{self.max_unit_characters}"
                )
            if timeline_ms > self.max_unit_timeline_ms:
                raise ValueError(
                    f"unit {index} exceeds provider timeline capacity: "
                    f"{timeline_ms}>{self.max_unit_timeline_ms}"
                )
            units.append(
                {
                    "id": f"semantic-unit-{index:04d}",
                    "start_token_id": unit_tokens[0].token_id,
                    "end_token_id": unit_tokens[-1].token_id,
                    "start_ms": unit_tokens[0].start_ms,
                    "end_ms": unit_tokens[-1].end_ms,
                    "cue_ids": list(
                        dict.fromkeys(token.cue_id for token in unit_tokens)
                    ),
                    "text": "".join(token.text for token in unit_tokens),
                }
            )
            start_position = boundary
        if start_position != len(tokens):
            raise ValueError("semantic speech plan omitted frozen master text")
        return units

    def _load_cached(
        self,
        path: Path,
        input_hash: str,
        frozen_text: str,
        tokens: Sequence[SemanticSpeechToken],
    ) -> dict[str, Any] | None:
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if (
                not isinstance(payload, dict)
                or payload.get("ok") is not True
                or payload.get("protocol") != SEMANTIC_SPEECH_PLAN_PROTOCOL
                or payload.get("input_hash") != input_hash
                or payload.get("frozen_text_sha256")
                != stable_hash({"text": frozen_text})
                or not isinstance(payload.get("boundary_compiler"), dict)
                or payload["boundary_compiler"].get("protocol")
                != SEMANTIC_SPEECH_BOUNDARY_COMPILER
            ):
                return None
            boundaries = self._validate_candidate(payload, tokens)
            if any(
                not self._is_safe_boundary(tokens, boundary)
                for boundary in boundaries
            ):
                return None
            if payload.get("units") != self._compile_units(tokens, boundaries):
                return None
            return payload
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            return None

    @staticmethod
    def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".part")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)


class FrozenMasterSemanticSpeechPlanner(MiniMaxSemanticSpeechPlanner):
    """Compile complete frozen-script sentences without another LLM call."""

    def __init__(
        self,
        *,
        max_unit_characters: int = SEMANTIC_SPEECH_MAX_UNIT_CHARACTERS,
        max_unit_timeline_ms: int = SEMANTIC_SPEECH_MAX_UNIT_TIMELINE_MS,
    ) -> None:
        if max_unit_characters < 1 or max_unit_timeline_ms < 1:
            raise ValueError("semantic speech capacity limits must be positive")
        self.minimax = None
        self.max_unit_characters = max_unit_characters
        self.max_unit_timeline_ms = max_unit_timeline_ms
        self.max_attempts = 0
        self.global_max_characters = 0

    def plan(
        self,
        source_cues: Sequence[SubtitleCue],
        master_cues: Sequence[SubtitleCue],
        workdir: Path,
    ) -> dict[str, Any]:
        started = time.monotonic()
        ordered_source = sorted(
            source_cues,
            key=lambda cue: (cue.start_ms, cue.index),
        )
        ordered_master = sorted(
            master_cues,
            key=lambda cue: (cue.start_ms, cue.index),
        )
        if [cue.index for cue in ordered_source] != [
            cue.index for cue in ordered_master
        ]:
            raise ValueError("semantic speech source/master cue IDs differ")
        tokens = build_semantic_speech_tokens(ordered_master)
        if not tokens:
            raise ValueError("semantic speech plan has no frozen text")
        frozen_text = "".join(cue.text for cue in ordered_master)
        input_hash = stable_hash(
            {
                "protocol": SEMANTIC_SPEECH_PLAN_PROTOCOL,
                "planner": "frozen-master-sentence-compiler-v2",
                "boundary_compiler": SEMANTIC_SPEECH_BOUNDARY_COMPILER,
                "capacity": {
                    "max_unit_characters": self.max_unit_characters,
                    "max_unit_timeline_ms": self.max_unit_timeline_ms,
                },
                "source_cues": [
                    self._cue_payload(cue) for cue in ordered_source
                ],
                "master_cues": [
                    self._cue_payload(cue) for cue in ordered_master
                ],
            }
        )
        plan_path = workdir / "semantic_speech_plan.json"
        cached = self._load_cached(
            plan_path,
            input_hash,
            frozen_text,
            tokens,
        )
        if cached is not None:
            return cached
        # The full-context translation already owns semantics.  Start only at
        # complete sentence endings instead of treating every subtitle cue as
        # a spoken boundary.  The deterministic compiler may add the latest
        # safe punctuation/cue edge only when the provider capacity requires
        # it; lexical cue edges such as ``M`` / ``理论`` remain indivisible.
        proposed = [
            boundary
            for boundary in range(1, len(tokens) + 1)
            if boundary == len(tokens)
            or tokens[boundary - 1].text in SENTENCE_FINAL_PUNCTUATION
        ]
        compiled, compiler = self._compile_model_boundaries(
            tokens,
            proposed,
        )
        units = self._compile_units(tokens, compiled)
        inserted_count = len(compiler["capacity_boundaries_inserted"])
        result = {
            "ok": True,
            "protocol": SEMANTIC_SPEECH_PLAN_PROTOCOL,
            "model": "none-frozen-master",
            "input_hash": input_hash,
            "frozen_text_sha256": stable_hash({"text": frozen_text}),
            "model_decision": False,
            "semantic_boundaries_owned_by_model": False,
            "generation_attempts": 0,
            "planning_mode": "frozen-master-safe-compiler",
            "input_character_count": len(frozen_text),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "boundary_compiler": compiler,
            "capacity_repair": inserted_count > 0,
            "capacity_repair_count": inserted_count,
            "capacity": {
                "max_unit_characters": self.max_unit_characters,
                "max_unit_timeline_ms": self.max_unit_timeline_ms,
            },
            "end_token_ids": compiled,
            "units": units,
        }
        self._atomic_write_json(plan_path, result)
        return result
