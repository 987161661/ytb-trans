from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from .contracts import SubtitleCue, stable_hash


SEMANTIC_SPEECH_PLAN_PROTOCOL = "minimax-semantic-speech-plan-v3-cue-offsets"
SEMANTIC_SPEECH_MAX_UNIT_CHARACTERS = 72
SEMANTIC_SPEECH_MAX_UNIT_TIMELINE_MS = 12_000
SEMANTIC_SPEECH_MERGED_MAX_UNIT_TIMELINE_MS = 16_000
SEMANTIC_SPEECH_MAX_ATTEMPTS = 2
SEMANTIC_SPEECH_MIN_TIMEOUT_SECONDS = 600.0
SEMANTIC_SPEECH_MAX_COMPLETION_TOKENS = 4_096
SEMANTIC_SPEECH_WINDOW_CHARACTERS = 180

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
        for offset, character in enumerate(cue.text):
            tokens.append(
                SemanticSpeechToken(
                    token_id=len(tokens) + 1,
                    cue_id=cue.index,
                    cue_offset=offset,
                    text=character,
                    start_ms=cue.start_ms + round(duration_ms * offset / length),
                    end_ms=cue.start_ms
                    + round(duration_ms * (offset + 1) / length),
                )
            )
    if not tokens:
        raise ValueError("semantic speech plan contains no text")
    return tokens


def build_reference_sentences_from_model_boundaries(
    source_cues: Sequence[SubtitleCue],
    master_cues: Sequence[SubtitleCue],
    end_token_ids: Sequence[int],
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
        max_unit_timeline_ms=SEMANTIC_SPEECH_MERGED_MAX_UNIT_TIMELINE_MS,
    )


def merge_incomplete_semantic_units(
    sentences: Sequence["ReferenceSentence"],
    *,
    max_unit_characters: int = SEMANTIC_SPEECH_MAX_UNIT_CHARACTERS,
    max_unit_timeline_ms: int = SEMANTIC_SPEECH_MERGED_MAX_UNIT_TIMELINE_MS,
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
            continues_previous=not _is_sentence_final(
                merged[index - 1].display_text
            ),
        )
    return merged


class MiniMaxSemanticSpeechPlanner:
    """Let MiniMax choose every semantic speech boundary.

    The planner never infers a linguistic boundary in code.  Its deterministic
    responsibilities are limited to freezing the text, exposing addressable
    character tokens, checking exact coverage/order and enforcing provider
    capacity limits.
    """

    def __init__(
        self,
        minimax: SemanticSpeechMiniMax,
        *,
        max_unit_characters: int = SEMANTIC_SPEECH_MAX_UNIT_CHARACTERS,
        max_unit_timeline_ms: int = SEMANTIC_SPEECH_MAX_UNIT_TIMELINE_MS,
        max_attempts: int = SEMANTIC_SPEECH_MAX_ATTEMPTS,
    ) -> None:
        if max_unit_characters < 1 or max_unit_timeline_ms < 1:
            raise ValueError("semantic speech capacity limits must be positive")
        if max_attempts < 1:
            raise ValueError("semantic speech max_attempts must be positive")
        self.minimax = minimax
        self.max_unit_characters = max_unit_characters
        self.max_unit_timeline_ms = max_unit_timeline_ms
        self.max_attempts = max_attempts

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

        request = {
            "task": (
                "把冻结的中文全文划分为自然、完整、连贯的配音语义单元。"
                "你拥有全部语义边界的决定权，也可以在任一字幕 cue 内划分。"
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
        if len(frozen_text) > SEMANTIC_SPEECH_WINDOW_CHARACTERS:
            result = self._plan_windowed(
                request=request,
                source_cues=ordered_source,
                master_cues=ordered_master,
                tokens=tokens,
                input_payload=input_payload,
                input_hash=input_hash,
                frozen_text=frozen_text,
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
                    end_token_ids = self._boundaries_from_cue_offsets(
                        candidate.get("boundaries"),
                        tokens,
                    )
                    self._compile_units(tokens, end_token_ids)
                elif "units" in candidate:
                    end_token_ids = self._boundaries_from_units(
                        candidate.get("units"),
                        frozen_text,
                    )
                    self._compile_units(tokens, end_token_ids)
                else:
                    end_token_ids = self._validate_candidate(candidate, tokens)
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
                "semantic_boundaries_owned_by_model": True,
                "generation_attempts": attempt,
                "capacity": input_payload["capacity"],
                "end_token_ids": end_token_ids,
                "units": units,
            }
            self._atomic_write_json(plan_path, result)
            return result
        raise RuntimeError(
            "MiniMax semantic speech plan failed deterministic validation: "
            + last_error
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
                candidate, _raw = generator(
                    system=(
                        "你是中文配音导演。语义边界只由你决定。"
                        "无需深度分析或解释，只输出严格 JSON。"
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
                generation_attempts += 1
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
                raise RuntimeError(
                    "MiniMax semantic speech window failed deterministic "
                    f"validation at token {cursor + 1}: {last_error}"
                )
            all_boundaries.extend(accepted)
            cursor = accepted[-1]
        units = self._compile_units(tokens, all_boundaries)
        return {
            "ok": True,
            "protocol": SEMANTIC_SPEECH_PLAN_PROTOCOL,
            "model": self.minimax.model,
            "input_hash": input_hash,
            "frozen_text_sha256": stable_hash({"text": frozen_text}),
            "model_decision": True,
            "semantic_boundaries_owned_by_model": True,
            "generation_attempts": generation_attempts,
            "planning_mode": "model-owned-windowed",
            "capacity": input_payload["capacity"],
            "end_token_ids": all_boundaries,
            "units": units,
        }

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

    def _validate_candidate(
        self,
        candidate: Mapping[str, Any],
        tokens: Sequence[SemanticSpeechToken],
    ) -> list[int]:
        raw_boundaries = candidate.get("end_token_ids")
        if not isinstance(raw_boundaries, list) or not raw_boundaries:
            raise ValueError("end_token_ids must be a non-empty JSON array")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in raw_boundaries):
            raise TypeError("every end_token_id must be an integer")
        boundaries = list(raw_boundaries)
        if boundaries != sorted(set(boundaries)):
            raise ValueError("end_token_ids must be strictly increasing and unique")
        if boundaries[-1] != tokens[-1].token_id:
            raise ValueError("the final boundary must cover the final frozen token")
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
            ):
                return None
            boundaries = self._validate_candidate(payload, tokens)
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
