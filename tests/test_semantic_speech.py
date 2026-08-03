from __future__ import annotations

import json

import pytest

from transfer_hub.adapters.minimax import MiniMaxTransientError
from transfer_hub.dubbing.contracts import SubtitleCue
from transfer_hub.dubbing.semantic_speech import (
    FrozenMasterSemanticSpeechPlanner,
    MiniMaxSemanticSpeechPlanner,
    build_reference_sentences_from_model_boundaries,
    build_semantic_speech_tokens,
)


class _SemanticPlannerMiniMax:
    model = "MiniMax-M3"
    timeout_seconds = 300

    def __init__(self, end_token_ids: list[int]) -> None:
        self.end_token_ids = end_token_ids
        self.calls = 0

    def generate_json_candidate(self, **_kwargs):
        self.calls += 1
        self.last_request = _kwargs
        return {"end_token_ids": self.end_token_ids}, "raw"


def test_minimax_semantic_plan_owns_the_only_spoken_boundaries(tmp_path) -> None:
    source = [SubtitleCue(1, 0, 8_000, "actual position. Here is the view.")]
    master = [SubtitleCue(1, 0, 8_000, "相对于其真实位置。下面是模拟画面。")]
    first = len("相对于其真实位置。")
    minimax = _SemanticPlannerMiniMax([first, len(master[0].text)])
    planner = MiniMaxSemanticSpeechPlanner(minimax)

    result = planner.plan(source, master, tmp_path)

    assert minimax.calls == 1
    assert minimax.last_request["timeout_seconds"] == 600.0
    assert minimax.last_request["max_completion_tokens"] == 16_384
    assert minimax.last_request["reasoning_split"] is True
    assert result["end_token_ids"] == [first, len(master[0].text)]
    assert [item["text"] for item in result["units"]] == [
        "相对于其真实位置。",
        "下面是模拟画面。",
    ]
    stored = json.loads(
        (tmp_path / "semantic_speech_plan.json").read_text(encoding="utf-8")
    )
    assert stored == result


def test_minimax_semantic_plan_reuses_only_matching_frozen_text(tmp_path) -> None:
    source = [SubtitleCue(1, 0, 4_000, "A complete sentence.")]
    master = [SubtitleCue(1, 0, 4_000, "一个完整句子。")]
    minimax = _SemanticPlannerMiniMax([len(master[0].text)])
    planner = MiniMaxSemanticSpeechPlanner(minimax)

    first = planner.plan(source, master, tmp_path)
    second = planner.plan(source, master, tmp_path)

    assert first == second
    assert minimax.calls == 1


def test_normal_video_uses_one_global_request_and_records_runtime(
    tmp_path,
) -> None:
    source = [
        SubtitleCue(index, index * 1_000, (index + 1) * 1_000, "context")
        for index in range(1, 41)
    ]
    master = [
        SubtitleCue(
            index,
            index * 1_000,
            (index + 1) * 1_000,
            "一段完整字幕。",
        )
        for index in range(1, 41)
    ]
    cue_length = len(master[0].text)
    minimax = _SemanticPlannerMiniMax(
        [cue_length * index for index in range(1, 41)]
    )

    result = MiniMaxSemanticSpeechPlanner(minimax).plan(
        source,
        master,
        tmp_path,
    )

    request = json.loads(minimax.last_request["prompt"])
    assert minimax.calls == 1
    assert "current_window" not in request
    assert result["planning_mode"] == "single-global-request"
    assert result["generation_attempts"] == 1
    assert result["elapsed_seconds"] >= 0


def test_boundary_compiler_removes_word_internal_model_cut(tmp_path) -> None:
    text = "我们只观察到完整运动的一部分。"
    source = [SubtitleCue(1, 0, 6_000, "We observe only part of it.")]
    master = [SubtitleCue(1, 0, 6_000, text)]
    unsafe_boundary = len("我们只观")
    minimax = _SemanticPlannerMiniMax([unsafe_boundary, len(text)])

    result = MiniMaxSemanticSpeechPlanner(minimax).plan(
        source,
        master,
        tmp_path,
    )

    assert result["end_token_ids"] == [len(text)]
    assert result["units"][0]["text"] == text
    assert result["boundary_compiler"]["unsafe_boundaries_removed"] == [
        unsafe_boundary
    ]
    assert result["semantic_boundaries_owned_by_model"] is False


def test_frozen_master_planner_is_local_and_rejoins_cross_cue_word(
    tmp_path,
) -> None:
    source = [
        SubtitleCue(1, 0, 2_000, "we only ob-"),
        SubtitleCue(2, 2_000, 4_000, "serve part of the motion."),
    ]
    master = [
        SubtitleCue(1, 0, 2_000, "我们只观"),
        SubtitleCue(2, 2_000, 4_000, "测到完整运动的一部分。"),
    ]

    result = FrozenMasterSemanticSpeechPlanner().plan(
        source,
        master,
        tmp_path,
    )
    sentences = build_reference_sentences_from_model_boundaries(
        source,
        master,
        result["end_token_ids"],
    )

    assert result["generation_attempts"] == 0
    assert result["planning_mode"] == "frozen-master-safe-compiler"
    assert result["elapsed_seconds"] < 1
    assert result["boundary_compiler"][
        "word_internal_boundaries_allowed"
    ] is False
    assert len(sentences) == 1
    assert sentences[0].display_text == "我们只观测到完整运动的一部分。"


def test_semantic_plan_repairs_repeated_oversized_model_unit(tmp_path) -> None:
    text = "这是第一部分，需要保持完整；这是第二部分，也必须完整。"
    source = [SubtitleCue(1, 0, 14_560, "One deliberately long sentence.")]
    master = [SubtitleCue(1, 0, 14_560, text)]
    minimax = _SemanticPlannerMiniMax([len(text)])
    planner = MiniMaxSemanticSpeechPlanner(minimax, max_attempts=2)

    result = planner.plan(source, master, tmp_path)

    assert minimax.calls == 1
    assert result["capacity_repair"] is True
    assert result["semantic_boundaries_owned_by_model"] is False
    assert result["boundary_compiler"]["capacity_boundaries_inserted"]
    assert "".join(item["text"] for item in result["units"]) == text
    assert max(
        item["end_ms"] - item["start_ms"] for item in result["units"]
    ) <= 12_000


def test_single_character_caption_does_not_claim_long_display_lifetime() -> None:
    tokens = build_semantic_speech_tokens(
        [SubtitleCue(1, 0, 14_560, "啊")]
    )

    assert len(tokens) == 1
    assert tokens[0].start_ms == 0
    assert tokens[0].end_ms == 12_000


def test_windowed_semantic_plan_makes_capacity_safe_progress_after_model_failure(
    tmp_path,
) -> None:
    class _OversizedWindowMiniMax:
        model = "MiniMax-M3"
        timeout_seconds = 300

        def __init__(self) -> None:
            self.calls = 0

        def generate_json_candidate(self, **kwargs):
            self.calls += 1
            request = json.loads(kwargs["prompt"])
            last = request["current_window"][-1]
            return {
                "boundaries": [
                    {
                        "cue_id": last["cue_id"],
                        "end_offset": last["end_offset"],
                    }
                ]
            }, "raw"

    text = "一段必须按容量安全推进的冻结文本，" * 12
    source = [SubtitleCue(1, 0, 60_000, "Long source context.")]
    master = [SubtitleCue(1, 0, 60_000, text)]
    minimax = _OversizedWindowMiniMax()
    planner = MiniMaxSemanticSpeechPlanner(
        minimax,
        max_attempts=2,
        global_max_characters=180,
    )

    result = planner.plan(source, master, tmp_path)

    assert result["capacity_repair"] is True
    assert result["capacity_repair_count"] >= 1
    assert "".join(item["text"] for item in result["units"]) == text
    assert max(
        item["end_ms"] - item["start_ms"] for item in result["units"]
    ) <= 12_000


def test_windowed_semantic_plan_resumes_from_durable_checkpoint(tmp_path) -> None:
    class _WindowMiniMax:
        model = "MiniMax-M3"
        timeout_seconds = 300

        def __init__(self, fail_on_call: int | None = None) -> None:
            self.fail_on_call = fail_on_call
            self.calls = 0

        def generate_json_candidate(self, **kwargs):
            self.calls += 1
            if self.calls == self.fail_on_call:
                raise MiniMaxTransientError("temporary empty stream")
            request = json.loads(kwargs["prompt"])
            window = request["current_window"]
            start = int(window[0]["start_offset"])
            end = int(window[-1]["end_offset"])
            offsets = list(range(start + 59, end, 60)) + [end]
            return {
                "boundaries": [
                    {"cue_id": 1, "end_offset": offset}
                    for offset in offsets
                ]
            }, "raw"

    source = [SubtitleCue(1, 0, 30_000, "a" * 200)]
    master = [
        SubtitleCue(
            1,
            0,
            30_000,
            ("中" * 59 + "。") * 3 + "中" * 20,
        )
    ]
    first = _WindowMiniMax(fail_on_call=2)

    with pytest.raises(MiniMaxTransientError):
        MiniMaxSemanticSpeechPlanner(
            first,
            global_max_characters=180,
        ).plan(source, master, tmp_path)

    checkpoint = json.loads(
        (tmp_path / "semantic_speech_plan.progress.json").read_text(
            encoding="utf-8"
        )
    )
    assert checkpoint["completed_token_count"] == 180

    resumed = _WindowMiniMax()
    result = MiniMaxSemanticSpeechPlanner(
        resumed,
        global_max_characters=180,
    ).plan(
        source,
        master,
        tmp_path,
    )

    assert resumed.calls == 1
    assert result["end_token_ids"][-1] == 200


def test_windowed_semantic_plan_retries_truncated_length_response(
    tmp_path,
) -> None:
    class _LengthThenSuccessMiniMax:
        model = "MiniMax-M3"
        timeout_seconds = 300

        def __init__(self) -> None:
            self.calls = 0
            self.max_completion_tokens = []

        def generate_json_candidate(self, **kwargs):
            self.calls += 1
            self.max_completion_tokens.append(
                kwargs["max_completion_tokens"]
            )
            if self.calls == 1:
                raise RuntimeError(
                    "MiniMax stream terminated without completing the "
                    "response (finish_reason=length)"
                )
            request = json.loads(kwargs["prompt"])
            window = request["current_window"]
            start = int(window[0]["start_offset"])
            end = int(window[-1]["end_offset"])
            offsets = list(range(start + 59, end, 60)) + [end]
            return {
                "boundaries": [
                    {"cue_id": 1, "end_offset": offset}
                    for offset in offsets
                ]
            }, "raw"

    source = [SubtitleCue(1, 0, 30_000, "a" * 200)]
    master = [
        SubtitleCue(
            1,
            0,
            30_000,
            ("中" * 59 + "。") * 3 + "中" * 20,
        )
    ]
    minimax = _LengthThenSuccessMiniMax()

    result = MiniMaxSemanticSpeechPlanner(
        minimax,
        global_max_characters=180,
    ).plan(source, master, tmp_path)

    assert minimax.calls == 3
    assert minimax.max_completion_tokens == [16_384, 16_384, 16_384]
    assert result["generation_attempts"] == 3
    assert result["end_token_ids"][-1] == 200


def test_minimax_semantic_units_are_converted_to_mechanical_boundaries(tmp_path) -> None:
    class _TextUnitMiniMax(_SemanticPlannerMiniMax):
        def generate_json_candidate(self, **kwargs):
            self.calls += 1
            self.last_request = kwargs
            return {"units": ["完整语义。", "下一完整语义。"]}, "raw"

    source = [SubtitleCue(1, 0, 6000, "Complete thought. Next thought.")]
    master = [SubtitleCue(1, 0, 6000, "完整语义。下一完整语义。")]
    minimax = _TextUnitMiniMax([])

    result = MiniMaxSemanticSpeechPlanner(minimax).plan(
        source, master, tmp_path
    )

    assert result["end_token_ids"] == [5, len(master[0].text)]
    assert [unit["text"] for unit in result["units"]] == [
        "完整语义。",
        "下一完整语义。",
    ]


def test_minimax_semantic_window_retries_multiple_invalid_boundaries(tmp_path) -> None:
    class _InvalidThenValidMiniMax(_SemanticPlannerMiniMax):
        def generate_json_candidate(self, **kwargs):
            self.calls += 1
            self.last_request = kwargs
            request = json.loads(kwargs["prompt"])
            window = request["current_window"]
            if self.calls < 3:
                return {
                    "boundaries": [
                        {
                            "cue_id": window[-1]["cue_id"],
                            "end_offset": window[-1]["end_offset"] + 1,
                        }
                    ]
                }, "raw"
            start = int(window[0]["start_offset"])
            end = int(window[-1]["end_offset"])
            offsets = list(range(start + 59, end, 60)) + [end]
            return {
                "boundaries": [
                    {
                        "cue_id": window[-1]["cue_id"],
                        "end_offset": offset,
                    }
                    for offset in offsets
                ]
            }, "raw"

    source = [SubtitleCue(1, 0, 20_000, "A complete thought." * 10)]
    master = [
        SubtitleCue(
            1,
            0,
            20_000,
            ("a" * 59 + ".") * 3 + "a" * 20,
        )
    ]
    minimax = _InvalidThenValidMiniMax([])

    result = MiniMaxSemanticSpeechPlanner(
        minimax,
        max_attempts=3,
        global_max_characters=180,
    ).plan(source, master, tmp_path)

    assert minimax.calls == 4
    assert result["generation_attempts"] == 4
    assert result["end_token_ids"][-1] == 200
    prompt = json.loads(minimax.last_request["prompt"])
    assert "character_tokens" not in prompt


def test_minimax_cue_offsets_are_converted_to_mechanical_boundaries(tmp_path) -> None:
    class _OffsetMiniMax(_SemanticPlannerMiniMax):
        def generate_json_candidate(self, **kwargs):
            self.calls += 1
            self.last_request = kwargs
            return {
                "boundaries": [
                    {"cue_id": 1, "end_offset": 5},
                    {"cue_id": 1, "end_offset": 12},
                ]
            }, "raw"

    source = [SubtitleCue(1, 0, 6000, "Complete thought. Next thought.")]
    master = [SubtitleCue(1, 0, 6000, "完整语义。下一完整语义。")]

    result = MiniMaxSemanticSpeechPlanner(_OffsetMiniMax([])).plan(
        source, master, tmp_path
    )

    assert result["end_token_ids"] == [5, len(master[0].text)]
    prompt = json.loads(
        (tmp_path / "semantic_speech_plan.json").read_text(encoding="utf-8")
    )
    assert prompt["units"][0]["text"] == "完整语义。"


def test_semantic_units_merge_incomplete_fragments_into_whole_sentences() -> None:
    source = [
        SubtitleCue(
            138,
            369_039,
            376_160,
            "exploding, its remains inevitably",
        ),
        SubtitleCue(
            139,
            371_680,
            378_960,
            "collapse entirely, forming a black hole.",
        ),
    ]
    master = [
        SubtitleCue(138, 369_039, 376_160, "它的残余必然会"),
        SubtitleCue(139, 371_680, 378_960, "彻底坍缩，形成一个黑洞。"),
    ]
    tokens = build_semantic_speech_tokens(master)
    first_end = len("它的残余必然会彻底")

    sentences = build_reference_sentences_from_model_boundaries(
        source,
        master,
        [tokens[first_end - 1].token_id, tokens[-1].token_id],
    )

    assert len(sentences) == 1
    assert sentences[0].display_text == "它的残余必然会彻底坍缩，形成一个黑洞。"
    assert sentences[0].source_text == (
        "exploding, its remains inevitably "
        "collapse entirely, forming a black hole."
    )
    assert sentences[0].continues_previous is False


def test_semantic_units_after_sentence_final_punctuation_do_not_continue() -> None:
    source = [
        SubtitleCue(1, 0, 4_000, "A complete sentence."),
        SubtitleCue(2, 4_000, 8_000, "Another sentence."),
    ]
    master = [
        SubtitleCue(1, 0, 4_000, "一个完整句子。"),
        SubtitleCue(2, 4_000, 8_000, "另一个句子。"),
    ]
    tokens = build_semantic_speech_tokens(master)
    first_end = len("一个完整句子。")

    sentences = build_reference_sentences_from_model_boundaries(
        source,
        master,
        [tokens[first_end - 1].token_id, tokens[-1].token_id],
    )

    assert sentences[0].continues_previous is False
    assert sentences[1].continues_previous is False


def test_semantic_units_after_long_timeline_gap_do_not_continue() -> None:
    source = [
        SubtitleCue(1, 0, 1_000, "An incomplete fragment"),
        SubtitleCue(2, 6_000, 7_000, "The next thought."),
    ]
    master = [
        SubtitleCue(1, 0, 1_000, "a" * 40),
        SubtitleCue(2, 6_000, 7_000, "b" * 39 + "."),
    ]
    tokens = build_semantic_speech_tokens(master)

    sentences = build_reference_sentences_from_model_boundaries(
        source,
        master,
        [40, tokens[-1].token_id],
        max_continuation_gap_ms=1_200,
    )

    assert len(sentences) == 2
    assert sentences[1].start_ms - sentences[0].end_ms == 5_000
    assert sentences[1].continues_previous is False


def test_semantic_units_treat_event_annotation_after_sentence_end_as_final() -> None:
    source = [
        SubtitleCue(1, 0, 6_000, "The distortion grows. [music]"),
        SubtitleCue(2, 6_000, 10_000, "Finally, we..."),
    ]
    master = [
        SubtitleCue(1, 0, 6_000, "畸变随之加剧。[音乐]"),
        SubtitleCue(2, 6_000, 10_000, "最后，我们……"),
    ]
    tokens = build_semantic_speech_tokens(master)
    first_end = len("畸变随之加剧。")

    sentences = build_reference_sentences_from_model_boundaries(
        source,
        master,
        [tokens[first_end - 1].token_id, tokens[-1].token_id],
    )

    assert sentences[0].display_text == "畸变随之加剧。"
    assert sentences[1].display_text == "[音乐]最后，我们……"
    assert sentences[1].continues_previous is False


def test_semantic_merge_respects_timeline_capacity_limit() -> None:
    source = [
        SubtitleCue(
            1,
            0,
            20_000,
            "An incomplete fragment here.",
        ),
        SubtitleCue(
            2,
            0,
            20_000,
            "The rest of the sentence follows.",
        ),
    ]
    master = [
        SubtitleCue(1, 0, 20_000, "这是一句未完的碎句"),
        SubtitleCue(
            2,
            0,
            20_000,
            "后面是超长时间轴上限的完整句子内容。",
        ),
    ]
    tokens = build_semantic_speech_tokens(master)
    first_end = len("这是一句未完的碎句")

    sentences = build_reference_sentences_from_model_boundaries(
        source,
        master,
        [tokens[first_end - 1].token_id, tokens[-1].token_id],
    )

    assert len(sentences) == 2
    assert sentences[0].display_text == "这是一句未完的碎句"
    assert sentences[1].display_text == (
        "后面是超长时间轴上限的完整句子内容。"
    )
