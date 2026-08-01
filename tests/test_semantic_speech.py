from __future__ import annotations

import json

from transfer_hub.dubbing.contracts import SubtitleCue
from transfer_hub.dubbing.semantic_speech import (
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
    assert minimax.last_request["max_completion_tokens"] == 4_096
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
