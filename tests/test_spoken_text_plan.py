from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from transfer_hub.dubbing.contracts import (
    SEMANTIC_SEGMENTATION_VERSION,
    DubbingScript,
    DubbingUtterance,
)
from transfer_hub.dubbing.spoken_text import (
    MiniMaxSpeechEquivalenceReviewer,
    MiniMaxSpokenTextPlanner,
    SPOKEN_TEXT_PROTOCOL,
)


@pytest.fixture(autouse=True)
def _english_source_semantic_evidence(tmp_path: Path) -> None:
    comparison = tmp_path.parent / "subtitle-comparison"
    comparison.mkdir(exist_ok=True)
    (comparison / "english_official.en.srt").write_text(
        "1\n00:00:00,000 --> 00:00:02,000\nCanonical English source.\n",
        encoding="utf-8",
    )


class FakeMiniMax:
    model = "MiniMax-M3"
    timeout_seconds = 60

    def __init__(self) -> None:
        self.calls = 0
        self.requests = []

    def generate_json_candidate(self, **kwargs):
        self.calls += 1
        self.requests.append(kwargs)
        payload = {
            "utterances": [
                {
                    "id": "utt-00001",
                    "spoken_text": "比如，x 的立方减三 x 等于零。",
                },
                {
                    "id": "utt-00002",
                    "spoken_text": "普通中文保持原样。",
                },
            ]
        }
        return payload, json.dumps(payload, ensure_ascii=False)


def _utterance(item_id: str, text: str) -> DubbingUtterance:
    return DubbingUtterance(
        utterance_id=item_id,
        cue_ids=(1,),
        speaker_id="speaker_1",
        role="host",
        spoken_text=text,
        subtitle_text=text,
        original_start_ms=0,
        original_end_ms=1000,
        elastic_start_ms=0,
        elastic_end_ms=1000,
        emotion="neutral",
        speech_rate=1.0,
        energy=0.5,
        relative_pitch=0.0,
        pause_ms=0,
        cloud_voice_id="voice",
        local_voice_ref="voice.wav",
        input_hash=f"source-{item_id}",
    )


@pytest.mark.parametrize(
    ("script_changes", "utterance_changes"),
    [
        ({"protocol": "speaker-aware-elastic-dubbing-v3"}, {}),
        ({}, {"input_hash": "resegmented-input"}),
        ({}, {"cue_ids": (7, 8)}),
        ({}, {"speaker_id": "speaker_2"}),
        (
            {},
            {
                "original_start_ms": 1000,
                "original_end_ms": 2000,
                "elastic_start_ms": 1000,
                "elastic_end_ms": 2000,
            },
        ),
    ],
    ids=(
        "script-protocol",
        "utterance-input",
        "cue-membership",
        "speaker",
        "timeline",
    ),
)
def test_spoken_text_cache_is_invalidated_by_frozen_script_semantics(
    tmp_path: Path,
    script_changes: dict,
    utterance_changes: dict,
) -> None:
    minimax = FakeMiniMax()
    planner = MiniMaxSpokenTextPlanner(minimax)  # type: ignore[arg-type]
    script = DubbingScript(
        protocol="speaker-aware-elastic-dubbing-v2",
        quality_gate_version="speech-integrity-gate-v2.3",
        semantic_segmentation_version=SEMANTIC_SEGMENTATION_VERSION,
        source_text_sha256="source",
        source_cue_count=2,
        speaker_limit=4,
        utterances=(
            _utterance("utt-00001", "first subtitle"),
            _utterance("utt-00002", "second subtitle"),
        ),
    )

    planner.plan(script, tmp_path)
    first_receipt = json.loads(
        (tmp_path / "spoken_text_plan.json").read_text(encoding="utf-8")
    )
    changed_first = replace(script.utterances[0], **utterance_changes)
    changed_script = replace(
        script,
        utterances=(changed_first, script.utterances[1]),
        **script_changes,
    )

    planner.plan(changed_script, tmp_path)
    second_receipt = json.loads(
        (tmp_path / "spoken_text_plan.json").read_text(encoding="utf-8")
    )

    assert minimax.calls == 4
    assert second_receipt["input_hash"] != first_receipt["input_hash"]


def test_minimax_decides_spoken_text_and_preserves_subtitle(tmp_path: Path) -> None:
    minimax = FakeMiniMax()
    planner = MiniMaxSpokenTextPlanner(minimax)  # type: ignore[arg-type]
    script = DubbingScript(
        protocol="speaker-aware-elastic-dubbing-v2",
        quality_gate_version="speech-integrity-gate-v2.3",
        semantic_segmentation_version=SEMANTIC_SEGMENTATION_VERSION,
        source_text_sha256="source",
        source_cue_count=2,
        speaker_limit=4,
        utterances=(
            _utterance("utt-00001", "比如 x³-3x=0。"),
            _utterance("utt-00002", "普通中文保持原样。"),
        ),
    )

    planned = planner.plan(script, tmp_path)
    cached = planner.plan(script, tmp_path)

    assert minimax.calls == 2
    assert planned.utterances[0].spoken_text == (
        "比如，x 的立方减三 x 等于零。"
    )
    assert planned.utterances[0].subtitle_text == (
        "比如，x 的立方减三 x 等于零。"
    )
    assert planned.utterances[0].input_hash != script.utterances[0].input_hash
    assert cached == planned
    receipt = json.loads(
        (tmp_path / "spoken_text_plan.json").read_text(encoding="utf-8")
    )
    assert receipt["protocol"] == SPOKEN_TEXT_PROTOCOL
    assert receipt["model_decision"] is True
    assert receipt["reviewed_by_model"] is True
    draft_prompt = json.loads(minimax.requests[0]["prompt"])
    review_prompt = json.loads(minimax.requests[1]["prompt"])
    assert draft_prompt["utterances"][0]["target_duration_ms"] == 1000
    assert "timing_objective" in draft_prompt
    assert review_prompt["pairs"][0]["target_duration_ms"] == 1000
    assert "timing_review" in review_prompt


def test_canonical_script_moves_boundaries_to_complete_sentences() -> None:
    script = DubbingScript(
        protocol="speaker-aware-elastic-dubbing-v2",
        quality_gate_version="speech-integrity-gate-v2.3",
        semantic_segmentation_version=SEMANTIC_SEGMENTATION_VERSION,
        source_text_sha256="source",
        source_cue_count=8,
        speaker_limit=4,
        utterances=(
            _utterance(
                "utt-00001",
                "想象一个数列，它让数学家和科学家着迷了数百年。"
                "这个数列出现在自然、",
            ),
            _utterance(
                "utt-00002",
                "艺术和建筑中。它被用来分析金融市场、设计算法，"
                "也是无数论文和书籍的主题。这就是",
            ),
            _utterance(
                "utt-00003",
                "斐波那契数列。莱昂纳多·斐波那契是意大利数学家。",
            ),
        ),
    )

    canonical = MiniMaxSpokenTextPlanner._canonicalize(script)
    texts = [item.spoken_text for item in canonical.utterances]

    assert len(texts) == 5
    assert texts[:2] == [
        "想象一个数列，它让数学家和科学家着迷了数百年。",
        "这个数列出现在自然、艺术和建筑中。",
    ]
    assert "".join(texts) == "".join(
        item.spoken_text for item in script.utterances
    )
    assert all(
        item.spoken_text == item.subtitle_text
        for item in canonical.utterances
    )
    assert not any(text.endswith("自然、") for text in texts)
    assert not any(text.startswith("艺术和建筑中") for text in texts)
    assert not any(text.endswith("这就是") for text in texts)


def test_spoken_text_review_reuses_draft_for_an_omitted_utterance(
    tmp_path: Path,
) -> None:
    class OmittedReviewItemMiniMax:
        model = "MiniMax-M3"
        timeout_seconds = 60

        def __init__(self) -> None:
            self.calls = 0

        def generate_json_candidate(self, **_kwargs):
            self.calls += 1
            utterances = [
                {"id": "utt-00001", "spoken_text": "审校后的第一句。"},
                {"id": "utt-00002", "spoken_text": "草稿第二句。"},
            ]
            if self.calls == 2:
                utterances = utterances[:1]
            payload = {"utterances": utterances}
            return payload, json.dumps(payload, ensure_ascii=False)

    minimax = OmittedReviewItemMiniMax()
    planner = MiniMaxSpokenTextPlanner(minimax)  # type: ignore[arg-type]
    script = DubbingScript(
        protocol="speaker-aware-elastic-dubbing-v2",
        quality_gate_version="speech-integrity-gate-v2.3",
        semantic_segmentation_version=SEMANTIC_SEGMENTATION_VERSION,
        source_text_sha256="source",
        source_cue_count=2,
        speaker_limit=4,
        utterances=(
            _utterance("utt-00001", "第一句"),
            _utterance("utt-00002", "第二句"),
        ),
    )

    planned = planner.plan(script, tmp_path)

    assert [item.spoken_text for item in planned.utterances] == [
        "审校后的第一句。",
        "草稿第二句。",
    ]
    receipt = json.loads(
        (tmp_path / "spoken_text_plan.json").read_text(encoding="utf-8")
    )
    assert receipt["review_fallback_count"] == 1
    assert receipt["review_fallback_ids"] == ["utt-00002"]


def test_spoken_text_review_cannot_delete_a_complete_source_sentence(
    tmp_path: Path,
) -> None:
    class SentenceDeletingReviewMiniMax:
        model = "MiniMax-M3"
        timeout_seconds = 60

        def __init__(self) -> None:
            self.calls = 0

        def generate_json_candidate(self, **_kwargs):
            self.calls += 1
            spoken_text = (
                "现在去参加AP生物考试吧——愿原力与你们同在！"
                "也祝星战日五月四日快乐！"
            )
            if self.calls == 2:
                spoken_text = (
                    "现在去参加AP生物考试吧——愿原力与你们同在！"
                )
            payload = {
                "utterances": [
                    {"id": "utt-00001", "spoken_text": spoken_text}
                ]
            }
            return payload, json.dumps(payload, ensure_ascii=False)

    minimax = SentenceDeletingReviewMiniMax()
    planner = MiniMaxSpokenTextPlanner(minimax)  # type: ignore[arg-type]
    source_text = (
        "现在去参加AP生物考试吧——愿原力与你们同在！"
        "也祝星战日（五月四日）快乐！"
    )
    script = DubbingScript(
        protocol="speaker-aware-elastic-dubbing-v2",
        quality_gate_version="speech-integrity-gate-v2.3",
        semantic_segmentation_version=SEMANTIC_SEGMENTATION_VERSION,
        source_text_sha256="source",
        source_cue_count=1,
        speaker_limit=4,
        utterances=(_utterance("utt-00001", source_text),),
    )

    planned = planner.plan(script, tmp_path)

    assert "".join(
        item.spoken_text for item in planned.utterances
    ) == source_text
    receipt = json.loads(
        (tmp_path / "spoken_text_plan.json").read_text(encoding="utf-8")
    )
    assert receipt["review_fallback_ids"] == ["utt-00001"]


def test_spoken_text_review_cannot_delete_a_parenthetical_semantic_anchor(
    tmp_path: Path,
) -> None:
    source_text = "也祝星战日（五月四日）快乐！"

    assert (
        MiniMaxSpokenTextPlanner._preserves_complete_source_sentences(
            source_text,
            "也祝星战日快乐！",
        )
        is False
    )


def test_speech_reviewer_retries_one_invalid_structured_response() -> None:
    class RetryMiniMax:
        model = "MiniMax-M3"
        timeout_seconds = 60

        def __init__(self) -> None:
            self.calls = 0

        def generate_json_candidate(self, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("invalid JSON")
            return (
                {
                    "equivalent": True,
                    "reason": "数字与中文数词的读法一致",
                    "canonical_heard_text": "一百个苹果",
                },
                "{}",
            )

    minimax = RetryMiniMax()
    reviewer = MiniMaxSpeechEquivalenceReviewer(  # type: ignore[arg-type]
        minimax
    )

    result = reviewer.review("100个苹果", "一百个苹果", ["一百", "苹果"])

    assert minimax.calls == 2
    assert result["equivalent"] is True
    assert result["model_decision"] is True


def test_speech_reviewer_retries_an_invalid_payload_schema() -> None:
    class InvalidSchemaThenReadyMiniMax:
        model = "MiniMax-M3"
        timeout_seconds = 60

        def __init__(self) -> None:
            self.calls = 0
            self.requests = []

        def generate_json_candidate(self, **kwargs):
            self.calls += 1
            self.requests.append(kwargs)
            if self.calls == 1:
                return {"equivalent": True}, "{}"
            return (
                {
                    "equivalent": True,
                    "reason": "同音识别差异",
                    "canonical_heard_text": "预期文本",
                },
                "{}",
            )

    minimax = InvalidSchemaThenReadyMiniMax()
    reviewer = MiniMaxSpeechEquivalenceReviewer(  # type: ignore[arg-type]
        minimax
    )

    result = reviewer.review("预期文本", "预期文本", ["预期", "文本"])

    assert minimax.calls == 2
    assert result["equivalent"] is True
    assert all(
        request["max_completion_tokens"] >= 8192
        for request in minimax.requests
    )


def test_speech_reviewer_backs_off_through_transient_empty_responses(
    monkeypatch,
) -> None:
    class EmptyThenReadyMiniMax:
        model = "MiniMax-M3"
        timeout_seconds = 60

        def __init__(self) -> None:
            self.calls = 0

        def generate_json_candidate(self, **_kwargs):
            self.calls += 1
            if self.calls < 4:
                raise RuntimeError("MiniMax stream returned no content")
            return (
                {
                    "equivalent": True,
                    "reason": "同音识别差异，不影响可听语义",
                    "canonical_heard_text": "我猜是穷人",
                },
                "{}",
            )

    delays = []
    monkeypatch.setattr(
        "transfer_hub.dubbing.spoken_text.time.sleep",
        delays.append,
    )
    minimax = EmptyThenReadyMiniMax()
    reviewer = MiniMaxSpeechEquivalenceReviewer(  # type: ignore[arg-type]
        minimax
    )

    result = reviewer.review("我猜是穷人", "我才是穷人", ["我", "才"])

    assert result["equivalent"] is True
    assert minimax.calls == 4
    assert delays == [1, 2, 4]


def test_speech_reviewer_asks_minimax_to_recheck_a_rejection() -> None:
    class RecheckingMiniMax:
        model = "MiniMax-M3"
        timeout_seconds = 60

        def __init__(self) -> None:
            self.calls = 0
            self.prompts: list[dict] = []

        def generate_json_candidate(self, **kwargs):
            self.calls += 1
            self.prompts.append(json.loads(kwargs["prompt"]))
            if self.calls == 1:
                return (
                    {
                        "equivalent": False,
                        "reason": "字面术语不同",
                        "canonical_heard_text": "这个规律对于弦也适用",
                    },
                    "{}",
                )
            return (
                {
                    "equivalent": True,
                    "reason": "复核读音后确认只是 ASR 同音换字和错误分词",
                    "canonical_heard_text": "这个规律对余弦也适用",
                },
                "{}",
            )

    minimax = RecheckingMiniMax()
    reviewer = MiniMaxSpeechEquivalenceReviewer(  # type: ignore[arg-type]
        minimax
    )

    result = reviewer.review(
        "这个规律对余弦也适用",
        "这个规律对于弦也适用",
        list("这个规律对于弦也适用"),
    )

    assert minimax.calls == 2
    assert result["equivalent"] is True
    assert result["review_passes"] == 2
    assert "previous_assessment" in minimax.prompts[1]
