from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from transfer_hub.dubbing.contracts import (
    SEMANTIC_SEGMENTATION_VERSION,
    DUBBING_SCRIPT_PROTOCOL,
    DubbingScript,
    DubbingUtterance,
)
from transfer_hub.dubbing.spoken_text import (
    MASTER_SCRIPT_SPOKEN_TEXT_PROTOCOL,
    IdentitySpokenTextPlanner,
    MiniMaxSpeechEquivalenceReviewer,
    MiniMaxSpokenTextPlanner,
    SPOKEN_TEXT_PROTOCOL,
    _normalize_tts_reading,
    _normalize_year_readings,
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
        prompt = json.loads(kwargs["prompt"])
        payload = {
            "utterances": [
                {
                    "id": item["id"],
                    "spoken_text": (
                        "比如，x 的立方减三 x 等于零。"
                        if item["id"] == "utt-00001"
                        else item["subtitle_text"]
                    ),
                }
                for item in prompt["utterances"]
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


def test_identity_planner_freezes_master_text_without_model_rewrite(
    tmp_path: Path,
) -> None:
    script = DubbingScript(
        protocol=DUBBING_SCRIPT_PROTOCOL,
        quality_gate_version="speech-integrity-gate-v2.3",
        semantic_segmentation_version=SEMANTIC_SEGMENTATION_VERSION,
        source_text_sha256="source",
        source_cue_count=1,
        speaker_limit=4,
        utterances=(_utterance("utt-00001", "唯一中文母稿。"),),
    )

    planned = IdentitySpokenTextPlanner().plan(script, tmp_path)
    receipt = json.loads(
        (tmp_path / "spoken_text_plan.json").read_text(encoding="utf-8")
    )

    assert planned == script
    assert receipt["protocol"] == MASTER_SCRIPT_SPOKEN_TEXT_PROTOCOL
    assert receipt["semantic_rewrite"] is False
    assert receipt["model_calls"] == 0
    assert receipt["source_text_hash"] == receipt["output_text_hash"]


def test_pronunciation_normalization_removes_inline_display_sound_tag() -> None:
    assert _normalize_tts_reading("嘿 [音乐]") == "黑"


@pytest.mark.parametrize(
    ("script_changes", "utterance_changes", "expected_calls"),
    [
        ({"protocol": "invalid-dubbing-script-protocol"}, {}, 2),
        ({}, {"input_hash": "resegmented-input"}, 1),
        ({}, {"cue_ids": (7, 8)}, 1),
        ({}, {"speaker_id": "speaker_2"}, 1),
        (
            {},
            {
                "original_start_ms": 1000,
                "original_end_ms": 2000,
                "elastic_start_ms": 1000,
                "elastic_end_ms": 2000,
            },
            1,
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
    expected_calls: int,
) -> None:
    minimax = FakeMiniMax()
    planner = MiniMaxSpokenTextPlanner(minimax)  # type: ignore[arg-type]
    script = DubbingScript(
        protocol=DUBBING_SCRIPT_PROTOCOL,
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

    assert minimax.calls == expected_calls
    assert second_receipt["input_hash"] != first_receipt["input_hash"]


def test_minimax_decides_spoken_text_and_preserves_subtitle(tmp_path: Path) -> None:
    minimax = FakeMiniMax()
    planner = MiniMaxSpokenTextPlanner(minimax)  # type: ignore[arg-type]
    script = DubbingScript(
        protocol=DUBBING_SCRIPT_PROTOCOL,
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

    assert minimax.calls == 1
    assert planned.utterances[0].spoken_text == (
        "比如，x 的立方减三 x 等于零。"
    )
    assert planned.utterances[0].subtitle_text == (
        "比如 x³-3x=0。"
    )
    assert planned.utterances[0].input_hash != script.utterances[0].input_hash
    assert cached == planned
    receipt = json.loads(
        (tmp_path / "spoken_text_plan.json").read_text(encoding="utf-8")
    )
    assert receipt["protocol"] == SPOKEN_TEXT_PROTOCOL
    assert receipt["model_decision"] is True
    assert receipt["reviewed_by_model"] is True
    assert receipt["semantic_rewrite"] is False
    assert receipt["pronunciation_only"] is True
    assert receipt["single_model_pass"] is True
    assert receipt["semantic_conservation_attested"] is True
    draft_prompt = json.loads(minimax.requests[0]["prompt"])
    assert draft_prompt["utterances"][0]["target_duration_ms"] == 1000
    assert "timing_objective" in draft_prompt
    assert "character by character" in draft_prompt[
        "semantic_fidelity_contract"
    ]


def test_spoken_text_batches_resume_after_only_the_failed_batch(
    tmp_path: Path,
) -> None:
    class FailingSecondBatchMiniMax:
        model = "MiniMax-M3"
        timeout_seconds = 60

        def __init__(self) -> None:
            self.calls = 0
            self.failed_once = False
            self.requests: list[dict] = []

        def generate_json_candidate(self, **kwargs):
            self.calls += 1
            prompt = json.loads(kwargs["prompt"])
            self.requests.append(prompt)
            values = prompt.get("utterances") or prompt.get("pairs")
            if (
                "utterances" in prompt
                and values[0]["id"] == "utt-00017"
                and not self.failed_once
            ):
                self.failed_once = True
                raise RuntimeError("truncated batch")
            payload = {
                "utterances": [
                    {
                        "id": item["id"],
                        "spoken_text": (
                            item.get("draft_spoken_text")
                            or item["subtitle_text"]
                        ),
                    }
                    for item in values
                ]
            }
            return payload, json.dumps(payload, ensure_ascii=False)

    minimax = FailingSecondBatchMiniMax()
    planner = MiniMaxSpokenTextPlanner(minimax)  # type: ignore[arg-type]
    script = DubbingScript(
        protocol=DUBBING_SCRIPT_PROTOCOL,
        quality_gate_version="speech-integrity-gate-v2.3",
        semantic_segmentation_version=SEMANTIC_SEGMENTATION_VERSION,
        source_text_sha256="source",
        source_cue_count=65,
        speaker_limit=4,
        utterances=tuple(
            _utterance(f"utt-{index:05d}", f"第{index}句。")
            for index in range(1, 66)
        ),
    )

    with pytest.raises(RuntimeError, match="truncated batch"):
        planner.plan(script, tmp_path)

    checkpoint_dir = tmp_path / "spoken_text_batches"
    assert (checkpoint_dir / "draft-001.json").is_file()
    assert not (checkpoint_dir / "draft-002.json").exists()

    planner.plan(script, tmp_path)

    assert minimax.calls == 6
    receipt = json.loads(
        (tmp_path / "spoken_text_plan.json").read_text(encoding="utf-8")
    )
    assert receipt["utterance_count"] == 65
    assert receipt["batch_count"] == 5
    assert receipt["generation_calls"] == 4
    assert all(
        len(request.get("utterances") or request.get("pairs")) <= 16
        for request in minimax.requests
    )
    resumed_first_request = minimax.requests[2]
    assert resumed_first_request["utterances"][0]["id"] == "utt-00017"
    assert resumed_first_request["context_before"][-1]["id"] == "utt-00016"


def test_spoken_text_length_failure_splits_only_the_failed_batch(
    tmp_path: Path,
) -> None:
    class LengthLimitedMiniMax:
        model = "MiniMax-M3"
        timeout_seconds = 60

        def __init__(self) -> None:
            self.calls = 0

        def generate_json_candidate(self, **kwargs):
            self.calls += 1
            values = json.loads(kwargs["prompt"])["utterances"]
            if len(values) > 4:
                raise RuntimeError(
                    "MiniMax stream terminated without completing the "
                    "response (finish_reason=length)"
                )
            payload = {
                "utterances": [
                    {"id": item["id"], "spoken_text": item["subtitle_text"]}
                    for item in values
                ]
            }
            return payload, json.dumps(payload, ensure_ascii=False)

    minimax = LengthLimitedMiniMax()
    planner = MiniMaxSpokenTextPlanner(minimax)  # type: ignore[arg-type]
    script = DubbingScript(
        protocol=DUBBING_SCRIPT_PROTOCOL,
        quality_gate_version="speech-integrity-gate-v2.3",
        semantic_segmentation_version=SEMANTIC_SEGMENTATION_VERSION,
        source_text_sha256="source",
        source_cue_count=6,
        speaker_limit=1,
        utterances=tuple(
            _utterance(f"utt-{index:05d}", f"第{index}句。")
            for index in range(1, 7)
        ),
    )

    planned = planner.plan(script, tmp_path)
    receipt = json.loads(
        (tmp_path / "spoken_text_plan.json").read_text(encoding="utf-8")
    )

    assert len(planned.utterances) == 6
    assert minimax.calls == 3
    assert receipt["batch_count"] == 1
    assert receipt["generation_calls"] == 3


def test_spoken_text_invalid_json_splits_only_the_failed_batch(
    tmp_path: Path,
) -> None:
    class InvalidJsonMiniMax:
        model = "MiniMax-M3"
        timeout_seconds = 60

        def __init__(self) -> None:
            self.calls = 0

        def generate_json_candidate(self, **kwargs):
            self.calls += 1
            values = json.loads(kwargs["prompt"])["utterances"]
            if len(values) > 4:
                raise RuntimeError(
                    "MiniMax structured generation returned invalid JSON"
                )
            payload = {
                "utterances": [
                    {"id": item["id"], "spoken_text": item["subtitle_text"]}
                    for item in values
                ]
            }
            return payload, json.dumps(payload, ensure_ascii=False)

    minimax = InvalidJsonMiniMax()
    planner = MiniMaxSpokenTextPlanner(minimax)  # type: ignore[arg-type]
    script = DubbingScript(
        protocol=DUBBING_SCRIPT_PROTOCOL,
        quality_gate_version="speech-integrity-gate-v2.3",
        semantic_segmentation_version=SEMANTIC_SEGMENTATION_VERSION,
        source_text_sha256="source",
        source_cue_count=6,
        speaker_limit=1,
        utterances=tuple(
            _utterance(f"utt-{index:05d}", f"第{index}句。")
            for index in range(1, 7)
        ),
    )

    planned = planner.plan(script, tmp_path)
    receipt = json.loads(
        (tmp_path / "spoken_text_plan.json").read_text(encoding="utf-8")
    )

    assert len(planned.utterances) == 6
    assert minimax.calls == 3
    assert receipt["generation_calls"] == 3


def test_pronunciation_plan_never_moves_frozen_boundaries() -> None:
    script = DubbingScript(
        protocol=DUBBING_SCRIPT_PROTOCOL,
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

    readings = [
        {"id": item.utterance_id, "spoken_text": item.spoken_text}
        for item in script.utterances
    ]
    planned = MiniMaxSpokenTextPlanner._apply(script, readings)

    assert [item.utterance_id for item in planned.utterances] == [
        item.utterance_id for item in script.utterances
    ]
    assert [item.cue_ids for item in planned.utterances] == [
        item.cue_ids for item in script.utterances
    ]
    assert [item.subtitle_text for item in planned.utterances] == [
        item.subtitle_text for item in script.utterances
    ]


def test_pronunciation_plan_ignores_benign_echoed_fields() -> None:
    source = [
        {
            "id": "utt-00001",
            "subtitle_text": "IP 地址。",
            "target_duration_ms": 1_000,
        }
    ]

    readings = MiniMaxSpokenTextPlanner._validate(
        {
            "utterances": [
                {
                    "id": "utt-00001",
                    "subtitle_text": "IP 地址。",
                    "spoken_text": "I-P 地址。",
                }
            ]
        },
        source,
    )

    assert readings == [
        {"id": "utt-00001", "spoken_text": "I-P 地址。"}
    ]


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


def test_year_cardinal_readings_are_normalized_to_digit_readings() -> None:
    assert (
        _normalize_year_readings(
            "一千九百三十九年，奥本海默和斯奈德研究了这一效应。"
        )
        == "一九三九年，奥本海默和斯奈德研究了这一效应。"
    )
    assert (
        _normalize_year_readings(
            "一千九百零九年，爱因斯坦发表了广义相对论。"
        )
        == "一九零九年，爱因斯坦发表了广义相对论。"
    )
    assert (
        _normalize_year_readings("一千九百年，普朗克提出了量子假说。")
        == "一九零零年，普朗克提出了量子假说。"
    )
    assert (
        _normalize_year_readings("1939年，奥本海默研究了这一效应。")
        == "一九三九年，奥本海默研究了这一效应。"
    )
    assert _normalize_year_readings("905年获得独立。") == "九零五年获得独立。"
    assert _normalize_year_readings("九〇五年获得独立。") == "九零五年获得独立。"
    assert (
        _normalize_year_readings("一九三九年，奥本海默研究了这一效应。")
        == "一九三九年，奥本海默研究了这一效应。"
    )
    assert (
        _normalize_year_readings("这发生在两千年前。")
        == "这发生在两千年前。"
    )


def test_isolated_hei_uses_unambiguous_tts_pronunciation_carrier() -> None:
    assert _normalize_tts_reading("嘿") == "黑"
    assert _normalize_tts_reading("嘿，大家好。") == "嘿，大家好。"


def test_year_reading_rule_is_present_in_pronunciation_prompt(
    tmp_path: Path,
) -> None:
    class _SingleUtteranceMiniMax(FakeMiniMax):
        def generate_json_candidate(self, **kwargs):
            self.calls += 1
            self.requests.append(kwargs)
            payload = {
                "utterances": [
                    {
                        "id": "utt-00001",
                        "spoken_text": (
                            "一千九百三十九年，奥本海默和斯奈德研究了这一效应。"
                        ),
                    }
                ]
            }
            return payload, json.dumps(payload, ensure_ascii=False)

    minimax = _SingleUtteranceMiniMax()
    planner = MiniMaxSpokenTextPlanner(minimax)
    draft = planner._generate_draft(
        [
            {
                "id": "utt-00001",
                "subtitle_text": (
                    "1939年，奥本海默和斯奈德研究了这一效应。"
                ),
                "target_duration_ms": 5_000,
            }
        ],
        tmp_path / "pronunciation.raw.txt",
        context_before=[],
        context_after=[],
    )

    assert draft[0]["spoken_text"] == (
        "一千九百三十九年，奥本海默和斯奈德研究了这一效应。"
    )
    prompt = json.loads(minimax.requests[0]["prompt"])
    assert any(
        "4 位年份按逐位读法" in str(rule)
        for rule in prompt["rules"]
    )
