from __future__ import annotations

import json
from pathlib import Path

from transfer_hub.dubbing.contracts import DubbingScript, DubbingUtterance
from transfer_hub.dubbing.spoken_text import (
    MiniMaxSpeechEquivalenceReviewer,
    MiniMaxSpokenTextPlanner,
    SPOKEN_TEXT_PROTOCOL,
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


def test_minimax_decides_spoken_text_and_preserves_subtitle(tmp_path: Path) -> None:
    minimax = FakeMiniMax()
    planner = MiniMaxSpokenTextPlanner(minimax)  # type: ignore[arg-type]
    script = DubbingScript(
        protocol="speaker-aware-elastic-dubbing-v2",
        quality_gate_version="speech-integrity-gate-v2.3",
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
    assert planned.utterances[0].subtitle_text == "比如 x³-3x=0。"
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
