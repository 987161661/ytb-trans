from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from transfer_hub.adapters.minimax import MiniMaxClient


def _long_cues(count: int = 60) -> list[dict[str, Any]]:
    return [
        {
            "id": index,
            "start_ms": (index - 1) * 1000,
            "end_ms": index * 1000,
            "text": (
                f"Sentence {index} explains one complete idea. "
                "It includes enough context for deterministic batching. "
                "The sentence ends here."
            ),
        }
        for index in range(1, count + 1)
    ]


class TranslationTransport:
    def __init__(self, *, fail_start_id: int | None = None) -> None:
        self.fail_start_id = fail_start_id
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._active = 0
        self.max_active = 0

    def __call__(
        self,
        _endpoint: str,
        _headers: dict[str, str],
        payload: dict[str, Any],
        _timeout: float,
    ) -> dict[str, Any]:
        request = json.loads(payload["messages"][1]["content"])
        cues = list(request["cues"])
        with self._lock:
            self.calls.append(payload)
            self._active += 1
            self.max_active = max(self.max_active, self._active)
        try:
            time.sleep(0.03)
            if self.fail_start_id == int(cues[0]["id"]):
                return {
                    "choices": [{"message": {"content": "not-json"}}],
                    "base_resp": {"status_code": 0},
                }
            content = json.dumps(
                {
                    "translations": [
                        {"id": int(cue["id"]), "text": f"译文{cue['id']}。"}
                        for cue in cues
                    ]
                },
                ensure_ascii=False,
            )
            return {
                "choices": [{"message": {"content": content}}],
                "base_resp": {"status_code": 0},
            }
        finally:
            with self._lock:
                self._active -= 1


def _client(transport: TranslationTransport) -> MiniMaxClient:
    return MiniMaxClient(
        api_key="test-key",
        region="cn",
        max_transient_attempts=1,
        transport=transport,
    )


def test_parallel_translation_uses_local_batches_and_bounded_requests(
    tmp_path: Path,
) -> None:
    transport = TranslationTransport()
    client = _client(transport)

    translations, segments = client.translate_subtitle_segments(
        _long_cues(),
        batch_tokens=1_000,
        max_segment_cues=20,
        max_parallel=4,
        translation_model="MiniMax-M2.7-highspeed",
        segment_completion_tokens=16_384,
        segment_max_attempts=1,
        receipt_dir=tmp_path,
    )

    assert [item["id"] for item in translations] == list(range(1, 61))
    assert all(segment["cue_count"] <= 20 for segment in segments)
    assert len(transport.calls) == len(segments)
    assert transport.max_active >= 2
    assert all(
        call["model"] == "MiniMax-M2.7-highspeed"
        and call["max_completion_tokens"] == 16_384
        for call in transport.calls
    )
    assert all(segment["status"] == "succeeded" for segment in segments)
    assert all(segment["cache_hit"] is False for segment in segments)


def test_parallel_translation_resumes_only_the_failed_segment(
    tmp_path: Path,
) -> None:
    cues = _long_cues()
    planner = _client(TranslationTransport())
    planned = planner.plan_translation_segments(
        cues,
        batch_tokens=1_000,
        max_segment_cues=20,
    )
    failed_start = int(planned[1]["start_id"])
    first_transport = TranslationTransport(fail_start_id=failed_start)

    with pytest.raises(RuntimeError):
        _client(first_transport).translate_subtitle_segments(
            cues,
            batch_tokens=1_000,
            max_segment_cues=20,
            max_parallel=4,
            translation_model="MiniMax-M2.7-highspeed",
            segment_completion_tokens=16_384,
            segment_max_attempts=1,
            receipt_dir=tmp_path,
        )

    retry_transport = TranslationTransport()
    translations, segments = _client(retry_transport).translate_subtitle_segments(
        cues,
        batch_tokens=1_000,
        max_segment_cues=20,
        max_parallel=4,
        translation_model="MiniMax-M2.7-highspeed",
        segment_completion_tokens=16_384,
        segment_max_attempts=1,
        receipt_dir=tmp_path,
    )

    assert [item["id"] for item in translations] == list(range(1, 61))
    assert len(retry_transport.calls) == 1
    assert [
        segment["start_id"]
        for segment in segments
        if not segment["cache_hit"]
    ] == [failed_start]


def test_subtitle_translation_repairs_only_a_missing_tail() -> None:
    requested_ids: list[list[int]] = []

    def transport(
        _endpoint: str,
        _headers: dict[str, str],
        payload: dict[str, Any],
        _timeout: float,
    ) -> dict[str, Any]:
        request = json.loads(payload["messages"][1]["content"])
        ids = [int(cue["id"]) for cue in request["cues"]]
        requested_ids.append(ids)
        returned = ids[:4] if len(requested_ids) == 1 else ids
        content = json.dumps(
            {
                "translations": [
                    {"id": cue_id, "text": f"译文{cue_id}。"}
                    for cue_id in returned
                ]
            },
            ensure_ascii=False,
        )
        return {
            "choices": [{"message": {"content": content}}],
            "base_resp": {"status_code": 0},
        }

    client = MiniMaxClient(
        api_key="test-key",
        region="cn",
        max_transient_attempts=1,
        transport=transport,
    )
    translations = client.translate_subtitles_once(
        _long_cues(6),
        max_attempts=1,
        transport_max_attempts=1,
        regenerate_on_contract_error=False,
    )

    assert [item["id"] for item in translations] == [1, 2, 3, 4, 5, 6]
    assert requested_ids == [[1, 2, 3, 4, 5, 6], [5, 6]]
    assert client.last_translation_generation_calls == 2


def test_subtitle_translation_repairs_only_empty_entries() -> None:
    requested_ids: list[list[int]] = []

    def transport(
        _endpoint: str,
        _headers: dict[str, str],
        payload: dict[str, Any],
        _timeout: float,
    ) -> dict[str, Any]:
        request = json.loads(payload["messages"][1]["content"])
        ids = [int(cue["id"]) for cue in request["cues"]]
        requested_ids.append(ids)
        empty_ids = {2, 5} if len(requested_ids) == 1 else set()
        content = json.dumps(
            {
                "translations": [
                    {
                        "id": cue_id,
                        "text": "" if cue_id in empty_ids else f"译文{cue_id}。",
                    }
                    for cue_id in ids
                ]
            },
            ensure_ascii=False,
        )
        return {
            "choices": [{"message": {"content": content}}],
            "base_resp": {"status_code": 0},
        }

    client = MiniMaxClient(
        api_key="test-key",
        region="cn",
        max_transient_attempts=1,
        transport=transport,
    )
    translations = client.translate_subtitles_once(
        _long_cues(6),
        max_attempts=1,
        transport_max_attempts=1,
        regenerate_on_contract_error=False,
    )

    assert [item["id"] for item in translations] == [1, 2, 3, 4, 5, 6]
    assert all(item["text"] for item in translations)
    assert requested_ids == [[1, 2, 3, 4, 5, 6], [2, 5]]


def test_missing_entry_recovery_does_not_send_neighbor_context() -> None:
    requests: list[dict[str, Any]] = []

    def transport(
        _endpoint: str,
        _headers: dict[str, str],
        payload: dict[str, Any],
        _timeout: float,
    ) -> dict[str, Any]:
        request = json.loads(payload["messages"][1]["content"])
        requests.append(request)
        ids = [int(cue["id"]) for cue in request["cues"]]
        returned = ids[:2] if len(requests) == 1 else ids
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "translations": [
                                    {"id": cue_id, "text": f"译文{cue_id}。"}
                                    for cue_id in returned
                                ]
                            },
                            ensure_ascii=False,
                        )
                    }
                }
            ],
            "base_resp": {"status_code": 0},
        }

    client = MiniMaxClient(
        api_key="test-key",
        region="cn",
        max_transient_attempts=1,
        transport=transport,
    )
    result = client.translate_subtitles_once(
        _long_cues(4),
        max_attempts=1,
        transport_max_attempts=1,
        regenerate_on_contract_error=False,
    )

    assert [item["id"] for item in result] == [1, 2, 3, 4]
    assert [cue["id"] for cue in requests[1]["cues"]] == [3, 4]
    assert "context" not in requests[1]


def test_quality_rework_accepts_a_complete_translation_response() -> None:
    calls = 0

    def transport(
        _endpoint: str,
        _headers: dict[str, str],
        payload: dict[str, Any],
        _timeout: float,
    ) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 1:
            translations = [
                {"id": 1, "text": "前半句重复内容"},
                {"id": 2, "text": "重复内容后半句"},
            ]
        else:
            translations = [
                {"id": 1, "text": "前半句已经修正"},
                {"id": 2, "text": "后半句也已修正"},
            ]
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {"translations": translations},
                            ensure_ascii=False,
                        )
                    }
                }
            ],
            "base_resp": {"status_code": 0},
        }

    client = MiniMaxClient(
        api_key="test-key",
        region="cn",
        max_transient_attempts=1,
        transport=transport,
    )
    result = client.translate_subtitles_once(
        _long_cues(2),
        max_attempts=2,
        transport_max_attempts=1,
    )

    assert result == [
        {"id": 1, "text": "前半句已经修正"},
        {"id": 2, "text": "后半句也已修正"},
    ]
    assert calls == 2


def test_reusable_parser_chooses_the_best_of_multiple_json_objects() -> None:
    content = """<think>ignored</think>
    {"translations":[{"id":1,"text":"旧译文。"}]}
    {"translations":[{"id":1,"text":"新译文。"},{"id":2,"text":"第二条。"}]}"""

    assert MiniMaxClient.parse_reusable_subtitle_translations(
        content,
        [1, 2, 3],
    ) == [
        {"id": 1, "text": "新译文。"},
        {"id": 2, "text": "第二条。"},
    ]


def test_translation_accepts_a_complete_reusable_json_object() -> None:
    def transport(
        _endpoint: str,
        _headers: dict[str, str],
        _payload: dict[str, Any],
        _timeout: float,
    ) -> dict[str, Any]:
        return {
            "choices": [
                {
                    "message": {
                        "content": (
                            '{"translations":[{"id":1,"text":"旧译文。"}]}'
                            '\n'
                            '{"translations":['
                            '{"id":1,"text":"新译文。"},'
                            '{"id":2,"text":"第二条。"}]}'
                        )
                    }
                }
            ],
            "base_resp": {"status_code": 0},
        }

    client = MiniMaxClient(
        api_key="test-key",
        region="cn",
        max_transient_attempts=1,
        transport=transport,
    )
    result = client.translate_subtitles_once(
        _long_cues(2),
        max_attempts=1,
        transport_max_attempts=1,
        regenerate_on_contract_error=False,
    )

    assert result == [
        {"id": 1, "text": "新译文。"},
        {"id": 2, "text": "第二条。"},
    ]


def test_subtitle_translation_retries_a_reasoning_only_response() -> None:
    calls = 0

    def transport(
        _endpoint: str,
        _headers: dict[str, str],
        payload: dict[str, Any],
        _timeout: float,
    ) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        request = json.loads(payload["messages"][1]["content"])
        if calls == 1:
            content = "<think>只产生了推理，没有最终答案。</think>"
        else:
            content = json.dumps(
                {
                    "translations": [
                        {"id": int(cue["id"]), "text": f"译文{cue['id']}。"}
                        for cue in request["cues"]
                    ]
                },
                ensure_ascii=False,
            )
        return {
            "choices": [
                {
                    "message": {"content": content},
                    "finish_reason": "stop",
                }
            ],
            "base_resp": {"status_code": 0},
        }

    client = MiniMaxClient(
        api_key="test-key",
        region="cn",
        max_transient_attempts=1,
        transport=transport,
    )
    result = client.translate_subtitles_once(
        _long_cues(2),
        max_attempts=2,
        transport_max_attempts=1,
        regenerate_on_contract_error=True,
    )

    assert [item["id"] for item in result] == [1, 2]
    assert calls == 2


def test_missing_entry_recovery_can_narrow_to_one_final_cue() -> None:
    requested_ids: list[list[int]] = []

    def transport(
        _endpoint: str,
        _headers: dict[str, str],
        payload: dict[str, Any],
        _timeout: float,
    ) -> dict[str, Any]:
        request = json.loads(payload["messages"][1]["content"])
        ids = [int(cue["id"]) for cue in request["cues"]]
        requested_ids.append(ids)
        if len(requested_ids) == 1:
            returned = ids[:2]
        else:
            returned = ids[:-1] if len(ids) > 1 else ids
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "translations": [
                                    {"id": cue_id, "text": f"译文{cue_id}。"}
                                    for cue_id in returned
                                ]
                            },
                            ensure_ascii=False,
                        )
                    }
                }
            ],
            "base_resp": {"status_code": 0},
        }

    client = MiniMaxClient(
        api_key="test-key",
        region="cn",
        max_transient_attempts=1,
        transport=transport,
    )
    result = client.translate_subtitles_once(
        _long_cues(4),
        max_attempts=1,
        transport_max_attempts=1,
        regenerate_on_contract_error=False,
    )

    assert [item["id"] for item in result] == [1, 2, 3, 4]
    assert requested_ids == [[1, 2, 3, 4], [3, 4], [4]]


def test_translation_prompt_forbids_moving_content_between_cue_ids() -> None:
    transport = TranslationTransport()
    client = _client(transport)

    client.translate_subtitles_once(
        _long_cues(2),
        max_attempts=1,
        transport_max_attempts=1,
    )

    request = json.loads(transport.calls[0]["messages"][1]["content"])
    rules = "\n".join(request["rules"])
    assert "不得把后续 cue 的内容提前到当前 id" in rules
    assert "不得把当前 cue 的内容延后到相邻 id" in rules
    assert "若自然语序与时间对齐冲突，必须以时间对齐为准" in rules
    assert "上下文仅用于消歧和术语" in rules


def test_parallel_translation_checks_overlap_across_segment_boundaries(
    tmp_path: Path,
) -> None:
    cues = _long_cues(40)
    planner = _client(TranslationTransport())
    segments = planner.plan_translation_segments(
        cues,
        batch_tokens=1_000,
        max_segment_cues=20,
    )
    boundary = int(segments[0]["end_id"])

    def transport(
        _endpoint: str,
        _headers: dict[str, str],
        payload: dict[str, Any],
        _timeout: float,
    ) -> dict[str, Any]:
        request = json.loads(payload["messages"][1]["content"])
        translations = []
        for cue in request["cues"]:
            cue_id = int(cue["id"])
            if cue_id == boundary:
                text = "前半句重复内容"
            elif cue_id == boundary + 1:
                text = "重复内容后半句"
            else:
                text = f"译文{cue_id}。"
            translations.append({"id": cue_id, "text": text})
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {"translations": translations},
                            ensure_ascii=False,
                        )
                    }
                }
            ],
            "base_resp": {"status_code": 0},
        }

    client = MiniMaxClient(
        api_key="test-key",
        region="cn",
        max_transient_attempts=1,
        transport=transport,
    )
    with pytest.raises(RuntimeError, match="global quality gate"):
        client.translate_subtitle_segments(
            cues,
            batch_tokens=1_000,
            max_segment_cues=20,
            max_parallel=4,
            segment_max_attempts=1,
            transport_max_attempts=1,
            context_cues=0,
            receipt_dir=tmp_path,
        )
