from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from transfer_hub.adapters.minimax import (
    CandidateIntelligence,
    MiniMaxBatchLengthError,
    MiniMaxClient,
    MiniMaxTransientError,
    constrain_to_available_facts,
    endpoint_for,
    parse_json_completion,
    strip_thinking,
    stream_endpoint_for,
)
from transfer_hub.config import Settings
from transfer_hub.dubbing.contracts import SubtitleCue
from transfer_hub.service import TransferService
from transfer_hub.subtitle_compare import resegment_empty_translations


class MiniMaxAdapterTest(unittest.TestCase):
    def test_strip_thinking_accepts_json_label_without_opening_fence(self) -> None:
        content = (
            "<think>internal reasoning</think>\n\n"
            'json\n{"boundaries": [{"id": 1, "continues_previous": false}]}\n'
            "```"
        )

        cleaned = strip_thinking(content)

        self.assertEqual(
            json.loads(cleaned),
            {"boundaries": [{"id": 1, "continues_previous": False}]},
        )

    def test_json_completion_repairs_one_early_top_level_close(self) -> None:
        content = (
            '{"summary":"whole","style_rules":["brief"]},'
            '"semantic_sections":[{"start_id":1,"end_id":2}]}'
        )

        self.assertEqual(
            parse_json_completion(content),
            {
                "summary": "whole",
                "style_rules": ["brief"],
                "semantic_sections": [{"start_id": 1, "end_id": 2}],
            },
        )

    def test_json_completion_rejects_unrelated_trailing_data(self) -> None:
        with self.assertRaises(json.JSONDecodeError):
            parse_json_completion('{"summary":"whole"} trailing')

    def test_region_endpoint_is_whitelisted(self) -> None:
        self.assertEqual(
            endpoint_for("cn"), "https://api.minimaxi.com/v1/chat/completions"
        )
        self.assertEqual(
            endpoint_for("global"), "https://api.minimax.io/v1/chat/completions"
        )

    def test_stream_rejects_partial_content_without_terminal_event(self) -> None:
        lines = [
            'data: {"choices":[{"delta":{"content":"{\\"translations\\":["}}]}',
            'data: {"choices":[{"delta":{"content":"{\\"id\\":1,\\"text\\":\\"第一条\\"}"}}]}',
        ]

        with self.assertRaisesRegex(
            MiniMaxTransientError, "ended before a terminal event"
        ):
            MiniMaxClient._stream_response_from_lines(lines)

    def test_stream_accepts_done_marker_as_terminal_event(self) -> None:
        lines = [
            'data: {"choices":[{"delta":{"content":"{\\"translations\\":[]}"}}]}',
            "data: [DONE]",
        ]

        response = MiniMaxClient._stream_response_from_lines(lines)

        self.assertEqual(
            response["choices"][0]["message"]["content"],
            '{"translations":[]}',
        )

    def test_stream_accepts_stop_finish_reason_as_terminal_event(self) -> None:
        lines = [
            'data: {"choices":[{"delta":{"content":"{\\"translations\\":[]}"}}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
        ]

        response = MiniMaxClient._stream_response_from_lines(lines)

        self.assertEqual(
            response["choices"][0]["message"]["content"],
            '{"translations":[]}',
        )

    def test_stream_accepts_complete_json_when_finish_reason_is_length(self) -> None:
        lines = [
            'data: {"choices":[{"delta":{"content":"<think>done</think>\\n```json\\n{\\"boundaries\\":[]}\\n```"}}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"length"}]}',
        ]

        response = MiniMaxClient._stream_response_from_lines(lines)

        self.assertEqual(response["choices"][0]["finish_reason"], "length")
        self.assertEqual(
            json.loads(
                strip_thinking(response["choices"][0]["message"]["content"])
            ),
            {"boundaries": []},
        )

    def test_stream_accepts_fenced_json_after_unclosed_thinking_at_length(self) -> None:
        lines = [
            'data: {"choices":[{"delta":{"content":"<think>unfinished reasoning\\n```json\\n{\\"boundaries\\":[]}\\n```"}}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"length"}]}',
        ]

        response = MiniMaxClient._stream_response_from_lines(lines)

        self.assertEqual(response["choices"][0]["finish_reason"], "length")
        self.assertEqual(
            parse_json_completion(
                response["choices"][0]["message"]["content"]
            ),
            {"boundaries": []},
        )

    def test_stream_rejects_truncated_json_when_finish_reason_is_length(self) -> None:
        lines = [
            'data: {"choices":[{"delta":{"content":"{\\"boundaries\\":["}}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"length"}]}',
        ]

        with self.assertRaisesRegex(RuntimeError, "finish_reason=length"):
            MiniMaxClient._stream_response_from_lines(lines)

    def test_curl_stream_does_not_concatenate_automatic_post_retries(
        self,
    ) -> None:
        captured = {}

        def run(command, **_kwargs):
            captured["config"] = Path(command[2]).read_text(encoding="utf-8")
            return SimpleNamespace(
                returncode=0,
                stdout=(
                    'data: {"choices":[{"delta":{"content":"ok"}}]}\n'
                    "data: [DONE]\n"
                    "__MINIMAX_HTTP_STATUS__:200"
                ),
                stderr="",
            )

        client = MiniMaxClient(api_key="key", region="cn")
        with patch(
            "transfer_hub.adapters.minimax.shutil.which",
            return_value=r"C:\Windows\System32\curl.exe",
        ), patch(
            "transfer_hub.adapters.minimax.subprocess.run",
            side_effect=run,
        ):
            response = client._curl_stream_transport(
                client.stream_endpoint,
                {"Authorization": "Bearer key"},
                {"stream": True},
                300,
            )

        self.assertEqual(response["choices"][0]["message"]["content"], "ok")
        self.assertNotIn("\nretry =", captured["config"])
        self.assertNotIn("retry-all-errors", captured["config"])
        self.assertEqual(
            stream_endpoint_for("cn"),
            "https://api.minimaxi.com/v1/chat/completions",
        )
        with self.assertRaises(ValueError):
            endpoint_for("auto")

    def test_stream_falls_back_to_httpx_for_local_curl_tls_failure(self) -> None:
        client = MiniMaxClient(api_key="key", region="cn")

        class Response:
            is_success = True

            @staticmethod
            def iter_lines():
                return [
                    'data: {"choices":[{"delta":{"content":"ok"}}]}',
                    'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
                ]

        class StreamContext:
            def __enter__(self):
                return Response()

            def __exit__(self, *_args):
                return False

        class HttpxClient:
            def __init__(self, **_kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def stream(self, *_args, **_kwargs):
                return StreamContext()

        with patch(
            "transfer_hub.adapters.minimax.shutil.which",
            return_value=r"C:\Windows\System32\curl.exe",
        ), patch.object(
            client,
            "_curl_stream_transport",
            side_effect=MiniMaxTransientError(
                "AcquireCredentialsHandle failed: SEC_E_NO_CREDENTIALS"
            ),
        ), patch(
            "transfer_hub.adapters.minimax.httpx.Client",
            HttpxClient,
        ):
            response = client._http_stream_transport(
                client.stream_endpoint,
                {"Authorization": "Bearer key"},
                {"stream": True},
                300,
            )

        self.assertEqual(response["choices"][0]["message"]["content"], "ok")

    def test_probe_uses_real_generation_contract_and_masks_key(self) -> None:
        calls = []

        def transport(endpoint, headers, payload, timeout):
            calls.append((endpoint, headers, payload, timeout))
            return {
                "choices": [{"message": {"content": "<think>done</think>\nOK"}}],
                "base_resp": {"status_code": 0, "status_msg": "success"},
            }

        client = MiniMaxClient(
            api_key="secret-example-1234",
            region="cn",
            transport=transport,
        )
        result = client.probe()
        self.assertTrue(result["generation_verified"])
        self.assertEqual(result["key_hint"], "••••1234")
        self.assertNotIn("secret-example", str(result))
        self.assertEqual(calls[0][2]["model"], "MiniMax-M3")
        self.assertFalse(calls[0][2]["reasoning_split"])
        self.assertGreaterEqual(calls[0][2]["max_completion_tokens"], 256)

    def test_candidate_analysis_is_schema_validated(self) -> None:
        calls = []

        def transport(_endpoint, _headers, payload, _timeout):
            calls.append(payload)
            return {
                "choices": [
                    {
                        "message": {
                            "content": """{
                              "topic_fit": 92,
                              "selection_reason": "内容主题与人工智能论文解读高度相关，且源站互动数据具备进一步观察价值。",
                              "chinese_title": "这项人工智能研究解决了什么问题",
                              "intro": "视频介绍一项人工智能研究及其核心思路，适合作为论文背景和技术概念的入门材料。",
                              "tags": ["人工智能", "论文解读", "机器学习"]
                            }"""
                        }
                    }
                ],
                "base_resp": {"status_code": 0},
            }

        client = MiniMaxClient(api_key="key", region="global", transport=transport)
        result = client.analyze_candidate(
            {
                "title": "A new AI research paper",
                "creator_name": "Example",
                "topic": "AI",
                "metadata": {"source_description": "An overview of a paper."},
            }
        )
        self.assertEqual(result.topic_fit, 92)
        self.assertEqual(len(result.tags), 3)
        self.assertEqual(calls[0]["max_completion_tokens"], 16384)

    def test_candidate_analysis_repairs_too_few_tags(self) -> None:
        def transport(_endpoint, _headers, _payload, _timeout):
            return {
                "choices": [
                    {
                        "message": {
                            "content": """{
                              "topic_fit": 88,
                              "selection_reason": "视频围绕数学知识结构展开，适合作为学科概览类内容的候选素材。",
                              "chinese_title": "一张图看懂数学版图",
                              "intro": "视频介绍数学各领域之间的关系，可用于建立数学知识结构的整体认识。",
                              "tags": ["数学"]
                            }"""
                        }
                    }
                ],
                "base_resp": {"status_code": 0},
            }

        result = MiniMaxClient(
            api_key="key", region="cn", transport=transport
        ).analyze_candidate(
            {
                "title": "The Map of Mathematics",
                "creator_name": "Domain of Science",
                "topic": "mathematics visualization",
                "metadata": {"source_description": "A map of mathematics."},
            }
        )
        self.assertGreaterEqual(len(result.tags), 3)
        self.assertIn("数学", result.tags)

    def test_candidate_analysis_retries_only_invalid_metadata_fields(
        self,
    ) -> None:
        calls = []
        responses = [
            {
                "topic_fit": 90,
                "selection_reason": "The transcript supports this AI topic and its economic implications.",
                "chinese_title": "Kimi K3 changes AI economics",
                "intro": "too short",
                "tags": ["AI", "Kimi", "open source"],
            },
            {
                "topic_fit": 90,
                "selection_reason": "The transcript supports this AI topic and its economic implications.",
                "chinese_title": "Kimi K3 changes AI economics",
                "intro": "This video explains how Kimi K3 changes the cost structure and availability of capable AI systems.",
                "tags": ["AI", "Kimi", "open source"],
            },
        ]

        def transport(_endpoint, _headers, payload, _timeout):
            calls.append(payload)
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(responses[len(calls) - 1])
                        }
                    }
                ],
                "base_resp": {"status_code": 0},
            }

        result = MiniMaxClient(
            api_key="key",
            region="cn",
            transport=transport,
        ).analyze_candidate(
            {
                "title": "Kimi K3",
                "creator_name": "Two Minute Papers",
                "topic": "AI",
                "metadata": {},
            },
            source_transcript="The model is open weight and changes AI costs.",
        )

        repair = json.loads(calls[1]["messages"][1]["content"])
        self.assertEqual(
            repair["validation_error"],
            "intro length must be 20..160",
        )
        self.assertEqual(repair["previous_output"]["intro"], "too short")
        self.assertEqual(repair["task"], "Repair the previous metadata JSON.")
        self.assertEqual(result.intro, responses[1]["intro"])

    def test_candidate_analysis_uses_complete_source_subtitle_without_cover_copy(
        self,
    ) -> None:
        calls = []

        def transport(_endpoint, _headers, payload, _timeout):
            calls.append(payload)
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "topic_fit": 95,
                                    "selection_reason": "完整字幕清楚说明了视频讨论章鱼神经系统、伪装能力与演化适应，适合制作中文科普版本。",
                                    "chinese_title": "章鱼为何拥有如此惊人的身体",
                                    "intro": "视频从神经系统、皮肤变色和身体结构等方面，解释章鱼如何适应复杂海洋环境。",
                                    "tags": ["章鱼", "海洋生物", "演化"],
                                },
                                ensure_ascii=False,
                            )
                        }
                    }
                ],
                "base_resp": {"status_code": 0},
            }

        result = MiniMaxClient(
            api_key="key", region="cn", transport=transport
        ).analyze_candidate(
            {
                "title": "The Insane Biology of the Octopus",
                "creator_name": "Real Science",
                "topic": "biology documentary",
                "metadata": {},
            },
            source_transcript="FIRST_CUE octopus neurons. LAST_CUE camouflage summary.",
        )

        request_text = calls[0]["messages"][1]["content"]
        self.assertIn("FIRST_CUE", request_text)
        self.assertIn("LAST_CUE", request_text)
        self.assertIn("不是对 source_title 的简单翻译", request_text)
        self.assertIn("让关总在 B 站信息流中看到后产生明确的点击理由", request_text)
        self.assertIn("符合 B 站调性", request_text)
        self.assertIn("完整字幕是标题创作的第一依据", request_text)
        system_text = calls[0]["messages"][0]["content"]
        self.assertIn("核心目标观众是“关总”", system_text)
        self.assertIn("内部构思至少 5 个方向明显不同的候选标题", request_text)
        self.assertIn("尤其是对关总的点击吸引力", request_text)
        self.assertIn("只输出胜出的一个", request_text)
        self.assertNotIn("cover_text", result.to_dict())

    def test_transient_transport_failure_retries_once(self) -> None:
        attempts = 0

        def transport(_endpoint, _headers, _payload, _timeout):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise MiniMaxTransientError("temporary TLS failure")
            return {
                "choices": [{"message": {"content": "OK"}}],
                "base_resp": {"status_code": 0},
            }

        client = MiniMaxClient(api_key="key", region="cn", transport=transport)
        self.assertTrue(client.probe()["generation_verified"])
        self.assertEqual(attempts, 2)

    def test_missing_choices_response_is_retried_as_transient(self) -> None:
        attempts = 0

        def transport(_endpoint, _headers, _payload, _timeout):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return {"base_resp": {"status_code": 0}}
            return {
                "choices": [{"message": {"content": "OK"}}],
                "base_resp": {"status_code": 0},
            }

        client = MiniMaxClient(
            api_key="key",
            region="cn",
            max_transient_attempts=2,
            transport=transport,
        )
        with patch("transfer_hub.adapters.minimax.time.sleep"):
            result = client.probe()

        self.assertTrue(result["generation_verified"])
        self.assertEqual(attempts, 2)

    def test_json_generation_survives_a_sustained_transient_transport_burst(
        self,
    ) -> None:
        attempts = 0

        def transport(_endpoint, _headers, _payload, _timeout):
            nonlocal attempts
            attempts += 1
            if attempts <= 5:
                raise MiniMaxTransientError(
                    "ConnectError: SSL UNEXPECTED_EOF_WHILE_READING"
                )
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"topic_fit": 8,'
                                '"selection_reason": "relevant",'
                                '"chinese_title": "标题",'
                                '"intro": "简介",'
                                '"tags": ["科普"]}'
                            )
                        }
                    }
                ],
                "base_resp": {"status_code": 0},
            }

        client = MiniMaxClient(
            api_key="key",
            region="cn",
            transport=transport,
        )
        with patch("transfer_hub.adapters.minimax.time.sleep"):
            result = client.generate_json_candidate(
                system="Return JSON.",
                prompt='{"title": "test"}',
            )

        self.assertEqual(result[0]["chinese_title"], "标题")
        self.assertEqual(attempts, 6)

    def test_full_subtitle_translation_uses_extended_timeout(self) -> None:
        calls = []

        def transport(endpoint, headers, payload, timeout):
            calls.append((endpoint, headers, payload, timeout))
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"translations":'
                                '["数学是一门广阔的学科。"]}'
                            )
                        }
                    }
                ],
                "base_resp": {"status_code": 0},
            }

        client = MiniMaxClient(
            api_key="key",
            region="cn",
            timeout_seconds=60,
            transport=transport,
        )
        result = client.translate_subtitles_once(
            [{"id": 1, "start_ms": 0, "end_ms": 2000, "text": "Mathematics is broad."}]
        )
        self.assertEqual(result[0]["text"], "数学是一门广阔的学科。")
        self.assertEqual(
            calls[0][0],
            "https://api.minimaxi.com/v1/chat/completions",
        )
        self.assertEqual(calls[0][3], 300)
        self.assertTrue(calls[0][2]["stream"])
        self.assertEqual(calls[0][2]["model"], "MiniMax-M3")
        user_payload = json.loads(
            calls[0][2]["messages"][1]["content"]
        )
        self.assertEqual(user_payload["target_locale"], "zh_cn")
        self.assertEqual(
            user_payload["cues"][0]["text"],
            "Mathematics is broad.",
        )
        self.assertNotIn("official_chinese_reference", user_payload)
        prompt = calls[0][2]["messages"][0]["content"]
        self.assertIn("ASCII 双引号 U+0022", prompt)
        self.assertIn("中文全角引号", prompt)

    def test_json_value_generation_accepts_a_top_level_array(self) -> None:
        def transport(_endpoint, _headers, _payload, _timeout):
            return {
                "choices": [{"message": {"content": "[7, 19, 31]"}}],
                "base_resp": {"status_code": 0},
            }

        client = MiniMaxClient(api_key="key", region="cn", transport=transport)

        parsed, raw = client.generate_json_value_candidate(
            system="Return JSON.",
            prompt="Return boundary IDs.",
        )

        self.assertEqual(parsed, [7, 19, 31])
        self.assertEqual(raw, "[7, 19, 31]")

    def test_json_generation_retries_without_stream_after_empty_stream(self) -> None:
        client = MiniMaxClient(api_key="key", region="cn")
        transports: list[bool] = []

        def complete(_messages, **kwargs):
            streaming = bool(kwargs.get("stream"))
            transports.append(streaming)
            if streaming:
                raise MiniMaxTransientError("MiniMax stream returned no content")
            return "[7, 19, 31]"

        with patch.object(client, "_complete", side_effect=complete):
            parsed, raw = client.generate_json_value_candidate(
                system="Return JSON.",
                prompt="Return boundary IDs.",
            )

        self.assertEqual(transports, [True, False])
        self.assertEqual(parsed, [7, 19, 31])
        self.assertEqual(raw, "[7, 19, 31]")

    def test_subtitle_translation_repairs_unescaped_inner_quotes(self) -> None:
        content = """```json
        {
          "translations": [
            "数学多少都是人类自己"造"出来的。",
            "仿佛看穿了"矩阵"。"
          ]
        }
        ```"""
        repaired = MiniMaxClient.parse_subtitle_translations(content, [1, 2])

        self.assertEqual(repaired[0]["text"], "数学多少都是人类自己“造”出来的。")
        self.assertEqual(repaired[1]["text"], "仿佛看穿了“矩阵”。")

    def test_subtitle_translation_rejects_extra_schema_fields(self) -> None:
        content = json.dumps(
            {
                "translations": ["自然中文。"],
                "explanation": "not allowed",
            },
            ensure_ascii=False,
        )
        with self.assertRaisesRegex(RuntimeError, "invalid root schema"):
            MiniMaxClient.parse_subtitle_translations(content, [1])

    def test_subtitle_translation_rejects_ascii_quotes_in_valid_json(self) -> None:
        content = json.dumps(
            {"translations": ['一座"复杂性孤岛"']},
            ensure_ascii=False,
        )
        with self.assertRaisesRegex(RuntimeError, "ASCII quotes"):
            MiniMaxClient.parse_subtitle_translations(content, [1])

        accepted = MiniMaxClient.parse_subtitle_translations(
            json.dumps(
                {"translations": ["一座“复杂性孤岛”"]},
                ensure_ascii=False,
            ),
            [1],
        )
        self.assertEqual(accepted[0]["text"], "一座“复杂性孤岛”")

    def test_subtitle_translation_rejects_wrong_text_count(self) -> None:
        content = json.dumps(
            {"translations": ["第一条", "多出来的一条"]},
            ensure_ascii=False,
        )
        with self.assertRaisesRegex(RuntimeError, "cue count"):
            MiniMaxClient.parse_subtitle_translations(content, [1])

    def test_subtitle_translation_maps_id_tagged_results_to_source_cues(self) -> None:
        content = json.dumps(
            {
                "translations": [
                    {"id": 9, "text": "\u7b2c\u4e8c\u6761\u3002"},
                    {"id": 7, "text": "\u7b2c\u4e00\u6761\u3002"},
                ]
            },
            ensure_ascii=False,
        )

        translated = MiniMaxClient.parse_subtitle_translations(content, [7, 9])

        self.assertEqual(
            translated,
            [
                {"id": 7, "text": "\u7b2c\u4e00\u6761\u3002"},
                {"id": 9, "text": "\u7b2c\u4e8c\u6761\u3002"},
            ],
        )

    def test_subtitle_translation_normalizes_decimal_string_ids(self) -> None:
        content = json.dumps(
            {
                "translations": [
                    {"id": "75", "text": "第一条。"},
                    {"id": "77", "text": "第三条。"},
                ]
            },
            ensure_ascii=False,
        )

        translated = MiniMaxClient.parse_subtitle_translations(
            content,
            [75, 77],
        )

        self.assertEqual(
            translated,
            [
                {"id": 75, "text": "第一条。"},
                {"id": 77, "text": "第三条。"},
            ],
        )

    def test_subtitle_translation_rejects_noncanonical_string_id(self) -> None:
        content = json.dumps(
            {"translations": [{"id": "75.0", "text": "第一条。"}]},
            ensure_ascii=False,
        )

        with self.assertRaisesRegex(RuntimeError, "invalid cue id"):
            MiniMaxClient.parse_subtitle_translations(content, [75])

    def test_closed_json_missing_tail_activates_semantic_fallback(self) -> None:
        client = MiniMaxClient(api_key="test-key", region="global")
        incomplete = json.dumps(
            {
                "translations": [
                    {"id": "173", "text": "第一条。"},
                    {"id": "174", "text": "第二条。"},
                ]
            },
            ensure_ascii=False,
        )
        core_cues = [
            {"id": cue_id, "text": f"source {cue_id}"}
            for cue_id in [173, 174, 175]
        ]

        with patch.object(
            client,
            "_complete",
            side_effect=[incomplete, incomplete],
        ):
            with self.assertRaises(MiniMaxBatchLengthError):
                client.translate_subtitle_batch(
                    core_cues,
                    context_before=[],
                    context_after=[],
                    global_plan={"summary": "fixture"},
                )

    def test_subtitle_translation_retries_once_with_id_contract_feedback(self) -> None:
        responses = [
            {
                "translations": [
                    "\u7b2c\u4e00\u6761\u3002",
                    "\u9519\u8bef\u63d2\u5165\u7684\u4e00\u6761\u3002",
                    "\u7b2c\u4e8c\u6761\u3002",
                ]
            },
            {
                "translations": [
                    {"id": 7, "text": "\u7b2c\u4e00\u6761\u3002"},
                    {"id": 9, "text": "\u7b2c\u4e8c\u6761\u3002"},
                ]
            },
        ]
        calls: list[dict[str, Any]] = []

        def transport(url, headers, payload, timeout):
            calls.append(payload)
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                responses[len(calls) - 1],
                                ensure_ascii=False,
                            )
                        }
                    }
                ],
                "base_resp": {"status_code": 0},
            }

        client = MiniMaxClient(
            api_key="test-key",
            region="global",
            transport=transport,
        )
        translated = client.translate_subtitles_once(
            [
                {"id": 7, "text": "first"},
                {"id": 9, "text": "second"},
            ]
        )

        self.assertEqual([item["id"] for item in translated], [7, 9])
        self.assertEqual(client.last_translation_generation_calls, 2)
        retry_payload = json.loads(calls[1]["messages"][1]["content"])
        self.assertEqual(
            retry_payload["contract_repair"]["expected_ids"],
            [7, 9],
        )

    def test_subtitle_translation_reworks_in_place_after_quality_gate_failure(
        self,
    ) -> None:
        client = MiniMaxClient(api_key="key", region="cn")
        calls = []
        responses = [
            {
                "translations": [
                    {"id": 7, "text": "因为它是由"},
                    {"id": 9, "text": "因为它是由"},
                ]
            },
            {
                "repairs": [
                    {"id": 9, "text": "肠衣制成的。"},
                ]
            },
        ]

        def complete(messages, **_kwargs):
            calls.append(json.loads(messages[1]["content"]))
            return json.dumps(
                responses[len(calls) - 1],
                ensure_ascii=False,
            )

        client._complete = complete
        translated = client.translate_subtitles_once(
            [
                {"id": 7, "text": "First cue."},
                {"id": 9, "text": "Second cue."},
            ],
            target_locale="zh_cn",
        )

        self.assertEqual(
            [item["text"] for item in translated],
            ["因为它是由", "肠衣制成的。"],
        )
        self.assertEqual(client.last_translation_generation_calls, 2)
        rework_payload = calls[1]
        self.assertEqual(
            rework_payload["rework"]["previous_translations"],
            [
                {"id": 7, "text": "因为它是由"},
                {"id": 9, "text": "因为它是由"},
            ],
        )
        self.assertIn(
            "adjacent translation overlap",
            rework_payload["rework"]["quality_issues"],
        )
        self.assertEqual(
            rework_payload["schema"],
            {"repairs": [{"id": "cue id", "text": "修正后的简体中文字幕"}]},
        )

    def test_subtitle_global_plan_reads_all_cues_and_returns_semantic_sections(
        self,
    ) -> None:
        calls = []
        plan = {
            "summary": "The complete argument.",
            "terminology": [{"source": "cell", "target": "细胞"}],
            "speaker_tone": "Conversational science narration.",
            "style_rules": ["Use natural concise Chinese."],
            "semantic_sections": [
                {"start_id": 1, "end_id": 2, "summary": "Origins."},
                {"start_id": 3, "end_id": 4, "summary": "Cells."},
            ],
            "semantic_sentences": [
                {"start_id": 1, "end_id": 2},
                {"start_id": 3, "end_id": 4},
            ],
        }

        def transport(url, headers, payload, timeout):
            calls.append(payload)
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(plan, ensure_ascii=False)
                        }
                    }
                ],
                "base_resp": {"status_code": 0},
            }

        client = MiniMaxClient(
            api_key="key",
            region="cn",
            transport=transport,
        )
        result = client.plan_subtitle_translation(
            [
                {"id": cue_id, "text": f"sentence fragment {cue_id}"}
                for cue_id in range(1, 5)
            ]
        )

        prompt = json.loads(calls[0]["messages"][1]["content"])
        self.assertEqual([cue["id"] for cue in prompt["cues"]], [1, 2, 3, 4])
        self.assertEqual(result, plan)

    def test_fast_subtitle_plan_uses_one_highspeed_call_and_deterministic_ranges(
        self,
    ) -> None:
        calls = []

        def transport(url, headers, payload, timeout):
            calls.append(payload)
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "summary": "A compact argument.",
                                    "terminology": [
                                        {"source": "cell", "target": "细胞"}
                                    ],
                                    "speaker_tone": "Conversational.",
                                    "style_rules": ["Use natural Chinese."],
                                },
                                ensure_ascii=False,
                            )
                        }
                    }
                ],
                "base_resp": {"status_code": 0},
            }

        client = MiniMaxClient(
            api_key="key",
            region="cn",
            transport=transport,
        )
        result = client.plan_subtitle_translation_fast(
            [
                {"id": 1, "text": "This starts"},
                {"id": 2, "text": "and finishes."},
                {"id": 3, "text": "Next thought"},
                {"id": 4, "text": "Another thought"},
            ]
        )

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["model"], "MiniMax-M2.7-highspeed")
        self.assertEqual(client.last_translation_generation_calls, 1)
        self.assertEqual(
            result["semantic_sentences"],
            [
                {"start_id": 1, "end_id": 2},
                {"start_id": 3, "end_id": 4},
            ],
        )

    def test_semantic_batches_translate_in_parallel_and_resume_from_receipts(
        self,
    ) -> None:
        client = MiniMaxClient(api_key="key", region="cn")
        cues = [
            {"id": cue_id, "text": f"Sentence {cue_id}."}
            for cue_id in range(1, 121)
        ]
        plan = {
            "summary": "A complete transcript.",
            "terminology": [],
            "speaker_tone": "Conversational.",
            "style_rules": ["Use natural Chinese."],
            "semantic_sections": [
                {"start_id": 1, "end_id": 40, "summary": "Part one."},
                {"start_id": 41, "end_id": 80, "summary": "Part two."},
                {"start_id": 81, "end_id": 120, "summary": "Part three."},
            ],
            "semantic_sentences": [
                {"start_id": cue_id, "end_id": cue_id}
                for cue_id in range(1, 121)
            ],
        }
        lock = threading.Lock()
        active = 0
        max_active = 0
        calls = 0

        def translate_batch(
            core_cues,
            *,
            context_before,
            context_after,
            global_plan,
            target_locale,
        ):
            nonlocal active, max_active, calls
            with lock:
                active += 1
                calls += 1
                max_active = max(max_active, active)
            time.sleep(0.03)
            with lock:
                active -= 1
            return [
                {"id": cue["id"], "text": f"译文{cue['id']}。"}
                for cue in core_cues
            ]

        client.translate_subtitle_batch = translate_batch
        with tempfile.TemporaryDirectory() as temporary:
            receipt_dir = Path(temporary)
            first, first_batches = client.translate_semantic_batches_parallel(
                cues,
                global_plan=plan,
                target_locale="zh_cn",
                max_parallel=3,
                receipt_dir=receipt_dir,
            )
            second, second_batches = client.translate_semantic_batches_parallel(
                cues,
                global_plan=plan,
                target_locale="zh_cn",
                max_parallel=3,
                receipt_dir=receipt_dir,
            )

        self.assertEqual(max_active, 3)
        self.assertEqual(calls, 3)
        self.assertEqual([item["id"] for item in first], list(range(1, 121)))
        self.assertEqual(first, second)
        self.assertTrue(all(not item["cache_hit"] for item in first_batches))
        self.assertTrue(all(item["cache_hit"] for item in second_batches))

    def test_parallel_semantic_repairs_only_a_duplicated_batch_boundary(
        self,
    ) -> None:
        client = MiniMaxClient(api_key="key", region="cn")
        cues = [
            {"id": cue_id, "text": f"source {cue_id}."}
            for cue_id in range(1, 81)
        ]
        plan = {
            "summary": "A complete transcript.",
            "terminology": [],
            "speaker_tone": "Conversational.",
            "style_rules": ["Natural Chinese."],
            "semantic_sections": [
                {"start_id": 1, "end_id": 40, "summary": "One."},
                {"start_id": 41, "end_id": 80, "summary": "Two."},
            ],
            "semantic_sentences": [
                {"start_id": cue_id, "end_id": cue_id}
                for cue_id in range(1, 81)
            ],
        }
        calls: list[list[int]] = []

        def translate_batch(
            core_cues,
            *,
            context_before,
            context_after,
            global_plan,
            target_locale,
        ):
            ids = [int(cue["id"]) for cue in core_cues]
            calls.append(ids)
            if ids == [40, 41]:
                return [
                    {"id": 40, "text": "很容易，"},
                    {"id": 41, "text": "所以继续。"},
                ]
            values = [
                {"id": cue_id, "text": f"译文{cue_id}。"}
                for cue_id in ids
            ]
            if ids[0] == 1:
                values[-1]["text"] = "很容易复制，"
            if ids[0] == 41:
                values[0]["text"] = "容易复制，所以继续。"
            return values

        client.translate_subtitle_batch = translate_batch
        translated, metadata = client.translate_semantic_batches_parallel(
            cues,
            global_plan=plan,
            max_parallel=2,
        )

        self.assertEqual(calls, [list(range(1, 41)), list(range(41, 81)), [40, 41]])
        by_id = {int(item["id"]): item["text"] for item in translated}
        self.assertEqual(by_id[40], "很容易，")
        self.assertEqual(by_id[41], "所以继续。")
        self.assertEqual(metadata[-1]["kind"], "boundary_repair")

    def test_subtitle_global_plan_falls_back_to_compact_boundary_batches_after_two_lengths(
        self,
    ) -> None:
        client = MiniMaxClient(api_key="key", region="cn")
        calls = []
        compact_plan = {
            "summary": "The complete argument.",
            "terminology": [{"source": "cell", "target": "细胞"}],
            "speaker_tone": "Conversational science narration.",
            "style_rules": ["Use natural concise Chinese."],
            "semantic_sections": [
                {"start_id": 1, "end_id": 4, "summary": "Cells."},
            ],
        }
        boundaries = {
            "boundaries": [
                {"id": 1, "continues_previous": False},
                {"id": 2, "continues_previous": True},
                {"id": 3, "continues_previous": False},
                {"id": 4, "continues_previous": True},
            ]
        }

        def complete(messages, **_kwargs):
            payload = json.loads(messages[1]["content"])
            calls.append(payload)
            if len(calls) <= 2:
                raise RuntimeError(
                    "MiniMax stream terminated without completing the "
                    "response (finish_reason=length)"
                )
            if len(calls) == 3:
                return json.dumps(compact_plan, ensure_ascii=False)
            return json.dumps(boundaries, ensure_ascii=False)

        client._complete = complete
        result = client.plan_subtitle_translation(
            [
                {"id": cue_id, "text": f"Caption {cue_id}"}
                for cue_id in range(1, 5)
            ]
        )

        self.assertEqual(
            result["semantic_sentences"],
            [
                {"start_id": 1, "end_id": 2},
                {"start_id": 3, "end_id": 4},
            ],
        )
        self.assertEqual(client.last_translation_generation_calls, 4)
        self.assertNotIn("semantic_sentences", calls[2]["schema"])
        self.assertEqual(calls[3]["contract"]["expected_ids"], [1, 2, 3, 4])

    def test_semantic_boundary_fallback_retries_only_invalid_core_batch(
        self,
    ) -> None:
        client = MiniMaxClient(api_key="key", region="cn")
        calls = []
        compact_plan = {
            "summary": "Whole video.",
            "terminology": [],
            "speaker_tone": "Conversational.",
            "style_rules": ["Use natural Chinese."],
            "semantic_sections": [
                {"start_id": 1, "end_id": 2, "summary": "Section."},
            ],
        }

        def complete(messages, **_kwargs):
            payload = json.loads(messages[1]["content"])
            calls.append(payload)
            if len(calls) <= 2:
                raise RuntimeError(
                    "MiniMax stream terminated without completing the "
                    "response (finish_reason=length)"
                )
            if len(calls) == 3:
                return json.dumps(compact_plan)
            if len(calls) == 4:
                return json.dumps(
                    {
                        "boundaries": [
                            {"id": 1, "continues_previous": False}
                        ]
                    }
                )
            return json.dumps(
                {
                    "boundaries": [
                        {"id": 1, "continues_previous": False},
                        {"id": 2, "continues_previous": True},
                    ]
                }
            )

        client._complete = complete
        result = client.plan_subtitle_translation(
            [{"id": 1, "text": "One"}, {"id": 2, "text": "continued"}]
        )

        self.assertEqual(
            result["semantic_sentences"],
            [{"start_id": 1, "end_id": 2}],
        )
        self.assertEqual(client.last_translation_generation_calls, 5)
        self.assertIn("contract_repair", calls[4])
        self.assertEqual(calls[4]["contract"]["expected_ids"], [1, 2])

    def test_semantic_boundary_batches_limit_each_completion_to_32_cues(
        self,
    ) -> None:
        client = MiniMaxClient(api_key="key", region="cn")
        batch_ids = []

        def complete(messages, **_kwargs):
            payload = json.loads(messages[1]["content"])
            expected_ids = payload["contract"]["expected_ids"]
            batch_ids.append(expected_ids)
            return json.dumps(
                {
                    "boundaries": [
                        {"id": cue_id, "continues_previous": False}
                        for cue_id in expected_ids
                    ]
                }
            )

        client._complete = complete
        cues = [
            {"id": cue_id, "text": f"Sentence {cue_id}."}
            for cue_id in range(1, 66)
        ]
        result = client._plan_subtitle_translation_in_boundary_batches(
            cues,
            target_locale="zh_cn",
            generation_calls=0,
            global_plan={
                "summary": "A complete transcript.",
                "terminology": [],
                "speaker_tone": "Conversational.",
                "style_rules": ["Use natural Chinese."],
                "semantic_sections": [
                    {"start_id": 1, "end_id": 30, "summary": "Part one."},
                    {"start_id": 31, "end_id": 60, "summary": "Part two."},
                    {"start_id": 61, "end_id": 65, "summary": "Part three."},
                ],
            },
        )

        self.assertEqual([len(ids) for ids in batch_ids], [32, 32, 1])
        self.assertEqual(len(result["semantic_sentences"]), 65)

    def test_semantic_boundary_enforces_12_cue_window_without_model_retry(
        self,
    ) -> None:
        client = MiniMaxClient(api_key="key", region="cn")
        calls = []

        def complete(messages, **_kwargs):
            payload = json.loads(messages[1]["content"])
            calls.append(payload)
            expected_ids = payload["contract"]["expected_ids"]
            return json.dumps(
                {
                    "boundaries": [
                        {
                            "id": cue_id,
                            "continues_previous": cue_id != expected_ids[0],
                        }
                        for cue_id in expected_ids
                    ]
                }
            )

        client._complete = complete
        cues = [
            {"id": cue_id, "text": f"fragment {cue_id}"}
            for cue_id in range(1, 33)
        ]
        result = client._plan_subtitle_translation_in_boundary_batches(
            cues,
            target_locale="zh_cn",
            generation_calls=0,
            global_plan={
                "summary": "A complete transcript.",
                "terminology": [],
                "speaker_tone": "Conversational.",
                "style_rules": ["Use natural Chinese."],
                "semantic_sections": [
                    {"start_id": 1, "end_id": 32, "summary": "All cues."}
                ],
            },
        )

        self.assertEqual(len(calls), 1)
        self.assertTrue(
            all(
                sentence["end_id"] - sentence["start_id"] + 1 <= 12
                for sentence in result["semantic_sentences"]
            )
        )

    def test_semantic_boundary_fallback_accepts_complete_bare_array(self) -> None:
        client = MiniMaxClient(api_key="key", region="cn")
        bare_boundaries = [
            {"id": 1, "continues_previous": False},
            {"id": 2, "continues_previous": True},
        ]
        client._complete = lambda *_args, **_kwargs: json.dumps(
            bare_boundaries
        )

        result = client._plan_subtitle_translation_in_boundary_batches(
            [{"id": 1, "text": "One"}, {"id": 2, "text": "continued"}],
            target_locale="zh_cn",
            generation_calls=0,
            global_plan={
                "summary": "One sentence.",
                "terminology": [],
                "speaker_tone": "Conversational.",
                "style_rules": ["Natural Chinese."],
                "semantic_sections": [
                    {"start_id": 1, "end_id": 2, "summary": "Sentence."}
                ],
            },
        )

        self.assertEqual(
            result["semantic_sentences"],
            [{"start_id": 1, "end_id": 2}],
        )
        self.assertEqual(client.last_translation_generation_calls, 1)

    def test_semantic_boundary_caps_overlong_sentence_at_cue_boundary(
        self,
    ) -> None:
        client = MiniMaxClient(api_key="key", region="cn")
        calls = []

        def complete(messages, **_kwargs):
            calls.append(json.loads(messages[1]["content"]))
            return json.dumps(
                [
                    {
                        "id": cue_id,
                        "continues_previous": cue_id != 1,
                    }
                    for cue_id in range(1, 14)
                ]
            )

        client._complete = complete
        result = client._plan_subtitle_translation_in_boundary_batches(
            [
                {"id": cue_id, "text": f"fragment {cue_id}"}
                for cue_id in range(1, 14)
            ],
            target_locale="zh_cn",
            generation_calls=0,
            global_plan={
                "summary": "One long sentence.",
                "terminology": [],
                "speaker_tone": "Conversational.",
                "style_rules": ["Natural Chinese."],
                "semantic_sections": [
                    {"start_id": 1, "end_id": 13, "summary": "Sentence."}
                ],
            },
        )

        self.assertEqual(
            result["semantic_sentences"],
            [
                {"start_id": 1, "end_id": 12},
                {"start_id": 13, "end_id": 13},
            ],
        )
        self.assertEqual(len(calls), 1)

    def test_semantic_boundary_conflict_uses_terminal_punctuation_locally(
        self,
    ) -> None:
        client = MiniMaxClient(api_key="key", region="cn")
        calls = []
        conflicting = {
            "boundaries": [
                {"id": 1, "continues_previous": False},
                {"id": 2, "continues_previous": True},
            ]
        }

        def complete(messages, **_kwargs):
            payload = json.loads(messages[1]["content"])
            calls.append(payload)
            return json.dumps(conflicting)

        client._complete = complete
        result = client._plan_subtitle_translation_in_boundary_batches(
            [
                {"id": 1, "text": "What?"},
                {"id": 2, "text": "A new answer."},
            ],
            target_locale="zh_cn",
            generation_calls=0,
            global_plan={
                "summary": "Interview.",
                "terminology": [],
                "speaker_tone": "Conversational.",
                "style_rules": ["Natural Chinese."],
                "semantic_sections": [
                    {"start_id": 1, "end_id": 2, "summary": "Exchange."}
                ],
            },
        )

        self.assertEqual(
            result["semantic_sentences"],
            [
                {"start_id": 1, "end_id": 1},
                {"start_id": 2, "end_id": 2},
            ],
        )
        self.assertEqual(len(calls), 1)

    def test_subtitle_batch_retries_only_its_core_ids_with_overlap_context(
        self,
    ) -> None:
        calls = []
        responses = [
            {"translations": [{"id": 20, "text": "错误上下文。"}]},
            {
                "translations": [
                    {"id": 21, "text": "第一条。"},
                    {"id": 22, "text": "第二条。"},
                ]
            },
        ]

        def transport(url, headers, payload, timeout):
            calls.append(payload)
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                responses[len(calls) - 1],
                                ensure_ascii=False,
                            )
                        }
                    }
                ],
                "base_resp": {"status_code": 0},
            }

        client = MiniMaxClient(
            api_key="key",
            region="cn",
            transport=transport,
        )
        translated = client.translate_subtitle_batch(
            [
                {"id": 21, "text": "First."},
                {"id": 22, "text": "Second."},
            ],
            context_before=[
                {"id": 20, "text": "Before.", "translated_text": "前文。"}
            ],
            context_after=[{"id": 23, "text": "After."}],
            global_plan={
                "summary": "Whole video.",
                "terminology": [],
                "speaker_tone": "Conversational.",
                "style_rules": ["Natural Chinese."],
                "semantic_sections": [
                    {"start_id": 1, "end_id": 30, "summary": "Section."}
                ],
            },
        )

        self.assertEqual([item["id"] for item in translated], [21, 22])
        self.assertEqual(len(calls), 2)
        retry_prompt = json.loads(calls[1]["messages"][1]["content"])
        self.assertEqual(retry_prompt["contract"]["expected_ids"], [21, 22])
        self.assertEqual(retry_prompt["context_before"][0]["id"], 20)
        self.assertEqual(retry_prompt["context_after"][0]["id"], 23)
        self.assertIn("contract_repair", retry_prompt)

    def test_subtitle_batch_repairs_target_only_adjacent_duplication(
        self,
    ) -> None:
        client = MiniMaxClient(api_key="key", region="cn")
        calls = []
        responses = [
            {
                "translations": [
                    {"id": 40, "text": "因为它是用肠衣做的。"},
                    {"id": 41, "text": "肠衣做的。"},
                ]
            },
            {
                "translations": [
                    {"id": 40, "text": "因为它是由"},
                    {"id": 41, "text": "肠衣制成的。"},
                ]
            },
        ]

        def complete(messages, **_kwargs):
            calls.append(json.loads(messages[1]["content"]))
            return json.dumps(responses[len(calls) - 1], ensure_ascii=False)

        client._complete = complete
        translated = client.translate_subtitle_batch(
            [
                {"id": 40, "text": "digested because it is made out of"},
                {"id": 41, "text": "sausage casing."},
            ],
            context_before=[],
            context_after=[],
            global_plan={
                "summary": "A robot.",
                "terminology": [],
                "speaker_tone": "Conversational.",
                "style_rules": ["Natural Chinese."],
                "semantic_sections": [
                    {"start_id": 40, "end_id": 41, "summary": "Ending."}
                ],
            },
        )

        self.assertEqual(
            [item["text"] for item in translated],
            ["因为它是由", "肠衣制成的。"],
        )
        self.assertEqual(len(calls), 2)
        self.assertIn(
            "相邻字幕块",
            calls[1]["contract_repair"]["instruction"],
        )

    def test_subtitle_batch_retries_stream_length_failure_inside_batch(
        self,
    ) -> None:
        client = MiniMaxClient(api_key="key", region="cn")
        calls = []
        completion_options = []

        def complete(messages, **kwargs):
            calls.append(json.loads(messages[1]["content"]))
            completion_options.append(kwargs)
            if len(calls) == 1:
                raise RuntimeError(
                    "MiniMax stream terminated without completing the "
                    "response (finish_reason=length)"
                )
            return json.dumps(
                {"translations": [{"id": 7, "text": "成功。"}]},
                ensure_ascii=False,
            )

        client._complete = complete
        translated = client.translate_subtitle_batch(
            [{"id": 7, "text": "Success."}],
            context_before=[],
            context_after=[],
            global_plan={
                "summary": "Whole video.",
                "terminology": [],
                "speaker_tone": "Conversational.",
                "style_rules": ["Natural Chinese."],
                "semantic_sections": [
                    {"start_id": 1, "end_id": 10, "summary": "Section."}
                ],
            },
        )

        self.assertEqual(translated, [{"id": 7, "text": "成功。"}])
        self.assertEqual(len(calls), 2)
        self.assertEqual(
            completion_options[0]["max_completion_tokens"], 16384
        )
        self.assertIn("finish_reason=length", calls[1]["contract_repair"]["reason"])

    def test_subtitle_batch_exposes_fallback_only_after_two_16k_length_failures(
        self,
    ) -> None:
        client = MiniMaxClient(api_key="key", region="cn")
        options = []

        def complete(_messages, **kwargs):
            options.append(kwargs)
            raise RuntimeError(
                "MiniMax stream terminated without completing the "
                "response (finish_reason=length)"
            )

        client._complete = complete
        with self.assertRaises(MiniMaxBatchLengthError):
            client.translate_subtitle_batch(
                [{"id": 7, "text": "Success."}],
                context_before=[],
                context_after=[],
                global_plan={
                    "summary": "Whole video.",
                    "terminology": [],
                    "speaker_tone": "Conversational.",
                    "style_rules": ["Natural Chinese."],
                    "semantic_sections": [
                        {"start_id": 1, "end_id": 10, "summary": "Section."}
                    ],
                },
            )

        self.assertEqual(len(options), 2)
        self.assertEqual(
            [item["max_completion_tokens"] for item in options],
            [16384, 16384],
        )

    def test_empty_continuation_cue_is_deterministically_resegmented(self) -> None:
        cues = [
            SubtitleCue(1, 0, 3000, "what you can do with them with"),
            SubtitleCue(2, 3000, 4000, "arithmetic operations"),
        ]
        result, affected = resegment_empty_translations(
            cues,
            [
                {"id": 1, "text": "看看能用算术运算对它们做些什么。"},
                {"id": 2, "text": ""},
            ],
        )
        self.assertEqual(affected, [1, 2])
        self.assertTrue(result[0]["text"])
        self.assertTrue(result[1]["text"])
        self.assertEqual(
            "".join(str(item["text"]) for item in result),
            "看看能用算术运算对它们做些什么。",
        )

    def test_title_only_candidate_is_downgraded_to_safe_copy(self) -> None:
        generated = CandidateIntelligence(
            topic_fit=90,
            selection_reason="模型声称视频提供了充分实验依据并证明了某个尚未给出的结论。",
            chinese_title="宇宙为什么不断膨胀",
            intro="视频通过多个实验和观测证明暗能量正在推动宇宙不断加速膨胀。",
            tags=["宇宙", "暗能量", "实验"],
        )
        safe = constrain_to_available_facts(
            generated,
            {
                "source_title": "Why is the universe expanding?",
                "topic": "宇宙 科普",
                "source_description": "",
                "views": 100,
                "likes": 10,
                "comments": 2,
            },
        )
        self.assertIn("尚未取得视频简介或字幕", safe.selection_reason)
        self.assertIn("取得字幕后复核", safe.intro)
        self.assertNotIn("暗能量", safe.tags)


class SubtitleCompletenessReviewTest(unittest.TestCase):
    def _global_plan(self) -> dict:
        return {
            "summary": "Gravitational lensing.",
            "terminology": [],
            "speaker_tone": "Explanatory.",
            "style_rules": ["Natural Chinese."],
            "semantic_sections": [
                {"start_id": 43, "end_id": 47, "summary": "Lensing."}
            ],
            "semantic_sentences": [
                {"start_id": 43, "end_id": 47}
            ],
        }

    def test_translate_batch_prompt_uses_semantic_sentences(self) -> None:
        client = MiniMaxClient(api_key="key", region="cn")
        calls = []

        def complete(messages, **_kwargs):
            calls.append(json.loads(messages[1]["content"]))
            return json.dumps(
                {
                    "translations": [
                        {"id": 45, "text": "相对于其真实位置。"},
                        {"id": 46, "text": "下面是这一效应的模拟。"},
                    ]
                },
                ensure_ascii=False,
            )

        client._complete = complete
        client.translate_subtitle_batch(
            [
                {"id": 45, "text": "near the sun compared to their actual"},
                {"id": 46, "text": "position. Here is a simulation of this"},
            ],
            context_before=[{"id": 44, "text": "images of nearby stars"}],
            context_after=[{"id": 47, "text": "effect as observed."}],
            global_plan=self._global_plan(),
        )

        prompt = calls[0]
        self.assertEqual(
            prompt["semantic_sentences"],
            [{"start_id": 43, "end_id": 47}],
        )
        rules = " ".join(str(rule) for rule in prompt["contract"]["rules"])
        self.assertIn("semantic_sentences", rules)
        self.assertIn("完整、通顺的中文句子", rules)
        self.assertIn("句末字幕块必须承载", rules)

class CreatorPresetTest(unittest.TestCase):
    def test_presets_are_seeded_as_authorized_watchlist_entries(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            service = TransferService(
                Settings(
                    root=root,
                    database=root / "data.db",
                    work_dir=root / "work",
                    model_path=root / "model.json",
                )
            )
            service.initialize()
            result = service.seed_creator_presets()
            self.assertEqual(result["installed"], 4)
            self.assertEqual(
                [item["name"] for item in result["excluded"]], ["3Blue1Brown"]
            )
            creators = service.store.list_creators(enabled_only=False)
            self.assertEqual(len(creators), 4)
            self.assertEqual(
                {creator["license_status"] for creator in creators},
                {"authorized"},
            )
            self.assertTrue(
                all(creator["authorization_ref"] for creator in creators)
            )
            self.assertTrue(
                {"biology", "physics", "mathematics", "artificial_intelligence"}
                == {
                    preset["category"]
                    for preset in __import__(
                        "transfer_hub.presets", fromlist=["creator_presets"]
                    ).creator_presets()
                }
            )


if __name__ == "__main__":
    unittest.main()
