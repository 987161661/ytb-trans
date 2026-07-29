from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from transfer_hub.adapters.minimax import (
    CandidateIntelligence,
    MiniMaxClient,
    MiniMaxTransientError,
    constrain_to_available_facts,
    endpoint_for,
    stream_endpoint_for,
)
from transfer_hub.config import Settings
from transfer_hub.dubbing.contracts import SubtitleCue
from transfer_hub.service import TransferService
from transfer_hub.subtitle_compare import resegment_empty_translations


class MiniMaxAdapterTest(unittest.TestCase):
    def test_region_endpoint_is_whitelisted(self) -> None:
        self.assertEqual(
            endpoint_for("cn"), "https://api.minimaxi.com/v1/chat/completions"
        )
        self.assertEqual(
            endpoint_for("global"), "https://api.minimax.io/v1/chat/completions"
        )
        self.assertEqual(
            stream_endpoint_for("cn"),
            "https://api.minimaxi.com/v1/text/chatcompletion_v2",
        )
        with self.assertRaises(ValueError):
            endpoint_for("auto")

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
        def transport(_endpoint, _headers, _payload, _timeout):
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
            "https://api.minimaxi.com/v1/text/chatcompletion_v2",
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
