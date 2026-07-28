from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from transfer_hub.config import Settings
from transfer_hub.dedupe import (
    BilibiliSearch,
    classify_candidate_localization,
    match_candidate,
    match_creator,
)
from transfer_hub.models import Candidate
from transfer_hub.service import TransferService


def _payload(results: list[dict]) -> dict:
    return {"code": 0, "message": "OK", "data": {"result": results}}


def _settings(root: Path) -> Settings:
    return Settings(
        root=root,
        database=root / "data.db",
        work_dir=root / "work",
        model_path=root / "model.json",
    )


def _candidate(candidate_id: str = "candidate-1") -> Candidate:
    return Candidate(
        id=candidate_id,
        source_id="YouTubeAbC123",
        source_url="https://www.youtube.com/watch?v=YouTubeAbC123",
        creator_id="creator-external",
        creator_name="Example Science",
        title="Why black holes are not black",
        topic="physics",
        published_at=datetime.now(timezone.utc).isoformat(),
        duration_seconds=601,
    )


class DedupeMatcherTest(unittest.TestCase):
    def test_cached_duplicate_evidence_can_be_reclassified(self) -> None:
        result = classify_candidate_localization(
            {
                "status": "duplicate",
                "matches": [
                    {
                        "title": "【双语字幕】The Map of Mathematics",
                        "confidence": 1.0,
                    }
                ],
            }
        )
        self.assertEqual(result["status"], "localization_opportunity")
        self.assertEqual(result["priority"], 2)

    def test_official_creator_identity_is_high_confidence(self) -> None:
        result = match_creator(
            {"id": "creator-1", "name": "Veritasium"},
            [
                {
                    "mid": 94742590,
                    "uname": "Veritasium真理元素",
                    "usign": "Veritasium中国官方频道",
                    "official_verify": {
                        "desc": "真理元素Veritasium中国官方频道"
                    },
                    "fans": 1_000_000,
                }
            ],
        )
        self.assertEqual(result["status"], "duplicate")
        self.assertGreaterEqual(result["confidence"], 0.95)

    def test_unverified_exact_username_requires_review(self) -> None:
        result = match_creator(
            {"id": "creator-1", "name": "3Blue1Brown"},
            [
                {
                    "mid": 123,
                    "uname": "3Blue-1Brown",
                    "usign": "",
                    "official_verify": {},
                    "fans": 3,
                }
            ],
        )
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["rule"], "exact_username_requires_review")

    def test_source_id_in_video_description_is_high_confidence(self) -> None:
        candidate = _candidate().to_dict()
        result = match_candidate(
            candidate,
            [
                {
                    "bvid": "BV1234567890",
                    "title": "黑洞为何不黑",
                    "description": "转载自 https://youtu.be/YouTubeAbC123",
                    "author": "搬运工",
                    "duration": "10:01",
                }
            ],
            ["YouTubeAbC123"],
        )
        self.assertEqual(result["status"], "localization_opportunity")
        self.assertEqual(result["priority"], 2)
        self.assertTrue(result["eligible_for_localization"])
        self.assertEqual(result["rule"], "youtube_source_id_in_bilibili_metadata")

    def test_plain_fuzzy_title_does_not_auto_reject(self) -> None:
        candidate = _candidate().to_dict()
        result = match_candidate(
            candidate,
            [
                {
                    "bvid": "BV1234567890",
                    "title": "Why black holes might look black",
                    "description": "",
                    "author": "Unrelated",
                    "duration": "03:00",
                }
            ],
            [candidate["title"]],
        )
        self.assertNotEqual(result["status"], "duplicate")

    def test_similar_series_title_with_different_subject_is_clear(self) -> None:
        candidate = _candidate().to_dict()
        candidate.update(
            {
                "title": "The Insane Biology of: The Octopus",
                "creator_name": "Real Science",
                "duration_seconds": 1287,
            }
        )

        result = match_candidate(
            candidate,
            [
                {
                    "bvid": "BV1234567890",
                    "title": "The Insane Biology of: The Platypus",
                    "description": "",
                    "author": "Unrelated uploader",
                    "duration": "16:08",
                }
            ],
            [candidate["title"]],
        )

        self.assertEqual(result["status"], "clear")


class DedupeServiceTest(unittest.TestCase):
    def test_creator_duplicate_disables_creator_and_rejects_existing_queue(self) -> None:
        def transport(search_type: str, _params: dict) -> dict:
            if search_type == "bili_user":
                return _payload(
                    [
                        {
                            "mid": 7,
                            "uname": "Example Science",
                            "usign": "",
                            "official_verify": {
                                "desc": "Example Science 官方账号"
                            },
                            "fans": 10,
                        }
                    ]
                )
            return _payload([])

        with tempfile.TemporaryDirectory() as temp:
            service = TransferService(
                _settings(Path(temp)), BilibiliSearch(transport=transport)
            )
            service.initialize()
            creator = service.add_creator(
                "Example Science", "https://youtube.com/@example"
            )
            item = _candidate()
            item.creator_id = creator["id"]
            service.ingest(item)

            result = service.check_creator_duplicate(creator["id"])

            self.assertEqual(result["action"], "creator_disabled")
            self.assertFalse(service.store.get_creator(creator["id"])["enabled"])
            self.assertEqual(
                service.store.get_candidate(item.id)["state"], "rejected"
            )
            self.assertEqual(len(service.store.list_dedupe_checks()), 1)

    def test_video_duplicate_rejects_candidate_and_persists_evidence(self) -> None:
        def transport(search_type: str, _params: dict) -> dict:
            if search_type == "video":
                return _payload(
                    [
                        {
                            "bvid": "BV1234567890",
                            "title": "【中文配音】黑洞为何不黑",
                            "description": "原视频 YouTubeAbC123",
                            "author": "搬运工",
                            "duration": "10:01",
                        }
                    ]
                )
            return _payload([])

        with tempfile.TemporaryDirectory() as temp:
            service = TransferService(
                _settings(Path(temp)), BilibiliSearch(transport=transport)
            )
            service.initialize()
            item = _candidate()
            service.ingest(item)

            result = service.check_candidate_duplicate(item.id)

            stored = service.store.get_candidate(item.id)
            self.assertEqual(result["action"], "candidate_rejected")
            self.assertEqual(stored["state"], "rejected")
            self.assertEqual(
                stored["metadata"]["dedupe"]["matches"][0]["bvid"],
                "BV1234567890",
            )

    def test_original_audio_duplicate_becomes_priority_two(self) -> None:
        def transport(search_type: str, _params: dict) -> dict:
            if search_type == "video":
                return _payload(
                    [
                        {
                            "bvid": "BV1234567890",
                            "title": "【双语字幕】黑洞为何不黑",
                            "description": "原视频 YouTubeAbC123",
                            "author": "搬运工",
                            "duration": "10:01",
                        }
                    ]
                )
            return _payload([])

        with tempfile.TemporaryDirectory() as temp:
            service = TransferService(
                _settings(Path(temp)), BilibiliSearch(transport=transport)
            )
            service.initialize()
            item = _candidate()
            service.ingest(item)

            result = service.check_candidate_duplicate(item.id)

            self.assertEqual(result["status"], "localization_opportunity")
            self.assertEqual(result["action"], "candidate_priority_2")
            self.assertNotEqual(
                service.store.get_candidate(item.id)["state"], "rejected"
            )

    def test_provider_error_never_excludes(self) -> None:
        def transport(_search_type: str, _params: dict) -> dict:
            raise RuntimeError("captcha")

        with tempfile.TemporaryDirectory() as temp:
            service = TransferService(
                _settings(Path(temp)), BilibiliSearch(transport=transport)
            )
            service.initialize()
            creator = service.add_creator(
                "Example Science", "https://youtube.com/@example"
            )

            result = service.check_creator_duplicate(creator["id"])

            self.assertEqual(result["status"], "error")
            self.assertTrue(service.store.get_creator(creator["id"])["enabled"])

    def test_creator_url_and_video_uploader_fallback_are_supported(self) -> None:
        def transport(search_type: str, _params: dict) -> dict:
            if search_type == "bili_user":
                raise RuntimeError("user search TLS failure")
            return _payload(
                [
                    {
                        "bvid": "BV1WtoTBiEdg",
                        "mid": 88461692,
                        "author": "3Blue1Brown",
                        "title": "【官方双语】毛球定理",
                    },
                    {
                        "bvid": "BV1cx411m78R",
                        "mid": 88461692,
                        "author": "3Blue1Brown",
                        "title": "【官方双语】微积分的本质",
                    },
                ]
            )

        with tempfile.TemporaryDirectory() as temp:
            service = TransferService(
                _settings(Path(temp)), BilibiliSearch(transport=transport)
            )
            service.initialize()
            creator = service.add_creator(
                "3Blue1Brown",
                "https://www.youtube.com/@3blue1brown/videos",
            )

            result = service.check_creator_duplicate(
                "https://www.youtube.com/@3blue1brown"
            )

            self.assertEqual(result["status"], "duplicate")
            self.assertEqual(result["lookup_mode"], "video_uploader_fallback")
            self.assertFalse(service.store.get_creator(creator["id"])["enabled"])

    def test_verified_registry_recovers_when_all_live_searches_fail(self) -> None:
        def transport(_search_type: str, _params: dict) -> dict:
            raise RuntimeError("TLS failure")

        with tempfile.TemporaryDirectory() as temp:
            service = TransferService(
                _settings(Path(temp)), BilibiliSearch(transport=transport)
            )
            service.initialize()
            creator = service.add_creator(
                "3Blue1Brown",
                "https://www.youtube.com/@3blue1brown/videos",
                channel_id="UCYO_jab_esuFRV4b17AJtAw",
            )

            result = service.check_creator_duplicate(creator["id"])

            self.assertEqual(result["status"], "duplicate")
            self.assertEqual(
                result["lookup_mode"], "verified_identity_registry_fallback"
            )
            self.assertEqual(result["matches"][0]["mid"], "88461692")
            self.assertIn("evidence_url", result)


if __name__ == "__main__":
    unittest.main()
