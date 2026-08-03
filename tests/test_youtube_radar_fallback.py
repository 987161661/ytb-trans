import json
from types import SimpleNamespace

from transfer_hub.discovery import YouTubeDiscovery
from transfer_hub.models import Candidate, LicenseStatus


def test_creator_search_includes_channel_subscriber_statistics():
    discovery = YouTubeDiscovery("configured-key", "US", "zh-Hans")

    def get_json(endpoint, _params):
        if endpoint == "search":
            return {
                "items": [
                    {
                        "id": {"channelId": "UC-real"},
                        "snippet": {
                            "channelTitle": "Real Creator",
                            "description": "Fixture",
                            "thumbnails": {
                                "high": {"url": "https://example.com/avatar.jpg"}
                            },
                        },
                    }
                ]
            }
        assert endpoint == "channels"
        return {
            "items": [
                {
                    "id": "UC-real",
                    "statistics": {
                        "subscriberCount": "123456",
                        "hiddenSubscriberCount": False,
                        "viewCount": "999999",
                        "videoCount": "80",
                    },
                }
            ]
        }

    discovery._get_json = get_json

    results = discovery.search_creators("Real Creator")

    assert results[0]["subscriber_count"] == 123_456
    assert results[0]["subscriber_count_hidden"] is False


def test_topic_discovery_falls_back_to_ytdlp_when_api_is_unreachable():
    discovery = YouTubeDiscovery("configured-key", "US", "zh-Hans")
    discovery._search = lambda **_kwargs: (_ for _ in ()).throw(
        RuntimeError("network unavailable")
    )
    discovery._discover_topic_with_ytdlp = lambda topic: [topic]

    assert discovery.discover_topic("physics explainer") == ["physics explainer"]


def test_related_topic_discovery_is_seeded_unique_and_excludes_followed_channels():
    discovery = YouTubeDiscovery("", "US", "zh-Hans")

    def topic_candidates(topic):
        return [
            Candidate(
                id=f"candidate-{topic}-{index}",
                source_id=f"{topic}-{index}",
                source_url=f"https://youtube.test/watch?v={topic}-{index}",
                creator_id=f"UC-{topic}-{index}",
                creator_name=f"{topic} creator {index}",
                title=f"{topic} video {index}",
                topic=topic,
                published_at="2026-07-01T00:00:00+00:00",
                license_status=LicenseStatus.UNKNOWN,
                metadata={"channel_id": f"UC-{topic}-{index}"},
            )
            for index in range(12)
        ]

    discovery.discover_topic = topic_candidates

    first = discovery.discover_related_topics(
        ["physics", "AI"],
        limit=10,
        seed="same-seed",
        excluded_source_ids={"physics-0"},
        excluded_channel_ids={"UC-AI-0"},
    )
    second = discovery.discover_related_topics(
        ["physics", "AI"],
        limit=10,
        seed="same-seed",
        excluded_source_ids={"physics-0"},
        excluded_channel_ids={"UC-AI-0"},
    )

    assert [item.source_id for item in first] == [
        item.source_id for item in second
    ]
    assert len({item.source_id for item in first}) == 10
    assert {item.topic for item in first}.issubset({"physics", "AI"})
    assert "physics-0" not in {item.source_id for item in first}
    assert "UC-AI-0" not in {item.creator_id for item in first}
    assert all(
        item.metadata["selection_origin"] == "youtube_related_topic"
        for item in first
    )


def test_creator_discovery_falls_back_to_ytdlp_when_api_is_unreachable():
    discovery = YouTubeDiscovery("configured-key", "US", "zh-Hans")
    discovery._search = lambda **_kwargs: (_ for _ in ()).throw(
        RuntimeError("network unavailable")
    )
    creator = {
        "id": "creator",
        "name": "Creator",
        "channel_id": "UC123",
        "source_url": "https://youtube.com/@creator/videos",
    }
    discovery._discover_with_ytdlp = lambda value: [value["id"]]

    assert discovery.discover_creator(creator) == ["creator"]


def test_creator_ytdlp_fallback_derives_thumbnail_when_flat_entry_omits_it(
    monkeypatch,
):
    discovery = YouTubeDiscovery("", "US", "zh-Hans")
    payload = {
        "entries": [
            {
                "id": "video-id",
                "url": "https://www.youtube.com/watch?v=video-id",
                "title": "Fixture",
                "upload_date": "20260414",
            }
        ]
    }
    monkeypatch.setattr(
        "transfer_hub.discovery.subprocess.run",
        lambda *_args, **_kwargs: SimpleNamespace(stdout=json.dumps(payload)),
    )
    creator = {
        "id": "creator",
        "name": "Creator",
        "source_url": "https://youtube.com/@creator/videos",
    }

    candidates = discovery._discover_with_ytdlp(creator)

    assert candidates[0].thumbnail_url == (
        "https://i.ytimg.com/vi/video-id/hqdefault.jpg"
    )
    assert candidates[0].published_at == "2026-04-14T00:00:00+00:00"


def test_followed_creator_preserves_verified_video_native_localization():
    discovery = YouTubeDiscovery("configured-key", "US", "zh-Hans")
    creator = {
        "id": "mark",
        "name": "Mark Tilbury",
        "channel_id": "UCxgAuX3XZROujMmGphN_scA",
        "source_url": "https://www.youtube.com/@marktilbury/videos",
        "license_status": "authorized",
        "authorization_ref": "user-confirmed://2026-07-28/mark-tilbury",
        "metadata": {
            "native_localization_overrides": {
                "ytAW1_g2IfI": {
                    "audio_language": "zh-CN",
                    "subtitle_language": "zh-Hans",
                    "evidence": "user_verified",
                }
            }
        },
    }
    discovery._search = lambda **_kwargs: [
        {
            "id": "ytAW1_g2IfI",
            "snippet": {
                "channelId": creator["channel_id"],
                "channelTitle": creator["name"],
                "title": "Laziest Ways to Make Money with AI (For Beginners)",
                "publishedAt": "2026-07-25T00:00:00Z",
                "description": "Seven AI methods.",
                "thumbnails": {"high": {"url": "https://example.com/cover.jpg"}},
            },
            "statistics": {"viewCount": "537417", "likeCount": "24296"},
        }
    ]
    discovery._channel_statistics = lambda _channel_id: {}

    candidates = discovery.discover_creator(creator)

    assert candidates[0].metadata["native_localization"] == {
        "audio_language": "zh-CN",
        "subtitle_language": "zh-Hans",
        "evidence": "user_verified",
    }
