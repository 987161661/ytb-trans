from transfer_hub.discovery import YouTubeDiscovery


def test_topic_discovery_falls_back_to_ytdlp_when_api_is_unreachable():
    discovery = YouTubeDiscovery("configured-key", "US", "zh-Hans")
    discovery._search = lambda **_kwargs: (_ for _ in ()).throw(
        RuntimeError("network unavailable")
    )
    discovery._discover_topic_with_ytdlp = lambda topic: [topic]

    assert discovery.discover_topic("physics explainer") == ["physics explainer"]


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
