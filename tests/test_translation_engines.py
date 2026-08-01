from __future__ import annotations

from pathlib import Path

import pytest

from transfer_hub.config import load_settings
from transfer_hub.core.translation import SubtitleTranslationRequest
from transfer_hub.plugins.translation_engines import (
    TokenSegmentParallelTranslationEngine,
    WholeTranscriptTranslationEngine,
)


class FakeMiniMaxTranslationPort:
    last_translation_generation_calls = 2

    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    def translate_subtitles_once(self, cues, *, target_locale):
        self.calls.append(("whole", (cues, target_locale)))
        return [
            {"id": cue["id"], "text": f"中:{cue['text']}"}
            for cue in cues
        ]

    def translate_subtitle_segments(
        self,
        cues,
        *,
        target_locale,
        batch_tokens,
        max_parallel,
    ):
        self.calls.append(
            (
                "segmented",
                (cues, target_locale, batch_tokens, max_parallel),
            )
        )
        translations = [
            {"id": cue["id"], "text": f"并:{cue['text']}"}
            for cue in cues
        ]
        return translations, [
            {
                "start_id": cues[0]["id"],
                "end_id": cues[-1]["id"],
                "estimated_tokens": 123,
            }
        ]


def request() -> SubtitleTranslationRequest:
    return SubtitleTranslationRequest(
        cues=(
            {"id": 1, "text": "hello"},
            {"id": 2, "text": "world"},
        ),
        target_locale="zh_cn",
    )


def test_whole_transcript_engine_hides_provider_call_details() -> None:
    port = FakeMiniMaxTranslationPort()

    result = WholeTranscriptTranslationEngine(port).translate(request())

    assert result.engine_id == "whole-transcript"
    assert result.generation_calls == 2
    assert [item["id"] for item in result.translations] == [1, 2]
    assert port.calls[0][0] == "whole"


def test_token_segment_engine_forwards_budget_and_parallelism() -> None:
    port = FakeMiniMaxTranslationPort()

    result = TokenSegmentParallelTranslationEngine(
        port,
        batch_tokens=8_000,
        max_parallel=4,
    ).translate(request())

    assert result.engine_id == "token-segment-parallel"
    assert result.generation_calls is None
    assert result.segments[0]["start_id"] == 1
    assert port.calls == [
        (
            "segmented",
            (
                [
                    {"id": 1, "text": "hello"},
                    {"id": 2, "text": "world"},
                ],
                "zh_cn",
                8_000,
                4,
            ),
        )
    ]


def test_translation_request_rejects_reordered_or_duplicate_ids() -> None:
    with pytest.raises(ValueError, match="unique and ordered"):
        SubtitleTranslationRequest(
            cues=(
                {"id": 2, "text": "second"},
                {"id": 1, "text": "first"},
            ),
            target_locale="zh_cn",
        )


def test_translation_strategy_is_configurable(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text(
        """
[subtitle_translation]
strategy = "token-segment-parallel"
batch_tokens = 9000
max_parallel = 3
""".strip(),
        encoding="utf-8",
    )

    settings = load_settings(config)

    assert settings.subtitle_translation_strategy == "token-segment-parallel"
    assert settings.subtitle_translation_batch_tokens == 9_000
    assert settings.subtitle_translation_max_parallel == 3


def test_quality_parallel_semantic_strategy_is_configurable(
    tmp_path: Path,
) -> None:
    config = tmp_path / "config.toml"
    config.write_text(
        """
[subtitle_translation]
strategy = "parallel-semantic"
max_parallel = 4
""".strip(),
        encoding="utf-8",
    )

    settings = load_settings(config)

    assert settings.subtitle_translation_strategy == "parallel-semantic"


def test_file_based_production_config_defaults_to_parallel_semantic(
    tmp_path: Path,
) -> None:
    config = tmp_path / "config.toml"
    config.write_text("[app]\n", encoding="utf-8")

    settings = load_settings(config)

    assert settings.subtitle_translation_strategy == "parallel-semantic"
