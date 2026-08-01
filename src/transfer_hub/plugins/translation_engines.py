from __future__ import annotations

from typing import Any, Protocol

from transfer_hub.core.translation import (
    SubtitleTranslationRequest,
    SubtitleTranslationResult,
)


class MiniMaxTranslationPort(Protocol):
    last_translation_generation_calls: int

    def translate_subtitles_once(
        self,
        cues: list[dict[str, Any]],
        *,
        target_locale: str,
    ) -> list[dict[str, Any]]:
        ...

    def translate_subtitle_segments(
        self,
        cues: list[dict[str, Any]],
        *,
        target_locale: str,
        batch_tokens: int,
        max_parallel: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        ...


class WholeTranscriptTranslationEngine:
    engine_id = "whole-transcript"
    engine_version = "whole-transcript-v1"

    def __init__(self, client: MiniMaxTranslationPort) -> None:
        self._client = client

    def translate(
        self, request: SubtitleTranslationRequest
    ) -> SubtitleTranslationResult:
        translations = self._client.translate_subtitles_once(
            [dict(cue) for cue in request.cues],
            target_locale=request.target_locale,
        )
        return SubtitleTranslationResult(
            engine_id=self.engine_id,
            engine_version=self.engine_version,
            translations=tuple(dict(item) for item in translations),
            generation_calls=int(
                self._client.last_translation_generation_calls
            ),
        )


class TokenSegmentParallelTranslationEngine:
    engine_id = "token-segment-parallel"
    engine_version = "token-segment-parallel-v1"

    def __init__(
        self,
        client: MiniMaxTranslationPort,
        *,
        batch_tokens: int = 8_000,
        max_parallel: int = 4,
    ) -> None:
        if batch_tokens < 2_000:
            raise ValueError("translation batch tokens must be at least 2000")
        if max_parallel < 1:
            raise ValueError("translation parallelism must be positive")
        self._client = client
        self._batch_tokens = batch_tokens
        self._max_parallel = max_parallel

    def translate(
        self, request: SubtitleTranslationRequest
    ) -> SubtitleTranslationResult:
        translations, segments = self._client.translate_subtitle_segments(
            [dict(cue) for cue in request.cues],
            target_locale=request.target_locale,
            batch_tokens=self._batch_tokens,
            max_parallel=self._max_parallel,
        )
        return SubtitleTranslationResult(
            engine_id=self.engine_id,
            engine_version=self.engine_version,
            translations=tuple(dict(item) for item in translations),
            segments=tuple(dict(item) for item in segments),
            # Segment calls execute concurrently on one transport.  The client
            # exposes only a process-wide last-call counter, so reporting an
            # invented aggregate would make receipts misleading.
            generation_calls=None,
        )
