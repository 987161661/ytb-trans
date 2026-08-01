from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class SubtitleTranslationRequest:
    cues: tuple[Mapping[str, Any], ...]
    target_locale: str

    def __post_init__(self) -> None:
        if not self.cues:
            raise ValueError("subtitle translation request has no cues")
        if not self.target_locale.strip():
            raise ValueError("subtitle target locale must not be empty")
        ids = [int(cue["id"]) for cue in self.cues]
        if ids != sorted(set(ids)):
            raise ValueError("subtitle cue ids must be unique and ordered")


@dataclass(frozen=True, slots=True)
class SubtitleTranslationResult:
    engine_id: str
    engine_version: str
    translations: tuple[Mapping[str, Any], ...]
    segments: tuple[Mapping[str, Any], ...] = ()
    generation_calls: int | None = None

    def __post_init__(self) -> None:
        if not self.engine_id.strip() or not self.engine_version.strip():
            raise ValueError("translation engine identity must not be empty")
        if not self.translations:
            raise ValueError("translation engine returned no translations")


@runtime_checkable
class SubtitleTranslationEngine(Protocol):
    @property
    def engine_id(self) -> str:
        ...

    @property
    def engine_version(self) -> str:
        ...

    def translate(
        self, request: SubtitleTranslationRequest
    ) -> SubtitleTranslationResult:
        ...
