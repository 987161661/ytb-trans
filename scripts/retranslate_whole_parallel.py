from __future__ import annotations

import json
import time

from transfer_hub.config import load_settings
from transfer_hub.dubbing.subtitles import (
    is_non_speech_caption,
    parse_srt,
)
from transfer_hub.service import TransferService


CANDIDATE_ID = "29e25b02-e58c-568b-8f94-b0b62c12c24d"


def main() -> None:
    settings = load_settings("config.toml")
    service = TransferService(settings)
    root = settings.work_dir / CANDIDATE_ID
    comparison = root / "subtitle-comparison"
    srt_path = comparison / "english_in_media.en.srt"
    cues = [
        cue
        for cue in parse_srt(srt_path.read_text(encoding="utf-8-sig"))
        if not is_non_speech_caption(cue.text)
    ]
    prompt_cues = [
        {
            "id": cue.index,
            "start_ms": cue.start_ms,
            "end_ms": cue.end_ms,
            "duration_ms": cue.end_ms - cue.start_ms,
            "text": cue.text,
        }
        for cue in cues
    ]
    started = time.monotonic()
    try:
        translations = service.minimax.translate_subtitles_once(
            prompt_cues,
            target_locale=settings.target_language,
        )
        print(
            "SUCCESS attempts:",
            service.minimax.last_translation_generation_calls,
            "elapsed:",
            round(time.monotonic() - started, 1),
            "count:",
            len(translations),
            flush=True,
        )
        sample = (
            translations[:3]
            + translations[len(translations) // 2 : len(translations) // 2 + 3]
            + translations[-3:]
        )
        for item in sample:
            print(
                item["id"],
                json.dumps(item["text"], ensure_ascii=False),
                flush=True,
            )
    except Exception as exc:
        print(
            "FAILED attempts:",
            service.minimax.last_translation_generation_calls,
            "elapsed:",
            round(time.monotonic() - started, 1),
            flush=True,
        )
        print(type(exc).__name__, str(exc)[:500], flush=True)
    print("PARALLEL_DONE", flush=True)


if __name__ == "__main__":
    main()
