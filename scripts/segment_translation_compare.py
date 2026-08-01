from __future__ import annotations

import json
import time

from transfer_hub.adapters.minimax import _translation_quality_errors
from transfer_hub.config import load_settings
from transfer_hub.dubbing.subtitles import (
    is_non_speech_caption,
    parse_srt,
)
from transfer_hub.service import TransferService
from transfer_hub.subtitle_compare import write_translated_srt


CANDIDATE_ID = "29e25b02-e58c-568b-8f94-b0b62c12c24d"
TRANSLATION_MODEL = "MiniMax-M2.7-highspeed"
BATCH_TOKENS = 700
MAX_PARALLEL = 4


def main() -> None:
    settings = load_settings("config.toml")
    service = TransferService(settings)
    root = settings.work_dir / CANDIDATE_ID
    comparison = root / "subtitle-comparison"
    srt_path = comparison / "english_in_media.en.srt"
    receipt_dir = comparison / "parallel-token-segments-v2"
    output_path = comparison / "minimax_parallel_segments_zh.srt"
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
        translations, segments = service.minimax.translate_subtitle_segments(
            prompt_cues,
            target_locale=settings.target_language,
            batch_tokens=BATCH_TOKENS,
            max_segment_cues=20,
            max_parallel=MAX_PARALLEL,
            translation_model=TRANSLATION_MODEL,
            segment_completion_tokens=8_192,
            segment_max_attempts=4,
            segment_timeout_seconds=300,
            transport_max_attempts=3,
            context_cues=0,
            receipt_dir=receipt_dir,
        )
        elapsed = round(time.monotonic() - started, 1)
        print(
            "SEGMENT_SUCCESS segments:",
            len(segments),
            "elapsed:",
            elapsed,
            "count:",
            len(translations),
            flush=True,
        )
        for segment in segments:
            print(
                "  seg",
                segment["start_id"],
                "-",
                segment["end_id"],
                "cues:",
                segment["cue_count"],
                "est_tokens:",
                segment["estimated_tokens"],
                "elapsed:",
                segment["elapsed_seconds"],
                "cache_hit:",
                segment["cache_hit"],
                "calls:",
                segment["generation_calls"],
                flush=True,
            )
        errors = _translation_quality_errors(
            translations,
            [int(cue["id"]) for cue in prompt_cues],
            prompt_cues,
        )
        print(
            "quality_errors:",
            errors if errors else "NONE",
            flush=True,
        )
        if errors:
            raise RuntimeError(
                "parallel translation failed quality gate: "
                + "; ".join(errors)
            )
        write_translated_srt(cues, translations, output_path)
        print("WROTE", output_path, flush=True)
        ids = [int(item["id"]) for item in translations]
        for target in (45, 46, 47, 200, 300, 400):
            if target in ids:
                item = translations[ids.index(target)]
                print(
                    "SAMPLE",
                    item["id"],
                    json.dumps(item["text"], ensure_ascii=False),
                    flush=True,
                )
    except Exception as exc:
        print(
            "SEGMENT_FAILED elapsed:",
            round(time.monotonic() - started, 1),
            flush=True,
        )
        print(type(exc).__name__, str(exc)[:600], flush=True)
    print("COMPARE_DONE", flush=True)


if __name__ == "__main__":
    main()
