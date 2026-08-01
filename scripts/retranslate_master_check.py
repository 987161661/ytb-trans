from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from transfer_hub.config import load_settings
from transfer_hub.dubbing.subtitles import (
    is_non_speech_caption,
    parse_srt,
)
from transfer_hub.service import TransferService
from transfer_hub.subtitle_compare import write_translated_srt
from transfer_hub.subtitle_translation import validate_global_plan


CANDIDATE_ID = "29e25b02-e58c-568b-8f94-b0b62c12c24d"
SOURCE_URL = "https://www.youtube.com/watch?v=q1g65sjQI-4"
OUTPUT_DIR = Path("work/voice-regression-20260801-ai-side-hustles")
REG_INPUT_HASH = "regression-ai-side-hustles-20260801"


def main() -> None:
    settings = load_settings("config.toml")
    service = TransferService(settings)
    root = settings.work_dir / CANDIDATE_ID
    comparison = root / "subtitle-comparison"
    localization = root / "localization"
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
    expected_ids = [int(cue["id"]) for cue in prompt_cues]
    target_locale = settings.target_language
    print("cue_count:", len(prompt_cues), flush=True)

    strategy = "whole_transcript"
    attempts = 0
    try:
        translations = service.minimax.translate_subtitles_once(
            prompt_cues,
            target_locale=target_locale,
        )
        attempts = int(service.minimax.last_translation_generation_calls)
    except Exception as exc:
        print(
            "whole-transcript failed:",
            type(exc).__name__,
            str(exc)[:300],
            flush=True,
        )
        translations, _workflow = (
            service._translate_subtitles_in_semantic_batches(
                prompt_cues,
                target_locale=target_locale,
                workdir=comparison,
                input_hash=REG_INPUT_HASH,
                legacy_raw_path=comparison / "minimax_raw_completion.txt",
            )
        )
        strategy = "semantic_batches"
        attempts = int(service.minimax.last_translation_generation_calls)
    print(
        "strategy:",
        strategy,
        "attempts:",
        attempts,
        "count:",
        len(translations),
        flush=True,
    )

    translated_srt = comparison / "minimax_full_context_zh.srt"
    write_translated_srt(cues, translations, translated_srt)
    print("wrote:", translated_srt, flush=True)

    plan_path = comparison / "semantic_batches" / "global_plan.json"
    if not plan_path.is_file():
        global_plan = service.minimax.plan_subtitle_translation(
            prompt_cues,
            target_locale=target_locale,
        )
        global_plan = validate_global_plan(
            global_plan,
            expected_ids,
            require_semantic_sentences=True,
        )
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        plan_path.write_text(
            json.dumps(
                {
                    "ok": True,
                    "protocol": (
                        "semantic-batched-m3-master-script-v8-"
                        "semantic-sentence-aware"
                    ),
                    "model": service.settings.minimax_model,
                    "input_hash": REG_INPUT_HASH,
                    "cue_count": len(expected_ids),
                    "generation_calls": int(
                        service.minimax.last_translation_generation_calls
                    ),
                    "plan": global_plan,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print("wrote global plan:", plan_path, flush=True)
    else:
        print("global plan exists:", plan_path, flush=True)

    prepared = service.krillin._prepare_contextual_caption(
        SOURCE_URL,
        localization,
        translated_srt,
    )
    print("prepare ok:", prepared.get("ok"), flush=True)
    print("READY_FOR_DUBBING", flush=True)

    dubbing = subprocess.run(
        [
            sys.executable,
            "scripts/regenerate_voice_regression.py",
            CANDIDATE_ID,
            str(OUTPUT_DIR),
        ],
        capture_output=True,
        text=True,
        timeout=60 * 60,
        cwd=str(Path.cwd()),
    )
    print("dubbing returncode:", dubbing.returncode, flush=True)
    if dubbing.returncode != 0:
        print("dubbing stderr:", dubbing.stderr[-3000:], flush=True)
        raise SystemExit(dubbing.returncode)
    print(dubbing.stdout[-3000:], flush=True)
    print("DUBBING_DONE", flush=True)


if __name__ == "__main__":
    main()
