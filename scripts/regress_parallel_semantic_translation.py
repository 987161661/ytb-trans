from __future__ import annotations

import argparse
import hashlib
import json
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from transfer_hub.adapters.minimax import _translation_quality_errors
from transfer_hub.config import load_settings
from transfer_hub.dubbing.subtitles import parse_srt
from transfer_hub.service import TransferService
from transfer_hub.subtitle_compare import write_translated_srt
from transfer_hub.subtitle_translation import PARALLEL_SEMANTIC_PROTOCOL


CANDIDATES = {
    "ai-side-hustles": "29e25b02-e58c-568b-8f94-b0b62c12c24d",
    "black-hole": "89354573-b9a5-54d7-8725-da3648290271",
}


def normalized_similarity(left: str, right: str) -> float:
    left = "".join(character for character in left if character.isalnum())
    right = "".join(character for character in right if character.isalnum())
    return SequenceMatcher(None, left, right).ratio()


def compare_alignment(
    old_by_id: dict[int, str],
    translations: list[dict[str, Any]],
) -> dict[str, Any]:
    ids = [int(item["id"]) for item in translations]
    new_by_id = {int(item["id"]): str(item["text"]) for item in translations}
    offset_signals = []
    for position, cue_id in enumerate(ids):
        if cue_id not in old_by_id:
            continue
        same = normalized_similarity(new_by_id[cue_id], old_by_id[cue_id])
        alternatives = []
        for offset in range(-4, 5):
            if offset == 0 or not 0 <= position + offset < len(ids):
                continue
            other_id = ids[position + offset]
            if other_id not in old_by_id:
                continue
            alternatives.append(
                (
                    normalized_similarity(
                        new_by_id[cue_id], old_by_id[other_id]
                    ),
                    offset,
                    other_id,
                )
            )
        if not alternatives:
            continue
        best, offset, other_id = max(alternatives)
        if best >= 0.5 and best - same >= 0.25:
            offset_signals.append(
                {
                    "id": cue_id,
                    "best_old_id": other_id,
                    "offset": offset,
                    "same_similarity": round(same, 3),
                    "neighbor_similarity": round(best, 3),
                }
            )
    return {
        "strong_neighbor_offset_count": len(offset_signals),
        "strong_neighbor_offset_ratio": round(
            len(offset_signals) / max(1, len(ids)), 4
        ),
        "signals": offset_signals,
    }


def run_one(service: TransferService, label: str, candidate_id: str) -> None:
    comparison = (
        service.settings.work_dir / candidate_id / "subtitle-comparison"
    )
    old_receipt = json.loads(
        (comparison / "translation_receipt.json").read_text(encoding="utf-8")
    )
    source_path = Path(old_receipt["english_subtitle"])
    old_path = Path(old_receipt["translated_subtitle"])
    source_cues = parse_srt(source_path.read_text(encoding="utf-8-sig"))
    old_cues = parse_srt(old_path.read_text(encoding="utf-8-sig"))
    prompt_cues = [
        {
            "id": cue.index,
            "start_ms": cue.start_ms,
            "end_ms": cue.end_ms,
            "duration_ms": cue.end_ms - cue.start_ms,
            "text": cue.text,
        }
        for cue in source_cues
    ]
    regression_root = comparison / "parallel-semantic-regression-v3"
    input_hash = hashlib.sha256(
        json.dumps(
            {
                "protocol": PARALLEL_SEMANTIC_PROTOCOL,
                "candidate_id": candidate_id,
                "target_locale": service.settings.target_language,
                "cues": prompt_cues,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    print(
        f"START {label} cues={len(prompt_cues)} candidate={candidate_id}",
        flush=True,
    )
    started = time.monotonic()
    translations, workflow = (
        service._translate_subtitles_in_parallel_semantic_batches(
            prompt_cues,
            target_locale=service.settings.target_language,
            workdir=regression_root,
            input_hash=input_hash,
        )
    )
    elapsed = round(time.monotonic() - started, 3)
    quality_errors = _translation_quality_errors(
        translations,
        [int(cue["id"]) for cue in prompt_cues],
        prompt_cues,
    )
    if quality_errors:
        raise RuntimeError("; ".join(quality_errors))
    output_path = comparison / "minimax_parallel_semantic_v3_zh.srt"
    write_translated_srt(source_cues, translations, output_path)
    old_by_id = {cue.index: cue.text for cue in old_cues}
    alignment = compare_alignment(old_by_id, translations)
    receipt = {
        "ok": True,
        "candidate_id": candidate_id,
        "label": label,
        "protocol": PARALLEL_SEMANTIC_PROTOCOL,
        "planner_model": "MiniMax-M2.7-highspeed",
        "translation_model": service.settings.minimax_model,
        "elapsed_seconds": elapsed,
        "cue_count": len(prompt_cues),
        "quality_errors": quality_errors,
        "alignment_vs_old": alignment,
        "workflow": workflow,
        "source_subtitle": str(source_path),
        "old_subtitle": str(old_path),
        "new_subtitle": str(output_path),
    }
    regression_root.mkdir(parents=True, exist_ok=True)
    receipt_path = regression_root / "regression_receipt.json"
    receipt_path.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        "DONE",
        label,
        f"elapsed={elapsed}s",
        f"batches={workflow['batch_count']}",
        f"calls={workflow['generation_calls_this_run']}",
        f"offset_signals={alignment['strong_neighbor_offset_count']}",
        flush=True,
    )
    for batch in workflow["translation_segments"]:
        print(
            "BATCH",
            label,
            batch["index"],
            f"ids={batch['start_id']}-{batch['end_id']}",
            f"elapsed={batch['elapsed_seconds']}s",
            f"calls={batch['generation_calls']}",
            f"cache={batch['cache_hit']}",
            flush=True,
        )
    print(f"WROTE {receipt_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "candidates",
        nargs="*",
        choices=sorted(CANDIDATES),
        default=list(CANDIDATES),
    )
    args = parser.parse_args()
    settings = load_settings("config.toml")
    service = TransferService(settings)
    for label in args.candidates:
        run_one(service, label, CANDIDATES[label])


if __name__ == "__main__":
    main()
