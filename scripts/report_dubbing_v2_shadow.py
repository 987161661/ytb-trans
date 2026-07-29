from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from transfer_hub.dubbing.contracts import PROTOCOL, SourceAudioAnalysis
from transfer_hub.dubbing.core import DubbingScriptBuilder
from transfer_hub.dubbing.subtitles import parse_srt


def _video_duration_ms(path: Path) -> int:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=nokey=1:noprint_wrappers=1",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return round(float(completed.stdout.strip()) * 1000)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("historical_localization", type=Path)
    parser.add_argument("v2_shadow", type=Path)
    args = parser.parse_args()
    historical = args.historical_localization.resolve()
    shadow = args.v2_shadow.resolve()

    cues = parse_srt(
        (historical / "target_language_srt.srt").read_text(
            encoding="utf-8-sig"
        )
    )
    analysis_payload = json.loads(
        (shadow / "source_audio_analysis.json").read_text(encoding="utf-8")
    )
    analysis = SourceAudioAnalysis.from_dict(analysis_payload)
    builder = DubbingScriptBuilder(max_speaker_gap_ms=3_000)
    speaker_split_blockers: list[dict[str, Any]] = []
    missing_turn_blockers: list[dict[str, Any]] = []
    for cue in cues:
        turns = builder._turns_for_cue(cue, analysis.turns)
        if not turns:
            nearest = builder._nearest_turn_for_cue(cue, analysis.turns)
            if nearest is None:
                missing_turn_blockers.append(
                    {
                        "cue_id": cue.index,
                        "start_ms": cue.start_ms,
                        "end_ms": cue.end_ms,
                        "text": cue.text,
                    }
                )
                continue
            turns = [nearest]
        try:
            builder._split_for_turns(cue.text, turns)
        except ValueError as exc:
            speaker_split_blockers.append(
                {
                    "cue_id": cue.index,
                    "start_ms": cue.start_ms,
                    "end_ms": cue.end_ms,
                    "text": cue.text,
                    "speaker_ids": list(
                        dict.fromkeys(turn.speaker_id for turn in turns)
                    ),
                    "reason": str(exc),
                }
            )

    duration_ms = _video_duration_ms(historical / "origin_video.mp4")
    cues_past_video = [
        {
            "cue_id": cue.index,
            "end_ms": cue.end_ms,
            "overrun_ms": cue.end_ms - duration_ms,
            "text": cue.text,
        }
        for cue in cues
        if cue.end_ms > duration_ms
    ]
    v1 = json.loads(
        (historical / "minimax_tts_receipt.json").read_text(encoding="utf-8")
    )
    v1_segments = v1.get("segments") or []
    rewritten = [
        int(segment.get("chunk") or 0)
        for segment in v1_segments
        if segment.get("rewritten")
    ]
    tempo_outside_v2 = [
        int(segment.get("chunk") or 0)
        for segment in v1_segments
        if not (
            0.97
            <= float((segment.get("fit") or {}).get("applied_tempo") or 1)
            <= 1.03
        )
    ]
    blockers = (
        len(speaker_split_blockers)
        + len(missing_turn_blockers)
        + len(cues_past_video)
    )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "candidate_id": historical.parent.name,
        "publish_task_created": False,
        "historical_input_read_only": True,
        "v1": {
            "protocol": v1.get("protocol"),
            "cue_count": v1.get("cue_count"),
            "chunk_count": v1.get("chunk_count"),
            "semantic_rewrite_count": len(rewritten),
            "semantic_rewrite_chunks": rewritten,
            "tempo_outside_v2_count": len(tempo_outside_v2),
            "tempo_outside_v2_chunks": tempo_outside_v2,
        },
        "v2": {
            "protocol": PROTOCOL,
            "status": (
                "blocked_before_synthesis"
                if blockers
                else "ready_for_synthesis"
            ),
            "source_analysis_cached": bool(
                analysis_payload.get("analysis_input_hash")
            ),
            "detected_speakers": sorted(
                {turn.speaker_id for turn in analysis.turns}
            ),
            "turn_count": len(analysis.turns),
            "speaker_split_without_punctuation": speaker_split_blockers,
            "cues_without_nearby_speaker": missing_turn_blockers,
            "cues_past_video_end": cues_past_video,
        },
        "gates": {
            "zero_semantic_rewrite": None,
            "zero_speech_crop": None,
            "all_segments_validated": None,
            "subtitle_from_aligned_speech": None,
            "final_duration_within_100ms": None,
            "performance_within_1800s": None,
            "input_contract_clear": blockers == 0,
        },
    }
    output = shadow / "shadow_gate_report.json"
    _write_json(output, report)
    print(output)
    return 0 if blockers == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
