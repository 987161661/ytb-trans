from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

from transfer_hub.adapters.minimax import MiniMaxClient
from transfer_hub.config import load_settings
from transfer_hub.dubbing.contracts import DubbingScript
from transfer_hub.dubbing.contracts import SubtitleCue
from transfer_hub.dubbing.master_script import (
    load_chinese_master_script,
    write_chinese_master_script,
)
from transfer_hub.dubbing.semantic_speech import FrozenMasterSemanticSpeechPlanner
from transfer_hub.dubbing.subtitles import format_srt, parse_srt
from transfer_hub.dubbing.voxcpm import VoxCPMReferencePipeline
from transfer_hub.dubbing.spoken_text import (
    IdentitySpokenTextPlanner,
    MiniMaxSpeechEquivalenceReviewer,
    MiniMaxSpokenTextPlanner,
)


class FrozenSpokenTextPlanner:
    """Replay the completed video's audited pronunciation plan verbatim."""

    def plan(self, script: DubbingScript, workdir: Path) -> DubbingScript:
        plan_path = workdir / "spoken_text_plan.json"
        if not plan_path.is_file():
            return IdentitySpokenTextPlanner().plan(script, workdir)
        payload = json.loads(plan_path.read_text(encoding="utf-8"))
        readings = {
            str(item["id"]): str(item["spoken_text"])
            for item in payload.get("utterances") or ()
        }
        expected_ids = {item.utterance_id for item in script.utterances}
        if set(readings) != expected_ids:
            raise ValueError(
                "frozen pronunciation plan does not match regression sentences"
            )
        return replace(
            script,
            utterances=tuple(
                replace(item, spoken_text=readings[item.utterance_id])
                for item in script.utterances
            ),
        )


def _candidate_inputs(root: Path, candidate_id: str) -> dict[str, Path]:
    candidate = root / "work" / candidate_id
    localization = candidate / "localization"
    source_choices = (
        candidate / "subtitle-comparison" / "english_spoken_in_media.en.srt",
        candidate / "subtitle-comparison" / "english_in_media.en.srt",
    )
    source_subtitle = next((path for path in source_choices if path.is_file()), None)
    if source_subtitle is None:
        raise FileNotFoundError("candidate has no in-media English subtitle")
    paths = {
        "master": localization / "chinese_master_script.json",
        "target": localization / "target_language_srt.srt",
        "video": localization / "origin_video.mp4",
        "speech": localization / "audio_separation" / "speech_removed.wav",
        "source": source_subtitle,
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"candidate regression inputs missing: {missing}")
    return paths


def _rebase_cues(
    cues: list[SubtitleCue],
    *,
    start_ms: int,
    end_ms: int,
    allowed_ids: set[int] | None = None,
    fully_contained: bool = False,
) -> list[SubtitleCue]:
    result = []
    for cue in cues:
        if allowed_ids is not None and cue.index not in allowed_ids:
            continue
        if fully_contained and (
            cue.start_ms < start_ms or cue.end_ms > end_ms
        ):
            continue
        clipped_start = max(cue.start_ms, start_ms)
        clipped_end = min(cue.end_ms, end_ms)
        if clipped_end <= clipped_start:
            continue
        result.append(
            SubtitleCue(
                index=cue.index,
                start_ms=clipped_start - start_ms,
                end_ms=clipped_end - start_ms,
                text=cue.text,
            )
        )
    return result


def _prepare_workdir(
    root: Path,
    candidate_id: str,
    output_dir: Path,
    *,
    start_ms: int | None,
    end_ms: int | None,
) -> tuple[Path, Path, Path, Path]:
    inputs = _candidate_inputs(root, candidate_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    master = load_chinese_master_script(inputs["master"])
    source = parse_srt(inputs["source"].read_text(encoding="utf-8-sig"))
    if start_ms is None and end_ms is None:
        frozen_plan_path = inputs["target"].parent / "voxcpm_sentence_plan.json"
        frozen_plan = json.loads(
            frozen_plan_path.read_text(encoding="utf-8")
        )
        frozen_sentences = frozen_plan.get("sentences") or []
        if not frozen_sentences:
            raise ValueError("completed video has no frozen VoxCPM sentence plan")
        master = [
            SubtitleCue(
                index,
                int(item["start_ms"]),
                int(item["end_ms"]),
                str(item["display_text"]),
            )
            for index, item in enumerate(frozen_sentences, start=1)
        ]
        source = [
            SubtitleCue(
                index,
                int(item["start_ms"]),
                int(item["end_ms"]),
                str(item["source_text"]),
            )
            for index, item in enumerate(frozen_sentences, start=1)
        ]
        semantic_sentences = []
        semantic_start = 1
        previous_semantic_id = None
        for index, item in enumerate(frozen_sentences, start=1):
            semantic_id = str(item["semantic_sentence_id"])
            if (
                previous_semantic_id is not None
                and semantic_id != previous_semantic_id
            ):
                semantic_sentences.append(
                    {"start_id": semantic_start, "end_id": index - 1}
                )
                semantic_start = index
            previous_semantic_id = semantic_id
        semantic_sentences.append(
            {"start_id": semantic_start, "end_id": len(frozen_sentences)}
        )
        write_chinese_master_script(
            master,
            output_dir / "chinese_master_script.json",
            semantic_sentences=semantic_sentences,
        )
        (output_dir / "target_language_srt.srt").write_text(
            format_srt(master, preserve_indices=True), encoding="utf-8"
        )
        (output_dir / "source_language_srt.srt").write_text(
            format_srt(source, preserve_indices=True), encoding="utf-8"
        )
        for checkpoint_name in (
            "spoken_text_plan.json",
        ):
            checkpoint = inputs["target"].parent / checkpoint_name
            if checkpoint.is_file():
                shutil.copy2(checkpoint, output_dir / checkpoint_name)
        return (
            output_dir / "target_language_srt.srt",
            output_dir / "source_language_srt.srt",
            inputs["video"],
            inputs["speech"],
        )
    if start_ms is None or end_ms is None or end_ms <= start_ms:
        raise ValueError("start-ms and end-ms must be supplied together and ordered")
    selected_master = _rebase_cues(
        master,
        start_ms=start_ms,
        end_ms=end_ms,
        fully_contained=True,
    )
    selected_ids = {cue.index for cue in selected_master}
    selected_source = _rebase_cues(
        source,
        start_ms=start_ms,
        end_ms=end_ms,
        allowed_ids=selected_ids,
        fully_contained=True,
    )
    if {cue.index for cue in selected_source} != selected_ids:
        raise ValueError("slice source/master cue IDs differ")
    write_chinese_master_script(
        selected_master,
        output_dir / "chinese_master_script.json",
    )
    (output_dir / "target_language_srt.srt").write_text(
        format_srt(selected_master, preserve_indices=True), encoding="utf-8"
    )
    (output_dir / "source_language_srt.srt").write_text(
        format_srt(selected_source, preserve_indices=True), encoding="utf-8"
    )
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg is required to extract a voice regression slice")
    clipped_speech = output_dir / "source_speech_slice.wav"
    completed = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-ss",
            f"{start_ms / 1000:.3f}",
            "-i",
            str(inputs["speech"]),
            "-t",
            f"{(end_ms - start_ms) / 1000:.3f}",
            "-ac",
            "1",
            "-ar",
            "48000",
            "-c:a",
            "pcm_s16le",
            str(clipped_speech),
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    if completed.returncode:
        raise RuntimeError(f"ffmpeg slice extraction failed: {completed.stderr[-2000:]}")
    # In voice-only mode the media input is used solely as the timeline-duration
    # authority. A WAV therefore avoids creating any rendered video artifact.
    return (
        output_dir / "target_language_srt.srt",
        output_dir / "source_language_srt.srt",
        clipped_speech,
        clipped_speech,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate_id")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--start-ms", type=int)
    parser.add_argument("--end-ms", type=int)
    parser.add_argument(
        "--current-production-strategy",
        action="store_true",
        help=(
            "run the current production semantic-boundary and pronunciation "
            "planners instead of replaying the completed video's frozen plan"
        ),
    )
    args = parser.parse_args()

    settings = load_settings("config.toml")
    output_dir = args.output_dir.resolve()
    target, source, media, speech = _prepare_workdir(
        settings.root,
        args.candidate_id,
        output_dir,
        start_ms=args.start_ms,
        end_ms=args.end_ms,
    )
    minimax = MiniMaxClient(
        api_key=settings.minimax_api_key,
        region=settings.minimax_region,
        model=settings.minimax_model,
        timeout_seconds=settings.minimax_timeout_seconds,
        https_proxy=settings.network_https_proxy,
        max_transient_attempts=settings.minimax_max_transient_attempts,
    )
    spoken_text_planner = (
        MiniMaxSpokenTextPlanner(minimax)
        if args.current_production_strategy
        else FrozenSpokenTextPlanner()
    )
    pipeline = VoxCPMReferencePipeline(
        settings,
        semantic_speech_planner=(
            FrozenMasterSemanticSpeechPlanner()
            if args.current_production_strategy
            else None
        ),
        spoken_text_planner=spoken_text_planner,
        speech_equivalence_reviewer=MiniMaxSpeechEquivalenceReviewer(minimax),
    )
    try:
        result = pipeline.run(
            target,
            source,
            media,
            speech,
            output_dir,
            background_audio=None,
            voice_only=True,
        )
    finally:
        pipeline.release_runtime()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
