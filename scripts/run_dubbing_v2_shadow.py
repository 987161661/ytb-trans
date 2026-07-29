from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from transfer_hub.adapters.minimax_tts import MiniMaxTTSAdapter
from transfer_hub.config import load_settings
from transfer_hub.dubbing.fallback import IndexTTS2Provider
from transfer_hub.dubbing.pipeline import DubbingPipelineV2


REQUIRED_SOURCE_ARTIFACTS = (
    "target_language_srt.srt",
    "origin_video.mp4",
    "audio_separation/speech_removed.wav",
    "audio_separation/background_preserved.wav",
)


def _emit(event: str, **payload: Any) -> None:
    print(
        json.dumps(
            {
                "at": datetime.now(timezone.utc).isoformat(),
                "event": event,
                **payload,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def _resolve_source(path: Path) -> Path:
    candidate = path.resolve()
    if (candidate / "localization").is_dir():
        candidate = candidate / "localization"
    missing = [
        relative
        for relative in REQUIRED_SOURCE_ARTIFACTS
        if not (candidate / relative).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"shadow source is incomplete: {', '.join(missing)}"
        )
    return candidate


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run speaker-aware-elastic-dubbing-v2 without changing the "
            "historical localization directory or creating a publish task."
        )
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    parser.add_argument("--creator-id", default="")
    args = parser.parse_args()

    source = _resolve_source(args.source)
    output = args.output.resolve()
    if output == source or source in output.parents:
        raise ValueError(
            "shadow output must be a sibling of the historical localization "
            "directory, never that directory or one of its children"
        )
    if output.name.casefold() == "localization":
        raise ValueError("refusing to use a production localization directory")

    settings = load_settings(args.config)
    if settings.dubbing_rollout_mode != "shadow":
        raise ValueError(
            "shadow runner requires dubbing_v2.rollout_mode = 'shadow'"
        )
    creator_id = args.creator_id.strip() or source.parent.name
    pipeline = DubbingPipelineV2(
        settings,
        primary_provider=MiniMaxTTSAdapter(settings),
        fallback_provider=IndexTTS2Provider(settings),
    )

    _emit(
        "shadow_started",
        protocol=settings.dubbing_protocol,
        source=str(source),
        output=str(output),
        creator_id=creator_id,
        publish=False,
    )

    def report(stage: str, status: str, payload: dict[str, Any]) -> None:
        _emit(
            "stage",
            stage=stage,
            status=status,
            details=payload,
        )

    receipt = pipeline.run(
        source / "target_language_srt.srt",
        source / "origin_video.mp4",
        source / "audio_separation" / "speech_removed.wav",
        output,
        background_audio=(
            source / "audio_separation" / "background_preserved.wav"
        ),
        creator_id=creator_id,
        stage_callback=report,
    )
    _emit(
        "shadow_succeeded",
        receipt=str(output / "dubbing_run_receipt.json"),
        provider=receipt["provider"],
        elapsed_seconds=receipt["elapsed_seconds"],
        performance_gate_passed=receipt["performance_gate_passed"],
        text_conserved=receipt["text_conserved"],
        publish=False,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        _emit(
            "shadow_failed",
            error=f"{type(exc).__name__}: {exc}",
            publish=False,
        )
        raise
