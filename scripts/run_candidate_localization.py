from __future__ import annotations

import argparse
import json
import subprocess
import sys
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

from transfer_hub.config import load_settings
from transfer_hub.service import (
    CANDIDATE_INTELLIGENCE_PROTOCOL,
    FULL_CONTEXT_SUBTITLE_PROTOCOL,
    TransferService,
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def emit(event: str, **payload: Any) -> None:
    print(
        json.dumps({"at": now(), "event": event, **payload}, ensure_ascii=False),
        flush=True,
    )


def save_receipt(path: Path, receipt: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def result_summary(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    allowed = (
        "ok",
        "state",
        "mode",
        "cache_hit",
        "reused",
        "cue_count",
        "chunk_count",
        "provider",
        "model",
        "cover",
        "description",
        "published",
        "bvid",
    )
    return {key: value[key] for key in allowed if key in value}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate_id")
    parser.add_argument("--config", default="config.toml")
    args = parser.parse_args()

    service = TransferService(load_settings(args.config))
    service.initialize()
    if service.krillin._yt_dlp_executable() is None:
        emit("dependency_install_started", dependency="yt-dlp")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "yt-dlp>=2025.5.22"],
            check=True,
        )
        if service.krillin._yt_dlp_executable() is None:
            raise FileNotFoundError(
                "yt-dlp installation completed but is not discoverable"
            )
        emit("dependency_install_succeeded", dependency="yt-dlp")

    candidate = service.store.get_candidate(args.candidate_id)
    run_id = str(uuid.uuid4())
    run_dir = service.settings.work_dir / args.candidate_id / "localization"
    receipt_path = run_dir / "manual_localization_run.json"
    receipt: dict[str, Any] = {
        "run_id": run_id,
        "candidate_id": args.candidate_id,
        "source_id": candidate["source_id"],
        "source_url": candidate["source_url"],
        "title": candidate["title"],
        "started_at": now(),
        "status": "running",
        "mode": "unattended" if service.settings.unattended_mode else "gated",
        "frozen": {
            "subtitle_protocol": FULL_CONTEXT_SUBTITLE_PROTOCOL,
            "intelligence_protocol": CANDIDATE_INTELLIGENCE_PROTOCOL,
            "subtitle_model": service.settings.minimax_model,
            "tts_protocol": service.krillin.active_tts_protocol,
            "tts_model": str(service.settings.voxcpm_model_dir),
            "tts_cfg_value": service.settings.voxcpm_cfg_value,
            "tts_inference_timesteps": (
                service.settings.voxcpm_inference_timesteps
            ),
            "audio_separator_preset": service.settings.audio_separator_preset,
            "cover_model": service.settings.cover_comfyui_unet,
            "cover_protocol": service.comfyui_cover.protocol,
            "unattended_mode": service.settings.unattended_mode,
            "publish_enabled": service.settings.publish_enabled,
        },
        "parallel_groups": [
            ["cover_generation", "description_generation"],
            ["subtitle_full_context", "audio_separation"],
        ],
        "stages": [],
    }
    receipt_lock = Lock()
    save_receipt(receipt_path, receipt)
    emit(
        "run_started",
        run_id=run_id,
        candidate_id=args.candidate_id,
        title=candidate["title"],
        mode=receipt["mode"],
    )

    def stage_callback(
        stage: str, status: str, payload: dict[str, Any]
    ) -> None:
        with receipt_lock:
            if status == "started":
                receipt["stages"].append(
                    {
                        "stage": stage,
                        "status": "running",
                        "started_at": now(),
                    }
                )
            else:
                row = next(
                    (
                        item
                        for item in reversed(receipt["stages"])
                        if item.get("stage") == stage
                        and item.get("status") == "running"
                    ),
                    None,
                )
                if row is None:
                    row = {"stage": stage, "started_at": now()}
                    receipt["stages"].append(row)
                row.update(
                    {
                        "status": status,
                        "finished_at": now(),
                    }
                )
                if payload.get("error"):
                    row["error"] = str(payload["error"])
                summary = result_summary(payload.get("result"))
                if summary:
                    row["result"] = summary
            save_receipt(receipt_path, receipt)
        emit(f"stage_{status}", stage=stage, **result_summary(payload.get("result")))

    try:
        result = service.run_production(
            args.candidate_id,
            execute_publish=None,
            stage_callback=stage_callback,
        )
        with receipt_lock:
            receipt.update(
                {
                    "status": "succeeded",
                    "finished_at": now(),
                    "published": bool(result.get("published")),
                    "artifacts": service.store.artifacts(args.candidate_id),
                }
            )
            save_receipt(receipt_path, receipt)
        emit(
            "run_succeeded",
            run_id=run_id,
            receipt=str(receipt_path),
            published=bool(result.get("published")),
        )
        return 0
    except Exception as exc:
        with receipt_lock:
            failed = next(
                (
                    item
                    for item in reversed(receipt["stages"])
                    if item.get("status") == "failed"
                ),
                None,
            )
            if failed is None:
                failed = {
                    "stage": "production_orchestrator",
                    "status": "failed",
                    "started_at": receipt["started_at"],
                    "finished_at": now(),
                    "error": f"{type(exc).__name__}: {exc}",
                }
                receipt["stages"].append(failed)
            receipt.update(
                {
                    "status": "failed",
                    "finished_at": now(),
                    "error": {
                        "stage": failed["stage"],
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                }
            )
            save_receipt(receipt_path, receipt)
        emit(
            "run_failed",
            run_id=run_id,
            error_type=type(exc).__name__,
            error=str(exc),
            receipt=str(receipt_path),
        )
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
