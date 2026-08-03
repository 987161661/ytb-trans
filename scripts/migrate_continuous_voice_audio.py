from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from transfer_hub.application.audio_rework import AUDIO_REWORK_BATCH_JOB_KIND
from transfer_hub.config import load_settings
from transfer_hub.dubbing.spoken_text import SPOKEN_TEXT_PROTOCOL
from transfer_hub.dubbing.voxcpm import (
    VOXCPM_PERFORMANCE_PLAN_PROTOCOL,
    VOXCPM_REFERENCE_PROTOCOL,
    VOXCPM_TIMELINE_POLICY,
)
from transfer_hub.tasks import TaskQueue


DERIVED_ARTIFACT_KINDS = {
    "dubbed_video",
    "dubbing_run_receipt",
    "dubbing_subtitle",
    "final_video",
    "semantic_speech_plan",
    "spoken_text_plan",
    "tts_audio",
    "tts_receipt",
    "voxcpm_sentence_plan",
    "voxcpm_validation",
}

DERIVED_DIRECTORIES = (
    "dubbing_normalized",
    "output",
    "spoken_text_batches",
    "voxcpm_fast_validation",
    "voxcpm_references",
    "voxcpm_segments",
    "voxcpm_validation_segments",
)

DERIVED_FILES = (
    "dubbing_performance_progress.json",
    "dubbing_run_receipt.json",
    "dubbing_subtitle.srt",
    "formatted_horizontal_dubbed.ass",
    "horizontal_dubbed.mp4",
    "krillinai_manifest.json",
    "semantic_speech_plan.json",
    "semantic_speech_plan.progress.json",
    "spoken_text_plan.json",
    "tts_final_audio.wav",
    "video_with_tts.mp4",
    "voxcpm_sentence_plan.json",
    "voxcpm_validation.json",
)


def _load_json(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _is_old_audio(localization: Path) -> tuple[bool, dict[str, str]]:
    receipt = _load_json(localization / "dubbing_run_receipt.json")
    sentence_plan = _load_json(localization / "voxcpm_sentence_plan.json")
    spoken_plan = _load_json(localization / "spoken_text_plan.json")
    validation = _load_json(localization / "voxcpm_validation.json")
    protocols = {
        "dubbing": str(receipt.get("protocol") or ""),
        "performance": str(
            receipt.get("performance_plan_protocol")
            or sentence_plan.get("performance_plan_protocol")
            or ""
        ),
        "spoken": str(spoken_plan.get("protocol") or ""),
        "timeline": str(validation.get("timeline_policy") or ""),
    }
    has_audio_work = any(
        (localization / name).exists()
        for name in (
            "tts_final_audio.wav",
            "video_with_tts.mp4",
            "horizontal_dubbed.mp4",
            "voxcpm_segments",
            "dubbing_run_receipt.json",
        )
    )
    current = (
        protocols["dubbing"] == VOXCPM_REFERENCE_PROTOCOL
        and protocols["performance"] == VOXCPM_PERFORMANCE_PLAN_PROTOCOL
        and protocols["spoken"] == SPOKEN_TEXT_PROTOCOL
        and protocols["timeline"] == VOXCPM_TIMELINE_POLICY
    )
    return has_audio_work and not current, protocols


def _safe_targets(localization: Path) -> list[Path]:
    root = localization.resolve()
    targets = [
        *(localization / name for name in DERIVED_DIRECTORIES),
        *(localization / name for name in DERIVED_FILES),
    ]
    resolved: list[Path] = []
    for target in targets:
        candidate = target.resolve()
        candidate.relative_to(root)
        if candidate != root:
            resolved.append(candidate)
    return resolved


def _size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    if path.is_dir():
        return sum(
            item.stat().st_size
            for item in path.rglob("*")
            if item.is_file()
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Invalidate old dubbing audio while retaining source video, "
            "translation, cover, title and description artifacts."
        )
    )
    parser.add_argument("--config", default="config.toml")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    settings = load_settings(args.config)
    work_root = settings.work_dir.resolve()
    candidates: list[dict] = []
    for candidate_dir in sorted(work_root.iterdir()):
        if not candidate_dir.is_dir():
            continue
        localization = candidate_dir / "localization"
        if not localization.is_dir():
            continue
        old, protocols = _is_old_audio(localization)
        if not old:
            continue
        targets = [path for path in _safe_targets(localization) if path.exists()]
        candidates.append(
            {
                "candidate_id": candidate_dir.name,
                "localization": str(localization.resolve()),
                "candidate_state": "",
                "old_protocols": protocols,
                "targets": [str(path) for path in targets],
                "bytes": sum(_size(path) for path in targets),
            }
        )

    # load_settings intentionally has no storage side effect; instantiate the
    # existing store only after the immutable deletion manifest is prepared.
    from transfer_hub.storage import Store

    store = Store(settings.database)
    for item in candidates:
        candidate = store.get_candidate(item["candidate_id"])
        item["candidate_state"] = candidate["state"]

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    manifest_dir = settings.root / "data" / "audio_rework_migrations"
    manifest_path = manifest_dir / f"continuous-voice-{timestamp}.json"
    manifest = {
        "protocol": "continuous-voice-audio-migration-v1",
        "execute": bool(args.execute),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "target_protocols": {
            "dubbing": VOXCPM_REFERENCE_PROTOCOL,
            "performance": VOXCPM_PERFORMANCE_PLAN_PROTOCOL,
            "spoken": SPOKEN_TEXT_PROTOCOL,
            "timeline": VOXCPM_TIMELINE_POLICY,
        },
        "candidate_count": len(candidates),
        "total_bytes": sum(item["bytes"] for item in candidates),
        "candidates": candidates,
    }
    if not args.execute:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0

    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    for item in candidates:
        candidate_id = item["candidate_id"]
        for raw_path in item["targets"]:
            target = Path(raw_path)
            target.resolve().relative_to(Path(item["localization"]).resolve())
            if target.is_dir():
                shutil.rmtree(target)
            elif target.exists():
                target.unlink()
        with store.connect() as connection:
            placeholders = ",".join("?" for _ in DERIVED_ARTIFACT_KINDS)
            parameters = (candidate_id, *sorted(DERIVED_ARTIFACT_KINDS))
            connection.execute(
                f"DELETE FROM artifacts WHERE candidate_id=? AND kind IN ({placeholders})",
                parameters,
            )
            connection.execute(
                f"DELETE FROM artifact_versions WHERE candidate_id=? AND kind IN ({placeholders})",
                parameters,
            )
        item["deleted"] = True

    batch_job = None
    if candidates:
        batch_job = TaskQueue(store).enqueue(
            AUDIO_REWORK_BATCH_JOB_KIND,
            {"migration_manifest": str(manifest_path)},
            idempotency_key=(
                "continuous-voice-audio-rework-batch:v1:"
                f"{VOXCPM_REFERENCE_PROTOCOL}:{timestamp}"
            ),
            priority=95,
            max_attempts=1,
        )
        manifest["batch_job_id"] = batch_job["id"]
        manifest["batch_job_status"] = batch_job["status"]
    manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "ok": True,
                "manifest": str(manifest_path),
                "candidate_count": len(candidates),
                "total_bytes_deleted": manifest["total_bytes"],
                "batch_job_id": "" if batch_job is None else batch_job["id"],
                "queued_rework_jobs": 0,
                "queue_limit": settings.production_campaign_queue_limit,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
