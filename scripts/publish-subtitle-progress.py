from __future__ import annotations

import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from transfer_hub.pipeline_evidence import (
    _dubbing_evidence,
    _partial_subtitle_evidence,
)


DESTINATION = ROOT / "src" / "transfer_hub" / "static" / "runtime" / "subtitle-progress.json"


def publish() -> None:
    candidates: dict[str, object] = {}
    dubbing: dict[str, object] = {}
    work = ROOT / "work"
    for candidate_root in work.iterdir() if work.is_dir() else ():
        if not candidate_root.is_dir():
            continue
        plan = candidate_root / "subtitle-comparison" / "parallel_semantic" / "global_plan.json"
        if not plan.is_file():
            cues, progress = [], {}
        else:
            cues, progress = _partial_subtitle_evidence(candidate_root)
        if progress.get("total_cues"):
            candidates[candidate_root.name] = {
                "kind": "subtitles",
                "completed": False,
                "cue_count": len(cues),
                "cues": cues,
                "progress": progress,
            }
        dubbing_value = _dubbing_evidence(candidate_root, candidate_root.name)
        if dubbing_value["phase"] != "semantic_planning" or (
            candidate_root / "localization" / "chinese_master_script.json"
        ).is_file():
            public_dir = DESTINATION.parent / "dubbing" / candidate_root.name
            for segment in dubbing_value["segments"]:
                filename = str(segment.get("audio_filename") or "")
                if not filename:
                    continue
                source = candidate_root / "localization" / "voxcpm_segments" / filename
                if not source.is_file():
                    continue
                public_dir.mkdir(parents=True, exist_ok=True)
                destination = public_dir / filename
                if not destination.is_file() or destination.stat().st_size != source.stat().st_size:
                    try:
                        if destination.exists():
                            destination.unlink()
                        os.link(source, destination)
                    except OSError:
                        shutil.copyfile(source, destination)
                segment["audio_url"] = (
                    f"/assets/runtime/dubbing/{candidate_root.name}/{filename}"
                )
            dubbing[candidate_root.name] = {
                "kind": "dubbing",
                "completed": False,
                "full_audio_url": "",
                **dubbing_value,
            }
    payload = {
        "version": "subtitle-progress-hotfix-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "candidates": candidates,
        "dubbing": dubbing,
    }
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    temporary = DESTINATION.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    temporary.replace(DESTINATION)


def main() -> None:
    while True:
        try:
            publish()
        except Exception:
            pass
        time.sleep(2)


if __name__ == "__main__":
    main()
