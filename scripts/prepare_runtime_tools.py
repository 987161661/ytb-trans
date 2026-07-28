from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import imageio_ffmpeg


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    source = Path(imageio_ffmpeg.get_ffmpeg_exe()).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"imageio-ffmpeg executable is missing: {source}")

    runtime_bin = project_root / "work" / "audio_separator_runtime" / "bin"
    runtime_bin.mkdir(parents=True, exist_ok=True)
    target = runtime_bin / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")
    if not target.is_file() or target.stat().st_size != source.stat().st_size:
        shutil.copy2(source, target)

    print(
        json.dumps(
            {
                "ffmpeg": str(target),
                "bytes": target.stat().st_size,
                "source": "imageio-ffmpeg",
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
