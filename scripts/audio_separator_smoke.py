from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PACKAGE_VERSION = "0.44.5"
DEFAULT_PRESET = "instrumental_clean"
MIN_SEPARATOR_INPUT_SECONDS = 60.0


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def resolve_ffmpeg(runtime_bin_dir: Path) -> str:
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise FileNotFoundError(
            "FFmpeg is unavailable and imageio-ffmpeg is not installed."
        ) from exc

    bundled_ffmpeg = Path(imageio_ffmpeg.get_ffmpeg_exe()).resolve()
    if not bundled_ffmpeg.is_file():
        raise FileNotFoundError(
            f"imageio-ffmpeg returned a missing executable: {bundled_ffmpeg}"
        )
    runtime_bin_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_shim = runtime_bin_dir / "ffmpeg.exe"
    if (
        not ffmpeg_shim.is_file()
        or ffmpeg_shim.stat().st_size != bundled_ffmpeg.stat().st_size
    ):
        shutil.copy2(bundled_ffmpeg, ffmpeg_shim)
    os.environ["PATH"] = f"{runtime_bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"
    return str(ffmpeg_shim)


def shared_runtime_bin(model_dir: Path) -> Path:
    """Keep the FFmpeg shim once beside the shared model directory."""
    return model_dir.resolve().parent / "audio_separator_runtime" / "bin"


def extract_clip(
    ffmpeg: str,
    source: Path,
    output: Path,
    start_seconds: float,
    duration_seconds: float | None,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start_seconds:.3f}",
        "-i",
        str(source),
        "-vn",
        "-ac",
        "2",
        "-ar",
        "44100",
        "-c:a",
        "pcm_s16le",
        str(output),
    ]
    if duration_seconds is not None:
        insert_at = command.index("-vn")
        command[insert_at:insert_at] = ["-t", f"{duration_seconds:.3f}"]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=(
            max(120, int(duration_seconds * 4))
            if duration_seconds is not None
            else 6 * 60 * 60
        ),
    )
    if result.returncode:
        raise RuntimeError(f"FFmpeg extraction failed: {result.stderr[-2000:]}")


def prepare_separator_input(
    ffmpeg: str,
    source: Path,
    padded_output: Path,
    *,
    minimum_duration_seconds: float = MIN_SEPARATOR_INPUT_SECONDS,
) -> tuple[Path, float, bool]:
    with wave.open(str(source), "rb") as input_audio:
        source_duration = (
            input_audio.getnframes() / float(input_audio.getframerate())
        )
    if source_duration <= 0:
        raise RuntimeError(f"Extracted audio is empty: {source}")
    if source_duration >= minimum_duration_seconds:
        return source, source_duration, False

    padded_output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-af",
        f"apad=whole_dur={minimum_duration_seconds:.3f}",
        "-t",
        f"{minimum_duration_seconds:.3f}",
        "-ac",
        "2",
        "-ar",
        "44100",
        "-c:a",
        "pcm_s16le",
        str(padded_output),
    ]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode:
        raise RuntimeError(
            f"FFmpeg short-input padding failed: {result.stderr[-2000:]}"
        )
    return padded_output, source_duration, True


def trim_audio(ffmpeg: str, path: Path, duration_seconds: float) -> None:
    temporary = path.with_name(f"{path.stem}.trimmed{path.suffix}")
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(path),
        "-t",
        f"{duration_seconds:.9f}",
        "-ac",
        "2",
        "-ar",
        "44100",
        "-c:a",
        "pcm_s16le",
        str(temporary),
    ]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"FFmpeg separated-output trim failed: {result.stderr[-2000:]}"
        )
    temporary.replace(path)


def gpu_snapshot() -> dict[str, Any]:
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return {"available": False, "reason": "nvidia-smi not found"}
    result = subprocess.run(
        [
            nvidia_smi,
            "--query-gpu=name,memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if result.returncode:
        return {
            "available": False,
            "reason": result.stderr.strip() or "nvidia-smi failed",
        }
    rows = []
    for line in result.stdout.splitlines():
        values = [item.strip() for item in line.split(",")]
        if len(values) == 4:
            rows.append(
                {
                    "name": values[0],
                    "memory_total_mib": int(values[1]),
                    "memory_used_mib": int(values[2]),
                    "memory_free_mib": int(values[3]),
                }
            )
    return {"available": bool(rows), "devices": rows}


def audio_metrics(path: Path) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf

    info = sf.info(str(path))
    frames = 0
    sum_squares = 0.0
    peak = 0.0
    for samples in sf.blocks(
        str(path),
        blocksize=1_048_576,
        dtype="float32",
        always_2d=True,
    ):
        if not np.isfinite(samples).all():
            raise RuntimeError(f"Output audio contains non-finite samples: {path}")
        frames += samples.shape[0]
        sum_squares += float(np.sum(np.square(samples, dtype=np.float64)))
        peak = max(peak, float(np.max(np.abs(samples))))
    if frames <= 0:
        raise RuntimeError(f"Output audio is empty: {path}")
    rms = float(math.sqrt(sum_squares / (frames * info.channels)))
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "frames": info.frames,
        "duration_seconds": round(info.duration, 3),
        "rms": rms,
        "peak": peak,
    }


def classify_error(exc: BaseException) -> str:
    message = f"{type(exc).__name__}: {exc}".lower()
    if isinstance(exc, ModuleNotFoundError):
        return "dependency_missing"
    if "cuda" in message or "out of memory" in message:
        return "cuda_runtime"
    if any(token in message for token in ("download", "connection", "proxy", "ssl")):
        return "model_download"
    return "separation_failed"


def run(args: argparse.Namespace) -> int:
    source = args.input.resolve()
    output_dir = args.output_dir.resolve()
    model_dir = args.model_dir.resolve()
    receipt_path = output_dir / "audio_separator_receipt.json"
    duration_seconds = None if args.full else args.duration
    clip_path = output_dir / ("input_audio.wav" if args.full else "input_30s.wav")
    stage_version = args.stage_version or os.getenv(
        "TRANSFER_HUB_AUDIO_SEPARATOR_STAGE_VERSION",
        "bs-roformer-instrumental-clean-smoke-v1",
    )
    input_hash = args.input_hash or os.getenv(
        "TRANSFER_HUB_AUDIO_SEPARATOR_INPUT_HASH", ""
    )
    receipt: dict[str, Any] = {
        "schema_version": 2,
        "status": "running",
        "started_at": utc_now(),
        "stage_version": stage_version,
        "input_hash": input_hash,
        "engine": "audio-separator",
        "engine_version_required": PACKAGE_VERSION,
        "preset": args.preset,
        "input": str(source),
        "clip": {
            "path": str(clip_path),
            "start_seconds": args.start,
            "duration_seconds": duration_seconds,
            "mode": "full" if args.full else "bounded",
        },
        "runtime": {
            "python": sys.executable,
            "python_version": sys.version.split()[0],
            "gpu_before": gpu_snapshot(),
        },
        "stages": {},
        "outputs": {},
        "semantic_validation": {
            "status": "pending_user_listening",
            "criteria": [
                "background_preserved.wav has minimal residual narration",
                "background music and sound effects remain natural",
                "speech_removed.wav contains removed narration without broadband noise",
            ],
        },
    }
    atomic_json(receipt_path, receipt)

    try:
        if not source.is_file():
            raise FileNotFoundError(f"Input media not found: {source}")
        runtime_bin_dir = shared_runtime_bin(args.model_dir)
        ffmpeg = resolve_ffmpeg(runtime_bin_dir)
        extract_started = time.perf_counter()
        extract_clip(ffmpeg, source, clip_path, args.start, duration_seconds)
        receipt["stages"]["extract_clip"] = {
            "ok": True,
            "elapsed_seconds": round(time.perf_counter() - extract_started, 3),
            "ffmpeg": ffmpeg,
            "bytes": clip_path.stat().st_size,
        }
        padded_input_path = output_dir / "separator_input_padded.wav"
        separator_input, source_duration, short_input_padded = (
            prepare_separator_input(
                ffmpeg,
                clip_path,
                padded_input_path,
            )
        )
        receipt["clip"].update(
            {
                "source_duration_seconds": round(source_duration, 3),
                "separator_input": str(separator_input),
                "short_input_padded": short_input_padded,
            }
        )
        if short_input_padded:
            receipt["stages"]["pad_short_input"] = {
                "ok": True,
                "minimum_duration_seconds": MIN_SEPARATOR_INPUT_SECONDS,
                "source_duration_seconds": round(source_duration, 3),
                "separator_duration_seconds": audio_metrics(separator_input)[
                    "duration_seconds"
                ],
            }
        atomic_json(receipt_path, receipt)

        import onnxruntime as ort
        import torch
        from audio_separator.separator import Separator

        installed_version = importlib.metadata.version("audio-separator")
        if installed_version != PACKAGE_VERSION:
            raise RuntimeError(
                f"audio-separator version drift: {installed_version}; "
                f"expected {PACKAGE_VERSION}"
            )
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable in PyTorch; CPU fallback is not accepted."
            )
        receipt["runtime"].update(
            {
                "audio_separator": installed_version,
                "torch": torch.__version__,
                "torch_cuda": torch.version.cuda,
                "torch_device": torch.cuda.get_device_name(0),
                "onnxruntime": ort.__version__,
                "onnxruntime_providers": ort.get_available_providers(),
            }
        )
        atomic_json(receipt_path, receipt)

        load_started = time.perf_counter()
        separator = Separator(
            model_file_dir=str(model_dir),
            output_dir=str(output_dir),
            output_format="WAV",
            sample_rate=44100,
            use_soundfile=True,
            use_autocast=True,
            ensemble_preset=args.preset,
        )
        presets = separator.list_ensemble_presets()
        if args.preset not in presets:
            raise RuntimeError(f"Preset is unavailable: {args.preset}")
        separator.load_model()
        receipt["stages"]["load_models"] = {
            "ok": True,
            "elapsed_seconds": round(time.perf_counter() - load_started, 3),
            "preset_definition": presets[args.preset],
            "model_cache": str(model_dir),
        }
        atomic_json(receipt_path, receipt)

        separation_started = time.perf_counter()
        output_files = separator.separate(
            str(separator_input),
            custom_output_names={
                "Instrumental": "background_preserved",
                "Vocals": "speech_removed",
            },
        )
        resolved_outputs = [
            (Path(item) if Path(item).is_absolute() else output_dir / item).resolve()
            for item in output_files
        ]
        expected = {
            "background_preserved": output_dir / "background_preserved.wav",
            "speech_removed": output_dir / "speech_removed.wav",
        }
        for name, expected_path in expected.items():
            if not expected_path.is_file():
                matches = [
                    path
                    for path in resolved_outputs
                    if name.lower() in path.stem.lower() and path.is_file()
                ]
                if len(matches) != 1:
                    raise RuntimeError(
                        f"Expected exactly one {name} output; got: "
                        f"{[str(path) for path in resolved_outputs]}"
                    )
                expected[name] = matches[0]

        if short_input_padded:
            for path in expected.values():
                trim_audio(ffmpeg, path, source_duration)
            padded_input_path.unlink(missing_ok=True)

        input_metrics = audio_metrics(clip_path)
        output_metrics = {
            name: audio_metrics(path)
            for name, path in expected.items()
        }
        for name, metrics in output_metrics.items():
            if abs(metrics["duration_seconds"] - input_metrics["duration_seconds"]) > 0.1:
                raise RuntimeError(
                    f"{name} duration mismatch: {metrics['duration_seconds']} vs "
                    f"{input_metrics['duration_seconds']}"
                )
            if metrics["rms"] <= 1e-7:
                raise RuntimeError(f"{name} is effectively silent")

        receipt["stages"]["separate"] = {
            "ok": True,
            "elapsed_seconds": round(
                time.perf_counter() - separation_started,
                3,
            ),
            "cuda_required": True,
            "autocast": True,
        }
        receipt["outputs"] = {
            "input": input_metrics,
            **output_metrics,
        }
        receipt["runtime"]["gpu_after"] = gpu_snapshot()
        receipt["status"] = "completed"
        receipt["completed_at"] = utc_now()
        atomic_json(receipt_path, receipt)
        print(json.dumps(receipt, ensure_ascii=False, indent=2))
        return 0
    except BaseException as exc:
        receipt["status"] = "failed"
        receipt["error"] = {
            "category": classify_error(exc),
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        receipt["completed_at"] = utc_now()
        atomic_json(receipt_path, receipt)
        print(json.dumps(receipt, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a traceable 30-second BS-RoFormer ensemble speech/background test."
        )
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--preset", default=DEFAULT_PRESET)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--stage-version", default="")
    parser.add_argument("--input-hash", default="")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Process the complete input audio instead of the bounded smoke-test clip.",
    )
    args = parser.parse_args()
    if args.start < 0:
        parser.error("--start must be >= 0")
    if not args.full and not 0 < args.duration <= 30:
        parser.error("--duration must be between 0 and 30 seconds")
    return args


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
