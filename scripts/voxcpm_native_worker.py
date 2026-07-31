from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import soundfile as sf
from voxcpm import VoxCPM


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _load_plan(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("protocol") != "voxcpm-reference-aligned-v2":
        raise ValueError("unsupported VoxCPM native plan protocol")
    entries = payload.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("VoxCPM native plan contains no entries")
    return payload


def run(plan_path: Path, model_dir: Path) -> None:
    plan = _load_plan(plan_path)
    model = VoxCPM.from_pretrained(
        str(model_dir),
        load_denoiser=False,
    )
    entries = plan["entries"]
    cfg_value = float(plan.get("cfg_value") or 2.0)
    inference_timesteps = int(plan.get("inference_timesteps") or 10)
    total = len(entries)
    for index, entry in enumerate(entries, start=1):
        output = Path(str(entry["output_path"])).resolve()
        reference = Path(str(entry["reference_path"])).resolve()
        receipt_path = output.with_suffix(".json")
        input_hash = str(entry["input_hash"])
        if output.is_file() and receipt_path.is_file():
            try:
                receipt = json.loads(
                    receipt_path.read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError):
                receipt = {}
            if (
                receipt.get("ok") is True
                and receipt.get("input_hash") == input_hash
                and receipt.get("output_sha256") == _sha256(output)
            ):
                print(
                    json.dumps(
                        {
                            "ok": True,
                            "index": index,
                            "total": total,
                            "cache_hit": True,
                        }
                    ),
                    flush=True,
                )
                continue
        if not reference.is_file():
            raise FileNotFoundError(
                f"missing VoxCPM reference audio: {reference}"
            )
        target_text = str(entry.get("target_text") or "").strip()
        source_text = str(entry.get("source_text") or "").strip()
        if not target_text or not source_text:
            raise ValueError("VoxCPM entry requires source and target text")
        output.parent.mkdir(parents=True, exist_ok=True)
        wav = model.generate(
            text=target_text,
            prompt_wav_path=str(reference),
            prompt_text=source_text,
            reference_wav_path=str(reference),
            cfg_value=cfg_value,
            inference_timesteps=inference_timesteps,
        )
        temporary = output.with_suffix(output.suffix + ".part.wav")
        sf.write(temporary, wav, model.tts_model.sample_rate)
        temporary.replace(output)
        info = sf.info(output)
        _write_json_atomic(
            receipt_path,
            {
                "ok": True,
                "protocol": "voxcpm-reference-aligned-v2",
                "input_hash": input_hash,
                "reference_sha256": _sha256(reference),
                "output_sha256": _sha256(output),
                "sample_rate": info.samplerate,
                "duration_ms": round(info.duration * 1000),
                "model_dir": str(model_dir),
                "cfg_value": cfg_value,
                "inference_timesteps": inference_timesteps,
            },
        )
        print(
            json.dumps(
                {
                    "ok": True,
                    "index": index,
                    "total": total,
                    "cache_hit": False,
                    "duration_ms": round(info.duration * 1000),
                }
            ),
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    run(args.plan.resolve(), args.model_dir.resolve())


if __name__ == "__main__":
    main()
