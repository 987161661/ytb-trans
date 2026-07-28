from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from huggingface_hub import hf_hub_download


MODEL_ASSETS = (
    {
        "target": "mel_band_roformer_instrumental_fv7z_gabox.ckpt",
        "repo_id": "lainlives/audio-separator-models",
        "revision": "d45990bb5c07262f7e65ade18df5ab3d3440d421",
        "filename": "mel_band_roformer_instrumental_fv7z_gabox.ckpt",
        "sha256": "ef229f0dcd370c1767e4292981c59e5248814da45f32bfacebcc0f28adaa30a1",
        "size": 913_031_195,
    },
    {
        "target": "bs_roformer_instrumental_resurrection_unwa.ckpt",
        "repo_id": "Politrees/UVR_resources",
        "revision": "main",
        "filename": (
            "models/Roformer/BandSplit/"
            "model_BandSplit-Roformer_Resurrection_Instrumental_by-Unwa.ckpt"
        ),
        "sha256": "16311025a5133ae6411760ccfe9e3e66b31a01d9d8bec0a03fa7ec4bedac7a15",
        "size": 204_483_033,
    },
)

CONFIG_ASSETS = (
    {
        "target": "config_mel_band_roformer_instrumental_gabox.yaml",
        "repo_id": "lainlives/audio-separator-models",
        "revision": "d45990bb5c07262f7e65ade18df5ab3d3440d421",
        "filename": "config_mel_band_roformer_instrumental_gabox.yaml",
    },
    {
        "target": "config_bs_roformer_instrumental_resurrection_unwa.yaml",
        "repo_id": "Politrees/UVR_resources",
        "revision": "main",
        "filename": (
            "models/Roformer/BandSplit/"
            "config_BandSplit-Roformer_Resurrection_Instrumental_by-Unwa.yaml"
        ),
    },
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_model(path: Path, expected_size: int, expected_hash: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise RuntimeError(
            f"Model size mismatch for {path.name}: {actual_size} != {expected_size}"
        )
    actual_hash = sha256(path)
    if actual_hash != expected_hash:
        raise RuntimeError(
            f"Model SHA-256 mismatch for {path.name}: "
            f"{actual_hash} != {expected_hash}"
        )
    return {"bytes": actual_size, "sha256": actual_hash}


def validate_config(path: Path) -> dict[str, Any]:
    raw_yaml = path.read_text(encoding="utf-8")
    python_tags = sorted(set(re.findall(r"!!python/[A-Za-z0-9_.:/-]+", raw_yaml)))
    unsupported_tags = sorted(set(python_tags).difference({"!!python/tuple"}))
    if unsupported_tags:
        raise RuntimeError(
            f"YAML config {path.name} contains unsupported Python tags: "
            f"{unsupported_tags}"
        )
    payload = yaml.load(raw_yaml, Loader=yaml.FullLoader)
    if not isinstance(payload, dict):
        raise RuntimeError(f"YAML config is not an object: {path}")
    required = {"audio", "model", "training", "inference"}
    missing = sorted(required.difference(payload))
    if missing:
        raise RuntimeError(f"YAML config {path.name} is missing keys: {missing}")
    return {
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "top_level_keys": sorted(payload),
        "python_tags": python_tags,
    }


def install_from_cache(cache_path: Path, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = target_path.with_suffix(target_path.suffix + ".part")
    shutil.copy2(cache_path, temporary)
    temporary.replace(target_path)


def download_asset(asset: dict[str, Any]) -> Path:
    return Path(
        hf_hub_download(
            repo_id=asset["repo_id"],
            filename=asset["filename"],
            revision=asset["revision"],
        )
    ).resolve()


def run(model_dir: Path) -> int:
    model_dir = model_dir.resolve()
    model_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = model_dir / "audio_separator_model_manifest.json"
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "started_at": utc_now(),
        "client": "huggingface_hub+hf_xet",
        "assets": [],
    }

    try:
        for asset in MODEL_ASSETS:
            target = model_dir / asset["target"]
            reused = False
            if target.is_file():
                try:
                    metrics = validate_model(
                        target,
                        asset["size"],
                        asset["sha256"],
                    )
                    reused = True
                except RuntimeError:
                    invalid = target.with_name(
                        f"{target.name}.invalid-{datetime.now():%Y%m%d-%H%M%S}"
                    )
                    target.replace(invalid)
            if not reused:
                cached = download_asset(asset)
                validate_model(cached, asset["size"], asset["sha256"])
                install_from_cache(cached, target)
                metrics = validate_model(target, asset["size"], asset["sha256"])
            manifest["assets"].append(
                {
                    "kind": "checkpoint",
                    "target": str(target),
                    "repo_id": asset["repo_id"],
                    "revision": asset["revision"],
                    "filename": asset["filename"],
                    "reused": reused,
                    **metrics,
                }
            )
            print(
                f"Verified checkpoint: {target.name} "
                f"({metrics['bytes']} bytes, {metrics['sha256']})",
                flush=True,
            )

        for asset in CONFIG_ASSETS:
            target = model_dir / asset["target"]
            reused = False
            if target.is_file():
                try:
                    metrics = validate_config(target)
                    reused = True
                except (OSError, RuntimeError, yaml.YAMLError):
                    invalid = target.with_name(
                        f"{target.name}.invalid-{datetime.now():%Y%m%d-%H%M%S}"
                    )
                    target.replace(invalid)
            if not reused:
                cached = download_asset(asset)
                validate_config(cached)
                install_from_cache(cached, target)
                metrics = validate_config(target)
            manifest["assets"].append(
                {
                    "kind": "yaml_config",
                    "target": str(target),
                    "repo_id": asset["repo_id"],
                    "revision": asset["revision"],
                    "filename": asset["filename"],
                    "reused": reused,
                    **metrics,
                }
            )
            print(
                f"Validated YAML: {target.name} ({metrics['sha256']})",
                flush=True,
            )

        manifest["status"] = "completed"
        manifest["completed_at"] = utc_now()
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return 0
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["completed_at"] = utc_now()
        manifest["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
        }
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(manifest, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and verify the pinned instrumental_clean model assets."
    )
    parser.add_argument("--model-dir", required=True, type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args().model_dir))
