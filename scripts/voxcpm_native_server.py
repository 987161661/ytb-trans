from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


PROTOCOL = "voxcpm-reference-aligned-v3-continuous-performance"
MODEL_DIR = Path(os.environ["VOXCPM_MODEL_DIR"]).resolve()
ALLOWED_ROOT = Path(
    os.environ.get("VOXCPM_ALLOWED_ROOT", str(Path.cwd()))
).resolve()
LOAD_DENOISER = (
    os.environ.get("VOXCPM_LOAD_DENOISER", "false").casefold() == "true"
)
PROMPT_CACHE_MAX_ENTRIES = max(
    1, int(os.environ.get("VOXCPM_PROMPT_CACHE_MAX_ENTRIES", "16"))
)
TAIL_MARGIN_MS = max(
    80, int(os.environ.get("VOXCPM_TAIL_MARGIN_MS", "120"))
)
AUDIO_TOKENS_PER_SECOND = 25
MAX_DURATION_RATIO = 2.5
MIN_GENERATION_TOKENS = 64
MAX_GENERATION_TOKENS = 1024
GENERATION_POLICY = "continuous-speaker-anchor-v3"

app = FastAPI(title="Native VoxCPM reference-aligned TTS")
_MODEL = None
_MODEL_LOCK = threading.RLock()
_PROMPT_CACHES: OrderedDict[str, Any] = OrderedDict()
_SYNTHESIS_EXECUTOR = ThreadPoolExecutor(
    max_workers=1,
    thread_name_prefix="voxcpm-synthesis",
)
_SYNTHESIS_JOBS_LOCK = threading.RLock()
_SYNTHESIS_JOBS: dict[str, dict[str, Any]] = {}


class SynthesisRequest(BaseModel):
    input_hash: str
    target_text: str
    prompt_text: str
    reference_path: str
    output_path: str
    target_duration_ms: int
    cfg_value: float = 2.0
    inference_timesteps: int = 20
    use_prompt_cache: bool = True


def _max_generation_tokens(target_duration_ms: int) -> int:
    if target_duration_ms <= 0:
        raise ValueError("target_duration_ms must be positive")
    scheduled_tokens = math.ceil(
        target_duration_ms * AUDIO_TOKENS_PER_SECOND / 1000
    )
    budget = math.ceil(
        scheduled_tokens * MAX_DURATION_RATIO
    ) + 16
    return min(
        max(budget, MIN_GENERATION_TOKENS),
        MAX_GENERATION_TOKENS,
    )


def _inside_allowed_root(value: str) -> Path:
    path = Path(value).resolve()
    if path != ALLOWED_ROOT and ALLOWED_ROOT not in path.parents:
        raise ValueError(f"path is outside the allowed root: {path}")
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_hash(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _synthesis_job_id(request: SynthesisRequest) -> str:
    """Scope in-memory idempotency to one concrete artifact target."""

    return _stable_hash(
        {
            "input_hash": request.input_hash,
            "output_path": str(Path(request.output_path).resolve()),
        }
    )


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _ensure_generated_tail(wav, sample_rate: int):
    """Return audio with a deterministic audible-tail safety margin."""
    import numpy as np

    audio = np.asarray(wav)
    if audio.ndim == 0:
        audio = audio.reshape(1)
    frames = audio if audio.ndim == 1 else audio.reshape(audio.shape[0], -1)
    amplitudes = (
        np.abs(frames)
        if audio.ndim == 1
        else np.max(np.abs(frames), axis=1)
    )
    voiced = np.flatnonzero(amplitudes >= 0.003)
    existing = (
        len(frames)
        if not len(voiced)
        else len(frames) - int(voiced[-1]) - 1
    )
    required = round(sample_rate * TAIL_MARGIN_MS / 1000)
    added = max(required - existing, 0)
    if not added:
        return audio, 0
    shape = (added,) if audio.ndim == 1 else (added, *audio.shape[1:])
    return np.concatenate(
        (audio, np.zeros(shape, dtype=audio.dtype)),
        axis=0,
    ), round(added * 1000 / sample_rate)


def _load_model():
    global _MODEL
    if _MODEL is None:
        from voxcpm import VoxCPM

        _MODEL = VoxCPM.from_pretrained(
            str(MODEL_DIR),
            load_denoiser=LOAD_DENOISER,
        )
    return _MODEL


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "protocol": PROTOCOL,
        "model_dir": str(MODEL_DIR),
        "model_loaded": _MODEL is not None,
        "prompt_cache_entries": len(_PROMPT_CACHES),
        "prompt_cache_max_entries": PROMPT_CACHE_MAX_ENTRIES,
        "lazy_loading": True,
        "resident_after_first_request": True,
        "generation_policy": GENERATION_POLICY,
    }


def _synthesize_impl(request: SynthesisRequest) -> dict[str, Any]:
    try:
        reference = _inside_allowed_root(request.reference_path)
        output = _inside_allowed_root(request.output_path)
        if not reference.is_file():
            raise FileNotFoundError(
                f"reference audio does not exist: {reference}"
            )
        target_text = request.target_text.strip()
        prompt_text = request.prompt_text.strip()
        if not target_text or not prompt_text:
            raise ValueError("target_text and prompt_text are required")
        receipt_path = output.with_suffix(".json")
        if output.is_file() and receipt_path.is_file():
            try:
                receipt = json.loads(
                    receipt_path.read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError):
                receipt = {}
            if (
                receipt.get("ok") is True
                and receipt.get("protocol") == PROTOCOL
                and receipt.get("input_hash") == request.input_hash
                and receipt.get("generation_policy") == GENERATION_POLICY
                and receipt.get("target_duration_ms")
                == request.target_duration_ms
                and receipt.get("output_sha256") == _sha256(output)
            ):
                return {
                    **receipt,
                    "cache_hit": True,
                    "model_loaded": _MODEL is not None,
                }

        with _MODEL_LOCK:
            model = _load_model()
            max_generation_tokens = _max_generation_tokens(
                request.target_duration_ms
            )
            reference_sha256 = _sha256(reference)
            speaker_seed = int(reference_sha256[:16], 16) & 0x7FFF_FFFF
            import torch

            torch.manual_seed(speaker_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(speaker_seed)
            cache_key = _stable_hash(
                {
                    "reference_sha256": reference_sha256,
                    "conditioning": "reference-audio-only",
                }
            )
            prompt_cache_hit = (
                request.use_prompt_cache and cache_key in _PROMPT_CACHES
            )
            if request.use_prompt_cache:
                if not prompt_cache_hit:
                    _PROMPT_CACHES[cache_key] = (
                        model.tts_model.build_prompt_cache(
                            reference_wav_path=str(reference),
                        )
                    )
                    while len(_PROMPT_CACHES) > PROMPT_CACHE_MAX_ENTRIES:
                        _PROMPT_CACHES.popitem(last=False)
                else:
                    _PROMPT_CACHES.move_to_end(cache_key)
                result = model.tts_model.generate_with_prompt_cache(
                    target_text=target_text,
                    prompt_cache=_PROMPT_CACHES[cache_key],
                    cfg_value=request.cfg_value,
                    inference_timesteps=request.inference_timesteps,
                    min_len=2,
                    max_len=max_generation_tokens,
                    retry_badcase=False,
                    retry_badcase_max_times=1,
                    retry_badcase_ratio_threshold=6.0,
                )
                wav_tensor, _predicted_tokens, _prompt_tokens = result
                wav = wav_tensor.squeeze(0).cpu().numpy()
            else:
                wav = model.generate(
                    text=target_text,
                    reference_wav_path=str(reference),
                    cfg_value=request.cfg_value,
                    inference_timesteps=request.inference_timesteps,
                    min_len=2,
                    max_len=max_generation_tokens,
                    retry_badcase=False,
                    retry_badcase_max_times=1,
                    retry_badcase_ratio_threshold=6.0,
                )
            import soundfile as sf

            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_suffix(output.suffix + ".part.wav")
            wav, added_tail_ms = _ensure_generated_tail(
                wav,
                model.tts_model.sample_rate,
            )
            sf.write(temporary, wav, model.tts_model.sample_rate)
            temporary.replace(output)
            info = sf.info(output)

        receipt = {
            "ok": True,
            "protocol": PROTOCOL,
            "input_hash": request.input_hash,
            "reference_sha256": reference_sha256,
            "speaker_seed": speaker_seed,
            "prompt_text_audit_sha256": hashlib.sha256(
                prompt_text.encode("utf-8")
            ).hexdigest(),
            "conditioning": (
                "reference-audio-prompt-cache"
                if request.use_prompt_cache
                else "reference-audio-direct"
            ),
            "prompt_cache_key": cache_key,
            "prompt_cache_hit": prompt_cache_hit,
            "output_sha256": _sha256(output),
            "sample_rate": info.samplerate,
            "duration_ms": round(info.duration * 1000),
            "tail_margin_required_ms": TAIL_MARGIN_MS,
            "tail_silence_added_ms": added_tail_ms,
            "cfg_value": request.cfg_value,
            "inference_timesteps": request.inference_timesteps,
            "target_duration_ms": request.target_duration_ms,
            "max_generation_tokens": max_generation_tokens,
            "generation_policy": GENERATION_POLICY,
            "retry_owner": "pipeline-speech-quality-gate",
            "cache_hit": False,
            "model_loaded": True,
        }
        _write_json_atomic(receipt_path, receipt)
        return receipt
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"VoxCPM synthesis failed: {type(exc).__name__}: {exc}",
        ) from exc


def _run_synthesis_job(request: SynthesisRequest) -> None:
    job_id = _synthesis_job_id(request)
    with _SYNTHESIS_JOBS_LOCK:
        _SYNTHESIS_JOBS[job_id] = {
            "ok": True,
            "job_id": job_id,
            "status": "running",
        }
    try:
        receipt = _synthesize_impl(request)
    except Exception as exc:
        detail = getattr(exc, "detail", str(exc))
        with _SYNTHESIS_JOBS_LOCK:
            _SYNTHESIS_JOBS[job_id] = {
                "ok": False,
                "job_id": job_id,
                "status": "failed",
                "error": str(detail),
            }
        return
    with _SYNTHESIS_JOBS_LOCK:
        _SYNTHESIS_JOBS[job_id] = {
            "ok": True,
            "job_id": job_id,
            "status": "succeeded",
            "receipt": receipt,
        }


@app.post("/v1/synthesis-jobs")
def submit_synthesis_job(request: SynthesisRequest) -> dict[str, Any]:
    if not request.input_hash.strip():
        raise HTTPException(status_code=400, detail="input_hash is required")
    job_id = _synthesis_job_id(request)
    with _SYNTHESIS_JOBS_LOCK:
        existing = _SYNTHESIS_JOBS.get(job_id)
        if existing and existing.get("status") in {
            "queued",
            "running",
            "succeeded",
        }:
            return dict(existing)
        _SYNTHESIS_JOBS[job_id] = {
            "ok": True,
            "job_id": job_id,
            "status": "queued",
        }
        _SYNTHESIS_EXECUTOR.submit(_run_synthesis_job, request)
        return dict(_SYNTHESIS_JOBS[job_id])


@app.get("/v1/synthesis-jobs/{job_id}")
def synthesis_job(job_id: str) -> dict[str, Any]:
    with _SYNTHESIS_JOBS_LOCK:
        job = _SYNTHESIS_JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="synthesis job not found")
        return dict(job)


@app.post("/v1/release")
def release() -> dict[str, Any]:
    global _MODEL
    with _MODEL_LOCK:
        was_loaded = _MODEL is not None
        _PROMPT_CACHES.clear()
        _MODEL = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
    return {"ok": True, "released": was_loaded}
