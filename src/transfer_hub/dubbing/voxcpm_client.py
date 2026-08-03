from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
import wave
from array import array
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Mapping, Sequence
from urllib.parse import urlparse

import httpx
from pypinyin import Style, lazy_pinyin

from ..config import Settings
from .analysis import LocalAudioAnalysisClient
from .contracts import (
    DubbingScript,
    DubbingUtterance,
    DUBBING_SCRIPT_PROTOCOL,
    QUALITY_GATE_VERSION,
    SEMANTIC_SEGMENTATION_VERSION,
    ScheduledUtterance,
    SourceAudioAnalysis,
    SpeechValidation,
    SubtitleCue,
    SynthesisResult,
    stable_hash,
)
from .core import DubbingScheduler, DubbingTimingError, SpeechValidator
from .master_script import (
    load_chinese_master_script,
    load_chinese_master_semantic_sentences,
)
from .semantic_speech import (
    SEMANTIC_SPEECH_PLAN_PROTOCOL,
    SemanticSpeechPlanner,
    build_reference_sentences_from_model_boundaries,
    is_sentence_final,
)
from .spoken_text import (
    IdentitySpokenTextPlanner,
    RejectingSpeechEquivalenceReviewer,
    SpeechEquivalenceReviewer,
    SpokenTextPlanner,
)
from .subtitles import (
    is_display_only_annotation,
    is_non_speech_caption,
    parse_srt,
    write_aligned_srt,
)
from .track import TrackAssembler
from .wav import append_silence, trim_validated_edge_silence

from .voxcpm_contracts import *
from .voxcpm_contracts import _CREDIT_ANNOTATION, _SENTENCE_END, _SOURCE_TURN_START

class VoxCPMServiceClient:
    """Loopback-only client for the lazy, resident native VoxCPM service."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings
        parsed = urlparse(settings.voxcpm_base_url)
        if parsed.scheme != "http" or parsed.hostname not in {
            "127.0.0.1",
            "localhost",
            "::1",
        }:
            raise ValueError("VoxCPM service must use a loopback HTTP URL")
        self.base_url = settings.voxcpm_base_url.rstrip("/")
        self.client = client or httpx.Client(
            base_url=self.base_url,
            timeout=settings.voxcpm_request_timeout_seconds,
            trust_env=False,
        )

    def health(self) -> dict[str, object]:
        response = self.client.get("/health")
        response.raise_for_status()
        body = response.json()
        if body.get("protocol") != VOXCPM_REFERENCE_PROTOCOL:
            raise RuntimeError("unexpected VoxCPM service protocol")
        return dict(body)

    def ensure_running(self) -> dict[str, object]:
        try:
            return self.health()
        except (httpx.HTTPError, RuntimeError):
            self._start_server()
        deadline = time.monotonic() + self.settings.voxcpm_startup_timeout_seconds
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            try:
                return self.health()
            except (httpx.HTTPError, RuntimeError) as exc:
                last_error = exc
                time.sleep(0.25)
        raise RuntimeError(
            f"VoxCPM service did not become healthy: {last_error}"
        )

    def release(self) -> dict[str, object]:
        """Unload the resident model before relinquishing its GPU lease."""

        try:
            response = self.client.post("/v1/release")
        except httpx.RequestError:
            # An unavailable loopback process cannot retain GPU memory.
            return {"ok": True, "released": False, "unavailable": True}
        response.raise_for_status()
        return dict(response.json())

    def synthesize(
        self,
        *,
        input_hash: str,
        target_text: str,
        prompt_text: str,
        reference_path: Path,
        output_path: Path,
        target_duration_ms: int,
        use_prompt_cache: bool = True,
    ) -> dict[str, object]:
        self.ensure_running()
        payload = self._synthesis_payload(
            input_hash=input_hash,
            target_text=target_text,
            prompt_text=prompt_text,
            reference_path=reference_path,
            output_path=output_path,
            target_duration_ms=target_duration_ms,
            use_prompt_cache=use_prompt_cache,
        )
        job = self._submit_synthesis(payload)
        return self._wait_for_synthesis(job, poll_interval_seconds=1.0)

    def synthesize_batch(
        self,
        requests: Sequence[Mapping[str, object]],
    ) -> list[dict[str, object]]:
        """Queue a whole first pass so the single GPU worker stays busy."""

        if not requests:
            return []
        self.ensure_running()
        jobs = [
            self._submit_synthesis(
                self._synthesis_payload(
                    input_hash=str(request["input_hash"]),
                    target_text=str(request["target_text"]),
                    prompt_text=str(request["prompt_text"]),
                    reference_path=Path(request["reference_path"]),
                    output_path=Path(request["output_path"]),
                    target_duration_ms=int(request["target_duration_ms"]),
                    use_prompt_cache=bool(
                        request.get("use_prompt_cache", True)
                    ),
                )
            )
            for request in requests
        ]
        return [
            self._wait_for_synthesis(job, poll_interval_seconds=0.1)
            for job in jobs
        ]

    def _synthesis_payload(
        self,
        *,
        input_hash: str,
        target_text: str,
        prompt_text: str,
        reference_path: Path,
        output_path: Path,
        target_duration_ms: int,
        use_prompt_cache: bool,
    ) -> dict[str, object]:
        return {
            "input_hash": input_hash,
            "target_text": target_text,
            "prompt_text": prompt_text,
            "reference_path": str(reference_path.resolve()),
            "output_path": str(output_path.resolve()),
            "target_duration_ms": target_duration_ms,
            "cfg_value": self.settings.voxcpm_cfg_value,
            "inference_timesteps": (
                self.settings.voxcpm_inference_timesteps
            ),
            "use_prompt_cache": use_prompt_cache,
        }

    def _submit_synthesis(
        self, payload: Mapping[str, object]
    ) -> dict[str, object]:
        response = self.client.post("/v1/synthesis-jobs", json=payload)
        response.raise_for_status()
        job = response.json()
        job_id = str(job.get("job_id") or "")
        if not job_id:
            raise RuntimeError("VoxCPM service omitted synthesis job id")
        return dict(job)

    def _wait_for_synthesis(
        self,
        job: Mapping[str, object],
        *,
        poll_interval_seconds: float,
    ) -> dict[str, object]:
        job = dict(job)
        job_id = str(job.get("job_id") or "")
        while True:
            status = str(job.get("status") or "")
            if status == "succeeded":
                receipt = job.get("receipt")
                if not isinstance(receipt, dict) or not receipt.get("ok"):
                    raise RuntimeError(
                        "VoxCPM synthesis job omitted a successful receipt"
                    )
                return dict(receipt)
            if status == "failed":
                raise RuntimeError(
                    "VoxCPM synthesis job failed: "
                    f"{job.get('error') or 'unknown error'}"
                )
            if status not in {"queued", "running"}:
                raise RuntimeError(
                    f"VoxCPM synthesis job has invalid status: {status!r}"
                )
            time.sleep(poll_interval_seconds)
            response = self.client.get(f"/v1/synthesis-jobs/{job_id}")
            response.raise_for_status()
            job = response.json()

    def _start_server(self) -> None:
        python = self.settings.voxcpm_python
        script = self.settings.voxcpm_server_script
        model_dir = self.settings.voxcpm_model_dir
        for required in (python, script, model_dir):
            if not required.exists():
                raise FileNotFoundError(f"VoxCPM runtime is missing: {required}")
        parsed = urlparse(self.base_url)
        environment = os.environ.copy()
        environment["VOXCPM_MODEL_DIR"] = str(model_dir)
        environment["VOXCPM_ALLOWED_ROOT"] = str(self.settings.root)
        creationflags = (
            subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        )
        subprocess.Popen(
            [
                str(python),
                "-m",
                "uvicorn",
                f"{script.stem}:app",
                "--app-dir",
                str(script.parent),
                "--host",
                parsed.hostname or "127.0.0.1",
                "--port",
                str(parsed.port or 8090),
            ],
            cwd=self.settings.root,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
