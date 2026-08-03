from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from ..core.feedback import FeedbackAnalystTransientError


class PiFeedbackAnalystTransientError(FeedbackAnalystTransientError):
    """External model backpressure that may be retried once by the caller."""


def _is_transient_failure(message: str) -> bool:
    normalized = message.casefold()
    return any(
        marker in normalized
        for marker in (
            "connection error",
            "econnreset",
            "etimedout",
            "socket hang up",
            "rate limit",
            "too many requests",
            "http 429",
            "http 502",
            "http 503",
            "http 504",
            "temporarily unavailable",
        )
    )


class PiFeedbackAnalystClient:
    """Run the isolated Pi/MiniMax feedback analyst over a JSON contract."""

    def __init__(
        self,
        *,
        api_key: str,
        region: str,
        model: str,
        node_command: str,
        script: Path,
        timeout_seconds: float,
    ) -> None:
        self.api_key = api_key
        self.region = region
        self.model = model
        self.node_command = node_command
        self.script = script
        self.timeout_seconds = timeout_seconds

    def analyze(self, evidence: dict[str, Any]) -> dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("MiniMax Token Plan API key is unavailable")
        if not self.script.is_file():
            raise FileNotFoundError(
                f"Pi feedback analyst is missing: {self.script}"
            )
        payload = {
            **evidence,
            "region": self.region,
            "model": self.model,
        }
        env = dict(os.environ)
        if self.region == "cn":
            env["MINIMAX_CN_API_KEY"] = self.api_key
        else:
            env["MINIMAX_API_KEY"] = self.api_key
        if sys.platform == "win32" and shutil.which("curl.exe"):
            env["TRANSFER_HUB_USE_CURL_FETCH"] = "1"
        try:
            result = subprocess.run(
                [self.node_command, str(self.script)],
                input=json.dumps(payload, ensure_ascii=False),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_seconds,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise PiFeedbackAnalystTransientError(
                "Pi feedback analyst timed out before returning an analysis"
            ) from exc
        if result.returncode:
            message = (result.stderr or result.stdout or "").strip()[-4000:]
            if _is_transient_failure(message):
                raise PiFeedbackAnalystTransientError(
                    "Pi feedback analyst connection is temporarily unavailable: "
                    + message
                )
            raise RuntimeError(
                "Pi feedback analyst failed with exit code "
                f"{result.returncode}: {message}"
            )
        try:
            response = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "Pi feedback analyst returned non-JSON output"
            ) from exc
        if not isinstance(response, dict):
            raise RuntimeError("Pi feedback analyst response must be an object")
        return response
