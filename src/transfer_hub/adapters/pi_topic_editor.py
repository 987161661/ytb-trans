from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

from ..selection import SUBJECTIVE_COMPONENTS, SUBJECTIVE_AGENT_VERSION


class PiTopicEditorClient:
    """Run the isolated Pi/MiniMax topic-editor sidecar over a JSON contract."""

    def __init__(
        self,
        *,
        api_key: str,
        region: str,
        model: str,
        node_command: str,
        script: Path,
        timeout_seconds: float,
    ):
        self.api_key = api_key
        self.region = region
        self.model = model
        self.node_command = node_command
        self.script = script
        self.timeout_seconds = timeout_seconds

    def score_batch(
        self,
        candidates: list[dict[str, Any]],
        *,
        cached_scores: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("MiniMax Token Plan API key is unavailable")
        if not self.script.exists():
            raise FileNotFoundError(f"Pi topic editor is missing: {self.script}")
        candidate_ids = [str(item["candidate_id"]) for item in candidates]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("Pi topic editor batch contains duplicate candidate ids")
        cached = cached_scores or {}
        payload = {
            "protocol": SUBJECTIVE_AGENT_VERSION,
            "region": self.region,
            "model": self.model,
            "candidates": candidates,
            "cached_scores": cached,
        }
        env = dict(os.environ)
        if self.region == "cn":
            env["MINIMAX_CN_API_KEY"] = self.api_key
        else:
            env["MINIMAX_API_KEY"] = self.api_key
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
        if result.returncode:
            message = (result.stderr or result.stdout or "").strip()[-4000:]
            raise RuntimeError(
                f"Pi topic editor failed with exit code {result.returncode}: {message}"
            )
        try:
            response = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError("Pi topic editor returned non-JSON output") from exc
        return validate_topic_editor_response(response, candidate_ids, cached)


def validate_topic_editor_response(
    response: dict[str, Any],
    candidate_ids: list[str],
    cached_scores: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if response.get("protocol") != SUBJECTIVE_AGENT_VERSION:
        raise ValueError("Pi topic editor protocol mismatch")
    scores = response.get("scores")
    if not isinstance(scores, list):
        raise ValueError("Pi topic editor scores must be an array")
    by_id: dict[str, dict[str, Any]] = {}
    for item in scores:
        if not isinstance(item, dict):
            raise ValueError("Pi topic editor score item must be an object")
        candidate_id = str(item.get("candidate_id") or "")
        if not candidate_id or candidate_id in by_id:
            raise ValueError("Pi topic editor score ids are missing or duplicated")
        normalized = dict(item)
        for name in SUBJECTIVE_COMPONENTS:
            value = float(normalized.get(name))
            if value < -100 or value > 100:
                raise ValueError(f"{name} must be between -100 and 100")
            normalized[name] = round(value, 3)
        normalized["confidence"] = max(
            0.0, min(1.0, float(normalized.get("confidence", 0.0)))
        )
        normalized["political_or_current_affairs"] = bool(
            normalized.get("political_or_current_affairs")
        )
        if normalized["political_or_current_affairs"]:
            normalized["topic"] = -100.0
        normalized["rationale"] = str(normalized.get("rationale") or "")[:2000]
        normalized["evidence_refs"] = [
            str(value)[:500]
            for value in (normalized.get("evidence_refs") or [])[:20]
        ]
        by_id[candidate_id] = normalized
    if set(by_id) != set(candidate_ids):
        missing = sorted(set(candidate_ids) - set(by_id))
        extra = sorted(set(by_id) - set(candidate_ids))
        raise ValueError(
            f"Pi topic editor score coverage mismatch: missing={missing}, extra={extra}"
        )
    for candidate_id, cached in (cached_scores or {}).items():
        previous = cached.get("subjective") or cached
        current = by_id.get(candidate_id) or {}
        for name in SUBJECTIVE_COMPONENTS:
            if round(float(current.get(name, 0)), 3) != round(
                float(previous.get(name, 0)), 3
            ):
                raise ValueError(
                    f"Pi topic editor changed immutable cached score: "
                    f"{candidate_id}.{name}"
                )
    return {
        "protocol": SUBJECTIVE_AGENT_VERSION,
        "model": str(response.get("model") or ""),
        "scores": [by_id[candidate_id] for candidate_id in candidate_ids],
        "audit_events": list(response.get("audit_events") or [])[:500],
        "usage": response.get("usage") or {},
    }
