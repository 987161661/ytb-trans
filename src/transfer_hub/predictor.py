from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .models import Prediction


FEATURE_NAMES = (
    "log_source_views",
    "log_source_likes",
    "log_source_comments",
    "source_age_hours",
    "duration_minutes",
    "title_length",
    "topic_keyword_hits",
    "source_like_rate",
    "source_comment_rate",
)


def _published_age_hours(value: str) -> float:
    try:
        published = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if not published.tzinfo:
            published = published.replace(tzinfo=timezone.utc)
        return max((datetime.now(timezone.utc) - published).total_seconds() / 3600, 0)
    except (TypeError, ValueError):
        return 24.0


def feature_vector(candidate: dict[str, Any]) -> np.ndarray:
    views = max(int(candidate.get("views", 0)), 0)
    likes = max(int(candidate.get("likes", 0)), 0)
    comments = max(int(candidate.get("comments", 0)), 0)
    topic = str(candidate.get("topic", "")).lower()
    title = str(candidate.get("title", ""))
    keywords = [word for word in topic.replace("，", " ").replace(",", " ").split() if word]
    hits = sum(word in title.lower() for word in keywords)
    return np.array(
        [
            math.log1p(views),
            math.log1p(likes),
            math.log1p(comments),
            min(_published_age_hours(candidate.get("published_at", "")), 24 * 365),
            max(int(candidate.get("duration_seconds", 0)), 0) / 60,
            len(title),
            hits,
            likes / max(views, 1),
            comments / max(views, 1),
        ],
        dtype=float,
    )


class EngagementPredictor:
    """Small, auditable multi-output MLP for 12-hour Bilibili outcomes."""

    def __init__(self, model_path: Path, min_samples: int = 20):
        self.model_path = model_path
        self.min_samples = min_samples
        self.model: dict[str, Any] | None = None
        if model_path.exists():
            self.model = json.loads(model_path.read_text(encoding="utf-8"))

    def predict(self, candidate: dict[str, Any]) -> Prediction:
        if not self.model or self.model.get("training_samples", 0) < self.min_samples:
            return self._baseline(candidate)
        x = feature_vector(candidate)
        mean = np.array(self.model["x_mean"])
        scale = np.array(self.model["x_scale"])
        x = (x - mean) / scale
        w1, b1, w2, b2 = (np.array(self.model[key]) for key in ("w1", "b1", "w2", "b2"))
        hidden = np.maximum(x @ w1 + b1, 0)
        log_targets = hidden @ w2 + b2
        targets = np.maximum(np.expm1(log_targets), 0).astype(int)
        samples = int(self.model["training_samples"])
        confidence = min(0.45 + math.log10(max(samples, 1)) / 5, 0.92)
        return Prediction(
            candidate_id=candidate["id"],
            model_version=self.model["version"],
            predicted_views_12h=int(targets[0]),
            predicted_likes_12h=int(targets[1]),
            predicted_comments_12h=int(targets[2]),
            confidence=round(confidence, 3),
            is_baseline=False,
        )

    def _baseline(self, candidate: dict[str, Any]) -> Prediction:
        source_views = max(int(candidate.get("views", 0)), 1)
        source_rate = min(source_views / max(_published_age_hours(candidate.get("published_at", "")), 1), 1e7)
        estimated_views = max(int(math.sqrt(source_rate) * 35), 100)
        like_rate = max(int(candidate.get("likes", 0)), 0) / source_views
        comment_rate = max(int(candidate.get("comments", 0)), 0) / source_views
        return Prediction(
            candidate_id=candidate["id"],
            model_version="baseline-v1",
            predicted_views_12h=estimated_views,
            predicted_likes_12h=max(int(estimated_views * min(like_rate, 0.3)), 1),
            predicted_comments_12h=max(int(estimated_views * min(comment_rate, 0.1)), 0),
            confidence=0.2,
            is_baseline=True,
        )

    def train(
        self,
        rows: list[tuple[dict[str, Any], tuple[int, int, int]]],
        *,
        epochs: int = 600,
        learning_rate: float = 0.015,
    ) -> dict[str, Any]:
        if len(rows) < self.min_samples:
            return {
                "trained": False,
                "samples": len(rows),
                "required": self.min_samples,
                "reason": "insufficient_outcomes",
            }
        x = np.vstack([feature_vector(candidate) for candidate, _ in rows])
        y = np.log1p(np.array([target for _, target in rows], dtype=float))
        x_mean, x_scale = x.mean(axis=0), x.std(axis=0)
        x_scale[x_scale < 1e-8] = 1
        x_norm = (x - x_mean) / x_scale

        rng = np.random.default_rng(20260726)
        hidden_size = 16
        w1 = rng.normal(0, 0.12, (x.shape[1], hidden_size))
        b1 = np.zeros(hidden_size)
        w2 = rng.normal(0, 0.12, (hidden_size, y.shape[1]))
        b2 = np.zeros(y.shape[1])
        for _ in range(epochs):
            hidden_pre = x_norm @ w1 + b1
            hidden = np.maximum(hidden_pre, 0)
            prediction = hidden @ w2 + b2
            delta = 2 * (prediction - y) / len(x)
            grad_w2 = hidden.T @ delta
            grad_b2 = delta.sum(axis=0)
            hidden_delta = (delta @ w2.T) * (hidden_pre > 0)
            grad_w1 = x_norm.T @ hidden_delta
            grad_b1 = hidden_delta.sum(axis=0)
            for grad in (grad_w1, grad_b1, grad_w2, grad_b2):
                np.clip(grad, -5, 5, out=grad)
            w1 -= learning_rate * grad_w1
            b1 -= learning_rate * grad_b1
            w2 -= learning_rate * grad_w2
            b2 -= learning_rate * grad_b2

        digest = hashlib.sha256(
            json.dumps([candidate["id"] for candidate, _ in rows], sort_keys=True).encode()
        ).hexdigest()[:10]
        model = {
            "version": f"mlp-v1-{digest}",
            "training_samples": len(rows),
            "feature_names": FEATURE_NAMES,
            "x_mean": x_mean.tolist(),
            "x_scale": x_scale.tolist(),
            "w1": w1.tolist(),
            "b1": b1.tolist(),
            "w2": w2.tolist(),
            "b2": b2.tolist(),
        }
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        self.model_path.write_text(json.dumps(model), encoding="utf-8")
        self.model = model
        mse = float(np.mean((np.maximum(x_norm @ w1 + b1, 0) @ w2 + b2 - y) ** 2))
        return {"trained": True, "version": model["version"], "samples": len(rows), "log_mse": mse}

