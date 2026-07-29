from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .selection import WEIGHTS


COMPONENT_NAMES = tuple(WEIGHTS)


class SelectionWeightCalibrator:
    """Learn bounded weight adjustments from 12-hour Bilibili outcomes."""

    def __init__(self, model_path: Path, min_samples: int = 20):
        self.model_path = model_path
        self.min_samples = max(6, min_samples)
        self.model: dict[str, Any] | None = None
        if model_path.exists():
            try:
                loaded = json.loads(model_path.read_text(encoding="utf-8"))
                if set(loaded.get("weights") or {}) == set(COMPONENT_NAMES):
                    self.model = loaded
            except (OSError, ValueError, TypeError):
                self.model = None

    def profile(self) -> dict[str, Any]:
        if not self.model:
            return {
                "version": "base",
                "weights": dict(WEIGHTS),
                "training_samples": 0,
                "target": "log1p(views_12h+10*likes_12h+20*comments_12h)",
            }
        return dict(self.model)

    def train(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        usable = []
        for row in rows:
            components = (row.get("score") or {}).get("components") or {}
            outcome = row.get("outcome") or {}
            if set(COMPONENT_NAMES) <= set(components):
                usable.append((components, outcome))
        if len(usable) < self.min_samples:
            return {
                "trained": False,
                "samples": len(usable),
                "required": self.min_samples,
                "reason": "insufficient_selection_outcomes",
                "active_profile": self.profile(),
            }

        x = np.array(
            [
                [float(components[name]) / 100.0 for name in COMPONENT_NAMES]
                for components, _outcome in usable
            ],
            dtype=float,
        )
        y = np.log1p(
            np.array(
                [
                    max(int(outcome.get("views_12h") or 0), 0)
                    + 10 * max(int(outcome.get("likes_12h") or 0), 0)
                    + 20 * max(int(outcome.get("comments_12h") or 0), 0)
                    for _components, outcome in usable
                ],
                dtype=float,
            )
        )
        x_centered = x - x.mean(axis=0)
        y_centered = y - y.mean()
        ridge = 2.0
        coefficients = np.linalg.solve(
            x_centered.T @ x_centered + ridge * np.eye(x.shape[1]),
            x_centered.T @ y_centered,
        )
        positive = np.maximum(coefficients, 0.0)
        if float(positive.sum()) < 1e-9:
            learned = np.array([WEIGHTS[name] for name in COMPONENT_NAMES])
        else:
            learned = positive / positive.sum()
        prior = np.array([WEIGHTS[name] for name in COMPONENT_NAMES])
        blend = min(0.65, 0.20 + len(usable) / 200.0)
        effective = prior * (1.0 - blend) + learned * blend
        effective /= effective.sum()
        weights = {
            name: round(float(value), 6)
            for name, value in zip(COMPONENT_NAMES, effective, strict=True)
        }
        digest = hashlib.sha256(
            json.dumps(
                {
                    "samples": len(usable),
                    "weights": weights,
                    "targets": y.round(6).tolist(),
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:12]
        model = {
            "version": f"feedback-{digest}",
            "weights": weights,
            "training_samples": len(usable),
            "target": "log1p(views_12h+10*likes_12h+20*comments_12h)",
            "ridge": ridge,
            "prior_weights": WEIGHTS,
            "blend": round(blend, 6),
            "raw_coefficients": {
                name: round(float(value), 8)
                for name, value in zip(
                    COMPONENT_NAMES, coefficients, strict=True
                )
            },
        }
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        self.model_path.write_text(
            json.dumps(model, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.model = model
        return {"trained": True, **model}
