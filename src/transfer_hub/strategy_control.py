from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any

from .core.feedback import (
    StrategyAssignment,
    StrategyContext,
    StrategyRepository,
)
from .selection import WEIGHTS


STRATEGY_PROFILE_PROTOCOL = "bilibili-feedback-strategy-v1"
STRATEGY_PROPOSAL_PROTOCOL = "bilibili-strategy-proposal-v1"
BASE_STRATEGY_VERSION = "base-v1"
MAX_CHALLENGER_FRACTION = 0.20


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _base_profile() -> dict[str, Any]:
    return {
        "protocol": STRATEGY_PROFILE_PROTOCOL,
        "version": BASE_STRATEGY_VERSION,
        "weights": dict(WEIGHTS),
        "creator_multipliers": {},
        "topic_multipliers": {},
        "title_guidance": [],
        "cover_guidance": [],
        "rollout": {
            "mode": "challenger",
            "fraction": 0.0,
        },
    }


class StrategyCompiler:
    """Pure compiler for bounded, reviewable challenger proposals."""

    def compile(
        self,
        base: dict[str, Any],
        recommendations: list[dict[str, Any]],
        *,
        case_count: int,
        input_hash: str,
    ) -> dict[str, Any]:
        profile = json.loads(json.dumps(base, ensure_ascii=False))
        profile["protocol"] = STRATEGY_PROFILE_PROTOCOL
        profile["rollout"] = {
            "mode": "challenger",
            "fraction": MAX_CHALLENGER_FRACTION,
        }
        changes: list[dict[str, Any]] = []
        weights = dict(profile.get("weights") or WEIGHTS)
        creators = dict(profile.get("creator_multipliers") or {})
        topics = dict(profile.get("topic_multipliers") or {})
        title_guidance = list(profile.get("title_guidance") or [])
        cover_guidance = list(profile.get("cover_guidance") or [])

        for item in recommendations:
            confidence = float(item.get("confidence") or 0)
            if confidence < 0.60 or not item.get("evidence_refs"):
                continue
            lever = str(item.get("lever") or "")
            target = str(item.get("target") or "").strip()
            delta = float(item.get("delta") or 0)
            if lever == "selection_weight" and target in weights:
                bounded = _clamp(delta, -0.03, 0.03)
                if bounded:
                    weights[target] = max(0.01, float(weights[target]) + bounded)
                    changes.append(
                        {"lever": lever, "target": target, "delta": bounded}
                    )
            elif lever == "creator_weight" and target:
                bounded = _clamp(delta, -0.05, 0.05)
                if bounded:
                    creators[target] = _clamp(
                        float(creators.get(target, 1.0)) + bounded,
                        0.85,
                        1.15,
                    )
                    changes.append(
                        {"lever": lever, "target": target, "delta": bounded}
                    )
            elif lever == "topic_weight" and target:
                bounded = _clamp(delta, -0.05, 0.05)
                if bounded:
                    topics[target] = _clamp(
                        float(topics.get(target, 1.0)) + bounded,
                        0.85,
                        1.15,
                    )
                    changes.append(
                        {"lever": lever, "target": target, "delta": bounded}
                    )
            elif lever in {"title_guidance", "cover_guidance"}:
                guidance = " ".join(
                    str(item.get("guidance") or item.get("action") or "").split()
                )[:400]
                destination = (
                    title_guidance if lever == "title_guidance" else cover_guidance
                )
                if guidance and guidance not in destination:
                    destination.append(guidance)
                    del destination[:-5]
                    changes.append({"lever": lever, "guidance": guidance})

        total = sum(max(float(value), 0.01) for value in weights.values())
        profile["weights"] = {
            name: round(max(float(value), 0.01) / total, 6)
            for name, value in weights.items()
        }
        profile["creator_multipliers"] = {
            key: round(float(value), 6) for key, value in creators.items()
        }
        profile["topic_multipliers"] = {
            key: round(float(value), 6) for key, value in topics.items()
        }
        profile["title_guidance"] = title_guidance[-5:]
        profile["cover_guidance"] = cover_guidance[-5:]
        return {
            "protocol": STRATEGY_PROPOSAL_PROTOCOL,
            "advisory_only": True,
            "automatic_apply": False,
            "case_count": int(case_count),
            "input_hash": input_hash,
            "changes": changes,
            "compiled_profile": profile,
            "guardrails": {
                "operator_review_required": True,
                "maximum_component_delta": 0.03,
                "maximum_creator_or_topic_delta": 0.05,
                "challenger_fraction": MAX_CHALLENGER_FRACTION,
                "publishing_policy_frozen": True,
            },
        }


class StrategyProfileManager:
    """Compile reviewed evidence into bounded, reversible challenger profiles."""

    def __init__(
        self,
        repository: StrategyRepository,
        *,
        compiler: StrategyCompiler | None = None,
    ) -> None:
        self.repository = repository
        self.compiler = compiler or StrategyCompiler()

    def profile(self) -> dict[str, Any]:
        active = self.repository.active_strategy_profile()
        return dict(active["profile"]) if active else _base_profile()

    def assignment(
        self,
        context: StrategyContext | None = None,
        *,
        candidate_id: str = "",
        creator_id: str = "",
        creator_name: str = "",
        topic: str = "",
    ) -> StrategyAssignment:
        context = context or StrategyContext(
            candidate_id=candidate_id,
            creator_id=creator_id,
            creator_name=creator_name,
            topic=topic,
        )
        active = self.profile()
        version = str(active.get("version") or BASE_STRATEGY_VERSION)
        fraction = _clamp(
            float((active.get("rollout") or {}).get("fraction") or 0),
            0.0,
            MAX_CHALLENGER_FRACTION,
        )
        bucket = int(
            hashlib.sha256(
                f"{version}:{context.candidate_id}".encode()
            ).hexdigest()[:8],
            16,
        ) / 0xFFFFFFFF
        challenger = version != BASE_STRATEGY_VERSION and bucket < fraction
        selected = active if challenger else _base_profile()
        creator_multipliers = selected.get("creator_multipliers") or {}
        topic_multipliers = selected.get("topic_multipliers") or {}
        creator_multiplier = float(
            creator_multipliers.get(context.creator_id)
            or creator_multipliers.get(context.creator_name)
            or 1.0
        )
        topic_multiplier = float(topic_multipliers.get(context.topic) or 1.0)
        return StrategyAssignment(
            strategy_version=version,
            variant="challenger" if challenger else "control",
            bucket=round(bucket, 6),
            rollout_fraction=fraction,
            weights=dict(selected.get("weights") or WEIGHTS),
            creator_multiplier=round(
                _clamp(creator_multiplier, 0.85, 1.15), 6
            ),
            topic_multiplier=round(
                _clamp(topic_multiplier, 0.85, 1.15), 6
            ),
            title_guidance=tuple(selected.get("title_guidance") or []),
            cover_guidance=tuple(selected.get("cover_guidance") or []),
        )

    def create_proposal(
        self,
        *,
        analysis_run_id: str,
        recommendations: list[dict[str, Any]],
        case_count: int,
        input_hash: str,
    ) -> dict[str, Any] | None:
        base = self.profile()
        compiled = self.compiler.compile(
            base,
            recommendations,
            case_count=case_count,
            input_hash=input_hash,
        )
        if not compiled["changes"]:
            return None
        return self.repository.create_strategy_proposal(
            proposal_id=str(uuid.uuid4()),
            analysis_run_id=analysis_run_id,
            protocol=STRATEGY_PROPOSAL_PROTOCOL,
            base_profile=base,
            proposal=compiled,
        )

    def approve(self, proposal_id: str, *, note: str = "") -> dict[str, Any]:
        proposal = self.repository.get_strategy_proposal(proposal_id)
        current = self.profile()
        base_version = str(
            (proposal.get("base_profile") or {}).get("version")
            or BASE_STRATEGY_VERSION
        )
        current_version = str(current.get("version") or BASE_STRATEGY_VERSION)
        if base_version != current_version:
            raise ValueError(
                "strategy proposal is stale because the active profile changed"
            )
        profile = dict((proposal.get("proposal") or {}).get("compiled_profile") or {})
        if profile.get("protocol") != STRATEGY_PROFILE_PROTOCOL:
            raise ValueError("strategy proposal has no valid compiled profile")
        digest = hashlib.sha256(
            json.dumps(profile, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()[:12]
        version = f"challenger-{digest}"
        profile["version"] = version
        return self.repository.activate_strategy_profile(
            proposal_id=proposal_id,
            version=version,
            parent_version=current_version,
            profile=profile,
            note=note,
        )

    def reject(self, proposal_id: str, *, note: str = "") -> dict[str, Any]:
        return self.repository.reject_strategy_proposal(proposal_id, note=note)
