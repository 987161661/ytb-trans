from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class LicenseStatus(StrEnum):
    UNKNOWN = "unknown"
    OWNED = "owned"
    AUTHORIZED = "authorized"
    CC_ALLOWED = "cc_allowed"
    REJECTED = "rejected"


class CandidateState(StrEnum):
    DISCOVERED = "discovered"
    PREDICTED = "predicted"
    PREPARED = "prepared"
    APPROVED = "approved"
    PUBLISHED = "published"
    REJECTED = "rejected"
    FAILED = "failed"


@dataclass
class Creator:
    id: str
    name: str
    source_url: str
    channel_id: str = ""
    enabled: bool = True
    authorization_ref: str = ""
    license_status: LicenseStatus = LicenseStatus.UNKNOWN
    topics: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["license_status"] = self.license_status.value
        return data


@dataclass
class Candidate:
    id: str
    source_id: str
    source_url: str
    creator_id: str
    creator_name: str
    title: str
    topic: str
    published_at: str
    duration_seconds: int = 0
    views: int = 0
    likes: int = 0
    comments: int = 0
    thumbnail_url: str = ""
    license_status: LicenseStatus = LicenseStatus.UNKNOWN
    authorization_ref: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    state: CandidateState = CandidateState.DISCOVERED
    created_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["license_status"] = self.license_status.value
        data["state"] = self.state.value
        return data


@dataclass
class Prediction:
    candidate_id: str
    model_version: str
    predicted_views_12h: int
    predicted_likes_12h: int
    predicted_comments_12h: int
    confidence: float
    is_baseline: bool
    created_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
