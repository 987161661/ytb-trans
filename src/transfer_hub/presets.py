from __future__ import annotations

from typing import Any


# Manually verified identity evidence is a recovery path when Bilibili search is
# rate-limited or unavailable. Keep the evidence URL and verification date so
# every automatic exclusion remains auditable.
BILIBILI_IDENTITY_HINTS: dict[str, dict[str, Any]] = {
    "UCYO_jab_esuFRV4b17AJtAw": {
        "mid": "88461692",
        "name": "3Blue1Brown",
        "url": "https://space.bilibili.com/88461692",
        "official_verification": "3Blue1Brown 中国官方账号",
        "evidence_url": "https://www.bilibili.com/video/BV1WtoTBiEdg",
        "verified_at": "2026-07-26",
    }
}


def bilibili_identity_hint(creator: dict[str, Any]) -> dict[str, Any] | None:
    hint = BILIBILI_IDENTITY_HINTS.get(str(creator.get("channel_id") or ""))
    return dict(hint) if hint else None


# Discovery presets are not republication permissions. They deliberately enter
# the system as unknown-license sources and cannot pass the approval gate.
CREATOR_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "name": "Amoeba Sisters",
        "category": "biology",
        "source_url": "https://www.youtube.com/@AmoebaSisters/videos",
        "channel_id": "UCb2GCoLSBXjmI_Qj1vk-44g",
        "topics": ["生物", "遗传学", "细胞生物学", "生态学"],
        "license_status": "unknown",
        "authorization_ref": "",
    },
    {
        "name": "Veritasium",
        "category": "physics",
        "source_url": "https://www.youtube.com/@veritasium/videos",
        "channel_id": "UCHnyfMqiRRG1u-2MsSQLbXA",
        "topics": ["物理", "科学实验", "科学史"],
        "license_status": "unknown",
        "authorization_ref": "",
    },
    {
        "name": "3Blue1Brown",
        "category": "mathematics",
        "source_url": "https://www.youtube.com/@3blue1brown/videos",
        "channel_id": "UCYO_jab_esuFRV4b17AJtAw",
        "topics": ["数学", "线性代数", "微积分", "数学可视化"],
        "license_status": "unknown",
        "authorization_ref": "",
    },
    {
        "name": "Two Minute Papers",
        "category": "artificial_intelligence",
        "source_url": "https://www.youtube.com/@TwoMinutePapers/videos",
        "channel_id": "UCbfYPyITQ-7l4upoX8nvctg",
        "topics": ["人工智能", "机器学习", "计算机图形学", "论文解读"],
        "license_status": "unknown",
        "authorization_ref": "",
    },
)


def creator_presets() -> list[dict[str, Any]]:
    return [dict(item) for item in CREATOR_PRESETS]
