from __future__ import annotations

import json
import urllib.parse
import urllib.request
from typing import Any


class BilibiliMetrics:
    API = "https://api.bilibili.com/x/web-interface/view"

    def fetch(self, bvid: str) -> dict[str, int]:
        url = f"{self.API}?{urllib.parse.urlencode({'bvid': bvid})}"
        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0",
                "Referer": f"https://www.bilibili.com/video/{bvid}",
            },
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            payload: dict[str, Any] = json.load(response)
        if payload.get("code") != 0:
            raise RuntimeError(f"Bilibili metrics failed: {payload.get('message')}")
        stat = payload["data"]["stat"]
        return {
            "views": int(stat.get("view", 0)),
            "likes": int(stat.get("like", 0)),
            "comments": int(stat.get("reply", 0)),
        }

