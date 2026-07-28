from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlencode


ARCHIVES_URL = "https://member.bilibili.com/x/web/archives"


def _cookie_header(account_file: Path) -> str:
    payload = json.loads(account_file.read_text(encoding="utf-8"))
    cookies = (payload.get("cookie_info") or {}).get("cookies") or []
    pairs = [
        f"{item['name']}={item['value']}"
        for item in cookies
        if item.get("name") and item.get("value")
    ]
    if not pairs:
        raise RuntimeError("Bilibili account file contains no cookies")
    return "; ".join(pairs)


def _curl_command(
    *,
    cookie: str,
    status: str,
    page: int,
    proxy: str,
    use_wsl: bool,
) -> list[str]:
    url = f"{ARCHIVES_URL}?{urlencode({'status': status, 'pn': page})}"
    curl = [
        "curl",
        "--silent",
        "--show-error",
        "--fail-with-body",
        "--max-time",
        "30",
        "--retry",
        "4",
        "--retry-all-errors",
        "--retry-delay",
        "2",
        "-H",
        "User-Agent: Mozilla/5.0",
        "-H",
        f"Cookie: {cookie}",
    ]
    if proxy:
        curl.extend(["--proxy", proxy])
    curl.append(url)
    if use_wsl:
        return ["wsl.exe", "-d", "Ubuntu-24.04", "--exec", *curl]
    curl[0] = "curl.exe" if sys.platform == "win32" else "curl"
    if sys.platform == "win32":
        curl.insert(1, "--ssl-no-revoke")
    return curl


def fetch_archives(
    account_file: Path,
    *,
    status: str,
    page: int,
    proxy: str,
    use_wsl: bool,
) -> list[dict[str, Any]]:
    result = subprocess.run(
        _curl_command(
            cookie=_cookie_header(account_file),
            status=status,
            page=page,
            proxy=proxy,
            use_wsl=use_wsl,
        ),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=45,
    )
    if result.returncode:
        raise RuntimeError(
            "Bilibili archive query failed: "
            + (result.stderr or result.stdout or "unknown curl error")[-600:]
        )
    if not result.stdout.strip():
        raise RuntimeError(
            "Bilibili archive query returned an empty body: "
            + (result.stderr or "curl exited without diagnostics")[-600:]
        )
    payload = json.loads(result.stdout)
    if payload.get("code") != 0:
        raise RuntimeError(
            f"Bilibili archive query returned code={payload.get('code')}"
        )
    rows: list[dict[str, Any]] = []
    for item in (payload.get("data") or {}).get("arc_audits") or []:
        archive = item.get("Archive") or {}
        rows.append(
            {
                key: archive.get(key)
                for key in (
                    "bvid",
                    "title",
                    "desc",
                    "duration",
                    "state",
                    "state_desc",
                    "ptime",
                    "ctime",
                )
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="List Bilibili creator archives without exposing account secrets."
    )
    parser.add_argument("--account-file", required=True, type=Path)
    parser.add_argument(
        "--status",
        default="is_pubing,pubed,not_pubed",
    )
    parser.add_argument("--page", type=int, default=1)
    parser.add_argument("--proxy", default="")
    parser.add_argument("--wsl", action="store_true")
    parser.add_argument("--title", default="")
    parser.add_argument("--source-url", default="")
    args = parser.parse_args()

    rows = fetch_archives(
        args.account_file,
        status=args.status,
        page=args.page,
        proxy=args.proxy,
        use_wsl=args.wsl,
    )
    if args.title:
        needle = args.title.casefold()
        rows = [row for row in rows if needle in str(row.get("title", "")).casefold()]
    if args.source_url:
        rows = [
            row
            for row in rows
            if args.source_url in str(row.get("desc", ""))
        ]
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
