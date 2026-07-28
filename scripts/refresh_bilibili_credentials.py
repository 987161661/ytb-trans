from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path


REQUIRED_TOKEN_FIELDS = {"access_token", "expires_in", "mid", "refresh_token"}


def _cookie_value(payload: dict, name: str) -> str:
    for cookie in (payload.get("cookie_info") or {}).get("cookies", []):
        if cookie.get("name") == name:
            return str(cookie.get("value") or "")
    return ""


def _valid_cli_payload(payload: dict) -> bool:
    token_info = payload.get("token_info") or {}
    return (
        REQUIRED_TOKEN_FIELDS.issubset(token_info)
        and bool(token_info.get("access_token"))
        and isinstance(token_info.get("expires_in"), int)
        and isinstance(token_info.get("mid"), int)
        and bool((payload.get("cookie_info") or {}).get("cookies"))
    )


def refresh(account_file: Path, proxy: str = "") -> dict:
    current = json.loads(account_file.read_text(encoding="utf-8"))
    if _valid_cli_payload(current):
        return {"ok": True, "refreshed": False}

    sessdata = _cookie_value(current, "SESSDATA")
    bili_jct = _cookie_value(current, "bili_jct")
    if not sessdata or not bili_jct:
        raise RuntimeError("Bilibili web session is missing SESSDATA or bili_jct")

    import stream_gears

    with tempfile.TemporaryDirectory(
        prefix="biliup-credential-", dir=account_file.parent
    ) as temporary:
        previous = Path.cwd()
        try:
            os.chdir(temporary)
            stream_gears.login_by_web_cookies(sessdata, bili_jct, proxy or None)
        finally:
            os.chdir(previous)
        generated = Path(temporary) / "cookies.json"
        if not generated.is_file():
            raise RuntimeError("biliup did not generate a credential file")
        payload = json.loads(generated.read_text(encoding="utf-8"))

    if not _valid_cli_payload(payload):
        raise RuntimeError("biliup generated an incomplete credential payload")
    account_file.parent.mkdir(parents=True, exist_ok=True)
    staged = account_file.with_suffix(".json.refreshing")
    staged.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    staged.replace(account_file)
    return {"ok": True, "refreshed": True}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--account-file", type=Path, required=True)
    parser.add_argument("--proxy", default="")
    args = parser.parse_args()
    result = refresh(args.account_file.resolve(), args.proxy)
    print(json.dumps(result, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
