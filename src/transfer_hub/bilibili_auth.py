from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable
from urllib.parse import urlencode

import requests

from .config import Settings


GENERATE_URL = "https://passport.bilibili.com/x/passport-tv-login/qrcode/auth_code"
POLL_URL = "https://passport.bilibili.com/x/passport-tv-login/qrcode/poll"
BILITV_APP_KEY = "4409e2ce8ffd12b8"
BILITV_APP_SECRET = "59b43e04ad6965f34319062b478f83dd"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 Chrome/126.0 Safari/537.36"
)


@dataclass
class _LoginSession:
    key: str
    started_at: str
    state: str = "waiting_scan"
    message: str = "请使用哔哩哔哩手机客户端扫码"


class BilibiliAuthManager:
    """Own one biliup-compatible QR login without exposing credentials to the UI."""

    def __init__(
        self,
        settings: Settings,
        http_factory: Callable[[], requests.Session] = requests.Session,
    ):
        self.settings = settings
        self.http_factory = http_factory
        self.account_file = (
            settings.social_repo
            / "cookies"
            / f"bilibili_{settings.bilibili_account}.json"
        )
        self.session_dir = settings.work_dir / "_auth" / "bilibili"
        self.qr_file = self.session_dir / "qrcode.png"
        self._lock = threading.Lock()
        self._session: _LoginSession | None = None
        self._thread: threading.Thread | None = None

    def status(self) -> dict:
        with self._lock:
            current = self._session
            running = bool(self._thread and self._thread.is_alive())
        authenticated = self._has_local_session()
        state = current.state if current else (
            "authenticated" if authenticated else "logged_out"
        )
        message = current.message if current else (
            "本机已保存可发布的 B 站登录凭据"
            if authenticated
            else "尚未登录 B 站，或现有会话不满足发布要求"
        )
        if authenticated and not running:
            state = "authenticated"
            message = "本机已保存可发布的 B 站登录凭据"
        return {
            "account": self.settings.bilibili_account,
            "state": state,
            "message": message,
            "authenticated": authenticated,
            "qr_ready": self.qr_file.exists()
            and state in {"waiting_scan", "scanned"},
            "started_at": current.started_at if current else None,
            "cookie_file_present": self.account_file.exists(),
        }

    def _has_local_session(self) -> bool:
        if not self.account_file.exists():
            return False
        try:
            payload = json.loads(self.account_file.read_text(encoding="utf-8"))
            return self._valid_cli_payload(payload)
        except (OSError, ValueError, TypeError):
            return False

    @staticmethod
    def _valid_cli_payload(payload: dict) -> bool:
        token_info = payload.get("token_info") or {}
        cookie_info = payload.get("cookie_info") or {}
        return (
            bool(cookie_info.get("cookies"))
            and bool(token_info.get("access_token"))
            and isinstance(token_info.get("expires_in"), int)
            and isinstance(token_info.get("mid"), int)
            and bool(token_info.get("refresh_token"))
        )

    @staticmethod
    def _signed_form(values: dict) -> dict:
        encoded = urlencode(values)
        signature = hashlib.md5(
            f"{encoded}{BILITV_APP_SECRET}".encode("utf-8")
        ).hexdigest()
        return {**values, "sign": signature}

    def start(self) -> dict:
        with self._lock:
            if self._thread and self._thread.is_alive():
                running = True
            else:
                running = False
                self.session_dir.mkdir(parents=True, exist_ok=True)
                self.qr_file.unlink(missing_ok=True)
                self._session = _LoginSession(
                    key="",
                    started_at=datetime.now(timezone.utc).isoformat(),
                    state="starting",
                    message="正在向 B 站申请发布凭据二维码",
                )
                self._thread = threading.Thread(
                    target=self._run_login,
                    name="bilibili-qr-login",
                    daemon=True,
                )
                self._thread.start()
        if running:
            return self.status()
        return self.status()

    def _set_state(self, state: str, message: str) -> None:
        with self._lock:
            if self._session:
                self._session.state = state
                self._session.message = message

    def _run_login(self) -> None:
        import qrcode

        client = self.http_factory()
        client.headers.update(
            {"User-Agent": USER_AGENT, "Referer": "https://www.bilibili.com/"}
        )
        if self.settings.network_https_proxy:
            client.proxies.update(
                {
                    "http": self.settings.network_https_proxy,
                    "https": self.settings.network_https_proxy,
                }
            )
        try:
            generated_form = self._signed_form(
                {
                    "appkey": BILITV_APP_KEY,
                    "local_id": "0",
                    "ts": int(time.time()),
                }
            )
            generated = client.post(
                GENERATE_URL, data=generated_form, timeout=15
            )
            generated.raise_for_status()
            payload = generated.json()
            if payload.get("code") != 0:
                raise RuntimeError(
                    payload.get("message") or "B 站未返回发布凭据二维码"
                )
            data = payload.get("data") or {}
            auth_code = data.get("auth_code")
            qr_url = data.get("url")
            if not auth_code or not qr_url:
                raise RuntimeError(
                    "Bilibili TV login did not return a usable QR code"
                )
            with self._lock:
                assert self._session is not None
                self._session.key = auth_code
            qrcode.make(qr_url).save(self.qr_file)
            self._set_state("waiting_scan", "请使用哔哩哔哩手机客户端扫码并确认")

            poll_form = self._signed_form(
                {
                    "appkey": BILITV_APP_KEY,
                    "auth_code": auth_code,
                    "local_id": "0",
                    "ts": int(time.time()),
                }
            )
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                response = client.post(POLL_URL, data=poll_form, timeout=15)
                response.raise_for_status()
                poll = response.json()
                code = poll.get("code")
                if code == 0:
                    login_info = poll.get("data") or {}
                    login_info["platform"] = "BiliTV"
                    self._save_login_payload(login_info)
                    self.qr_file.unlink(missing_ok=True)
                    self._set_state(
                        "authenticated",
                        "扫码成功，完整发布凭据已安全保存到本机",
                    )
                    return
                if code == 86039:
                    self._set_state(
                        "waiting_scan", "等待扫码并在手机端确认登录"
                    )
                elif code in {86038, 86090}:
                    self._set_state("expired", "二维码已过期，请重新生成")
                    return
                else:
                    raise RuntimeError(
                        poll.get("message")
                        or f"Bilibili TV QR login returned code {code}"
                    )
                time.sleep(2)
            self._set_state("expired", "二维码已过期，请重新生成")
        except Exception as exc:
            self._set_state("failed", f"二维码登录失败：{exc}")

    def _save_login_payload(self, payload: dict) -> None:
        if not self._valid_cli_payload(payload):
            raise RuntimeError(
                "Bilibili QR login returned incomplete biliup credentials"
            )
        self.account_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.account_file.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        temporary.replace(self.account_file)
