from __future__ import annotations

import time

from transfer_hub.bilibili_auth import BilibiliAuthManager, GENERATE_URL
from transfer_hub.config import Settings


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class _Client:
    def __init__(self):
        self.headers = {}
        self.proxies = {}

    def post(self, url, **_kwargs):
        if url == GENERATE_URL:
            return _Response(
                {
                    "code": 0,
                    "data": {
                        "auth_code": "auth-code",
                        "url": "https://example.test/qr",
                    },
                }
            )
        return _Response(
            {
                "code": 0,
                "data": {
                    "cookie_info": {
                        "cookies": [
                            {"name": "SESSDATA", "value": "secret-session"},
                            {"name": "bili_jct", "value": "secret-csrf"},
                        ]
                    },
                    "sso": [],
                    "token_info": {
                        "access_token": "secret-access",
                        "expires_in": 15552000,
                        "mid": 12345,
                        "refresh_token": "secret-refresh",
                    },
                },
            }
        )


def _settings(tmp_path):
    return Settings(
        root=tmp_path,
        database=tmp_path / "db.sqlite",
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
        social_repo=tmp_path / "social-auto-upload",
    )


def test_qr_login_saves_biliup_cookie_locally_without_exposing_values(tmp_path):
    manager = BilibiliAuthManager(_settings(tmp_path), http_factory=_Client)

    response = manager.start()
    assert "secret" not in repr(response)

    for _ in range(100):
        if manager.status()["authenticated"]:
            break
        time.sleep(0.01)

    status = manager.status()
    assert status["authenticated"] is True
    assert status["cookie_file_present"] is True
    assert "secret" not in repr(status)
    payload = manager.account_file.read_text(encoding="utf-8")
    assert "SESSDATA" in payload
    assert "secret-refresh" in payload
    assert '"platform":"BiliTV"' in payload


def test_status_is_logged_out_when_no_local_cookie_exists(tmp_path):
    status = BilibiliAuthManager(_settings(tmp_path)).status()
    assert status["state"] == "logged_out"
    assert status["authenticated"] is False


def test_partial_web_cookie_is_not_reported_as_publish_ready(tmp_path):
    manager = BilibiliAuthManager(_settings(tmp_path))
    manager.account_file.parent.mkdir(parents=True)
    manager.account_file.write_text(
        '{"cookie_info":{"cookies":['
        '{"name":"SESSDATA","value":"secret"},'
        '{"name":"bili_jct","value":"secret"}]},'
        '"token_info":{"access_token":"","refresh_token":"secret"}}',
        encoding="utf-8",
    )

    status = manager.status()

    assert status["state"] == "logged_out"
    assert status["authenticated"] is False
    assert "secret" not in repr(status)
