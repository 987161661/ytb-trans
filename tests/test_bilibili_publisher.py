import json
import subprocess

from transfer_hub.adapters.social_upload import (
    BilibiliRateLimitError,
    BilibiliTransportError,
    SocialAutoUploadAdapter,
)
from transfer_hub.config import Settings, load_settings


def _settings(tmp_path):
    return Settings(
        root=tmp_path,
        database=tmp_path / "db.sqlite",
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
        social_repo=tmp_path / "social-auto-upload",
    )


def test_publish_plan_marks_original_and_redacts_session_path(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    video = tmp_path / "video.mp4"
    cover = tmp_path / "cover.jpg"
    video.write_bytes(b"video")
    cover.write_bytes(b"cover")
    adapter = SocialAutoUploadAdapter(settings)
    monkeypatch.setattr(adapter, "runtime_prefix", lambda: ["biliup"])

    result = adapter.publish(
        video=video,
        title="Science",
        description="Translated science video",
        cover=cover,
        source_url="https://www.youtube.com/watch?v=source",
        dry_run=True,
    )

    command = result["command"]
    assert command[0] == "bilibili"
    assert command[command.index("--copyright") + 1] == "1"
    assert "--source" not in command
    assert command[command.index("--title") + 1] == "Science"
    assert result["copyright"] == "original"
    assert command[command.index("--line") + 1] == "cnbd"
    assert command[command.index("--limit") + 1] == "1"
    assert command[command.index("--submit") + 1] == "web"
    assert str(adapter.account_file) not in command


def test_publish_title_removes_legacy_prefix_and_respects_limit(
    tmp_path, monkeypatch
):
    settings = _settings(tmp_path)
    video = tmp_path / "video.mp4"
    cover = tmp_path / "cover.jpg"
    video.write_bytes(b"video")
    cover.write_bytes(b"cover")
    adapter = SocialAutoUploadAdapter(settings)
    monkeypatch.setattr(adapter, "runtime_prefix", lambda: ["biliup"])

    result = adapter.publish(
        video=video,
        title="【中译】" + ("数学" * 60),
        description="Translated science video",
        cover=cover,
        source_url="https://www.youtube.com/watch?v=source",
        dry_run=True,
    )

    final_title = result["command"][result["command"].index("--title") + 1]
    assert not final_title.startswith("【中译】")
    assert len(final_title) == 80


def test_biliup_transport_proxy_is_inserted_before_account_option():
    command = ["biliup", "-u", "account.json", "upload", "video.mp4"]

    proxied = SocialAutoUploadAdapter._with_transport_proxy(
        command, "http://127.0.0.1:45678"
    )

    assert proxied == [
        "biliup",
        "-p",
        "http://127.0.0.1:45678",
        "-u",
        "account.json",
        "upload",
        "video.mp4",
    ]


def test_bilibili_publish_does_not_inherit_global_https_proxy(tmp_path):
    base = _settings(tmp_path)
    settings = Settings(
        **{
            **base.__dict__,
            "network_https_proxy": "http://127.0.0.1:7890",
        }
    )
    adapter = SocialAutoUploadAdapter(settings)

    with adapter._publication_transport() as transport_proxy:
        assert transport_proxy == ""
        assert adapter._active_bilibili_proxy == ""


def test_bilibili_publish_proxy_must_be_configured_explicitly(tmp_path):
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        "\n".join(
            [
                "[network]",
                'https_proxy = "http://127.0.0.1:7890"',
                "[social_auto_upload]",
                'https_proxy = "http://127.0.0.1:7891"',
            ]
        ),
        encoding="utf-8",
    )

    settings = load_settings(config_path)

    assert settings.network_https_proxy == "http://127.0.0.1:7890"
    assert settings.bilibili_https_proxy == "http://127.0.0.1:7891"


def test_bilibili_submit_mode_is_explicit_and_validated(tmp_path):
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        "\n".join(
            [
                "[social_auto_upload]",
                'submit = "app"',
            ]
        ),
        encoding="utf-8",
    )

    assert load_settings(config_path).bilibili_submit_mode == "app"

    config_path.write_text(
        "\n".join(
            [
                "[social_auto_upload]",
                'submit = "desktop"',
            ]
        ),
        encoding="utf-8",
    )

    try:
        load_settings(config_path)
    except ValueError as exc:
        assert "social_auto_upload.submit" in str(exc)
    else:
        raise AssertionError("invalid Bilibili submit mode was accepted")


def test_bilibili_publish_uses_dedicated_proxy_without_local_relay(tmp_path):
    base = _settings(tmp_path)
    settings = Settings(
        **{
            **base.__dict__,
            "bilibili_https_proxy": "http://127.0.0.1:7891",
        }
    )
    adapter = SocialAutoUploadAdapter(settings)

    with adapter._publication_transport() as transport_proxy:
        assert transport_proxy == "http://127.0.0.1:7891"
        assert adapter._active_bilibili_proxy == "http://127.0.0.1:7891"


def test_direct_upload_scrubs_inherited_proxy_environment(tmp_path, monkeypatch):
    adapter = SocialAutoUploadAdapter(_settings(tmp_path))
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:7890")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:7890")
    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:7890")
    captured = {}

    def run(command, **kwargs):
        captured.update(kwargs)
        return subprocess.CompletedProcess(
            command, 0, "published BV1ab411c7DE", ""
        )

    monkeypatch.setattr(
        "transfer_hub.adapters.social_upload.subprocess.run", run
    )

    adapter._run_upload(["biliup", "upload", "video.mp4"])

    child_environment = captured["env"]
    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        assert name not in child_environment
    assert child_environment["NO_PROXY"] == "*"
    assert child_environment["no_proxy"] == "*"


def test_submission_rate_limit_defers_without_blind_cli_retry(
    tmp_path, monkeypatch
):
    adapter = SocialAutoUploadAdapter(_settings(tmp_path))
    calls = 0

    def run(command, **_kwargs):
        nonlocal calls
        calls += 1
        return subprocess.CompletedProcess(
            command,
            1,
            "",
            'ResponseData { code: 21566, message: "投稿过于频繁" }',
        )

    monkeypatch.setattr(
        "transfer_hub.adapters.social_upload.subprocess.run", run
    )

    try:
        adapter._run_upload(["biliup", "upload", "video.mp4"])
    except BilibiliRateLimitError as exc:
        assert exc.retry_after_seconds == 600
    else:
        raise AssertionError("expected BilibiliRateLimitError")
    assert calls == 1


def test_remote_submission_pacing_defers_before_upload(tmp_path, monkeypatch):
    base = _settings(tmp_path)
    settings = Settings(
        **{
            **base.__dict__,
            "bilibili_min_submit_interval_seconds": 3600,
        }
    )
    adapter = SocialAutoUploadAdapter(settings)
    monkeypatch.setattr(
        adapter,
        "_list_remote_archives",
        lambda **_kwargs: [
            {
                "bvid": "BV1ab411c7DE",
                "state": 0,
                "ptime": 10_000,
            }
        ],
    )
    monkeypatch.setattr(
        "transfer_hub.adapters.social_upload.time.time", lambda: 10_100
    )

    assert adapter._submission_cooldown_remaining() == 3560


def test_publisher_status_reports_inaccessible_runtime_without_crashing(
    tmp_path, monkeypatch
):
    settings = _settings(tmp_path)
    adapter = SocialAutoUploadAdapter(settings)

    def inaccessible_runtime():
        raise PermissionError("runtime path is inaccessible")

    monkeypatch.setattr(adapter, "runtime_prefix", inaccessible_runtime)

    status = adapter.status()

    assert status["runtime_ready"] is False
    assert status["available"] is False
    assert status["runtime"] == ""
    assert "PermissionError" in status["runtime_error"]


def test_publisher_status_rejects_web_cookies_without_cli_tokens(tmp_path):
    settings = _settings(tmp_path)
    adapter = SocialAutoUploadAdapter(settings)
    adapter.account_file.parent.mkdir(parents=True)
    adapter.account_file.write_text(
        json.dumps(
            {
                "cookie_info": {
                    "cookies": [
                        {"name": "SESSDATA", "value": "secret"},
                        {"name": "bili_jct", "value": "secret"},
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    status = adapter.status()
    assert status["session_ready"] is False
    assert "secret" not in repr(status)


def test_live_publish_refreshes_web_cookie_into_cli_credentials(
    tmp_path, monkeypatch
):
    settings = _settings(tmp_path)
    settings = Settings(
        **{
            **settings.__dict__,
            "social_python": tmp_path / ".venv" / "python.exe",
        }
    )
    adapter = SocialAutoUploadAdapter(settings)
    adapter.account_file.parent.mkdir(parents=True)
    adapter.account_file.write_text(
        json.dumps(
            {
                "cookie_info": {
                    "cookies": [
                        {"name": "SESSDATA", "value": "session-secret"},
                        {"name": "bili_jct", "value": "csrf-secret"},
                    ]
                },
                "token_info": {"access_token": "", "refresh_token": "web-refresh"},
            }
        ),
        encoding="utf-8",
    )
    helper = settings.root / "scripts" / "refresh_bilibili_credentials.py"
    helper.parent.mkdir(parents=True)
    helper.write_text("# helper", encoding="utf-8")
    video = tmp_path / "video.mp4"
    cover = tmp_path / "cover.jpg"
    video.write_bytes(b"video")
    cover.write_bytes(b"cover")
    monkeypatch.setattr(adapter, "runtime_prefix", lambda: ["biliup"])
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        if str(helper) in command:
            adapter.account_file.write_text(
                json.dumps(
                    {
                        "cookie_info": {
                            "cookies": [
                                {"name": "SESSDATA", "value": "session-secret"},
                                {"name": "bili_jct", "value": "csrf-secret"},
                            ]
                        },
                        "sso": [],
                        "token_info": {
                            "access_token": "app-token",
                            "expires_in": 3600,
                            "mid": 123,
                            "refresh_token": "app-refresh",
                        },
                    }
                ),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(command, 0, '{"ok":true}', "")
        return subprocess.CompletedProcess(
            command,
            0,
            "published BV1ab411c7DE",
            "",
        )

    monkeypatch.setattr("transfer_hub.adapters.social_upload.subprocess.run", run)

    result = adapter.publish(
        video=video,
        title="中文标题",
        description="转载说明",
        cover=cover,
        source_url="https://www.youtube.com/watch?v=source",
        dry_run=False,
    )

    assert result["bvid"] == "BV1ab411c7DE"
    assert len(calls) == 2
    helper_command = calls[0][0]
    assert "session-secret" not in repr(helper_command)
    assert "csrf-secret" not in repr(helper_command)


def test_live_publish_retries_transient_tls_and_redacts_tokens(
    tmp_path, monkeypatch
):
    settings = _settings(tmp_path)
    adapter = SocialAutoUploadAdapter(settings)
    adapter.account_file.parent.mkdir(parents=True)
    adapter.account_file.write_text(
        json.dumps(
            {
                "cookie_info": {
                    "cookies": [
                        {"name": "SESSDATA", "value": "session"},
                        {"name": "bili_jct", "value": "csrf"},
                    ]
                },
                "sso": [],
                "token_info": {
                    "access_token": "app-token",
                    "expires_in": 3600,
                    "mid": 123,
                    "refresh_token": "app-refresh",
                },
            }
        ),
        encoding="utf-8",
    )
    video = tmp_path / "video.mp4"
    cover = tmp_path / "cover.jpg"
    video.write_bytes(b"video")
    cover.write_bytes(b"cover")
    monkeypatch.setattr(adapter, "runtime_prefix", lambda: ["biliup"])
    monkeypatch.setattr(
        "transfer_hub.adapters.social_upload.time.sleep", lambda _delay: None
    )
    calls = []

    def run(command, **_kwargs):
        calls.append(command)
        if len(calls) < 3:
            return subprocess.CompletedProcess(
                command,
                1,
                "",
                "client error (Connect): tls handshake eof "
                "access_key=do-not-expose&ts=1",
            )
        return subprocess.CompletedProcess(
            command, 0, "published BV1ab411c7DE", ""
        )

    monkeypatch.setattr(
        "transfer_hub.adapters.social_upload.subprocess.run", run
    )

    result = adapter.publish(
        video=video,
        title="中文标题",
        description="转载说明",
        cover=cover,
        source_url="https://www.youtube.com/watch?v=source",
        dry_run=False,
    )

    assert result["bvid"] == "BV1ab411c7DE"
    assert result["transport_attempts"] == 3
    assert len(calls) == 3
    assert "do-not-expose" not in repr(result)


def test_exhausted_bilibili_tls_retries_defer_the_same_artifact(
    tmp_path, monkeypatch
):
    adapter = SocialAutoUploadAdapter(_settings(tmp_path))
    monkeypatch.setattr(
        "transfer_hub.adapters.social_upload.time.sleep", lambda _delay: None
    )
    calls = 0

    def run(command, **_kwargs):
        nonlocal calls
        calls += 1
        return subprocess.CompletedProcess(
            command,
            1,
            "",
            "client error (Connect): tls handshake eof",
        )

    monkeypatch.setattr(
        "transfer_hub.adapters.social_upload.subprocess.run", run
    )

    try:
        adapter._run_upload(["biliup", "upload", "video.mp4"])
    except BilibiliTransportError as exc:
        assert exc.retry_after_seconds == 60
    else:
        raise AssertionError("expected BilibiliTransportError")

    assert calls == 4


def test_bilibili_windows_connection_reset_is_transient() -> None:
    assert SocialAutoUploadAdapter._is_transient_transport_error(
        "connection error: 远程主机强迫关闭了一个现有的连接 (os error 10054)"
    )


def test_bilibili_upos_server_error_is_transient() -> None:
    assert SocialAutoUploadAdapter._is_transient_transport_error(
        "HTTP status server error (500 Internal Server Error) "
        "for url (https://upos.example/video?chunk=1)"
    )


def test_transient_failure_reconciles_before_reupload(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    adapter = SocialAutoUploadAdapter(settings)
    adapter.account_file.parent.mkdir(parents=True)
    adapter.account_file.write_text(
        json.dumps(
            {
                "cookie_info": {
                    "cookies": [
                        {"name": "SESSDATA", "value": "session"},
                        {"name": "bili_jct", "value": "csrf"},
                    ]
                },
                "token_info": {
                    "access_token": "app-token",
                    "expires_in": 3600,
                    "mid": 123,
                    "refresh_token": "app-refresh",
                },
            }
        ),
        encoding="utf-8",
    )
    video = tmp_path / "video.mp4"
    cover = tmp_path / "cover.jpg"
    video.write_bytes(b"video")
    cover.write_bytes(b"cover")
    monkeypatch.setattr(adapter, "runtime_prefix", lambda: ["biliup"])
    monkeypatch.setattr(
        "transfer_hub.adapters.social_upload.time.sleep", lambda _delay: None
    )
    upload_calls = []

    def run(command, **_kwargs):
        upload_calls.append(command)
        return subprocess.CompletedProcess(
            command, 1, "", "client error (Connect): tls handshake eof"
        )

    reconciliations = iter(
        [
            None,
            {
                "bvid": "BV1ab411c7DE",
                "state": 0,
                "state_desc": "open",
                "ptime": 123,
            },
        ]
    )
    monkeypatch.setattr(
        "transfer_hub.adapters.social_upload.subprocess.run", run
    )
    monkeypatch.setattr(
        adapter,
        "_reconcile_publication",
        lambda _title, _source: next(reconciliations),
    )

    result = adapter.publish(
        video=video,
        title="中文标题",
        description="转载说明",
        cover=cover,
        source_url="https://www.youtube.com/watch?v=source",
        dry_run=False,
    )

    assert result["bvid"] == "BV1ab411c7DE"
    assert result["reconciled"] is True
    assert len(upload_calls) == 1


def test_live_publish_reconciles_existing_archive_before_upload(
    tmp_path, monkeypatch
):
    settings = _settings(tmp_path)
    adapter = SocialAutoUploadAdapter(settings)
    adapter.account_file.parent.mkdir(parents=True)
    adapter.account_file.write_text(
        json.dumps(
            {
                "cookie_info": {
                    "cookies": [
                        {"name": "SESSDATA", "value": "session"},
                        {"name": "bili_jct", "value": "csrf"},
                    ]
                },
                "sso": [],
                "token_info": {
                    "access_token": "app-token",
                    "expires_in": 3600,
                    "mid": 123,
                    "refresh_token": "app-refresh",
                },
            }
        ),
        encoding="utf-8",
    )
    video = tmp_path / "video.mp4"
    cover = tmp_path / "cover.jpg"
    video.write_bytes(b"video")
    cover.write_bytes(b"cover")
    monkeypatch.setattr(adapter, "runtime_prefix", lambda: ["biliup"])
    monkeypatch.setattr(
        adapter,
        "_reconcile_publication",
        lambda _title, _source: {
            "bvid": "BV1ab411c7DE",
            "state": 0,
            "state_desc": "开放浏览",
            "ptime": 123,
        },
    )

    def fail_if_uploaded(*_args, **_kwargs):
        raise AssertionError("upload must not run after publication reconciliation")

    monkeypatch.setattr(adapter, "_run_upload", fail_if_uploaded)

    result = adapter.publish(
        video=video,
        title="中文标题",
        description="转载说明",
        cover=cover,
        source_url="https://www.youtube.com/watch?v=source",
        dry_run=False,
    )

    assert result["bvid"] == "BV1ab411c7DE"
    assert result["reconciled"] is True
    assert result["upload_skipped"] is True


def test_archive_reconciliation_uses_windows_before_wsl(
    tmp_path, monkeypatch
):
    settings = _settings(tmp_path)
    helper = settings.root / "scripts" / "list_bilibili_archives.py"
    helper.parent.mkdir(parents=True)
    helper.write_text("# test helper", encoding="utf-8")
    adapter = SocialAutoUploadAdapter(settings)
    commands = []

    def run(command, **_kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(
            command,
            0,
            json.dumps(
                [
                    {
                        "bvid": "BV1ab411c7DE",
                        "title": "目标标题",
                        "desc": (
                            "https://www.youtube.com/watch?v=source"
                        ),
                        "state": 0,
                        "ptime": 123,
                    }
                ]
            ),
            "",
        )

    monkeypatch.setattr(
        "transfer_hub.adapters.social_upload.subprocess.run",
        run,
    )
    monkeypatch.setattr(
        "transfer_hub.adapters.social_upload.shutil.which",
        lambda _name: "C:\\Windows\\System32\\wsl.exe",
    )

    result = adapter._reconcile_publication(
        "目标标题",
        "https://www.youtube.com/watch?v=source",
    )

    assert result is not None
    assert result["bvid"] == "BV1ab411c7DE"
    assert len(commands) == 1
    assert "--wsl" not in commands[0]


def test_live_publish_reconciles_success_without_bvid(
    tmp_path, monkeypatch
):
    settings = _settings(tmp_path)
    adapter = SocialAutoUploadAdapter(settings)
    adapter.account_file.parent.mkdir(parents=True)
    adapter.account_file.write_text(
        json.dumps(
            {
                "cookie_info": {
                    "cookies": [
                        {"name": "SESSDATA", "value": "session"},
                        {"name": "bili_jct", "value": "csrf"},
                    ]
                },
                "sso": [],
                "token_info": {
                    "access_token": "app-token",
                    "expires_in": 3600,
                    "mid": 123,
                    "refresh_token": "app-refresh",
                },
            }
        ),
        encoding="utf-8",
    )
    video = tmp_path / "video.mp4"
    cover = tmp_path / "cover.jpg"
    video.write_bytes(b"video")
    cover.write_bytes(b"cover")
    monkeypatch.setattr(adapter, "runtime_prefix", lambda: ["biliup"])
    reconciliations = iter(
        [
            None,
            {
                "bvid": "BV1ab411c7DE",
                "state": 0,
                "state_desc": "开放浏览",
                "ptime": 123,
            },
        ]
    )
    monkeypatch.setattr(
        adapter,
        "_reconcile_publication",
        lambda _title, _source: next(reconciliations),
    )
    monkeypatch.setattr(
        adapter,
        "_run_upload",
        lambda _command, **_kwargs: (
            subprocess.CompletedProcess(_command, 0, "", ""),
            "APP接口投稿成功",
            1,
        ),
    )

    result = adapter.publish(
        video=video,
        title="中文标题",
        description="转载说明",
        cover=cover,
        source_url="https://www.youtube.com/watch?v=source",
        dry_run=False,
    )

    assert result["bvid"] == "BV1ab411c7DE"
    assert result["reconciled"] is True
    assert result["upload_skipped"] is False
