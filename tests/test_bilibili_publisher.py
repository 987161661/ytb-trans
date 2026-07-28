import json
import subprocess

from transfer_hub.adapters.social_upload import SocialAutoUploadAdapter
from transfer_hub.config import Settings


def _settings(tmp_path):
    return Settings(
        root=tmp_path,
        database=tmp_path / "db.sqlite",
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
        social_repo=tmp_path / "social-auto-upload",
    )


def test_publish_plan_marks_repost_source_and_redacts_session_path(tmp_path, monkeypatch):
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
    assert command[command.index("--copyright") + 1] == "2"
    assert command[command.index("--source") + 1].startswith("https://www.youtube.com/")
    assert command[command.index("--line") + 1] == "cnbd"
    assert command[command.index("--limit") + 1] == "1"
    assert str(adapter.account_file) not in command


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
        lambda _command: (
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
