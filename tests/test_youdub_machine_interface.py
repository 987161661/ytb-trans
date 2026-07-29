from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "youdub-machine-interface.py"
)


def test_machine_interface_pid_probe_handles_current_process() -> None:
    spec = importlib.util.spec_from_file_location(
        "youdub_machine_interface", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module._pid_alive(os.getpid()) is True
    assert module._pid_alive(0) is False


def test_machine_interface_strips_minimax_reasoning_before_json() -> None:
    spec = importlib.util.spec_from_file_location(
        "youdub_machine_interface_reasoning", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module._strip_minimax_reasoning(
        '<think>{"dst":"internal"}</think>\n{"dst":"译文"}'
    ) == '{"dst":"译文"}'


def test_machine_interface_retries_only_transient_render_failures() -> None:
    spec = importlib.util.spec_from_file_location(
        "youdub_machine_interface_retry", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module._is_transient_render_failure(
        {
            "status": "failed",
            "current_stage": "merge_video",
            "error_message": "ffmpeg returned non-zero exit status 3221225477",
        }
    )
    assert not module._is_transient_render_failure(
        {
            "status": "failed",
            "current_stage": "tts",
            "error_message": "model failed",
        }
    )


def test_machine_interface_removes_only_failed_render_output(
    tmp_path: Path,
) -> None:
    spec = importlib.util.spec_from_file_location(
        "youdub_machine_interface_cleanup", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    session = tmp_path / "workfolder" / "channel" / "video"
    final_video = session / "media" / "video_final.mp4"
    subtitle = session / "metadata" / "subtitles.zh.srt"
    final_video.parent.mkdir(parents=True)
    subtitle.parent.mkdir(parents=True)
    final_video.write_bytes(b"partial")
    subtitle.write_text("subtitle", encoding="utf-8")
    backend = module.SimpleNamespace(
        config=module.SimpleNamespace(WORKFOLDER=tmp_path / "workfolder")
    )

    module._remove_failed_render_output(
        backend,
        {
            "status": "failed",
            "current_stage": "merge_video",
            "error_message": "ffmpeg returned non-zero exit status",
            "session_path": str(session),
        },
    )

    assert not final_video.exists()
    assert subtitle.read_text(encoding="utf-8") == "subtitle"


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content), encoding="utf-8")


def _fake_youdub(root: Path) -> None:
    _write(root / "backend" / "__init__.py", "")
    _write(root / "backend" / "app" / "__init__.py", "")
    _write(
        root / "backend" / "app" / "config.py",
        """
        from pathlib import Path

        REPO_ROOT = Path(__file__).resolve().parents[2]
        DATA_DIR = REPO_ROOT / "data"
        WORKFOLDER = REPO_ROOT / "workfolder"
        """,
    )
    _write(
        root / "backend" / "app" / "stages.py",
        """
        from dataclasses import dataclass

        @dataclass(frozen=True)
        class Stage:
            name: str
            label: str

        STAGES = tuple(
            Stage(name, name.replace("_", " ").title())
            for name in (
                "download", "separate", "asr", "asr_fix", "translate",
                "split_audio", "tts", "merge_audio", "merge_video"
            )
        )
        """,
    )
    _write(
        root / "backend" / "app" / "sources.py",
        """
        from types import SimpleNamespace

        def detect_source(url):
            if "youtube.com" in url or "youtu.be" in url or "direction=en-zh" in url:
                return SimpleNamespace(asr_language="en", target_language="zh")
            if "bilibili.com" in url or "direction=zh-en" in url:
                return SimpleNamespace(asr_language="zh", target_language="en")
            raise ValueError("unsupported source")
        """,
    )
    _write(
        root / "backend" / "app" / "database.py",
        """
        import json
        from datetime import datetime, timezone
        from pathlib import Path

        from .config import DATA_DIR
        from .stages import STAGES

        STATE = DATA_DIR / "tasks.json"

        def now_iso():
            return datetime.now(timezone.utc).isoformat(timespec="seconds")

        def init_db():
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            if not STATE.exists():
                STATE.write_text("{}", encoding="utf-8")

        def _read():
            init_db()
            return json.loads(STATE.read_text(encoding="utf-8"))

        def _write(data):
            STATE.write_text(json.dumps(data), encoding="utf-8")

        def create_task(url, task_id=None, execution_mode="auto"):
            data = _read()
            task_id = task_id or "generated"
            if task_id in data:
                raise ValueError("duplicate")
            data[task_id] = {
                "id": task_id,
                "url": url,
                "status": "queued",
                "current_stage": "download",
                "session_path": None,
                "final_video_path": None,
                "error_message": None,
                "created_at": now_iso(),
                "started_at": None,
                "completed_at": None,
                "run_count": 0,
                "stages": [
                    {
                        "name": stage.name,
                        "label": stage.label,
                        "status": "pending",
                        "progress": None,
                    }
                    for stage in STAGES
                ],
            }
            _write(data)
            return task_id

        def get_task(task_id):
            task = _read().get(task_id)
            return dict(task) if task else None

        def update_task(task_id, **fields):
            data = _read()
            data[task_id].update(fields)
            _write(data)

        def update_stage(task_id, name, **fields):
            data = _read()
            for stage in data[task_id]["stages"]:
                if stage["name"] == name:
                    stage.update(fields)
            _write(data)

        def reset_failed_for_resume(task_id):
            update_task(
                task_id, status="queued", error_message=None, completed_at=None
            )

        def queue_task_for_continue(task_id):
            update_task(task_id, status="queued")

        def log_path(task_id):
            return DATA_DIR / f"{task_id}.log"
        """,
    )
    _write(
        root / "backend" / "app" / "pipeline.py",
        """
        import subprocess
        from pathlib import Path

        from . import database, sources
        from .config import WORKFOLDER

        def run_task(task_id):
            print("pipeline diagnostic that must not corrupt JSON stdout")
            task = database.get_task(task_id)
            session = WORKFOLDER / "youtube" / task_id
            media = session / "media"
            metadata = session / "metadata"
            tmp = session / "tmp"
            for directory in (media, metadata, tmp):
                directory.mkdir(parents=True, exist_ok=True)
            source = sources.detect_source(task["url"])
            (media / "video_source.mp4").write_bytes(b"source")
            if "render-retry" in task["url"] and int(task.get("run_count") or 0) == 0:
                (media / "video_final.mp4").write_bytes(b"partial")
                message = "ffmpeg returned non-zero exit status 3221225477"
                database.update_task(
                    task_id,
                    status="failed",
                    current_stage="merge_video",
                    session_path=str(session),
                    error_message=message,
                    run_count=1,
                )
                raise subprocess.CalledProcessError(3221225477, ["ffmpeg"])
            (media / "video_final.mp4").write_bytes(b"localized-video")
            (media / "audio_bgm.wav").write_bytes(b"background")
            (media / "audio_vocals.wav").write_bytes(b"vocals")
            (tmp / "audio_dubbing.wav").write_bytes(b"dubbing")
            (metadata / f"subtitles.{source.target_language}.srt").write_text(
                "1\\n00:00:00,000 --> 00:00:01,000\\nlocalized\\n",
                encoding="utf-8",
            )
            (metadata / f"translation.{source.target_language}.json").write_text(
                '{"translation":[]}', encoding="utf-8"
            )
            (metadata / "timings.json").write_text(
                '{"translation":[]}', encoding="utf-8"
            )
            (metadata / "asr.json").write_text(
                '{"result":{}}', encoding="utf-8"
            )
            for stage in task["stages"]:
                database.update_stage(
                    task_id, stage["name"], status="succeeded", progress=100
                )
            latest = database.get_task(task_id)
            database.update_task(
                task_id,
                status="succeeded",
                current_stage="done",
                session_path=str(session),
                final_video_path=str(media / "video_final.mp4"),
                started_at=database.now_iso(),
                completed_at=database.now_iso(),
                run_count=int(latest.get("run_count") or 0) + 1,
            )
        """,
    )


def _call(root: Path, *args: str) -> tuple[subprocess.CompletedProcess[str], dict]:
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--youdub-root",
            str(root),
            *args,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    lines = result.stdout.splitlines()
    assert len(lines) == 1, result.stdout
    return result, json.loads(lines[0])


def test_machine_interface_runs_idempotently_and_emits_manifest(
    tmp_path: Path,
) -> None:
    root = tmp_path / "YouDub"
    _fake_youdub(root)

    capabilities_result, capabilities = _call(root, "capabilities")
    assert capabilities_result.returncode == 0
    assert capabilities["interface_version"] == "1"
    assert capabilities["language_pairs"] == ["en->zh", "zh->en"]
    assert capabilities["cancellation"]["mode"] == "cooperative"

    command = (
        "run",
        "--task-id",
        "hub-fixed-id",
        "--source-url",
        "https://www.youtube.com/watch?v=abcdefghijk",
        "--source-language",
        "en",
        "--target-language",
        "zh-CN",
        "--profile",
        "production",
    )
    first_result, first = _call(root, *command)
    second_result, second = _call(root, *command)

    assert first_result.returncode == 0
    assert second_result.returncode == 0
    assert first["status"] == "succeeded"
    assert first["reused"] is False
    assert second["status"] == "succeeded"
    assert second["reused"] is True
    stored = json.loads(
        (root / "data" / "tasks.json").read_text(encoding="utf-8")
    )
    assert stored["hub-fixed-id"]["run_count"] == 1

    status_result, status = _call(
        root, "status", "--task-id", "hub-fixed-id"
    )
    assert status_result.returncode == 0
    assert status["normalized_stage"] == "done"
    assert status["stages"][0]["normalized_stage"] == "acquire"

    manifest_result, manifest = _call(
        root, "manifest", "--task-id", "hub-fixed-id"
    )
    assert manifest_result.returncode == 0
    artifacts = {item["kind"]: item for item in manifest["artifacts"]}
    assert {"final_video", "target_subtitle"} <= artifacts.keys()
    assert artifacts["final_video"]["sha256"] == hashlib.sha256(
        b"localized-video"
    ).hexdigest()


def test_machine_interface_retries_a_render_crash_raised_by_pipeline(
    tmp_path: Path,
) -> None:
    root = tmp_path / "YouDub"
    _fake_youdub(root)

    result, payload = _call(
        root,
        "run",
        "--task-id",
        "hub-render-retry",
        "--source-url",
        "https://www.youtube.com/watch?v=render-retry",
        "--source-language",
        "en",
        "--target-language",
        "zh",
    )

    assert result.returncode == 0
    assert payload["status"] == "succeeded"
    stored = json.loads(
        (root / "data" / "tasks.json").read_text(encoding="utf-8")
    )
    assert stored["hub-render-retry"]["run_count"] == 2


def test_machine_interface_local_input_and_cooperative_cancel(
    tmp_path: Path,
) -> None:
    root = tmp_path / "YouDub"
    _fake_youdub(root)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source-video")
    subtitle = tmp_path / "translation.srt"
    subtitle.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n本地化\n", encoding="utf-8"
    )

    result, payload = _call(
        root,
        "run",
        "--task-id",
        "hub-local-id",
        "--source-video",
        str(source),
        "--subtitle",
        str(subtitle),
        "--source-language",
        "en",
        "--target-language",
        "zh",
    )
    assert result.returncode == 0
    assert payload["status"] == "succeeded"
    assert (
        root
        / "workfolder"
        / "_uploads"
        / "hub-local-id"
        / "video"
        / "source.mp4"
    ).read_bytes() == b"source-video"

    state_path = root / "data" / "tasks.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["hub-local-id"]["status"] = "queued"
    state_path.write_text(json.dumps(state), encoding="utf-8")

    cancel_result, cancelled = _call(
        root, "cancel", "--task-id", "hub-local-id"
    )
    assert cancel_result.returncode == 0
    assert cancelled == {
        "ok": True,
        "task_id": "hub-local-id",
        "status": "cancelled",
        "cancel_requested": True,
        "runner_alive": False,
        "cancellation_mode": "cooperative",
    }


def test_machine_interface_rejects_idempotency_conflict_without_secrets(
    tmp_path: Path,
) -> None:
    root = tmp_path / "YouDub"
    _fake_youdub(root)
    common = (
        "--task-id",
        "hub-conflict",
        "--source-language",
        "en",
        "--target-language",
        "zh",
    )
    first, _ = _call(
        root,
        "run",
        *common,
        "--source-url",
        "https://www.youtube.com/watch?v=abcdefghijk",
    )
    second, payload = _call(
        root,
        "run",
        *common,
        "--source-url",
        "https://www.youtube.com/watch?v=lmnopqrstuv",
    )
    assert first.returncode == 0
    assert second.returncode == 1
    assert payload["ok"] is False
    assert payload["error"]["type"] == "ValueError"
    assert "Idempotency conflict" in payload["error"]["message"]
