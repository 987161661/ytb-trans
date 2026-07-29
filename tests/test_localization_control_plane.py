from __future__ import annotations

from fastapi import BackgroundTasks

from transfer_hub import api
from transfer_hub.cli import build_parser


def test_cli_localize_accepts_engine_and_profile() -> None:
    args = build_parser().parse_args(
        [
            "localize",
            "candidate-1",
            "--execute",
            "--engine",
            "youdub",
            "--profile",
            "default",
        ]
    )

    assert args.engine == "youdub"
    assert args.profile == "default"


def test_cli_exposes_unattended_localization_acceptance() -> None:
    args = build_parser().parse_args(
        [
            "accept-localization-engines",
            "--report",
            "work/acceptance/report.json",
        ]
    )

    assert args.command == "accept-localization-engines"
    assert args.report == "work/acceptance/report.json"


def test_api_localization_job_freezes_engine_and_profile(monkeypatch) -> None:
    class FakeStore:
        @staticmethod
        def get_candidate(candidate_id: str) -> dict:
            return {"id": candidate_id, "source_id": "source-1"}

    class FakeService:
        store = FakeStore()

        class settings:
            localization_default_engine = "native"

    captured: dict = {}

    class FakeQueue:
        @staticmethod
        def enqueue(kind: str, payload: dict, **kwargs) -> dict:
            captured.update(
                {"kind": kind, "payload": payload, "options": kwargs}
            )
            return {"status": "finished"}

    monkeypatch.setattr(api, "service", lambda: FakeService())
    monkeypatch.setattr(api, "task_queue", lambda: FakeQueue())

    result = api.enqueue_localize(
        "candidate-1",
        api.LocalizationJobInput(
            execute=True,
            engine_id="native",
            profile="native-production",
        ),
        BackgroundTasks(),
    )

    assert result["status"] == "finished"
    assert captured["kind"] == "candidate.localize"
    assert captured["payload"] == {
        "candidate_id": "candidate-1",
        "execute": True,
        "engine_id": "native",
        "profile": "native-production",
    }
    assert captured["options"]["idempotency_key"].endswith(
        ":native:native-production"
    )
