from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from transfer_hub.application.acceptance import (
    AcceptanceCriteriaNotMet,
    UnattendedLocalizationAcceptanceRunner,
)


def _candidate(
    candidate_id: str,
    *,
    state: str = "predicted",
    license_status: str = "authorized",
    authorization_ref: str = "authorization-proof",
    duration_seconds: int = 90,
) -> dict:
    return {
        "id": candidate_id,
        "state": state,
        "license_status": license_status,
        "authorization_ref": authorization_ref,
        "duration_seconds": duration_seconds,
        "metadata": {},
    }


class FakeStore:
    def __init__(self, candidates: list[dict]) -> None:
        self.candidates = candidates

    def list_candidates(self):
        return [dict(candidate) for candidate in self.candidates]


class FakeAcceptanceService:
    def __init__(
        self,
        candidates: list[dict],
        root: Path,
        *,
        fail_localize=None,
        on_localize=None,
    ) -> None:
        self.store = FakeStore(candidates)
        self.root = root
        self.fail_localize = fail_localize
        self.on_localize = on_localize
        self.calls: list[tuple] = []
        self.publish_calls = 0

    def check_candidate_duplicate(self, candidate_id: str):
        self.calls.append(("dedupe", candidate_id))
        return {"status": "clear"}

    def prepare(self, candidate_id: str):
        self.calls.append(("prepare", candidate_id))
        return {"prepared": True}

    def approve(self, candidate_id: str, *, automated: bool = False):
        self.calls.append(("approve", candidate_id, automated))
        assert automated is True
        return {"approved": True}

    def localize_with_engine(self, candidate_id: str, *, engine_id: str):
        self.calls.append(("localize", candidate_id, engine_id))
        if self.on_localize:
            self.on_localize(candidate_id, engine_id)
        if self.fail_localize:
            failure = self.fail_localize(candidate_id, engine_id)
            if failure is not None:
                raise failure
        output = self.root / candidate_id / engine_id
        output.mkdir(parents=True)
        paths = {
            "final_video": output / "final.mp4",
            "target_subtitle": output / "target.srt",
            "engine_receipt": output / "receipt.json",
        }
        paths["final_video"].write_bytes(b"synthetic-video")
        paths["target_subtitle"].write_text(
            "1\n00:00:00,000 --> 00:00:01,000\n字幕\n",
            encoding="utf-8",
        )
        paths["engine_receipt"].write_text("{}", encoding="utf-8")
        return {
            "ok": True,
            "candidate_id": candidate_id,
            "run_id": f"run-{candidate_id}-{engine_id}",
            "engine_id": engine_id,
            "engine_version": "1.0.0",
            "artifacts": {
                kind: str(path) for kind, path in paths.items()
            },
            "quality": {
                "passed": True,
                "evidence": {"duration_seconds": 89.5},
            },
            "published": False,
        }

    def publish(self, *_args, **_kwargs):
        self.publish_calls += 1
        raise AssertionError("acceptance must never publish")


def _runner(
    service,
    credential_probe,
    *,
    seed: str = "fixed-seed",
    max_attempts: int = 8,
):
    return UnattendedLocalizationAcceptanceRunner(
        service,
        credential_fingerprint=credential_probe,
        seed=seed,
        per_engine=2,
        max_attempts=max_attempts,
        max_duration_seconds=300,
    )


def test_runner_produces_two_videos_per_engine_without_publishing(
    tmp_path: Path,
) -> None:
    candidates = [_candidate(f"candidate-{index}") for index in range(1, 7)]
    service = FakeAcceptanceService(candidates, tmp_path / "artifacts")
    report_path = tmp_path / "acceptance.json"

    report = _runner(service, lambda: "unchanged").run(str(report_path))

    assert report.passed is True
    assert len(report.successes) == 4
    assert {item.candidate_id for item in report.successes} == {
        call[1] for call in service.calls if call[0] == "localize"
    }
    assert [item.engine_id for item in report.successes].count("youtome") == 2
    assert [item.engine_id for item in report.successes].count("youdub") == 2
    assert len({item.candidate_id for item in report.successes}) == 4
    assert service.publish_calls == 0
    assert all(
        Path(item.artifact_paths["final_video"]).suffix == ".mp4"
        for item in report.successes
    )
    written = json.loads(report_path.read_text(encoding="utf-8"))
    assert written["passed"] is True
    assert written["credential_preservation"]["preserved"] is True
    assert "authorization-proof" not in report_path.read_text(encoding="utf-8")


def test_candidate_order_is_seeded_and_filters_ineligible_candidates(
    tmp_path: Path,
) -> None:
    eligible = [_candidate(f"eligible-{index}") for index in range(1, 7)]
    ineligible = [
        _candidate("rejected", state="rejected"),
        _candidate("published", state="published"),
        _candidate("failed", state="failed"),
        _candidate("unknown-license", license_status="unknown"),
        _candidate("no-proof", authorization_ref=""),
        _candidate("unknown-duration", duration_seconds=0),
        _candidate("too-long", duration_seconds=301),
    ]
    first = FakeAcceptanceService(
        eligible + ineligible, tmp_path / "first"
    )
    second = FakeAcceptanceService(
        list(reversed(eligible + ineligible)), tmp_path / "second"
    )

    _runner(first, lambda: "same").run(tmp_path / "first.json")
    _runner(second, lambda: "same").run(tmp_path / "second.json")

    first_order = [
        call[1] for call in first.calls if call[0] == "dedupe"
    ]
    second_order = [
        call[1] for call in second.calls if call[0] == "dedupe"
    ]
    assert first_order == second_order
    assert len(first_order) == 4
    assert set(first_order) <= {
        candidate["id"] for candidate in eligible
    }


def test_each_candidate_runs_dedupe_prepare_approval_then_localization(
    tmp_path: Path,
) -> None:
    service = FakeAcceptanceService(
        [_candidate(f"candidate-{index}") for index in range(4)],
        tmp_path / "artifacts",
    )

    _runner(service, lambda: "same").run(tmp_path / "report.json")

    for candidate_id in {
        call[1] for call in service.calls if call[0] == "localize"
    }:
        stages = [
            call[0] for call in service.calls if call[1] == candidate_id
        ]
        assert stages == ["dedupe", "prepare", "approve", "localize"]


def test_runner_prefers_localization_specific_preprocess(tmp_path: Path) -> None:
    service = FakeAcceptanceService(
        [_candidate(f"candidate-{index}") for index in range(4)],
        tmp_path / "artifacts",
    )

    def preprocess(candidate_id: str):
        service.calls.append(("localization_prepare", candidate_id))
        return {"prepared": True}

    service.preprocess_for_localization_acceptance = preprocess

    _runner(service, lambda: "same").run(tmp_path / "report.json")

    assert not any(call[0] == "prepare" for call in service.calls)
    assert [
        call[0] for call in service.calls[:4]
    ] == ["dedupe", "localization_prepare", "approve", "localize"]


def test_ineligible_live_dedupe_is_replaced_without_lowering_target(
    tmp_path: Path,
) -> None:
    candidates = [_candidate(f"candidate-{index}") for index in range(5)]
    service = FakeAcceptanceService(candidates, tmp_path / "artifacts")
    original = service.check_candidate_duplicate
    ordered_ids = sorted(candidate["id"] for candidate in candidates)
    random.Random("fixed-seed").shuffle(ordered_ids)
    duplicate_id = ordered_ids[0]

    def dedupe(candidate_id):
        if candidate_id == duplicate_id:
            service.calls.append(("dedupe", candidate_id))
            return {"status": "duplicate"}
        return original(candidate_id)

    service.check_candidate_duplicate = dedupe

    report = _runner(service, lambda: "same").run(tmp_path / "report.json")

    assert report.passed is True
    assert len(report.attempted_candidate_ids) == 5
    assert duplicate_id not in {
        item.candidate_id for item in report.successes
    }
    assert report.failures[0].stage == "dedupe"


def test_real_service_agent_preprocess_is_preferred_without_repeating_dedupe(
    tmp_path: Path,
) -> None:
    service = FakeAcceptanceService(
        [_candidate(f"candidate-{index}") for index in range(4)],
        tmp_path / "artifacts",
    )

    def agent_preprocess(candidate_id, *, require_dedupe):
        service.calls.append(
            ("agent_preprocess", candidate_id, require_dedupe)
        )
        assert require_dedupe is False
        return {"prepared": True}

    service.agent_preprocess = agent_preprocess

    _runner(service, lambda: "same").run(tmp_path / "report.json")

    assert not any(call[0] == "prepare" for call in service.calls)
    for candidate_id in {
        call[1] for call in service.calls if call[0] == "localize"
    }:
        stages = [
            call[0] for call in service.calls if call[1] == candidate_id
        ]
        assert stages == [
            "dedupe",
            "agent_preprocess",
            "approve",
            "localize",
        ]


def test_same_failure_category_is_retried_only_once_and_is_redacted(
    tmp_path: Path,
) -> None:
    secret = "credential-value-that-must-not-leak"

    def fail_localize(_candidate_id, _engine_id):
        return RuntimeError(f"api_key={secret}")

    service = FakeAcceptanceService(
        [_candidate(f"candidate-{index}") for index in range(8)],
        tmp_path / "artifacts",
        fail_localize=fail_localize,
    )
    report_path = tmp_path / "failed.json"

    with pytest.raises(AcceptanceCriteriaNotMet) as caught:
        _runner(service, lambda: "same").run(report_path)

    report = caught.value.report
    assert len(
        [call for call in service.calls if call[0] == "localize"]
    ) == 2
    assert len(report.failures) == 2
    assert report.failures[0].category == "localize:runtime_error"
    serialized = report_path.read_text(encoding="utf-8")
    assert secret not in serialized
    assert "[REDACTED]" in serialized


def test_runner_never_exceeds_eight_distinct_candidates(
    tmp_path: Path,
) -> None:
    failures = {
        f"candidate-{index}": type(
            f"Failure{index}", (RuntimeError,), {}
        )(f"failure-{index}")
        for index in range(12)
    }

    def fail_localize(candidate_id, _engine_id):
        return failures[candidate_id]

    service = FakeAcceptanceService(
        [_candidate(candidate_id) for candidate_id in failures],
        tmp_path / "artifacts",
        fail_localize=fail_localize,
    )

    with pytest.raises(AcceptanceCriteriaNotMet) as caught:
        _runner(service, lambda: "same").run(tmp_path / "failed.json")

    attempted = [
        call[1] for call in service.calls if call[0] == "dedupe"
    ]
    assert len(attempted) == 8
    assert len(set(attempted)) == 8
    assert len(caught.value.report.failures) == 8


def test_credential_change_fails_acceptance_after_artifacts_are_preserved(
    tmp_path: Path,
) -> None:
    credential = {"value": "before"}

    def mutate_credentials(_candidate_id, _engine_id):
        credential["value"] = "after"

    service = FakeAcceptanceService(
        [_candidate(f"candidate-{index}") for index in range(4)],
        tmp_path / "artifacts",
        on_localize=mutate_credentials,
    )

    with pytest.raises(AcceptanceCriteriaNotMet) as caught:
        _runner(
            service, lambda: credential["value"]
        ).run(tmp_path / "failed.json")

    report = caught.value.report
    assert len(report.successes) == 4
    assert report.credential_preservation.preserved is False
    assert (
        report.credential_preservation.before_fingerprint
        != report.credential_preservation.after_fingerprint
    )


def test_candidate_store_failure_still_writes_a_redacted_report(
    tmp_path: Path,
) -> None:
    secret = "credential-value-in-store-error"
    service = FakeAcceptanceService([], tmp_path / "artifacts")

    def failed_list():
        raise RuntimeError(f"token={secret}")

    service.store.list_candidates = failed_list
    report_path = tmp_path / "failed.json"

    with pytest.raises(AcceptanceCriteriaNotMet) as caught:
        _runner(service, lambda: "same").run(report_path)

    assert caught.value.report.failures[0].stage == "candidate_selection"
    serialized = report_path.read_text(encoding="utf-8")
    assert secret not in serialized
    assert "[REDACTED]" in serialized


def test_success_requires_positive_duration_from_quality_evidence(
    tmp_path: Path,
) -> None:
    service = FakeAcceptanceService(
        [_candidate(f"candidate-{index}") for index in range(8)],
        tmp_path / "artifacts",
    )
    original = service.localize_with_engine

    def no_duration(candidate_id, *, engine_id):
        result = original(candidate_id, engine_id=engine_id)
        result["quality"] = {"passed": True, "evidence": {}}
        return result

    service.localize_with_engine = no_duration

    with pytest.raises(AcceptanceCriteriaNotMet) as caught:
        _runner(service, lambda: "same").run(tmp_path / "failed.json")

    assert not caught.value.report.successes
    assert caught.value.report.failures[0].stage == "localize"
    assert "duration" in caught.value.report.failures[0].error
