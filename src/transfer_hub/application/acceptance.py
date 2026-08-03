from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol


_ENGINES = ("youtome", "youdub")
_AUTHORIZED_LICENSES = frozenset({"owned", "authorized", "cc_allowed"})
_EXCLUDED_STATES = frozenset({"rejected", "published", "failed"})
_ALLOWED_DEDUPE = frozenset({"clear", "localization_opportunity"})
_REQUIRED_ARTIFACTS = (
    "final_video",
    "target_subtitle",
    "engine_receipt",
)


class CandidateStore(Protocol):
    def list_candidates(self) -> list[dict[str, Any]]:
        ...


class AcceptanceService(Protocol):
    store: CandidateStore

    def check_candidate_duplicate(
        self, candidate_id: str
    ) -> Mapping[str, Any]:
        ...

    def prepare(self, candidate_id: str) -> Mapping[str, Any]:
        ...

    def approve(
        self, candidate_id: str, *, automated: bool = False
    ) -> Mapping[str, Any]:
        ...

    def localize_with_engine(
        self, candidate_id: str, *, engine_id: str
    ) -> Mapping[str, Any]:
        ...


@dataclass(frozen=True, slots=True)
class AcceptanceSuccess:
    candidate_id: str
    run_id: str
    engine_id: str
    engine_version: str
    duration_seconds: float
    elapsed_seconds: float
    artifact_paths: Mapping[str, str]
    quality: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class AcceptanceFailure:
    candidate_id: str
    engine_id: str
    stage: str
    category: str
    error_type: str
    error: str


@dataclass(frozen=True, slots=True)
class CredentialPreservation:
    before_fingerprint: str
    after_fingerprint: str
    preserved: bool


@dataclass(frozen=True, slots=True)
class AcceptanceReport:
    schema_version: str
    run_id: str
    passed: bool
    seed: str
    started_at: str
    completed_at: str
    elapsed_seconds: float
    max_attempts: int
    attempted_candidate_ids: tuple[str, ...]
    target_per_engine: int
    successes: tuple[AcceptanceSuccess, ...]
    failures: tuple[AcceptanceFailure, ...]
    credential_preservation: CredentialPreservation
    published_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AcceptanceCriteriaNotMet(RuntimeError):
    def __init__(self, report: AcceptanceReport) -> None:
        self.report = report
        counts = {
            engine: sum(
                item.engine_id == engine for item in report.successes
            )
            for engine in _ENGINES
        }
        super().__init__(
            "unattended localization acceptance did not pass: "
            f"youtome={counts['youtome']}, youdub={counts['youdub']}, "
            f"credentials_preserved="
            f"{report.credential_preservation.preserved}"
        )


class _CandidateAttemptError(RuntimeError):
    pass


class UnattendedLocalizationAcceptanceRunner:
    """Produce and audit a bounded 2-engine acceptance run without publishing."""

    def __init__(
        self,
        service: AcceptanceService,
        *,
        credential_fingerprint: Callable[[], object],
        seed: str,
        per_engine: int = 2,
        max_attempts: int = 8,
        max_duration_seconds: int = 300,
    ) -> None:
        if per_engine < 1:
            raise ValueError("per_engine must be at least 1")
        if max_attempts < per_engine * len(_ENGINES):
            raise ValueError(
                "max_attempts cannot satisfy the per-engine target"
            )
        if max_duration_seconds < 1:
            raise ValueError("max_duration_seconds must be positive")
        if not seed:
            raise ValueError("acceptance seed must not be empty")
        self._service = service
        self._credential_fingerprint = credential_fingerprint
        self._seed = seed
        self._per_engine = per_engine
        self._max_attempts = max_attempts
        self._max_duration_seconds = max_duration_seconds

    def run(self, report_path: str | Path) -> AcceptanceReport:
        acceptance_run_id = str(uuid.uuid4())
        started_at = _utc_now()
        started_clock = time.monotonic()
        successes: list[AcceptanceSuccess] = []
        failures: list[AcceptanceFailure] = []
        attempted: list[str] = []
        failure_counts: dict[str, int] = {}
        engine_attempts = {engine: 0 for engine in _ENGINES}

        try:
            before_fingerprint = self._credential_digest()
        except Exception as exc:
            before_fingerprint = ""
            failures.append(
                self._failure("", "", "credential_preflight", exc)
            )
            return self._finish(
                report_path=report_path,
                acceptance_run_id=acceptance_run_id,
                started_at=started_at,
                started_clock=started_clock,
                attempted=attempted,
                successes=successes,
                failures=failures,
                before_fingerprint=before_fingerprint,
            )

        try:
            candidates = self._eligible_candidates()
        except Exception as exc:
            failures.append(self._failure("", "", "candidate_selection", exc))
            return self._finish(
                report_path=report_path,
                acceptance_run_id=acceptance_run_id,
                started_at=started_at,
                started_clock=started_clock,
                attempted=attempted,
                successes=successes,
                failures=failures,
                before_fingerprint=before_fingerprint,
            )
        for candidate in candidates:
            if len(attempted) >= self._max_attempts:
                break
            engine_id = self._next_engine(successes, engine_attempts)
            if engine_id is None:
                break
            candidate_id = str(candidate["id"])
            attempted.append(candidate_id)
            engine_attempts[engine_id] += 1
            stage = "dedupe"
            attempt_clock = time.monotonic()
            try:
                dedupe = self._service.check_candidate_duplicate(
                    candidate_id
                )
                dedupe_status = _enum_value(dedupe.get("status"))
                if dedupe_status not in _ALLOWED_DEDUPE:
                    raise _CandidateAttemptError(
                        f"dedupe status is not eligible: {dedupe_status}"
                    )
                stage = "prepare"
                localization_preprocess = getattr(
                    self._service,
                    "preprocess_for_localization_acceptance",
                    None,
                )
                if callable(localization_preprocess):
                    localization_preprocess(candidate_id)
                else:
                    agent_preprocess = getattr(
                        self._service, "agent_preprocess", None
                    )
                    if callable(agent_preprocess):
                        agent_preprocess(
                            candidate_id, require_dedupe=False
                        )
                    else:
                        self._service.prepare(candidate_id)
                stage = "approve"
                self._service.approve(candidate_id, automated=True)
                stage = "localize"
                result = self._service.localize_with_engine(
                    candidate_id, engine_id=engine_id
                )
                successes.append(
                    self._validate_success(
                        candidate_id,
                        engine_id,
                        result,
                        elapsed_seconds=(
                            time.monotonic() - attempt_clock
                        ),
                    )
                )
            except Exception as exc:
                failure = self._failure(
                    candidate_id, engine_id, stage, exc
                )
                failures.append(failure)
                failure_counts[failure.category] = (
                    failure_counts.get(failure.category, 0) + 1
                )
                # One replacement is the only retry allowed for the same
                # diagnosed failure class. A second identical failure is
                # evidence that further candidate churn would be wasteful.
                if failure_counts[failure.category] >= 2:
                    break

        return self._finish(
            report_path=report_path,
            acceptance_run_id=acceptance_run_id,
            started_at=started_at,
            started_clock=started_clock,
            attempted=attempted,
            successes=successes,
            failures=failures,
            before_fingerprint=before_fingerprint,
        )

    def _finish(
        self,
        *,
        report_path: str | Path,
        acceptance_run_id: str,
        started_at: str,
        started_clock: float,
        attempted: list[str],
        successes: list[AcceptanceSuccess],
        failures: list[AcceptanceFailure],
        before_fingerprint: str,
    ) -> AcceptanceReport:
        try:
            after_fingerprint = self._credential_digest()
        except Exception as exc:
            after_fingerprint = ""
            failures.append(
                self._failure("", "", "credential_postflight", exc)
            )
        preservation = CredentialPreservation(
            before_fingerprint=before_fingerprint,
            after_fingerprint=after_fingerprint,
            preserved=bool(before_fingerprint)
            and before_fingerprint == after_fingerprint,
        )
        passed = self._meets_target(successes) and preservation.preserved
        report = AcceptanceReport(
            schema_version="unattended-localization-acceptance-v1",
            run_id=acceptance_run_id,
            passed=passed,
            seed=self._seed,
            started_at=started_at,
            completed_at=_utc_now(),
            elapsed_seconds=round(time.monotonic() - started_clock, 3),
            max_attempts=self._max_attempts,
            attempted_candidate_ids=tuple(attempted),
            target_per_engine=self._per_engine,
            successes=tuple(successes),
            failures=tuple(failures),
            credential_preservation=preservation,
            published_count=0,
        )
        self._write_report(report_path, report)
        if not passed:
            raise AcceptanceCriteriaNotMet(report)
        return report

    def _eligible_candidates(self) -> list[Mapping[str, Any]]:
        unique: dict[str, Mapping[str, Any]] = {}
        for candidate in self._service.store.list_candidates():
            if not isinstance(candidate, Mapping):
                continue
            candidate_id = str(candidate.get("id") or "").strip()
            if not candidate_id or candidate_id in unique:
                continue
            state = _enum_value(candidate.get("state"))
            license_status = _enum_value(candidate.get("license_status"))
            authorization_ref = str(
                candidate.get("authorization_ref") or ""
            ).strip()
            source_url = str(candidate.get("source_url") or "").strip()
            thumbnail_url = str(
                candidate.get("thumbnail_url") or ""
            ).strip()
            try:
                duration = float(candidate.get("duration_seconds") or 0)
            except (TypeError, ValueError):
                continue
            if (
                state in _EXCLUDED_STATES
                or license_status not in _AUTHORIZED_LICENSES
                or not authorization_ref
                or ("source_url" in candidate and not source_url)
                or ("thumbnail_url" in candidate and not thumbnail_url)
                or not math.isfinite(duration)
                or duration <= 0
                or duration > self._max_duration_seconds
            ):
                continue
            unique[candidate_id] = candidate
        candidates = [
            unique[candidate_id] for candidate_id in sorted(unique)
        ]
        random.Random(self._seed).shuffle(candidates)
        return candidates

    def _next_engine(
        self,
        successes: list[AcceptanceSuccess],
        engine_attempts: Mapping[str, int],
    ) -> str | None:
        counts = {
            engine: sum(item.engine_id == engine for item in successes)
            for engine in _ENGINES
        }
        pending = tuple(
            engine
            for engine in _ENGINES
            if counts[engine] < self._per_engine
        )
        if not pending:
            return None
        return min(
            pending,
            key=lambda engine: (
                engine_attempts[engine],
                _ENGINES.index(engine),
            ),
        )

    def _validate_success(
        self,
        candidate_id: str,
        engine_id: str,
        result: Mapping[str, Any],
        *,
        elapsed_seconds: float,
    ) -> AcceptanceSuccess:
        if not isinstance(result, Mapping) or result.get("ok") is not True:
            raise _CandidateAttemptError(
                "localization did not return ok=true"
            )
        if str(result.get("candidate_id") or "") != candidate_id:
            raise _CandidateAttemptError(
                "localization returned a different candidate"
            )
        if str(result.get("engine_id") or "") != engine_id:
            raise _CandidateAttemptError(
                "localization returned a different engine"
            )
        if result.get("published") is not False:
            raise _CandidateAttemptError(
                "localization result did not prove published=false"
            )
        run_id = str(result.get("run_id") or "").strip()
        engine_version = str(
            result.get("engine_version") or ""
        ).strip()
        if not run_id or not engine_version:
            raise _CandidateAttemptError(
                "localization result has no run or engine version"
            )

        artifacts_value = result.get("artifacts")
        if not isinstance(artifacts_value, Mapping):
            raise _CandidateAttemptError(
                "localization result has no artifact mapping"
            )
        artifact_paths: dict[str, str] = {}
        for kind in _REQUIRED_ARTIFACTS:
            value = artifacts_value.get(kind)
            if not isinstance(value, (str, Path)):
                raise _CandidateAttemptError(
                    f"localization result has no {kind}"
                )
            path = Path(value).resolve()
            if not path.is_file() or path.stat().st_size <= 0:
                raise _CandidateAttemptError(
                    f"localization artifact is missing or empty: {kind}"
                )
            artifact_paths[kind] = str(path)
        if Path(artifact_paths["final_video"]).suffix.lower() != ".mp4":
            raise _CandidateAttemptError(
                "localized final video must be an MP4"
            )

        quality_value = result.get("quality")
        if not isinstance(quality_value, Mapping):
            raise _CandidateAttemptError(
                "localization result has no quality report"
            )
        if quality_value.get("passed") is not True:
            raise _CandidateAttemptError(
                "localization quality gate did not pass"
            )
        evidence = quality_value.get("evidence")
        duration_value = (
            evidence.get("duration_seconds")
            if isinstance(evidence, Mapping)
            else result.get("duration_seconds")
        )
        try:
            duration_seconds = float(duration_value)
        except (TypeError, ValueError) as exc:
            raise _CandidateAttemptError(
                "localization quality report has no video duration"
            ) from exc
        if duration_seconds <= 0:
            raise _CandidateAttemptError(
                "localized video duration must be positive"
            )

        return AcceptanceSuccess(
            candidate_id=candidate_id,
            run_id=run_id,
            engine_id=engine_id,
            engine_version=engine_version,
            duration_seconds=duration_seconds,
            elapsed_seconds=round(elapsed_seconds, 3),
            artifact_paths=artifact_paths,
            quality=_sanitize(quality_value),
        )

    def _meets_target(
        self, successes: list[AcceptanceSuccess]
    ) -> bool:
        if len({item.candidate_id for item in successes}) != len(successes):
            return False
        return all(
            sum(item.engine_id == engine for item in successes)
            == self._per_engine
            for engine in _ENGINES
        )

    def _credential_digest(self) -> str:
        value = self._credential_fingerprint()
        try:
            encoded = json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                default=_json_default,
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                "credential fingerprint could not be serialized"
            ) from exc
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _failure(
        candidate_id: str,
        engine_id: str,
        stage: str,
        error: Exception,
    ) -> AcceptanceFailure:
        error_type = type(error).__name__
        category = f"{stage}:{_snake_case(error_type)}"
        if isinstance(
            error,
            (FileNotFoundError, ValueError, _CandidateAttemptError),
        ) or error_type.startswith("Localization"):
            diagnostic = _safe_text(str(error))
            category += ":" + hashlib.sha256(
                diagnostic.encode("utf-8")
            ).hexdigest()[:12]
        return AcceptanceFailure(
            candidate_id=candidate_id,
            engine_id=engine_id,
            stage=stage,
            category=category,
            error_type=error_type,
            error=_safe_text(str(error)),
        )

    @staticmethod
    def _write_report(
        report_path: str | Path, report: AcceptanceReport
    ) -> None:
        report_path = Path(report_path).resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = report_path.with_suffix(report_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(
                report.to_dict(),
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        temporary.replace(report_path)


def _enum_value(value: Any) -> str:
    return str(getattr(value, "value", value) or "").strip().lower()


def _snake_case(value: str) -> str:
    return re.sub(
        r"(?<!^)(?=[A-Z])", "_", value
    ).replace("__", "_").lower()


def _safe_text(value: str) -> str:
    value = re.sub(
        (
            r"(?i)\b(api[_-]?key|authorization|cookie|credential|password|"
            r"secret|token)\b\s*[:=]\s*[^\s,;]+"
        ),
        lambda match: f"{match.group(1)}=[REDACTED]",
        value,
    )
    value = re.sub(
        r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+",
        "Bearer [REDACTED]",
        value,
    )
    value = re.sub(
        r"(?i)\b(?:sk|ak)-[A-Za-z0-9_-]{8,}",
        "[REDACTED]",
        value,
    )
    return value


def _sanitize(value: Any, *, key: str = "") -> Any:
    normalized_key = key.lower().replace("-", "_")
    if any(
        marker in normalized_key
        for marker in (
            "api_key",
            "authorization",
            "cookie",
            "credential",
            "password",
            "secret",
            "token",
        )
    ):
        return "[REDACTED]"
    if isinstance(value, Mapping):
        return {
            str(item_key): _sanitize(item, key=str(item_key))
            for item_key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, str):
        return _safe_text(value)
    if value is None or isinstance(value, (int, float, bool)):
        return value
    return _safe_text(repr(value))


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "__dict__"):
        return vars(value)
    raise TypeError(f"unsupported fingerprint type: {type(value).__name__}")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
