from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..feedback import METRIC_JOB_KIND, METRIC_WINDOWS
from ..models import Candidate, CandidateState, Creator, Prediction, utc_now


class ModuleTestingStoreMixin:
    def create_module_test_suite(
        self,
        *,
        suite_id: str,
        name: str,
        module_id: str,
        module_version: str,
        cases: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not cases:
            raise ValueError("module test suite requires at least one case")
        now = utc_now()
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """INSERT INTO module_test_suites(
                id,name,module_id,module_version,status,case_count,created_at,updated_at
                ) VALUES(?,?,?,?, 'active',?,?,?)""",
                (
                    suite_id,
                    name,
                    module_id,
                    module_version,
                    len(cases),
                    now,
                    now,
                ),
            )
            for item in cases:
                connection.execute(
                    """INSERT INTO module_test_cases(
                    id,suite_id,fault_id,candidate_id,module_id,input_snapshot,
                    expected,created_at) VALUES(?,?,?,?,?,?,?,?)""",
                    (
                        str(item["id"]),
                        suite_id,
                        str(item["fault_id"]),
                        str(item["candidate_id"]),
                        module_id,
                        json.dumps(
                            item.get("input_snapshot") or {},
                            ensure_ascii=False,
                        ),
                        json.dumps(
                            item.get("expected") or {},
                            ensure_ascii=False,
                        ),
                        now,
                    ),
                )
        return self.get_module_test_suite(suite_id)

    def list_module_test_suites(self, limit: int = 100) -> list[dict[str, Any]]:
            with self.connect() as connection:
                rows = connection.execute(
                    """SELECT * FROM module_test_suites
                    ORDER BY updated_at DESC LIMIT ?""",
                    (max(1, min(int(limit), 500)),),
                ).fetchall()
            return [dict(row) for row in rows]

    def get_module_test_suite(self, suite_id: str) -> dict[str, Any]:
            with self.connect() as connection:
                suite = connection.execute(
                    "SELECT * FROM module_test_suites WHERE id=?", (suite_id,)
                ).fetchone()
                if suite is None:
                    raise KeyError(f"module test suite not found: {suite_id}")
                cases = connection.execute(
                    """SELECT * FROM module_test_cases WHERE suite_id=?
                    ORDER BY created_at,id""",
                    (suite_id,),
                ).fetchall()
            payload = dict(suite)
            payload["cases"] = []
            for row in cases:
                item = dict(row)
                item["input_snapshot"] = json.loads(
                    item["input_snapshot"] or "{}"
                )
                item["expected"] = json.loads(item["expected"] or "{}")
                payload["cases"].append(item)
            return payload

    def create_module_test_run(
            self,
            *,
            run_id: str,
            suite_id: str,
            module_id: str,
            module_version: str,
        ) -> dict[str, Any]:
            now = utc_now()
            with self.connect() as connection:
                connection.execute(
                    """INSERT INTO module_test_runs(
                    id,suite_id,module_id,module_version,status,created_at
                    ) VALUES(?,?,?,?, 'queued',?)""",
                    (run_id, suite_id, module_id, module_version, now),
                )
                connection.execute(
                    "UPDATE module_test_suites SET updated_at=? WHERE id=?",
                    (now, suite_id),
                )
            return self.get_module_test_run(run_id)

    def bind_module_test_run_job(self, run_id: str, job_id: str) -> None:
            with self.connect() as connection:
                cursor = connection.execute(
                    "UPDATE module_test_runs SET job_id=? WHERE id=?",
                    (job_id, run_id),
                )
            if not cursor.rowcount:
                raise KeyError(f"module test run not found: {run_id}")

    def start_module_test_run(self, run_id: str) -> dict[str, Any]:
            now = utc_now()
            with self.connect() as connection:
                cursor = connection.execute(
                    """UPDATE module_test_runs SET status='running',started_at=?
                    WHERE id=? AND status='queued'""",
                    (now, run_id),
                )
            if not cursor.rowcount:
                raise ValueError(f"module test run cannot start: {run_id}")
            return self.get_module_test_run(run_id)

    def resume_module_test_run(self, run_id: str) -> dict[str, Any]:
            now = utc_now()
            with self.connect() as connection:
                cursor = connection.execute(
                    """UPDATE module_test_runs
                    SET status='running',started_at=?,finished_at='',summary='{}'
                    WHERE id=? AND status='failed'""",
                    (now, run_id),
                )
            if not cursor.rowcount:
                raise ValueError(f"module test run cannot resume: {run_id}")
            return self.get_module_test_run(run_id)

    def record_module_test_result(
            self,
            *,
            run_id: str,
            case_id: str,
            status: str,
            error: str = "",
            evidence: dict[str, Any] | None = None,
            started_at: str,
            finished_at: str,
        ) -> None:
            with self.connect() as connection:
                connection.execute(
                    """INSERT INTO module_test_results(
                    run_id,case_id,status,error,evidence,started_at,finished_at
                    ) VALUES(?,?,?,?,?,?,?)
                    ON CONFLICT(run_id,case_id) DO UPDATE SET
                      status=excluded.status,error=excluded.error,
                      evidence=excluded.evidence,started_at=excluded.started_at,
                      finished_at=excluded.finished_at""",
                    (
                        run_id,
                        case_id,
                        status,
                        error[-3000:],
                        json.dumps(evidence or {}, ensure_ascii=False),
                        started_at,
                        finished_at,
                    ),
                )

    def finish_module_test_run(
            self,
            run_id: str,
            *,
            status: str,
            summary: dict[str, Any],
        ) -> dict[str, Any]:
            now = utc_now()
            with self.connect() as connection:
                cursor = connection.execute(
                    """UPDATE module_test_runs SET status=?,summary=?,finished_at=?
                    WHERE id=?""",
                    (
                        status,
                        json.dumps(summary, ensure_ascii=False),
                        now,
                        run_id,
                    ),
                )
            if not cursor.rowcount:
                raise KeyError(f"module test run not found: {run_id}")
            return self.get_module_test_run(run_id)

    def get_module_test_run(self, run_id: str) -> dict[str, Any]:
            with self.connect() as connection:
                run = connection.execute(
                    "SELECT * FROM module_test_runs WHERE id=?", (run_id,)
                ).fetchone()
                if run is None:
                    raise KeyError(f"module test run not found: {run_id}")
                results = connection.execute(
                    """SELECT * FROM module_test_results WHERE run_id=?
                    ORDER BY id""",
                    (run_id,),
                ).fetchall()
            payload = dict(run)
            payload["summary"] = json.loads(payload["summary"] or "{}")
            payload["results"] = []
            for row in results:
                item = dict(row)
                item["evidence"] = json.loads(item["evidence"] or "{}")
                payload["results"].append(item)
            return payload

    def list_module_test_runs(self, limit: int = 100) -> list[dict[str, Any]]:
            with self.connect() as connection:
                rows = connection.execute(
                    """SELECT * FROM module_test_runs
                    ORDER BY created_at DESC LIMIT ?""",
                    (max(1, min(int(limit), 500)),),
                ).fetchall()
            result = []
            for row in rows:
                item = dict(row)
                item["summary"] = json.loads(item["summary"] or "{}")
                result.append(item)
            return result
