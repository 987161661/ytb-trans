from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import uuid
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

from ..dubbing.semantic_speech import (
    FrozenMasterSemanticSpeechPlanner,
    build_reference_sentences_from_model_boundaries,
)
from ..dubbing.subtitles import is_non_substantive_dialogue, parse_srt
from ..models import utc_now
from ..runtime.resources import PRIMARY_GPU_RESOURCE, ResourceLeaseManager
from ..subtitle_compare import (
    resegment_empty_translations,
    write_translated_srt,
)


MODULE_REGRESSION_JOB_KIND = "module.regression.run"
MODULE_REGRESSION_PROTOCOL = "fault-golden-module-regression-v1"


def infer_fault_module(failed_stage: str, error: str) -> str:
    """Attribute a production fault to the narrowest plausible module."""

    stage = str(failed_stage or "").strip().lower()
    message = str(error or "").strip().lower()
    if stage in {"quality", "quality_gate"}:
        return "quality.localization"
    if stage in {"cover", "cover_generation"}:
        return "cover.production"
    if stage in {"description", "description_generation", "intelligence"}:
        return "content.intelligence"
    if stage in {"subtitle", "subtitle_full_context", "translation"}:
        return "localization.subtitle-translation"
    if stage in {"audio_separation", "separation"}:
        return "localization.audio-separation"
    if stage in {"render", "mix"}:
        return "localization.render"
    if stage == "localization":
        if any(
            marker in message
            for marker in (
                "translation",
                "subtitle batch",
                "字幕翻译",
                "translated subtitle",
            )
        ):
            return "localization.subtitle-translation"
        if any(
            marker in message
            for marker in (
                "semantic speech window",
                "semantic speech plan",
                "word-internal",
                "语义切分",
            )
        ):
            return "localization.semantic-segmentation"
        if any(
            marker in message
            for marker in (
                "voxcpm",
                "spoken-text",
                "speech validation",
                "semantic-unit",
                "acoustic gap",
                "speaker routing",
                "cer",
            )
        ):
            return "localization.dubbing"
        return "localization.run-controller"
    if stage in {"publish", "publication"}:
        return "publication.bilibili"
    if stage in {"approval", "approval_gate"}:
        return "candidate.preparation"
    return "production.candidate-dag"


class ModuleRegressionApplication:
    """Build immutable fault-derived goldens and replay one module in isolation."""

    SUPPORTED_MODULES = {
        "localization.dubbing": "isolated dubbing preflight and audio replay",
        "localization.subtitle-translation": "真实翻译隔离回放",
        "localization.semantic-segmentation": "本地语义边界回放",
        "quality.localization": "只读质量证据复验",
    }

    def __init__(self, service: Any) -> None:
        self.service = service
        self.store = service.store
        self.settings = service.settings
        self.catalog = service.module_catalog

    def dashboard(
        self,
        *,
        module_id: str | None = None,
        status: str | None = None,
    ) -> dict[str, Any]:
        report = self.catalog.report()
        modules = []
        for module in report.get("modules") or []:
            catalog_module_id = str(module.get("module_id") or "")
            modules.append(
                {
                    "module_id": catalog_module_id,
                    "display_name": module.get("display_name"),
                    "version": module.get("version"),
                    "runnable": bool(module.get("runnable")),
                    "regression_supported": (
                        catalog_module_id in self.SUPPORTED_MODULES
                    ),
                    "regression_mode": self.SUPPORTED_MODULES.get(
                        catalog_module_id,
                        "尚未接入隔离回放适配器",
                    ),
                }
            )
        faults = []
        for fault in self.store.list_production_faults(
            status=status,
            limit=500,
        ):
            item = {
                key: fault.get(key)
                for key in (
                    "id",
                    "candidate_id",
                    "failed_stage",
                    "error",
                    "status",
                    "created_at",
                    "updated_at",
                )
            }
            item["error"] = self._redact_sensitive_text(
                str(item.get("error") or "")
            )
            candidate = (fault.get("snapshot") or {}).get("candidate") or {}
            item["candidate_title"] = candidate.get("title") or fault.get(
                "candidate_id"
            )
            item["module_id"] = infer_fault_module(
                str(fault.get("failed_stage") or ""),
                str(fault.get("error") or ""),
            )
            if module_id and item["module_id"] != module_id:
                continue
            item.update(
                self._fixture_readiness(
                    str(item["module_id"]),
                    fault.get("snapshot") or {},
                    candidate_id=str(item.get("candidate_id") or ""),
                )
            )
            faults.append(item)
        return {
            "protocol": MODULE_REGRESSION_PROTOCOL,
            "agent_contract": self.agent_contract(),
            "modules": modules,
            "faults": faults,
            "suites": [
                self._decorate_suite(item)
                for item in self.store.list_module_test_suites(limit=200)
            ],
            "runs": [
                self._decorate_run(item)
                for item in self.store.list_module_test_runs(limit=200)
            ],
        }

    def agent_contract(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0.0",
            "protocol": MODULE_REGRESSION_PROTOCOL,
            "purpose": (
                "Freeze production faults as evaluation-only golden cases and "
                "replay exactly one current module implementation."
            ),
            "workflow": [
                "inspect_faults_and_supported_modules",
                "build_versioned_suite",
                "run_one_module_in_isolation",
                "poll_run_receipt",
                "inspect_failed_case_evidence",
            ],
            "invariants": [
                "golden data is evaluation-only",
                "production candidate state is never mutated",
                "publication is never invoked",
                "unsupported replay adapters fail explicitly",
                "suite records the module version at creation",
                "run records the current module version and per-case evidence",
            ],
            "http": {
                "inspect": "GET /module-tests",
                "create_suite": "POST /module-tests/suites",
                "run_suite": "POST /module-tests/suites/{suite_id}/runs",
                "suite": "GET /module-tests/suites/{suite_id}",
                "run": "GET /module-tests/runs/{run_id}",
                "resume": "POST /module-tests/runs/{run_id}/resume",
            },
            "cli": {
                "inspect": (
                    "transfer-hub module-test-list "
                    "[--module MODULE_ID] [--status STATUS]"
                ),
                "create_suite": (
                    "transfer-hub module-test-build --module MODULE_ID "
                    "--fault FAULT_ID [--fault FAULT_ID]"
                ),
                "run_suite": (
                    "transfer-hub module-test-run SUITE_ID --execute"
                ),
                "show_run": "transfer-hub module-test-show RUN_ID",
                "resume_run": "transfer-hub module-test-resume RUN_ID",
            },
            "schemas": {
                "create_suite": {
                    "name": "string",
                    "module_id": "registered module id",
                    "fault_ids": ["production fault id"],
                    "profile": "standard|preflight|full-audio",
                },
                "run_receipt": {
                    "status": "queued|running|passed|failed",
                    "summary": {
                        "total": "integer",
                        "passed": "integer",
                        "failed": "integer",
                        "pass_rate": "number 0..1",
                    },
                    "results": [
                        {
                            "case_id": "golden case id",
                            "status": "passed|failed",
                            "error": "string",
                            "evidence": "module-specific JSON",
                        }
                    ],
                },
            },
            "exit_codes": {
                "module-test-run --execute": {
                    "0": "all golden cases passed",
                    "1": "one or more cases failed",
                }
            },
            "supported_modules": dict(self.SUPPORTED_MODULES),
        }

    def suite(self, suite_id: str) -> dict[str, Any]:
        return self._decorate_suite(
            self.store.get_module_test_suite(suite_id), include_cases=True
        )

    def run_receipt(self, run_id: str) -> dict[str, Any]:
        return self._decorate_run(self.store.get_module_test_run(run_id))

    def create_suite(
        self,
        *,
        name: str,
        module_id: str,
        fault_ids: list[str],
        profile: str = "standard",
    ) -> dict[str, Any]:
        contract = self.catalog.contract(module_id)
        profile = str(profile or "standard").strip().lower()
        allowed_profiles = (
            {"preflight", "full-audio"}
            if module_id == "localization.dubbing"
            else {"standard"}
        )
        if profile == "standard" and module_id == "localization.dubbing":
            profile = "preflight"
        if profile not in allowed_profiles:
            raise ValueError(
                f"unsupported regression profile for {module_id}: {profile}"
            )
        normalized_fault_ids = list(
            dict.fromkeys(str(value).strip() for value in fault_ids if str(value).strip())
        )
        if not normalized_fault_ids:
            raise ValueError("至少选择一个故障样例")
        known = {
            str(item["id"]): item
            for item in self.store.list_production_faults(limit=500)
        }
        missing = [value for value in normalized_fault_ids if value not in known]
        if missing:
            raise KeyError(f"production faults not found: {missing}")
        mismatched = [
            fault_id
            for fault_id in normalized_fault_ids
            if infer_fault_module(
                str(known[fault_id].get("failed_stage") or ""),
                str(known[fault_id].get("error") or ""),
            )
            != module_id
        ]
        if mismatched:
            raise ValueError(
                "faults are attributed to a different module: "
                + ", ".join(mismatched)
            )
        suite_id = str(uuid.uuid4())
        cases = []
        for fault_id in normalized_fault_ids:
            fault = known[fault_id]
            case_id = str(uuid.uuid4())
            frozen = self._freeze_fault_inputs(
                suite_id=suite_id,
                case_id=case_id,
                fault=fault,
            )
            cases.append(
                {
                    "id": case_id,
                    "fault_id": fault_id,
                    "candidate_id": str(fault["candidate_id"]),
                    "input_snapshot": frozen,
                    "expected": {
                        "protocol": MODULE_REGRESSION_PROTOCOL,
                        "must_pass_current_contract": True,
                        "historical_failure": self._redact_sensitive_text(
                            str(fault.get("error") or "")
                        ),
                        "historical_stage": str(
                            fault.get("failed_stage") or ""
                        ),
                        "failure_fingerprint": self._failure_fingerprint(
                            str(fault.get("failed_stage") or ""),
                            str(fault.get("error") or ""),
                        ),
                        "execution_profile": profile,
                    },
                }
            )
        suite = self.store.create_module_test_suite(
            suite_id=suite_id,
            name=name.strip() or f"{contract.display_name} 故障回归",
            module_id=module_id,
            module_version=contract.version,
            cases=cases,
        )
        return self._decorate_suite(suite, include_cases=True)

    def create_run(self, suite_id: str) -> dict[str, Any]:
        suite = self.store.get_module_test_suite(suite_id)
        module_id = str(suite["module_id"])
        if module_id not in self.SUPPORTED_MODULES:
            raise ValueError(
                f"module regression adapter is not installed: {module_id}"
            )
        contract = self.catalog.contract(module_id)
        if not self.catalog.report().get("runnable"):
            self.catalog.assert_compatible((module_id,))
        run = self.store.create_module_test_run(
            run_id=str(uuid.uuid4()),
            suite_id=suite_id,
            module_id=module_id,
            module_version=contract.version,
        )
        return self._decorate_run(run)

    def run(self, run_id: str) -> dict[str, Any]:
        current = self.store.get_module_test_run(run_id)
        if current["status"] == "queued":
            run = self.store.start_module_test_run(run_id)
        elif current["status"] == "failed":
            run = self.store.resume_module_test_run(run_id)
        elif current["status"] == "running":
            run = current
        else:
            raise ValueError(f"module test run cannot resume: {run_id}")
        suite = self.store.get_module_test_suite(str(run["suite_id"]))
        adapter = self._adapter(str(run["module_id"]))
        completed = {
            str(item["case_id"]): item
            for item in run.get("results") or []
            if item.get("status") == "passed"
        }
        passed = sum(
            item.get("status") == "passed" for item in completed.values()
        )
        failed = 0
        for case in suite["cases"]:
            if str(case["id"]) in completed:
                continue
            started_at = utc_now()
            started = time.monotonic()
            before_hash = self._production_candidate_hash(
                str(case.get("candidate_id") or "")
            )
            error = ""
            try:
                evidence = dict(adapter(case, run_id))
                status = "passed"
            except Exception as exc:
                status = "failed"
                error = f"{type(exc).__name__}: {exc}"
                evidence = {}
            after_hash = self._production_candidate_hash(
                str(case.get("candidate_id") or "")
            )
            production_state_mutated = before_hash != after_hash
            evidence.update(
                {
                    "protocol": MODULE_REGRESSION_PROTOCOL,
                    "elapsed_seconds": round(time.monotonic() - started, 3),
                    "production_candidate_sha256_before": before_hash,
                    "production_candidate_sha256_after": after_hash,
                    "production_state_mutated": production_state_mutated,
                }
            )
            if production_state_mutated:
                status = "failed"
                isolation_error = "production candidate changed during regression"
                error = f"{error}; {isolation_error}" if error else isolation_error
            if status == "passed":
                passed += 1
            else:
                failed += 1
            self.store.record_module_test_result(
                run_id=run_id,
                case_id=str(case["id"]),
                status=status,
                error=error,
                evidence=evidence,
                started_at=started_at,
                finished_at=utc_now(),
            )
        summary = {
            "total": passed + failed,
            "passed": passed,
            "failed": failed,
            "pass_rate": passed / (passed + failed) if passed + failed else 0.0,
        }
        return self.store.finish_module_test_run(
            run_id,
            status="passed" if failed == 0 else "failed",
            summary=summary,
        )

    def _adapter(
        self, module_id: str
    ) -> Callable[[dict[str, Any], str], dict[str, Any]]:
        return {
            "localization.subtitle-translation": self._run_translation,
            "localization.semantic-segmentation": self._run_segmentation,
            "localization.dubbing": self._run_dubbing,
            "quality.localization": self._run_quality,
        }[module_id]

    def _run_dubbing(
        self, case: dict[str, Any], run_id: str
    ) -> dict[str, Any]:
        artifacts = self._artifacts(case)
        workspace_files = self._workspace_files(case)
        source_subtitle = self._first_artifact(
            artifacts,
            "english_in_media_subtitle",
            "english_official_subtitle",
        )
        target_subtitle = self._first_artifact(
            artifacts, "minimax_contextual_subtitle"
        )
        source_speech = self._first_artifact(artifacts, "removed_speech")
        background = self._first_artifact(artifacts, "background_audio")
        origin_video = self._first_artifact(workspace_files, "origin_video")
        master_script = self._first_artifact(
            workspace_files, "chinese_master_script"
        )
        workdir = self._run_workdir(run_id, str(case["id"]))
        isolated = {
            "source_subtitle": workdir / "source_language.srt",
            "target_subtitle": workdir / "target_language_srt.srt",
            "source_speech": workdir / "source_speech.wav",
            "background": workdir / "background.wav",
            "origin_video": workdir / "origin_video.mp4",
            "master_script": workdir / "chinese_master_script.json",
        }
        for source, target in (
            (source_subtitle, isolated["source_subtitle"]),
            (target_subtitle, isolated["target_subtitle"]),
            (source_speech, isolated["source_speech"]),
            (background, isolated["background"]),
            (origin_video, isolated["origin_video"]),
            (master_script, isolated["master_script"]),
        ):
            if not target.exists():
                try:
                    os.link(source, target)
                except OSError:
                    shutil.copy2(source, target)
        profile = str(
            (case.get("expected") or {}).get("execution_profile")
            or "preflight"
        )
        historical_failure = str(
            (case.get("expected") or {}).get("historical_failure") or ""
        ).lower()
        pronunciation_regression = "spoken-text" in historical_failure
        source_cues = parse_srt(
            isolated["source_subtitle"].read_text(encoding="utf-8-sig")
        )
        if is_non_substantive_dialogue(source_cues):
            return {
                "execution_profile": profile,
                "pronunciation_regression": pronunciation_regression,
                "recommended_outcome": "bypass_dubbing",
                "reason_code": "non_substantive_dialogue",
                "source_cue_count": len(source_cues),
            }
        gpu_evidence: dict[str, Any] = {}
        resource_guard = nullcontext()
        if profile == "full-audio":
            gpu_used_gib = self._gpu_memory_used_gib()
            gpu_budget_gib = int(self.settings.gpu_memory_budget_gib)
            requested_gib = int(self.settings.gpu_dubbing_render_gib)
            gpu_evidence = {
                "gpu_memory_used_before_gib": gpu_used_gib,
                "gpu_memory_budget_gib": gpu_budget_gib,
                "gpu_memory_reserved_gib": requested_gib,
            }
            if (
                gpu_used_gib is not None
                and gpu_used_gib + requested_gib > gpu_budget_gib
            ):
                raise RuntimeError(
                    "full-audio regression would exceed the GPU memory "
                    f"budget: used={gpu_used_gib:.2f} GiB, "
                    f"requested={requested_gib} GiB, "
                    f"budget={gpu_budget_gib} GiB"
                )
            resource_guard = ResourceLeaseManager(self.store).hold(
                PRIMARY_GPU_RESOURCE,
                f"module-test:{run_id}:{case['id']}",
                capacity=gpu_budget_gib,
                units=requested_gib,
            )
        try:
            with resource_guard:
                receipt = self.service.krillin.voxcpm_dubbing.run(
                    isolated["target_subtitle"],
                    isolated["source_subtitle"],
                    isolated["origin_video"],
                    isolated["source_speech"],
                    workdir,
                    background_audio=isolated["background"],
                    creator_id=str(
                        case.get("candidate_id") or "module-regression"
                    ),
                    voice_only=profile == "full-audio",
                    plan_only=profile == "preflight",
                    plan_pronunciation=(
                        profile == "full-audio" or pronunciation_regression
                    ),
                )
        finally:
            if profile == "full-audio":
                self.service.krillin.voxcpm_dubbing.release_runtime()
        if not receipt.get("ok"):
            raise ValueError("dubbing regression did not return an ok receipt")
        if profile == "full-audio":
            output = Path(
                str((receipt.get("outputs") or {}).get("tts_audio") or "")
            )
            if not output.is_file():
                raise ValueError("full-audio regression produced no voice track")
        return {
            "execution_profile": profile,
            "pronunciation_regression": pronunciation_regression,
            **gpu_evidence,
            "dubbing_receipt": receipt,
        }

    @staticmethod
    def _gpu_memory_used_gib() -> float | None:
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
            values = [
                float(line.strip()) / 1024
                for line in result.stdout.splitlines()
                if line.strip()
            ]
            return max(values) if values else None
        except (OSError, ValueError, subprocess.SubprocessError):
            return None

    def _run_translation(
        self, case: dict[str, Any], run_id: str
    ) -> dict[str, Any]:
        artifacts = self._artifacts(case)
        source = self._first_artifact(
            artifacts,
            "english_in_media_subtitle",
            "english_official_subtitle",
        )
        cues = parse_srt(source.read_text(encoding="utf-8-sig"))
        if not cues:
            raise ValueError("golden case has no source subtitle cues")
        prompt_cues = [
            {
                "id": cue.index,
                "start_ms": cue.start_ms,
                "end_ms": cue.end_ms,
                "duration_ms": cue.end_ms - cue.start_ms,
                "text": cue.text,
            }
            for cue in cues
        ]
        workdir = self._run_workdir(run_id, str(case["id"]))
        input_hash = hashlib.sha256(
            (
                "module-regression:translation:"
                + str(self.catalog.contract("localization.subtitle-translation").version)
                + ":"
                + hashlib.sha256(source.read_bytes()).hexdigest()
            ).encode("utf-8")
        ).hexdigest()
        translations, workflow = (
            self.service.subtitle_translation._translate_subtitles_in_parallel_semantic_batches(
                prompt_cues,
                target_locale=self.settings.target_language,
                workdir=workdir,
                input_hash=input_hash,
            )
        )
        translations, resegmented = resegment_empty_translations(
            cues, translations
        )
        output = write_translated_srt(
            cues,
            translations,
            workdir / "translated.srt",
        )
        parsed = parse_srt(output.read_text(encoding="utf-8-sig"))
        if [cue.index for cue in parsed] != [cue.index for cue in cues]:
            raise ValueError("translation regression changed cue ownership")
        return {
            "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "cue_count": len(cues),
            "generation_calls_this_run": workflow.get(
                "generation_calls_this_run"
            ),
            "resegmented_ids": resegmented,
            "output": str(output),
        }

    def _run_segmentation(
        self, case: dict[str, Any], run_id: str
    ) -> dict[str, Any]:
        artifacts = self._artifacts(case)
        source_path = self._first_artifact(
            artifacts,
            "english_in_media_subtitle",
            "english_official_subtitle",
        )
        target_path = self._first_artifact(
            artifacts,
            "minimax_contextual_subtitle",
        )
        source = parse_srt(source_path.read_text(encoding="utf-8-sig"))
        target = parse_srt(target_path.read_text(encoding="utf-8-sig"))
        target_ids = {cue.index for cue in target}
        source = [cue for cue in source if cue.index in target_ids]
        if [cue.index for cue in source] != [cue.index for cue in target]:
            raise ValueError("golden source and target subtitle IDs differ")
        workdir = self._run_workdir(run_id, str(case["id"]))
        plan = FrozenMasterSemanticSpeechPlanner().plan(source, target, workdir)
        sentences = build_reference_sentences_from_model_boundaries(
            source,
            target,
            plan.get("end_token_ids") or (),
        )
        expected_text = "".join(cue.text for cue in target)
        actual_text = "".join(item.display_text for item in sentences)
        if actual_text != expected_text:
            raise ValueError("semantic segmentation changed frozen text")
        return {
            "input_character_count": len(expected_text),
            "semantic_unit_count": len(sentences),
            "generation_attempts": plan.get("generation_attempts"),
            "planner_protocol": plan.get("protocol"),
            "plan": str(workdir / "semantic_speech_plan.json"),
        }

    def _run_quality(
        self, case: dict[str, Any], _run_id: str
    ) -> dict[str, Any]:
        artifacts = self._artifacts(case)
        if "localization_bypass_receipt" in artifacts:
            result = self.service.localization_quality_evidence.validate_bypass(
                artifacts
            )
        else:
            result = self.service.localization_quality_evidence.validate_dubbing(
                artifacts
            )
        return {"quality_result": result, "artifact_count": len(artifacts)}

    def _freeze_fault_inputs(
        self,
        *,
        suite_id: str,
        case_id: str,
        fault: dict[str, Any],
    ) -> dict[str, Any]:
        case_root = (
            self.settings.work_dir
            / "module-tests"
            / "datasets"
            / suite_id
            / case_id
        )
        artifact_root = case_root / "artifacts"
        artifact_root.mkdir(parents=True, exist_ok=False)
        frozen_artifacts: dict[str, str] = {}
        artifact_inventory: list[dict[str, Any]] = []
        missing_artifacts: list[dict[str, str]] = []
        snapshot = fault.get("snapshot") or {}
        for item in snapshot.get("artifacts") or []:
            kind = str(item.get("kind") or "artifact")
            source = Path(str(item.get("path") or ""))
            if not source.is_file():
                missing_artifacts.append({"kind": kind, "path": str(source)})
                continue
            safe_kind = re.sub(r"[^a-zA-Z0-9_.-]+", "-", kind)
            target = artifact_root / f"{safe_kind}{source.suffix}"
            if target.exists():
                target = artifact_root / f"{safe_kind}-{len(frozen_artifacts)}{source.suffix}"
            hardlinked = False
            try:
                os.link(source, target)
                hardlinked = True
            except OSError:
                shutil.copy2(source, target)
            frozen_artifacts[kind] = str(target)
            artifact_inventory.append(
                {
                    "kind": kind,
                    "source_path": str(source),
                    "frozen_path": str(target),
                    "size_bytes": target.stat().st_size,
                    "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                    "hardlinked": hardlinked,
                }
            )
        frozen_workspace: dict[str, str] = {}
        candidate_id = str(fault.get("candidate_id") or "")
        workspace_root = self.settings.work_dir / candidate_id / "localization"
        workspace_artifact_root = case_root / "workspace"
        for kind, filename in {
            "origin_video": "origin_video.mp4",
            "chinese_master_script": "chinese_master_script.json",
        }.items():
            source = workspace_root / filename
            if not source.is_file():
                missing_artifacts.append({"kind": kind, "path": str(source)})
                continue
            workspace_artifact_root.mkdir(parents=True, exist_ok=True)
            target = workspace_artifact_root / filename
            hardlinked = False
            try:
                os.link(source, target)
                hardlinked = True
            except OSError:
                shutil.copy2(source, target)
            frozen_workspace[kind] = str(target)
            artifact_inventory.append(
                {
                    "kind": kind,
                    "source_path": str(source),
                    "frozen_path": str(target),
                    "size_bytes": target.stat().st_size,
                    "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                    "hardlinked": hardlinked,
                }
            )
        payload = {
            "protocol": MODULE_REGRESSION_PROTOCOL,
            "fault_id": str(fault["id"]),
            "candidate_id": str(fault["candidate_id"]),
            "candidate": snapshot.get("candidate") or {},
            "failed_stage": str(fault.get("failed_stage") or ""),
            "historical_error": self._redact_sensitive_text(
                str(fault.get("error") or "")
            ),
            "artifacts": frozen_artifacts,
            "workspace_files": frozen_workspace,
            "artifact_inventory": artifact_inventory,
            "missing_artifacts": missing_artifacts,
            "frozen_at": utc_now(),
        }
        manifest = case_root / "case.json"
        manifest.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        payload["manifest"] = str(manifest)
        return payload

    def _production_candidate_hash(self, candidate_id: str) -> str | None:
        if not candidate_id:
            return None
        try:
            candidate = self.store.get_candidate(candidate_id)
        except KeyError:
            return None
        encoded = json.dumps(
            candidate,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _fixture_readiness(
        self,
        module_id: str,
        snapshot: dict[str, Any],
        *,
        candidate_id: str = "",
    ) -> dict[str, Any]:
        existing = {
            str(item.get("kind") or ""): str(item.get("path") or "")
            for item in snapshot.get("artifacts") or []
            if str(item.get("kind") or "")
            and Path(str(item.get("path") or "")).is_file()
        }
        kinds = sorted(existing)
        missing: list[str]
        if module_id == "localization.subtitle-translation":
            alternatives = {
                "english_in_media_subtitle",
                "english_official_subtitle",
            }
            missing = [] if alternatives.intersection(existing) else [
                "english_in_media_subtitle|english_official_subtitle"
            ]
        elif module_id == "localization.semantic-segmentation":
            alternatives = {
                "english_in_media_subtitle",
                "english_official_subtitle",
            }
            missing = [] if alternatives.intersection(existing) else [
                "english_in_media_subtitle|english_official_subtitle"
            ]
            if "minimax_contextual_subtitle" not in existing:
                missing.append("minimax_contextual_subtitle")
        elif module_id == "localization.dubbing":
            alternatives = {
                "english_in_media_subtitle",
                "english_official_subtitle",
            }
            missing = [] if alternatives.intersection(existing) else [
                "english_in_media_subtitle|english_official_subtitle"
            ]
            for kind in (
                "minimax_contextual_subtitle",
                "removed_speech",
                "background_audio",
            ):
                if kind not in existing:
                    missing.append(kind)
            workspace_root = (
                self.settings.work_dir / candidate_id / "localization"
            )
            if not (workspace_root / "origin_video.mp4").is_file():
                missing.append("origin_video")
            if not (workspace_root / "chinese_master_script.json").is_file():
                missing.append("chinese_master_script")
        elif module_id == "quality.localization":
            required = (
                self.service.localization_quality_evidence.required_artifacts(
                    existing
                )
            )
            missing = [kind for kind in required if kind not in existing]
        else:
            missing = ["regression_adapter_not_installed"]
        return {
            "artifact_count": len(kinds),
            "artifact_kinds": kinds,
            "fixture_ready": not missing,
            "fixture_missing": missing,
        }

    @staticmethod
    def _failure_fingerprint(failed_stage: str, error: str) -> str:
        normalized_error = re.sub(r"\b\d+(?:\.\d+)?\b", "#", error.lower())
        normalized_error = re.sub(r"\s+", " ", normalized_error).strip()
        payload = f"{failed_stage.strip().lower()}:{normalized_error}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]

    @staticmethod
    def _redact_sensitive_text(value: str) -> str:
        safe = str(value).replace("\r", " ").replace("\n", " ")
        safe = re.sub(
            r"(?i)(access_key|access_token|refresh_token|api[_-]?key)"
            r"=([^&\s]+)",
            r"\1=<redacted>",
            safe,
        )
        safe = re.sub(
            r"(?i)Bearer\s+[A-Za-z0-9._~+/=-]+",
            "Bearer <redacted>",
            safe,
        )
        return safe[:3000]

    @staticmethod
    def _artifacts(case: dict[str, Any]) -> dict[str, str]:
        return {
            str(key): str(value)
            for key, value in (
                (case.get("input_snapshot") or {}).get("artifacts") or {}
            ).items()
        }

    @staticmethod
    def _workspace_files(case: dict[str, Any]) -> dict[str, str]:
        return {
            str(key): str(value)
            for key, value in (
                (case.get("input_snapshot") or {}).get("workspace_files") or {}
            ).items()
        }

    @staticmethod
    def _first_artifact(
        artifacts: dict[str, str], *kinds: str
    ) -> Path:
        for kind in kinds:
            value = artifacts.get(kind)
            if value and Path(value).is_file():
                return Path(value)
        raise ValueError(
            "golden case is missing required artifact: " + ", ".join(kinds)
        )

    def _run_workdir(self, run_id: str, case_id: str) -> Path:
        path = (
            self.settings.work_dir / "module-tests" / "runs" / run_id / case_id
        )
        path.mkdir(parents=True, exist_ok=True)
        return path

    @staticmethod
    def _decorate_suite(
        suite: dict[str, Any], *, include_cases: bool = False
    ) -> dict[str, Any]:
        suite_id = str(suite["id"])
        payload = dict(suite)
        if not include_cases:
            payload.pop("cases", None)
        payload["agent_commands"] = {
            "inspect": f"transfer-hub module-test-suite {suite_id}",
            "run": f"transfer-hub module-test-run {suite_id} --execute",
        }
        return payload

    @staticmethod
    def _decorate_run(run: dict[str, Any]) -> dict[str, Any]:
        run_id = str(run["id"])
        payload = dict(run)
        payload["agent_commands"] = {
            "show": f"transfer-hub module-test-show {run_id}",
        }
        return payload
