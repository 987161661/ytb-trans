from __future__ import annotations

from pathlib import Path

import pytest

from transfer_hub.core.internal_modules import (
    InternalModuleContract,
    ModuleDependency,
    ModuleDependencyConflictError,
    ModuleVerification,
)
from transfer_hub.internal_module_manifest import (
    LOCALIZATION_QUALITY_MODULE_ID,
    LOCALIZATION_RUN_CONTROLLER_MODULE_ID,
    SEMANTIC_SEGMENTATION_MODULE_ID,
    YOUTOME_ENGINE_MODULE_ID,
    YOUDUB_ENGINE_MODULE_ID,
    build_internal_module_catalog,
)
from transfer_hub.runtime.module_catalog import InternalModuleCatalog


def module(
    module_id: str,
    version: str,
    *dependencies: ModuleDependency,
) -> InternalModuleContract:
    return InternalModuleContract(
        module_id=module_id,
        version=version,
        display_name=module_id,
        category="test",
        interface_id=f"{module_id}.interface",
        interface_version="1.0.0",
        dependencies=dependencies,
        responsibilities=("perform the declared test capability",),
        non_responsibilities=("do not bypass dependencies",),
        verification=(
            ModuleVerification(
                check_id="test-contract",
                method="inspect the test module report",
                success_criteria="declared dependency state is accurate",
                evidence="unit-test assertion",
            ),
        ),
    )


def test_builtin_internal_modules_are_compatible_and_versioned() -> None:
    report = build_internal_module_catalog().report()

    assert report["runnable"] is True
    assert report["conflict_count"] == 0
    assert report["installed_count"] >= 19
    assert all(
        len(str(item["version"]).split(".")) == 3
        for item in report["modules"]
    )


def test_quality_gate_is_blocked_when_semantic_segmentation_version_moves() -> None:
    catalog = InternalModuleCatalog(
        (
            module(SEMANTIC_SEGMENTATION_MODULE_ID, "1.1.0"),
            module(
                LOCALIZATION_QUALITY_MODULE_ID,
                "1.0.0",
                ModuleDependency(
                    module_id=SEMANTIC_SEGMENTATION_MODULE_ID,
                    version="1.0.0",
                    reason="quality rules are bound to segmentation output",
                ),
            ),
        )
    )

    with pytest.raises(ModuleDependencyConflictError) as caught:
        catalog.assert_compatible((LOCALIZATION_QUALITY_MODULE_ID,))

    conflict = caught.value.conflicts[0]
    assert conflict.conflict_type == "version_mismatch"
    assert conflict.required_version == "1.0.0"
    assert conflict.installed_version == "1.1.0"


def test_missing_dependency_and_cycles_are_reported_not_silenced() -> None:
    catalog = InternalModuleCatalog(
        (
            module(
                "module.alpha",
                "1.0.0",
                ModuleDependency(
                    "module.beta", "1.0.0", "alpha consumes beta"
                ),
            ),
        )
    )
    report = catalog.report()
    assert report["runnable"] is False
    assert report["conflicts"][0]["type"] == "missing"

    cyclic = InternalModuleCatalog(
        (
            module(
                "module.alpha",
                "1.0.0",
                ModuleDependency("module.beta", "1.0.0", "alpha to beta"),
            ),
            module(
                "module.beta",
                "1.0.0",
                ModuleDependency("module.alpha", "1.0.0", "beta to alpha"),
            ),
        )
    )
    assert any(item["type"] == "cycle" for item in cyclic.report()["conflicts"])


def test_transitive_dependency_conflict_marks_consumer_not_runnable() -> None:
    catalog = InternalModuleCatalog(
        (
            module("module.source", "2.0.0"),
            module(
                "module.middle",
                "1.0.0",
                ModuleDependency(
                    "module.source", "1.0.0", "middle expects source v1"
                ),
            ),
            module(
                "module.consumer",
                "1.0.0",
                ModuleDependency(
                    "module.middle", "1.0.0", "consumer uses middle"
                ),
            ),
        )
    )

    modules = {
        item["module_id"]: item for item in catalog.report()["modules"]
    }
    assert modules["module.consumer"]["runnable"] is False
    assert modules["module.consumer"]["conflicts"][0]["dependency_id"] == (
        "module.source"
    )


def test_console_replaces_candidate_preprocess_page_with_module_patchbay() -> None:
    root = Path(__file__).parents[1]
    html = (root / "src/transfer_hub/static/index.html").read_text(
        encoding="utf-8"
    )
    javascript = (root / "src/transfer_hub/static/app.js").read_text(
        encoding="utf-8"
    )

    assert "候选预加工区" not in html
    assert 'data-page="modules"' in html
    assert 'id="module-list"' in html
    assert 'id="module-detail"' in html
    assert "renderModules(state.moduleReport || state.data?.modules || {})" in javascript
    assert "模块负责什么" in javascript
    assert "模块不能做什么" in javascript
    assert "如何确认它工作正常" in javascript
    assert 'module.parent_module_id === parentId' in javascript
    assert "ARCHITECTURE RELATIONS" in javascript
    assert 'contains: "包含"' in javascript


def test_module_report_exposes_human_capability_and_agent_contract() -> None:
    report = build_internal_module_catalog().report()
    quality = next(
        item
        for item in report["modules"]
        if item["module_id"] == LOCALIZATION_QUALITY_MODULE_ID
    )

    assert quality["capability"]["responsibilities"]
    assert quality["capability"]["non_responsibilities"]
    assert quality["capability"]["verification"]
    assert quality["agent_contract"]["schema_version"] == "2.0.0"
    assert quality["agent_contract"]["conflict_policy"] == "block_execution"
    assert quality["agent_contract"]["can"] == quality["capability"]["responsibilities"]


def test_module_report_exposes_engine_choice_and_real_containment() -> None:
    report = build_internal_module_catalog().report()
    modules = {item["module_id"]: item for item in report["modules"]}

    controller = modules[LOCALIZATION_RUN_CONTROLLER_MODULE_ID]
    youtome = modules[YOUTOME_ENGINE_MODULE_ID]
    youdub = modules[YOUDUB_ENGINE_MODULE_ID]

    assert controller["display_name"] == "本地化运行控制器"
    assert {item["module_id"] for item in controller["relations"]} == {
        YOUTOME_ENGINE_MODULE_ID,
        YOUDUB_ENGINE_MODULE_ID,
    }
    assert controller["dependencies"] == []
    assert youtome["module_kind"] == "engine"
    assert youtome["provider_id"] == "youtome"
    assert len(youtome["children"]) == 6
    assert all(
        modules[module_id]["parent_module_id"] == YOUTOME_ENGINE_MODULE_ID
        for module_id in youtome["children"]
    )
    assert youdub["provider_id"] == "youdub"
    assert "localization.composite" not in modules


def test_module_console_loads_its_contract_without_waiting_for_dashboard() -> None:
    root = Path(__file__).parents[1]
    javascript = (root / "src/transfer_hub/static/app.js").read_text(
        encoding="utf-8"
    )

    assert 'optionalRequest("/modules").then(moduleReport => {' in javascript
    assert "state.moduleReport = moduleReport" in javascript
    assert "renderModules(moduleReport)" in javascript
    assert "if (selectionChanged) detail.scrollTop = 0" in javascript
