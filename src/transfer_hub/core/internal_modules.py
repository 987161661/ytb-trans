from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping


_SEMVER = re.compile(
    r"^(?P<major>0|[1-9]\d*)\."
    r"(?P<minor>0|[1-9]\d*)\."
    r"(?P<patch>0|[1-9]\d*)$"
)
_IDENTIFIER = re.compile(r"^[a-z][a-z0-9]*(?:[.-][a-z0-9]+)*$")
_MODULE_KINDS = {
    "engine",
    "evaluator",
    "orchestrator",
    "processor",
    "quality-gate",
    "runtime",
}
_RELATION_TYPES = {"contains", "implements", "orchestrates", "selects"}


class ModuleContractError(ValueError):
    """An internal module declared an invalid public contract."""


class ModuleDependencyConflictError(RuntimeError):
    """One or more internal modules cannot be wired safely."""

    def __init__(self, conflicts: tuple["ModuleConflict", ...]) -> None:
        self.conflicts = conflicts
        summary = "; ".join(item.message for item in conflicts)
        super().__init__(f"internal module dependency conflict: {summary}")


@dataclass(frozen=True, slots=True)
class ModuleDependency:
    """An exact dependency on another internal module contract version."""

    module_id: str
    version: str
    reason: str

    def __post_init__(self) -> None:
        _validate_identifier(self.module_id, "dependency module id")
        _validate_semver(self.version, "dependency version")
        if not self.reason.strip():
            raise ModuleContractError("dependency reason must not be empty")

    def to_dict(self) -> dict[str, str]:
        return {
            "module_id": self.module_id,
            "version": self.version,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class ModuleRelation:
    """A non-blocking architectural relationship between installed modules."""

    relation_type: str
    module_id: str
    reason: str

    def __post_init__(self) -> None:
        if self.relation_type not in _RELATION_TYPES:
            raise ModuleContractError(
                f"unsupported module relation type: {self.relation_type!r}"
            )
        _validate_identifier(self.module_id, "related module id")
        if not self.reason.strip():
            raise ModuleContractError("module relation reason must not be empty")

    def to_dict(self) -> dict[str, str]:
        return {
            "type": self.relation_type,
            "module_id": self.module_id,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class ModuleVerification:
    """A deterministic or evidence-backed way to verify module behavior."""

    check_id: str
    method: str
    success_criteria: str
    evidence: str

    def __post_init__(self) -> None:
        _validate_identifier(self.check_id, "verification check id")
        for label, value in (
            ("verification method", self.method),
            ("verification success criteria", self.success_criteria),
            ("verification evidence", self.evidence),
        ):
            if not value.strip():
                raise ModuleContractError(f"{label} must not be empty")

    def to_dict(self) -> dict[str, str]:
        return {
            "check_id": self.check_id,
            "method": self.method,
            "success_criteria": self.success_criteria,
            "evidence": self.evidence,
        }


@dataclass(frozen=True, slots=True)
class InternalModuleContract:
    """Stable, UI-safe contract for one in-process Transfer Hub module."""

    module_id: str
    version: str
    display_name: str
    category: str
    interface_id: str
    interface_version: str
    input_contracts: Mapping[str, str] = field(default_factory=dict)
    output_contracts: Mapping[str, str] = field(default_factory=dict)
    dependencies: tuple[ModuleDependency, ...] = ()
    module_kind: str = "processor"
    parent_module_id: str = ""
    relations: tuple[ModuleRelation, ...] = ()
    provider_id: str = ""
    description: str = ""
    responsibilities: tuple[str, ...] = ()
    non_responsibilities: tuple[str, ...] = ()
    verification: tuple[ModuleVerification, ...] = ()

    def __post_init__(self) -> None:
        _validate_identifier(self.module_id, "module id")
        _validate_semver(self.version, "module version")
        _validate_identifier(self.interface_id, "interface id")
        _validate_semver(self.interface_version, "interface version")
        if not self.display_name.strip():
            raise ModuleContractError("module display name must not be empty")
        if not self.category.strip():
            raise ModuleContractError("module category must not be empty")
        if self.module_kind not in _MODULE_KINDS:
            raise ModuleContractError(
                f"unsupported module kind: {self.module_kind!r}"
            )
        if self.parent_module_id:
            _validate_identifier(self.parent_module_id, "parent module id")
            if self.parent_module_id == self.module_id:
                raise ModuleContractError("module cannot contain itself")
        if self.provider_id:
            _validate_identifier(self.provider_id, "provider id")
        if not self.responsibilities or any(
            not value.strip() for value in self.responsibilities
        ):
            raise ModuleContractError(
                f"module responsibilities must not be empty: {self.module_id}"
            )
        if not self.non_responsibilities or any(
            not value.strip() for value in self.non_responsibilities
        ):
            raise ModuleContractError(
                f"module non-responsibilities must not be empty: {self.module_id}"
            )
        if not self.verification:
            raise ModuleContractError(
                f"module verification must not be empty: {self.module_id}"
            )
        dependency_ids = [item.module_id for item in self.dependencies]
        if len(dependency_ids) != len(set(dependency_ids)):
            raise ModuleContractError(
                f"module dependencies must be unique: {self.module_id}"
            )
        relation_keys = [
            (item.relation_type, item.module_id) for item in self.relations
        ]
        if len(relation_keys) != len(set(relation_keys)):
            raise ModuleContractError(
                f"module relations must be unique: {self.module_id}"
            )
        for label, contracts in (
            ("input", self.input_contracts),
            ("output", self.output_contracts),
        ):
            for contract_id, version in contracts.items():
                _validate_identifier(str(contract_id), f"{label} contract id")
                _validate_semver(str(version), f"{label} contract version")

    def to_dict(self) -> dict[str, object]:
        return {
            "module_id": self.module_id,
            "version": self.version,
            "display_name": self.display_name,
            "category": self.category,
            "module_kind": self.module_kind,
            "parent_module_id": self.parent_module_id or None,
            "provider_id": self.provider_id or None,
            "interface": {
                "id": self.interface_id,
                "version": self.interface_version,
            },
            "inputs": dict(self.input_contracts),
            "outputs": dict(self.output_contracts),
            "dependencies": [item.to_dict() for item in self.dependencies],
            "relations": [item.to_dict() for item in self.relations],
            "description": self.description,
            "capability": {
                "responsibilities": list(self.responsibilities),
                "non_responsibilities": list(self.non_responsibilities),
                "verification": [
                    item.to_dict() for item in self.verification
                ],
            },
            "agent_contract": {
                "schema_version": "2.0.0",
                "module_id": self.module_id,
                "module_version": self.version,
                "interface_id": self.interface_id,
                "interface_version": self.interface_version,
                "can": list(self.responsibilities),
                "cannot": list(self.non_responsibilities),
                "verify": [item.to_dict() for item in self.verification],
                "inputs": dict(self.input_contracts),
                "outputs": dict(self.output_contracts),
                "dependencies": [
                    item.to_dict() for item in self.dependencies
                ],
                "module_kind": self.module_kind,
                "parent_module_id": self.parent_module_id or None,
                "provider_id": self.provider_id or None,
                "relations": [item.to_dict() for item in self.relations],
                "conflict_policy": "block_execution",
            },
        }


@dataclass(frozen=True, slots=True)
class ModuleConflict:
    module_id: str
    dependency_id: str
    conflict_type: str
    required_version: str
    installed_version: str | None
    message: str

    def to_dict(self) -> dict[str, str | None]:
        return {
            "module_id": self.module_id,
            "dependency_id": self.dependency_id,
            "type": self.conflict_type,
            "required_version": self.required_version,
            "installed_version": self.installed_version,
            "message": self.message,
        }


def _validate_identifier(value: str, label: str) -> None:
    if not _IDENTIFIER.fullmatch(value):
        raise ModuleContractError(
            f"{label} must be a lowercase dotted identifier: {value!r}"
        )


def _validate_semver(value: str, label: str) -> None:
    if not _SEMVER.fullmatch(value):
        raise ModuleContractError(
            f"{label} must be an internal semantic version (x.y.z): {value!r}"
        )
