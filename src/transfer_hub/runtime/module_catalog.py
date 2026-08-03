from __future__ import annotations

from collections.abc import Iterable

from ..core.internal_modules import (
    InternalModuleContract,
    ModuleConflict,
    ModuleDependencyConflictError,
)


class DuplicateInternalModuleError(ValueError):
    pass


class InternalModuleCatalog:
    """Resolve exact internal versions and expose a diagnostic-safe report."""

    REPORT_VERSION = "2.0.0"

    def __init__(
        self, contracts: Iterable[InternalModuleContract] = ()
    ) -> None:
        self._contracts: dict[str, InternalModuleContract] = {}
        for contract in contracts:
            self.register(contract)

    def register(self, contract: InternalModuleContract) -> None:
        if contract.module_id in self._contracts:
            raise DuplicateInternalModuleError(
                f"internal module is already installed: {contract.module_id}"
            )
        self._contracts[contract.module_id] = contract

    def contract(self, module_id: str) -> InternalModuleContract:
        try:
            return self._contracts[module_id]
        except KeyError as exc:
            raise KeyError(f"internal module is not installed: {module_id}") from exc

    def conflicts(
        self, module_ids: Iterable[str] | None = None
    ) -> tuple[ModuleConflict, ...]:
        roots = (
            tuple(dict.fromkeys(module_ids))
            if module_ids is not None
            else tuple(sorted(self._contracts))
        )
        reachable = self._reachable(roots)
        conflicts: list[ModuleConflict] = []
        for module_id in sorted(reachable):
            contract = self._contracts.get(module_id)
            if contract is None:
                continue
            for dependency in contract.dependencies:
                installed = self._contracts.get(dependency.module_id)
                if installed is None:
                    conflicts.append(
                        ModuleConflict(
                            module_id=module_id,
                            dependency_id=dependency.module_id,
                            conflict_type="missing",
                            required_version=dependency.version,
                            installed_version=None,
                            message=(
                                f"{module_id} requires {dependency.module_id} "
                                f"v{dependency.version}, but it is not installed"
                            ),
                        )
                    )
                elif installed.version != dependency.version:
                    conflicts.append(
                        ModuleConflict(
                            module_id=module_id,
                            dependency_id=dependency.module_id,
                            conflict_type="version_mismatch",
                            required_version=dependency.version,
                            installed_version=installed.version,
                            message=(
                                f"{module_id} requires {dependency.module_id} "
                                f"v{dependency.version}, installed v{installed.version}"
                            ),
                        )
                    )
        conflicts.extend(self._cycle_conflicts(reachable))
        return tuple(conflicts)

    def assert_compatible(self, module_ids: Iterable[str]) -> None:
        roots = tuple(dict.fromkeys(module_ids))
        missing_roots = tuple(
            module_id for module_id in roots if module_id not in self._contracts
        )
        conflicts = list(self.conflicts(roots))
        for module_id in missing_roots:
            conflicts.append(
                ModuleConflict(
                    module_id=module_id,
                    dependency_id=module_id,
                    conflict_type="module_not_installed",
                    required_version="",
                    installed_version=None,
                    message=f"required internal module is not installed: {module_id}",
                )
            )
        if conflicts:
            raise ModuleDependencyConflictError(tuple(conflicts))

    def report(self) -> dict[str, object]:
        conflicts = self.conflicts()
        modules = []
        children_by_parent: dict[str, list[str]] = {}
        for contract in self._contracts.values():
            if contract.parent_module_id:
                children_by_parent.setdefault(
                    contract.parent_module_id, []
                ).append(contract.module_id)
        for module_id in sorted(self._contracts):
            contract = self._contracts[module_id]
            # A module is not runnable when any transitive dependency is
            # conflicted, even if its own direct edges still match.
            module_conflicts = [
                item.to_dict() for item in self.conflicts((module_id,))
            ]
            modules.append(
                {
                    **contract.to_dict(),
                    "children": sorted(children_by_parent.get(module_id, [])),
                    "runnable": not module_conflicts,
                    "conflicts": module_conflicts,
                }
            )
        relationships = [
            {
                "source_module_id": contract.module_id,
                **relation.to_dict(),
            }
            for contract in self._contracts.values()
            for relation in contract.relations
        ]
        return {
            "report_version": self.REPORT_VERSION,
            "runnable": not conflicts,
            "installed_count": len(modules),
            "conflict_count": len(conflicts),
            "modules": modules,
            "relationships": relationships,
            "conflicts": [item.to_dict() for item in conflicts],
        }

    def _reachable(self, roots: Iterable[str]) -> set[str]:
        visited: set[str] = set()
        pending = list(roots)
        while pending:
            module_id = pending.pop()
            if module_id in visited:
                continue
            visited.add(module_id)
            contract = self._contracts.get(module_id)
            if contract is not None:
                pending.extend(
                    dependency.module_id
                    for dependency in contract.dependencies
                )
        return visited

    def _cycle_conflicts(
        self, reachable: set[str]
    ) -> tuple[ModuleConflict, ...]:
        visiting: list[str] = []
        visited: set[str] = set()
        emitted: set[tuple[str, str]] = set()
        conflicts: list[ModuleConflict] = []

        def visit(module_id: str) -> None:
            if module_id in visited or module_id not in self._contracts:
                return
            if module_id in visiting:
                return
            visiting.append(module_id)
            for dependency in self._contracts[module_id].dependencies:
                dependency_id = dependency.module_id
                if dependency_id in visiting:
                    edge = (module_id, dependency_id)
                    if edge not in emitted:
                        emitted.add(edge)
                        conflicts.append(
                            ModuleConflict(
                                module_id=module_id,
                                dependency_id=dependency_id,
                                conflict_type="cycle",
                                required_version=dependency.version,
                                installed_version=(
                                    self._contracts[dependency_id].version
                                    if dependency_id in self._contracts
                                    else None
                                ),
                                message=(
                                    "internal module dependency cycle: "
                                    + " -> ".join(
                                        [*visiting, dependency_id]
                                    )
                                ),
                            )
                        )
                    continue
                visit(dependency_id)
            visiting.pop()
            visited.add(module_id)

        for module_id in sorted(reachable):
            visit(module_id)
        return tuple(conflicts)
