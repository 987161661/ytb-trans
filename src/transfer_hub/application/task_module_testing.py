from __future__ import annotations

from .module_regression import MODULE_REGRESSION_JOB_KIND
from .task_catalog_context import Job, JobHandler, TaskCatalogContext


class ModuleTestingTaskRegistrar:
    """Durable, production-isolated module regression execution."""

    def __init__(self, context: TaskCatalogContext) -> None:
        self._context = context

    def handlers(self) -> dict[str, JobHandler]:
        return {MODULE_REGRESSION_JOB_KIND: self._run_regression}

    def _run_regression(self, job: Job) -> dict[str, object]:
        return self._context.service.module_regression.run(
            str(job["payload"]["run_id"])
        )
