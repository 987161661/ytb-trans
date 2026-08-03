from __future__ import annotations

from typing import Any

from ..core.plugins import Capability
from .task_catalog_context import Job, JobHandler, TaskCatalogContext


class LocalizationTaskRegistrar:
    """Explicit localization and media-processing jobs outside production DAGs."""

    def __init__(self, context: TaskCatalogContext) -> None:
        self._context = context

    def handlers(self) -> dict[str, JobHandler]:
        return {
            "candidate.localize": self._candidate_localize,
            "candidate.subtitle_compare": self._subtitle_compare,
            "candidate.audio_separate": self._audio_separate,
        }

    def _candidate_localize(self, job: Job) -> dict[str, Any]:
        payload = job["payload"]
        engine_id = str(payload.get("engine_id") or "").strip()
        if bool(payload.get("execute", True)):
            selected_engine = (
                engine_id
                or self._default_localization_engine()
            ).strip().lower()
            translator = None
            separator = None
            if selected_engine in {"native", "youtome"}:
                translator = self._context.registry.resolve(
                    Capability.SUBTITLE_TRANSLATOR,
                    plugin_id=self._context.plugin_ids[
                        Capability.SUBTITLE_TRANSLATOR
                    ],
                )
                if self._context.service.settings.audio_separator_enabled:
                    separator = self._context.registry.resolve(
                        Capability.AUDIO_SEPARATOR,
                        plugin_id=self._context.plugin_ids[
                            Capability.AUDIO_SEPARATOR
                        ],
                    )
            return self._context.service.localization_workflow.localize_with_engine(
                str(payload["candidate_id"]),
                engine_id=engine_id or None,
                profile=str(payload.get("profile") or "").strip() or None,
                job_id=str(job["id"]),
                subtitle_translator=translator,
                audio_separator=separator,
                allow_legacy_engine=selected_engine == "native",
            )
        return self._context.service.localization_workflow.localize(
            str(payload["candidate_id"]),
            dry_run=True,
        )

    def _subtitle_compare(self, job: Job) -> dict[str, Any]:
        plugin = self._context.plugin(
            Capability.SUBTITLE_TRANSLATOR,
            profile="production",
        )
        return dict(plugin.translate(str(job["payload"]["candidate_id"])))

    def _audio_separate(self, job: Job) -> dict[str, Any]:
        plugin = self._context.plugin(
            Capability.AUDIO_SEPARATOR,
            profile="production",
        )
        return dict(plugin.separate(str(job["payload"]["candidate_id"])))

    def _default_localization_engine(self) -> str:
        selector = getattr(
            self._context.service, "localization_default_engine", None
        )
        if callable(selector):
            return str(selector())
        settings = getattr(self._context.service, "settings", None)
        return str(
            getattr(settings, "localization_default_engine", "youtome")
        )
