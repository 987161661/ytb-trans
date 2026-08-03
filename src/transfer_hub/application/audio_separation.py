from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..models import utc_now


class AudioSeparationApplication:
    """Own source-audio separation and its durable evidence."""

    def __init__(
        self,
        *,
        settings: Any,
        store: Any,
        krillin: Any,
        require_approved: Callable[[dict[str, Any]], None],
    ) -> None:
        self.settings = settings
        self.store = store
        self.krillin = krillin
        self._require_approved = require_approved

    def separate_audio(self, candidate_id: str) -> dict[str, Any]:
        candidate = self.store.get_candidate(candidate_id)
        self._require_approved(candidate)
        workdir = self.settings.work_dir / candidate_id / "localization"
        origin_video = self.krillin.ensure_origin_video(
            candidate["source_url"], workdir
        )
        output_dir = workdir / "audio_separation"
        started = utc_now()
        input_hash = self.krillin.audio_separator.input_hash(origin_video)
        try:
            result = self.krillin.audio_separator.separate(
                origin_video, output_dir
            )
            outputs = result["outputs"]
            self.store.save_artifact(
                candidate_id,
                "background_audio",
                Path(outputs["background_preserved"]["path"]),
            )
            self.store.save_artifact(
                candidate_id,
                "removed_speech",
                Path(outputs["speech_removed"]["path"]),
            )
            receipt_path = output_dir / "audio_separator_receipt.json"
            self.store.save_artifact(
                candidate_id,
                "audio_separation_receipt",
                receipt_path,
            )
            self.store.add_receipt(
                candidate_id,
                "audio_separate",
                "succeeded",
                input_hash,
                result,
                started,
            )
            return result
        except AudioSeparationError as exc:
            payload = {
                **exc.receipt,
                "error": str(exc),
            }
            self.store.add_receipt(
                candidate_id,
                "audio_separate",
                "failed",
                input_hash,
                payload,
                started,
            )
            raise
        except Exception as exc:
            self.store.add_receipt(
                candidate_id,
                "audio_separate",
                "failed",
                input_hash,
                {
                    "error": f"{type(exc).__name__}: {exc}",
                    "category": "orchestration",
                },
                started,
            )
            raise
