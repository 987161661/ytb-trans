from __future__ import annotations

import tempfile
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path

from transfer_hub.config import Settings
from transfer_hub.adapters.minimax import CandidateIntelligence
from transfer_hub.models import Candidate, LicenseStatus
from transfer_hub.pipeline_monitor import pipeline_snapshot
from transfer_hub.service import TransferService


def settings(root: Path, min_samples: int = 3) -> Settings:
    return Settings(
        root=root,
        database=root / "data.db",
        work_dir=root / "work",
        model_path=root / "model.json",
        prediction_min_samples=min_samples,
        krillin_repo=root / "components/KrillinAI",
        krillin_executable=root / "components/KrillinAI/build/krillinai-cli.exe",
        social_repo=root / "components/social-auto-upload",
        social_python=root / ".venv/Scripts/python.exe",
    )


def candidate(index: int, authorization: bool = True) -> Candidate:
    return Candidate(
        id=f"candidate-{index}",
        source_id=f"source-{index}",
        source_url=f"https://www.youtube.com/watch?v=source-{index}",
        creator_id="creator-1",
        creator_name="Science Creator",
        title=f"Why the universe behaves this way {index}",
        topic="science universe",
        published_at=datetime.now(timezone.utc).isoformat(),
        duration_seconds=600 + index,
        views=10000 * (index + 1),
        likes=500 * (index + 1),
        comments=30 * (index + 1),
        license_status=(
            LicenseStatus.AUTHORIZED if authorization else LicenseStatus.UNKNOWN
        ),
        authorization_ref="contract://demo" if authorization else "",
    )


def allow_unattended_dedupe(service: TransferService, candidate_id: str) -> None:
    service.store.add_dedupe_check(
        {
            "entity_type": "candidate",
            "entity_id": candidate_id,
            "status": "clear",
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }
    )


class VerticalSliceTest(unittest.TestCase):
    def test_intelligence_downloads_full_source_subtitle_for_later_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            configured = Settings(
                **{**settings(root).__dict__, "minimax_enabled": True}
            )
            service = TransferService(configured)
            service.initialize()
            service.ingest(candidate(20))
            observed = {}
            cached_download = service.krillin.download_english_subtitle

            def download_source(_source_url, workdir, *, stem="english_source"):
                subtitle = workdir / f"{stem}.en.srt"
                subtitle.parent.mkdir(parents=True, exist_ok=True)
                subtitle.write_text(
                    "1\n00:00:00,000 --> 00:00:01,000\nFIRST_CUE\n\n"
                    "2\n00:00:01,000 --> 00:00:02,000\nLAST_CUE\n",
                    encoding="utf-8",
                )
                return subtitle, "youtube_official_en"

            def analyze(_candidate, *, source_transcript):
                observed["transcript"] = source_transcript
                observed["calls"] = observed.get("calls", 0) + 1
                return CandidateIntelligence(
                    topic_fit=90,
                    selection_reason="完整字幕覆盖了视频开头和结尾，可以据此生成忠实且完整的中文发布文案。",
                    chinese_title="完整字幕驱动的中文标题",
                    intro="这是一段根据完整原字幕生成的中文简介，内容已经覆盖视频的主要论点和最终结论。",
                    tags=["完整字幕", "知识科普", "中文译制"],
                )

            service.krillin.download_english_subtitle = download_source
            service.minimax.analyze_candidate = analyze

            result = service.enrich_candidate("candidate-20")

            self.assertIn("FIRST_CUE", observed["transcript"])
            self.assertIn("LAST_CUE", observed["transcript"])
            self.assertEqual(result["chinese_title"], "完整字幕驱动的中文标题")
            self.assertNotIn("cover_text", result)
            prepared = service.prepare("candidate-20")
            final_description = Path(prepared["description"]).read_text(
                encoding="utf-8"
            )
            self.assertIn(result["intro"], final_description)
            self.assertNotIn("待字幕复核", final_description)
            artifacts = service.store.artifacts("candidate-20")
            self.assertIn("source_subtitle", artifacts)
            self.assertNotIn("english_official_subtitle", artifacts)
            monitor = pipeline_snapshot(service.store, configured, {"checks": []})
            monitored = {stage["key"]: stage for stage in monitor["stages"]}
            self.assertEqual(monitored["preprocess"]["status"], "succeeded")
            self.assertNotEqual(monitored["subtitle"]["status"], "succeeded")
            cached_path, caption_source = cached_download(
                service.store.get_candidate("candidate-20")["source_url"],
                root / "work" / "candidate-20" / "subtitle-comparison",
                stem="english_official",
            )
            self.assertEqual(caption_source, "cached")
            self.assertEqual(Path(artifacts["source_subtitle"]), cached_path)
            cached_result = service.enrich_candidate("candidate-20")
            self.assertEqual(observed["calls"], 1)
            self.assertTrue(cached_result["cache_hit"])

    def test_candidate_can_be_predicted_prepared_approved_and_planned(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            service = TransferService(settings(Path(temp)))
            service.initialize()
            prediction = service.ingest(candidate(1))
            self.assertTrue(prediction["is_baseline"])
            prepared = service.prepare("candidate-1", "一段经授权的科学知识介绍。")
            self.assertTrue(Path(prepared["cover"]).exists())
            approved = service.approve("candidate-1")
            self.assertEqual(approved["state"], "approved")
            localization = service.localize("candidate-1", dry_run=True)
            self.assertEqual(len(localization["commands"]), 4)

            final_video = Path(temp) / "final.mp4"
            final_video.write_bytes(b"dry-run-placeholder")
            service.store.save_artifact("candidate-1", "final_video", final_video)
            publish = service.publish("candidate-1", execute=False)
            self.assertTrue(publish["dry_run"])
            self.assertIn("bilibili", publish["command"])

    def test_executed_publish_uses_chinese_title_and_requires_bvid(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            configured = settings(Path(temp))
            configured = Settings(
                **{**configured.__dict__, "publish_enabled": True}
            )
            service = TransferService(configured)
            service.initialize()
            service.ingest(candidate(9))
            service.store.update_candidate(
                "candidate-9",
                state="approved",
                metadata={"intelligence": {"chinese_title": "中文生产标题"}},
            )
            final_video = Path(temp) / "final.mp4"
            cover = Path(temp) / "cover.jpg"
            description = Path(temp) / "description.txt"
            final_video.write_bytes(b"video")
            cover.write_bytes(b"cover")
            description.write_text("转载说明", encoding="utf-8")
            service.store.save_artifact("candidate-9", "final_video", final_video)
            service.store.save_artifact("candidate-9", "cover", cover)
            service.store.save_artifact("candidate-9", "description", description)
            observed = {}

            def publish(**kwargs):
                observed.update(kwargs)
                return {
                    "ok": True,
                    "dry_run": False,
                    "bvid": "BV1ab411c7DE",
                    "stdout": "",
                    "command": ["bilibili"],
                }

            service.publisher.publish = publish

            result = service.publish("candidate-9", execute=True)

            self.assertEqual(observed["title"], "中文生产标题")
            self.assertEqual(result["bvid"], "BV1ab411c7DE")
            stored = service.store.get_candidate("candidate-9")
            self.assertEqual(stored["state"], "published")
            self.assertEqual(stored["metadata"]["bilibili_bvid"], "BV1ab411c7DE")

    def test_executed_publish_without_bvid_does_not_mark_published(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            configured = settings(Path(temp))
            configured = Settings(
                **{**configured.__dict__, "publish_enabled": True}
            )
            service = TransferService(configured)
            service.initialize()
            service.ingest(candidate(10))
            service.store.update_candidate("candidate-10", state="approved")
            final_video = Path(temp) / "final.mp4"
            cover = Path(temp) / "cover.jpg"
            description = Path(temp) / "description.txt"
            final_video.write_bytes(b"video")
            cover.write_bytes(b"cover")
            description.write_text("转载说明", encoding="utf-8")
            service.store.save_artifact("candidate-10", "final_video", final_video)
            service.store.save_artifact("candidate-10", "cover", cover)
            service.store.save_artifact("candidate-10", "description", description)
            service.publisher.publish = lambda **_kwargs: {
                "ok": True,
                "dry_run": False,
                "bvid": "",
                "stdout": "upload command exited successfully",
                "command": ["bilibili"],
            }

            with self.assertRaisesRegex(RuntimeError, "no valid BV id"):
                service.publish("candidate-10", execute=True)

            stored = service.store.get_candidate("candidate-10")
            self.assertEqual(stored["state"], "approved")
            self.assertNotIn("bilibili_published_at", stored["metadata"])

    def test_authorization_is_a_hard_gate(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            service = TransferService(settings(Path(temp)))
            service.initialize()
            service.ingest(candidate(2, authorization=False))
            service.prepare("candidate-2")
            with self.assertRaises(PermissionError):
                service.approve("candidate-2")

    def test_manual_approval_requires_completed_cover_and_description(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            service = TransferService(settings(Path(temp)))
            service.initialize()
            service.ingest(candidate(3))

            with self.assertRaisesRegex(ValueError, "prepared"):
                service.approve("candidate-3")

    def test_localization_rejects_legacy_approval_without_preproduction_artifacts(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp:
            service = TransferService(settings(Path(temp)))
            service.initialize()
            service.ingest(candidate(4))
            service.store.update_candidate("candidate-4", state="approved")

            with self.assertRaisesRegex(
                FileNotFoundError, "cover, description"
            ):
                service.localize("candidate-4", dry_run=True)

    def test_unattended_preparation_auto_approves_after_parallel_artifacts(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp:
            configured = settings(Path(temp))
            configured = Settings(
                **{**configured.__dict__, "unattended_mode": True}
            )
            service = TransferService(configured)
            service.initialize()
            service.ingest(candidate(5))
            allow_unattended_dedupe(service, "candidate-5")
            rendezvous = threading.Barrier(2)

            def cover(*_args, **_kwargs):
                rendezvous.wait(timeout=2)
                path = configured.work_dir / "candidate-5" / "cover.jpg"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"cover")
                service.store.save_artifact("candidate-5", "cover", path)
                return {"cover": str(path)}

            def description(*_args, **_kwargs):
                rendezvous.wait(timeout=2)
                path = configured.work_dir / "candidate-5" / "description.txt"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("转载来源与内容简介", encoding="utf-8")
                service.store.save_artifact("candidate-5", "description", path)
                return {"description": str(path)}

            service.generate_cover = cover
            service.prepare_description = description

            prepared = service.prepare("candidate-5")

            self.assertTrue(prepared["parallel"])
            self.assertEqual(
                service.store.get_candidate("candidate-5")["state"],
                "approved",
            )

    def test_unattended_approval_requires_a_successful_dedupe_gate(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            configured = settings(Path(temp))
            configured = Settings(
                **{**configured.__dict__, "unattended_mode": True}
            )
            service = TransferService(configured)
            service.initialize()
            service.ingest(candidate(6))

            with self.assertRaisesRegex(PermissionError, "dedupe"):
                service.prepare("candidate-6")

            self.assertEqual(
                service.store.get_candidate("candidate-6")["state"],
                "prepared",
            )

    def test_executed_localization_uses_full_context_subtitle(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            service = TransferService(settings(Path(temp)))
            service.initialize()
            service.ingest(candidate(7))
            service.prepare("candidate-7")
            service.approve("candidate-7")
            subtitle = Path(temp) / "full-context.srt"
            subtitle.write_text(
                "1\n00:00:00,000 --> 00:00:01,000\n自然中文。\n",
                encoding="utf-8",
            )
            service.translate_subtitles_once = lambda _candidate_id: {
                "translated_subtitle": str(subtitle),
                "protocol": "full-context-once-v2",
            }
            observed = {}
            background = Path(temp) / "background.wav"
            background.write_bytes(b"background")
            service.separate_audio = lambda _candidate_id: {
                "outputs": {
                    "background_preserved": {"path": str(background)},
                }
            }

            def run(
                source_url,
                workdir,
                dry_run=True,
                *,
                prepared_subtitle=None,
                prepared_background=None,
                stage_callback=None,
            ):
                observed.update(
                    {
                        "source_url": source_url,
                        "workdir": workdir,
                        "dry_run": dry_run,
                        "prepared_subtitle": prepared_subtitle,
                        "prepared_background": prepared_background,
                        "stage_callback": stage_callback,
                    }
                )
                return {
                    "ok": True,
                    "dry_run": False,
                    "artifacts": {},
                }

            service.krillin.run = run
            result = service.localize("candidate-7", dry_run=False)
            self.assertFalse(observed["dry_run"])
            self.assertEqual(observed["prepared_subtitle"], subtitle)
            self.assertEqual(observed["prepared_background"], background)
            self.assertEqual(
                result["subtitle_stage"]["protocol"],
                "full-context-once-v2",
            )

    def test_production_resumes_after_unchanged_successful_quality_gate(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp:
            service = TransferService(settings(Path(temp)))
            service.initialize()
            service.ingest(candidate(21))
            service.store.update_candidate("candidate-21", state="approved")
            artifacts = {
                "cover": b"cover",
                "description": "转载说明".encode(),
                "minimax_contextual_subtitle": b"subtitle",
                "background_audio": b"background",
                "tts_audio": b"speech",
                "final_video": b"video",
            }
            for kind, content in artifacts.items():
                path = Path(temp) / f"{kind}.bin"
                path.write_bytes(content)
                service.store.save_artifact("candidate-21", kind, path)
            service.quality_gate("candidate-21")

            def should_not_rerun(*_args, **_kwargs):
                raise AssertionError("expensive localization must be resumed")

            service.localize = should_not_rerun
            result = service.run_production(
                "candidate-21", execute_publish=False
            )

            self.assertTrue(result["localization"]["cached"])
            self.assertTrue(result["quality_gate"]["cached"])

    def test_production_does_not_repeat_candidate_selection_dedupe(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            configured = Settings(
                **{**settings(Path(temp)).__dict__, "unattended_mode": True}
            )
            service = TransferService(configured)
            service.initialize()
            service.ingest(candidate(22))
            service.store.update_candidate("candidate-22", state="approved")
            for kind in (
                "cover",
                "description",
                "minimax_contextual_subtitle",
                "background_audio",
                "tts_audio",
                "final_video",
            ):
                path = Path(temp) / f"{kind}.bin"
                path.write_bytes(kind.encode())
                service.store.save_artifact("candidate-22", kind, path)
            service.quality_gate("candidate-22")

            def duplicate_gate_must_not_run(*_args, **_kwargs):
                raise AssertionError("production repeated selection-time dedupe")

            service.check_candidate_duplicate = duplicate_gate_must_not_run
            result = service.run_production(
                "candidate-22", execute_publish=False
            )

            self.assertTrue(result["quality_gate"]["cached"])

    def test_subtitle_and_audio_separation_run_in_parallel(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            service = TransferService(settings(Path(temp)))
            service.initialize()
            service.ingest(candidate(8))
            service.prepare("candidate-8")
            service.approve("candidate-8")
            rendezvous = threading.Barrier(2)
            subtitle = Path(temp) / "parallel.srt"
            subtitle.write_text(
                "1\n00:00:00,000 --> 00:00:01,000\n并行处理。\n",
                encoding="utf-8",
            )
            background = Path(temp) / "parallel-background.wav"
            background.write_bytes(b"background")

            def translate(_candidate_id):
                rendezvous.wait(timeout=2)
                return {
                    "translated_subtitle": str(subtitle),
                    "protocol": "full-context-once-v2",
                }

            def separate(_candidate_id):
                rendezvous.wait(timeout=2)
                return {
                    "outputs": {
                        "background_preserved": {"path": str(background)}
                    }
                }

            service.translate_subtitles_once = translate
            service.separate_audio = separate
            service.krillin.run = lambda *_args, **_kwargs: {
                "ok": True,
                "artifacts": {},
            }

            result = service.localize("candidate-8", dry_run=False)

            self.assertTrue(result["ok"])
            self.assertEqual(
                result["audio_separation_stage"]["outputs"][
                    "background_preserved"
                ]["path"],
                str(background),
            )

    def test_outcomes_train_mlp_and_report_accuracy(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            service = TransferService(settings(Path(temp), min_samples=3))
            service.initialize()
            for index in range(3):
                item = candidate(index)
                service.ingest(item)
                service.record_outcome(
                    item.id,
                    views=1500 * (index + 1),
                    likes=120 * (index + 1),
                    comments=12 * (index + 1),
                )
            trained = service.train()
            self.assertTrue(trained["trained"])
            prediction = service.predict_candidate("candidate-2")
            self.assertFalse(prediction["is_baseline"])
            self.assertEqual(service.status()["prediction_accuracy"]["evaluated"], 3)


if __name__ == "__main__":
    unittest.main()
