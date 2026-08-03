from __future__ import annotations

import json
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path

from transfer_hub.config import Settings
from transfer_hub.adapters.minimax import CandidateIntelligence
from transfer_hub.dubbing.master_script import write_chinese_master_script
from transfer_hub.dubbing.spoken_text import (
    SPOKEN_TEXT_PROTOCOL,
)
from transfer_hub.dubbing.contracts import SubtitleCue
from transfer_hub.dubbing.semantic_speech import SEMANTIC_SPEECH_PLAN_PROTOCOL
from transfer_hub.dubbing.voxcpm import (
    VOXCPM_GENERATION_POLICY,
    VOXCPM_MEDIA_BOUNDARY_POLICY,
    VOXCPM_PERFORMANCE_PLAN_PROTOCOL,
    VOXCPM_REFERENCE_PROTOCOL,
    VOXCPM_TIMELINE_POLICY,
)
from transfer_hub.models import Candidate, LicenseStatus
from transfer_hub.pipeline_monitor import pipeline_snapshot
from transfer_hub.plugins.publishing import BilibiliPublisherPlugin
from transfer_hub.service import SourceNotLocalizableError, TransferService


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


def add_valid_voxcpm_evidence(
    service: TransferService,
    candidate_id: str,
    root: Path,
    *,
    speaker_recognition: bool = False,
) -> None:
    text = "完整配音。"
    sentence_id = "sentence-0001"
    source_subtitle = root / f"{candidate_id}-source.srt"
    dubbed_subtitle = root / f"{candidate_id}-dubbed.srt"
    srt = f"1\n00:00:00,000 --> 00:00:01,000\n{text}\n"
    source_subtitle.write_text(srt, encoding="utf-8")
    dubbed_subtitle.write_text(srt, encoding="utf-8")
    service.store.save_artifact(
        candidate_id, "minimax_contextual_subtitle", source_subtitle
    )
    service.store.save_artifact(
        candidate_id, "dubbing_subtitle", dubbed_subtitle
    )

    master_script = root / f"{candidate_id}-chinese-master-script.json"
    write_chinese_master_script(
        [SubtitleCue(1, 0, 1_000, text)],
        master_script,
    )
    service.store.save_artifact(
        candidate_id, "chinese_master_script", master_script
    )

    semantic_path = root / f"{candidate_id}-semantic-speech-plan.json"
    semantic_payload = {
        "ok": True,
        "protocol": SEMANTIC_SPEECH_PLAN_PROTOCOL,
        "model_decision": True,
        "semantic_boundaries_owned_by_model": True,
        "units": [
            {"id": sentence_id, "cue_ids": [1], "text": text}
        ],
    }
    semantic_path.write_text(
        json.dumps(semantic_payload, ensure_ascii=False), encoding="utf-8"
    )
    service.store.save_artifact(
        candidate_id, "semantic_speech_plan", semantic_path
    )

    text_hash = __import__("hashlib").sha256(text.encode("utf-8")).hexdigest()
    spoken_path = root / f"{candidate_id}-spoken-text-plan.json"
    spoken_payload = {
        "ok": True,
        "protocol": SPOKEN_TEXT_PROTOCOL,
        "semantic_rewrite": False,
        "pronunciation_only": True,
        "reviewed_by_model": True,
        "single_model_pass": True,
        "semantic_conservation_attested": True,
        "frozen_subtitle_text_sha256": text_hash,
        "utterances": [{"id": sentence_id, "spoken_text": text}],
    }
    spoken_path.write_text(
        json.dumps(spoken_payload, ensure_ascii=False), encoding="utf-8"
    )
    service.store.save_artifact(candidate_id, "spoken_text_plan", spoken_path)

    spoken_hash = service._file_sha256(spoken_path)
    semantic_hash = service._file_sha256(semantic_path)
    plan_payload = {
        "ok": True,
        "protocol": VOXCPM_REFERENCE_PROTOCOL,
        "performance_plan_protocol": VOXCPM_PERFORMANCE_PLAN_PROTOCOL,
        "media_boundary_policy": VOXCPM_MEDIA_BOUNDARY_POLICY,
        "semantic_source": SEMANTIC_SPEECH_PLAN_PROTOCOL,
        "semantic_speech_plan": str(semantic_path),
        "semantic_speech_plan_sha256": semantic_hash,
        "pronunciation_plan_sha256": spoken_hash,
        "speaker_recognition": speaker_recognition,
        "person_ids": False,
        "emotion_recognition": False,
        "system_voice_assignment": False,
        "excluded_cues": {},
        "sentences": [
            {
                "id": sentence_id,
                "semantic_sentence_id": "semantic-0001",
                "continues_previous": False,
                "performance_member_ids": [sentence_id],
                "performance_unit_count": 1,
                "cue_ids": [1],
                "display_text": text,
                "spoken_text": text,
                "source_text": "Complete dubbing.",
                "reference_path": "reference.wav",
                **(
                    {"speaker_id": "SPEAKER_00"}
                    if speaker_recognition
                    else {}
                ),
            }
        ],
    }
    validation_payload = {
        "ok": True,
        "protocol": VOXCPM_REFERENCE_PROTOCOL,
        "performance_plan_protocol": VOXCPM_PERFORMANCE_PLAN_PROTOCOL,
        "timeline_policy": VOXCPM_TIMELINE_POLICY,
        "all_passed": True,
        "semantic_continuity_passed": True,
        "semantic_continuity_violations": [],
        "timeline_alignment_passed": True,
        "timeline_alignment_violations": [],
        "max_continuation_head_advance_ms": 8_000,
        "acoustic_continuity_passed": True,
        "acoustic_continuity_violations": [],
        "assembled_continuity_passed": True,
        "assembled_continuity_violations": [],
        "segments": [
            {
                "sentence_id": sentence_id,
                "passed": True,
                "expected_text": text,
            }
        ],
    }
    receipt_payload = {
        "ok": True,
        "protocol": VOXCPM_REFERENCE_PROTOCOL,
        "performance_plan_protocol": VOXCPM_PERFORMANCE_PLAN_PROTOCOL,
        "timeline_policy": VOXCPM_TIMELINE_POLICY,
        "generation_policy": VOXCPM_GENERATION_POLICY,
        "text_conserved": True,
        "semantic_rewrite": False,
        "pronunciation_plan_applied": True,
        "pronunciation_plan_sha256": spoken_hash,
        "semantic_speech_plan_sha256": semantic_hash,
        "source_audio_uploaded": False,
        "model_lifecycle": "lazy-loaded-resident-service",
        "prompt_cache": True,
        "stage_cache": "content-hash",
        "speaker_recognition": speaker_recognition,
        "person_ids": False,
        "emotion_recognition": False,
        "system_voice_assignment": False,
        "max_timeline_advance_ms": 0,
        "max_continuation_head_advance_ms": 8_000,
        "video_duration_ms": 1_000,
        "assembly": {"duration_ms": 1_000, "speech_crop": False},
        "mix": {"ok": True, "duration_ms": 1_000},
    }
    for kind, payload in {
        "voxcpm_sentence_plan": plan_payload,
        "voxcpm_validation": validation_payload,
        "dubbing_run_receipt": receipt_payload,
    }.items():
        artifact_path = root / f"{candidate_id}-{kind}.json"
        artifact_path.write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
        service.store.save_artifact(candidate_id, kind, artifact_path)

class VerticalSliceTest(unittest.TestCase):
    def test_quality_gate_allows_anonymous_speaker_reference_routing(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            service = TransferService(settings(root))
            service.initialize()
            service.ingest(candidate(28))
            add_valid_voxcpm_evidence(
                service,
                "candidate-28",
                root,
                speaker_recognition=True,
            )

            result = service._validate_voxcpm_artifacts(
                service.store.artifacts("candidate-28")
            )

            self.assertEqual(result["segment_count"], 1)
            self.assertTrue(result["text_conserved"])

    def test_quality_gate_accepts_deterministically_merged_semantic_units(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            service = TransferService(settings(root))
            service.initialize()
            service.ingest(candidate(29))
            add_valid_voxcpm_evidence(service, "candidate-29", root)
            artifacts = service.store.artifacts("candidate-29")
            semantic_path = Path(artifacts["semantic_speech_plan"])
            semantic = json.loads(semantic_path.read_text(encoding="utf-8"))
            semantic["units"] = [
                {
                    "id": "sentence-0001",
                    "cue_ids": [1],
                    "text": "完整",
                },
                {
                    "id": "sentence-0002",
                    "cue_ids": [1],
                    "text": "配音。",
                },
            ]
            semantic_path.write_text(
                json.dumps(semantic, ensure_ascii=False), encoding="utf-8"
            )
            semantic_hash = service._file_sha256(semantic_path)
            for kind in ("voxcpm_sentence_plan", "dubbing_run_receipt"):
                path = Path(artifacts[kind])
                payload = json.loads(path.read_text(encoding="utf-8"))
                payload["semantic_speech_plan_sha256"] = semantic_hash
                path.write_text(
                    json.dumps(payload, ensure_ascii=False),
                    encoding="utf-8",
                )

            result = service._validate_voxcpm_artifacts(
                service.store.artifacts("candidate-29")
            )

            self.assertEqual(result["segment_count"], 1)
            self.assertTrue(result["text_conserved"])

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
            service.store.update_candidate(
                "candidate-1",
                metadata={"intelligence": {"chinese_title": "中文测试标题"}},
            )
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

    def test_executed_publish_uses_localized_title_and_requires_bvid(self) -> None:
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

            plugin = BilibiliPublisherPlugin(
                publish,
                readiness=lambda: {
                    "available": True,
                    "session_ready": True,
                },
                execution_enabled=lambda: True,
            )

            result = service.publish(
                "candidate-9",
                execute=True,
                publisher=plugin,
            )

            self.assertEqual(
                observed["title"],
                "中文生产标题",
            )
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
            service.store.update_candidate(
                "candidate-10",
                state="approved",
                metadata={"intelligence": {"chinese_title": "中文测试标题"}},
            )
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

    def test_manual_approval_is_an_authorization_gate_before_render(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            service = TransferService(settings(Path(temp)))
            service.initialize()
            service.ingest(candidate(3))

            approved = service.approve("candidate-3")

            self.assertEqual(approved["state"], "approved")
            self.assertEqual(service.store.artifacts("candidate-3"), {})

    def test_localization_can_render_before_publication_artifacts_exist(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp:
            service = TransferService(settings(Path(temp)))
            service.initialize()
            service.ingest(candidate(4))
            service.store.update_candidate("candidate-4", state="approved")

            result = service.localize("candidate-4", dry_run=True)

            self.assertTrue(result["dry_run"])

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
                "protocol": "parallel-semantic-m3-v3-32cue-recoverable",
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
                creator_id="",
                stage_callback=None,
            ):
                observed.update(
                    {
                        "source_url": source_url,
                        "workdir": workdir,
                        "dry_run": dry_run,
                        "prepared_subtitle": prepared_subtitle,
                        "prepared_background": prepared_background,
                        "creator_id": creator_id,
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
                "parallel-semantic-m3-v3-32cue-recoverable",
            )

    def test_native_chinese_audio_reviews_official_subtitles_before_render(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            service = TransferService(settings(root))
            service.initialize()
            service.ingest(candidate(23))
            service.prepare("candidate-23")
            service.approve("candidate-23")
            source_video = root / "native-chinese.mp4"
            source_subtitle = root / "native-chinese.srt"
            reviewed_subtitle = root / "reviewed-chinese.srt"
            final_video = root / "native-chinese-final.mp4"
            source_video.write_bytes(b"native chinese audio")
            source_subtitle.write_text(
                "1\n00:00:00,000 --> 00:00:01,000\n原生中文字幕。\n",
                encoding="utf-8",
            )
            reviewed_subtitle.write_text(
                "1\n00:00:00,000 --> 00:00:01,000\n全文审校中文字幕。\n",
                encoding="utf-8",
            )
            final_video.write_bytes(b"rendered native localization")
            service.store.update_candidate(
                "candidate-23",
                metadata={
                    "native_localization": {
                        "audio_language": "zh-CN",
                        "subtitle_language": "zh-Hans",
                        "evidence": "user_verified",
                    }
                },
            )

            observed = {}

            def translate(candidate_id, *, reference_language):
                observed["translation"] = (
                    candidate_id,
                    reference_language,
                )
                return {
                    "translated_subtitle": str(reviewed_subtitle),
                    "generated": True,
                    "source": (
                        "minimax_full_context_from_english_"
                        "official_comparison"
                    ),
                    "target_locale": "zh_cn",
                }

            def must_not_run(*_args, **_kwargs):
                raise AssertionError("native Chinese audio must bypass dubbing")

            service._translate_subtitles_once = translate
            service.separate_audio = must_not_run
            service.krillin.run = must_not_run

            def run_native(*_args, prepared_subtitle=None, **_kwargs):
                observed["prepared_subtitle"] = prepared_subtitle
                return {
                    "ok": True,
                    "dry_run": False,
                    "localization_mode": "native_target",
                    "artifacts": {
                        "native_audio_video": str(source_video),
                        "native_target_subtitle": str(reviewed_subtitle),
                        "target_subtitle": str(reviewed_subtitle),
                        "final_video": str(final_video),
                    },
                }

            service.krillin.run_native_localization = run_native

            result = service.localize("candidate-23", dry_run=False)
            quality = service.quality_gate("candidate-23")

            self.assertEqual(result["localization_mode"], "native_target")
            self.assertEqual(
                observed["translation"],
                ("candidate-23", "zh-Hans"),
            )
            self.assertEqual(
                observed["prepared_subtitle"], reviewed_subtitle
            )
            self.assertEqual(
                result["subtitle_stage"]["source"],
                "minimax_full_context_from_english_official_comparison",
            )
            self.assertTrue(result["subtitle_stage"]["generated"])
            self.assertFalse(result["audio_separation_stage"]["planned"])
            self.assertEqual(
                quality["required_artifacts"],
                [
                    "cover",
                    "description",
                    "native_audio_video",
                    "native_target_subtitle",
                    "final_video",
                ],
            )

    def test_localization_route_distinguishes_official_subtitles_from_automatic_captions(
        self,
    ) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        service = TransferService(settings(Path(temp.name)))
        captions = {
            "zh-Hans": [{"ext": "srt", "name": "Chinese (Simplified)"}]
        }
        chinese_audio = {
            "formats": [
                {
                    "format_id": "video-1080",
                    "vcodec": "avc1.640028",
                    "acodec": "none",
                    "ext": "mp4",
                    "height": 1080,
                },
                {
                    "format_id": "audio-en",
                    "vcodec": "none",
                    "acodec": "opus",
                    "language": "en-US",
                    "abr": 128,
                },
                {
                    "format_id": "audio-zh",
                    "vcodec": "none",
                    "acodec": "opus",
                    "language": "zh-CN",
                    "abr": 96,
                },
            ],
            "subtitles": captions,
        }
        automatic_captions_with_chinese_audio = {
            "formats": chinese_audio["formats"],
            "automatic_captions": captions,
        }
        official_captions_without_chinese_audio = {
            "formats": chinese_audio["formats"][:2],
            "subtitles": captions,
        }
        no_chinese_assets = {
            "formats": chinese_audio["formats"][:2],
            "automatic_captions": captions,
        }

        native_official = service.krillin.localization_route_from_info(
            chinese_audio
        )
        native_asr = service.krillin.localization_route_from_info(
            automatic_captions_with_chinese_audio
        )
        official_dubbing = service.krillin.localization_route_from_info(
            official_captions_without_chinese_audio
        )
        generated = service.krillin.localization_route_from_info(
            no_chinese_assets
        )

        self.assertEqual(native_official["mode"], "native_audio_official_subtitle")
        self.assertEqual(native_official["audio_format_id"], "audio-zh")
        self.assertEqual(native_official["subtitle_language"], "zh-Hans")
        self.assertEqual(native_asr["mode"], "native_audio_asr_subtitle")
        self.assertNotIn("subtitle_language", native_asr)
        self.assertEqual(
            native_asr["ignored_automatic_subtitle_language"], "zh-Hans"
        )
        self.assertEqual(official_dubbing["mode"], "official_subtitle_dubbing")
        self.assertEqual(official_dubbing["subtitle_language"], "zh-Hans")
        self.assertEqual(generated["mode"], "generated_localization")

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
            add_valid_voxcpm_evidence(
                service,
                "candidate-21",
                Path(temp),
            )
            service.quality_gate("candidate-21")

            def should_not_rerun(*_args, **_kwargs):
                raise AssertionError("expensive localization must be resumed")

            service.localize = should_not_rerun
            result = service.run_production(
                "candidate-21", execute_publish=False
            )

            self.assertTrue(result["localization"]["cached"])
            self.assertTrue(result["quality_gate"]["cached"])

    def test_production_resumes_localization_when_only_cover_is_incomplete(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp:
            service = TransferService(settings(Path(temp)))
            service.initialize()
            service.ingest(candidate(27))
            service.store.update_candidate("candidate-27", state="approved")
            for kind, content in {
                "minimax_contextual_subtitle": b"subtitle",
                "background_audio": b"background",
                "tts_audio": b"speech",
                "final_video": b"video",
            }.items():
                path = Path(temp) / f"{kind}.bin"
                path.write_bytes(content)
                service.store.save_artifact("candidate-27", kind, path)
            add_valid_voxcpm_evidence(
                service,
                "candidate-27",
                Path(temp),
            )

            def should_not_rerun(*_args, **_kwargs):
                raise AssertionError("completed localization must be resumed")

            service.localize = should_not_rerun
            service.enrich_candidate = lambda *_args, **_kwargs: {
                "chinese_title": "cached title"
            }
            service.prepare = lambda *_args, **_kwargs: {"cover": "prepared"}
            service.quality_gate = lambda *_args, **_kwargs: {"ok": True}

            result = service.run_production(
                "candidate-27", execute_publish=False
            )

            self.assertTrue(result["localization"]["cached"])
            self.assertEqual(
                result["localization"]["cache_reason"],
                "validated localization artifacts matched",
            )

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
            add_valid_voxcpm_evidence(
                service,
                "candidate-22",
                Path(temp),
            )
            service.quality_gate("candidate-22")

            def duplicate_gate_must_not_run(*_args, **_kwargs):
                raise AssertionError("production repeated selection-time dedupe")

            service.check_candidate_duplicate = duplicate_gate_must_not_run
            result = service.run_production(
                "candidate-22", execute_publish=False
            )

            self.assertTrue(result["quality_gate"]["cached"])

    def test_production_generates_title_cover_and_description_after_render_before_quality(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp:
            configured = Settings(
                **{**settings(Path(temp)).__dict__, "unattended_mode": True}
            )
            service = TransferService(configured)
            service.initialize()
            service.ingest(candidate(24))
            allow_unattended_dedupe(service, "candidate-24")
            order: list[str] = []

            def localize(*_args, **_kwargs):
                order.append("render")
                service.store.update_candidate("candidate-24", state="approved")
                return {"ok": True, "dry_run": False, "artifacts": {}}

            def enrich(*_args, **_kwargs):
                order.append("title")
                current = service.store.get_candidate("candidate-24")
                metadata = dict(current.get("metadata") or {})
                metadata["intelligence"] = {
                    "protocol": "full-source-subtitle-intelligence-v4-guan-click-title-tournament",
                    "chinese_title": "会让观众点进去的标题",
                    "intro": "完整简介",
                }
                service.store.update_candidate(
                    "candidate-24", metadata=metadata
                )
                return metadata["intelligence"]

            def prepare(*_args, **_kwargs):
                order.extend(["cover", "description"])
                service.store.update_candidate("candidate-24", state="approved")
                return {"parallel": True}

            def quality(*_args, **_kwargs):
                order.append("quality")
                return {"ok": True}

            service.localize = localize
            service.enrich_candidate = enrich
            service.prepare = prepare
            service.quality_gate = quality

            result = service.run_production(
                "candidate-24", execute_publish=False
            )

            self.assertEqual(
                order,
                ["render", "title", "cover", "description", "quality"],
            )
            self.assertEqual(
                result["postproduction"]["intelligence"]["chinese_title"],
                "会让观众点进去的标题",
            )

    def test_rediscovery_does_not_regress_a_published_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            service = TransferService(settings(Path(temp)))
            service.initialize()
            original = candidate(25)
            service.ingest(original)
            service.store.update_candidate(
                original.id,
                state="published",
                metadata={
                    "bilibili_bvid": "BV1234567890",
                    "bilibili_published_at": datetime.now(
                        timezone.utc
                    ).isoformat(),
                },
            )

            service.store.upsert_candidate(candidate(25))
            service.predict_candidate(original.id)
            rediscovered = service.store.get_candidate(original.id)

            self.assertEqual(rediscovered["state"], "published")
            self.assertEqual(
                rediscovered["metadata"]["bilibili_bvid"],
                "BV1234567890",
            )

    def test_campaign_selects_unique_authorized_followed_videos_and_resumes(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp:
            configured = Settings(
                **{
                    **settings(Path(temp)).__dict__,
                    "unattended_mode": True,
                    "publish_enabled": True,
                }
            )
            service = TransferService(configured)
            service.initialize()
            creator = service.add_creator(
                "Authorized Creator",
                "https://www.youtube.com/@authorized/videos",
                "UC-authorized",
                ["science"],
                "authorized",
                "contract://creator",
            )
            selected = []
            for index in (26, 27):
                item = candidate(index)
                item.creator_id = creator["id"]
                item.creator_name = creator["name"]
                service.ingest(item)
                allow_unattended_dedupe(service, item.id)

            selection_batches = []
            selection_seeds = []

            def selection_batch(**_kwargs):
                selection_seeds.append(_kwargs.get("seed"))
                available = [
                    service.store.get_candidate(candidate_id)
                    for candidate_id in ("candidate-26", "candidate-27")
                    if service.store.get_candidate(candidate_id)["state"]
                    != "published"
                ]
                current = available[0]
                batch_id = f"batch-{len(selection_batches) + 1}"
                selection_batches.append(batch_id)
                return {
                    "id": batch_id,
                    "status": "ready_for_production",
                    "selected_candidate_id": current["id"],
                    "payload": {
                        "ranking": [
                            {
                                "candidate_id": current["id"],
                                "total_score": 75,
                            }
                        ]
                    },
                }

            service.create_topic_selection_batch = selection_batch

            def production(candidate_id, **_kwargs):
                selected.append(candidate_id)
                bvid = f"BV{len(selected):010d}"
                current = service.store.get_candidate(candidate_id)
                metadata = dict(current.get("metadata") or {})
                metadata.update(
                    {
                        "bilibili_bvid": bvid,
                        "bilibili_published_at": datetime.now(
                            timezone.utc
                        ).isoformat(),
                    }
                )
                service.store.update_candidate(
                    candidate_id, state="published", metadata=metadata
                )
                return {
                    "candidate_id": candidate_id,
                    "published": True,
                    "publication": {"bvid": bvid},
                }

            service.run_production = production
            result = service.run_production_campaign(
                "campaign-test", target_count=2
            )
            resumed = service.run_production_campaign(
                "campaign-test", target_count=2
            )

            self.assertEqual(result["published_count"], 2)
            self.assertEqual(len(set(selected)), 2)
            self.assertEqual(len(selection_batches), 2)
            self.assertEqual(
                selection_seeds,
                [
                    "production-campaign-selection-v1:campaign-test:round:1",
                    "production-campaign-selection-v1:campaign-test:round:2",
                ],
            )
            self.assertEqual(resumed["published_count"], 2)
            self.assertTrue(resumed["resumed"])

    def test_campaign_rejects_no_dialogue_source_and_replaces_it(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            configured = Settings(
                **{
                    **settings(Path(temp)).__dict__,
                    "unattended_mode": True,
                    "publish_enabled": True,
                }
            )
            service = TransferService(configured)
            service.initialize()
            creator = service.add_creator(
                "Authorized Creator",
                "https://www.youtube.com/@authorized/videos",
                "UC-authorized",
                ["science"],
                "authorized",
                "contract://creator",
            )
            for index in (26, 27):
                item = candidate(index)
                item.creator_id = creator["id"]
                item.creator_name = creator["name"]
                service.ingest(item)
                allow_unattended_dedupe(service, item.id)

            selection_seeds = []

            def selection_batch(**_kwargs):
                selection_seeds.append(_kwargs.get("seed"))
                available = [
                    service.store.get_candidate(candidate_id)
                    for candidate_id in ("candidate-26", "candidate-27")
                    if service.store.get_candidate(candidate_id)["state"]
                    not in {"published", "rejected"}
                ]
                current = available[0]
                return {
                    "id": f"batch-{current['id']}",
                    "status": "ready_for_production",
                    "selected_candidate_id": current["id"],
                    "payload": {
                        "ranking": [
                            {
                                "candidate_id": current["id"],
                                "total_score": 75,
                            }
                        ]
                    },
                }

            service.create_topic_selection_batch = selection_batch
            attempted = []

            def production(candidate_id, **_kwargs):
                attempted.append(candidate_id)
                if candidate_id == "candidate-26":
                    raise SourceNotLocalizableError("no dialogue")
                bvid = "BV1234567890"
                current = service.store.get_candidate(candidate_id)
                metadata = dict(current.get("metadata") or {})
                metadata["bilibili_bvid"] = bvid
                service.store.update_candidate(
                    candidate_id,
                    state="published",
                    metadata=metadata,
                )
                return {
                    "candidate_id": candidate_id,
                    "published": True,
                    "publication": {"bvid": bvid},
                }

            service.run_production = production

            result = service.run_production_campaign(
                "campaign-no-dialogue",
                target_count=1,
            )

            rejected = service.store.get_candidate("candidate-26")
            assert attempted == ["candidate-26", "candidate-27"]
            assert selection_seeds == [
                (
                    "production-campaign-selection-v1:"
                    "campaign-no-dialogue:round:1"
                ),
                (
                    "production-campaign-selection-v1:"
                    "campaign-no-dialogue:round:1:attempt:2"
                ),
            ]
            assert rejected["state"] == "rejected"
            assert (
                rejected["metadata"]["production_campaign"]["status"]
                == "rejected_not_localizable"
            )
            assert result["published_count"] == 1
            assert result["publications"][0]["candidate_id"] == "candidate-27"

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
                    "protocol": "parallel-semantic-m3-v3-32cue-recoverable",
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

    def test_audio_rework_reuses_preserved_inputs_for_published_video(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            service = TransferService(settings(root))
            service.initialize()
            service.ingest(candidate(28))
            service.store.update_candidate("candidate-28", state="published")
            localization = root / "work" / "candidate-28" / "localization"
            localization.mkdir(parents=True)
            subtitle = localization / "target_language_srt.srt"
            subtitle.write_text(
                "1\n00:00:00,000 --> 00:00:01,000\n保留的字幕。\n",
                encoding="utf-8",
            )
            background = (
                localization
                / "audio_separation"
                / "background_preserved.wav"
            )
            background.parent.mkdir()
            background.write_bytes(b"background")
            service.store.save_artifact(
                "candidate-28", "target_subtitle", subtitle
            )
            service.store.save_artifact(
                "candidate-28", "background_audio", background
            )
            service.translate_subtitles_once = lambda *_args, **_kwargs: (
                self.fail("audio rework must not translate again")
            )
            service.separate_audio = lambda *_args, **_kwargs: self.fail(
                "audio rework must not separate audio again"
            )
            service.krillin.resolve_localization_route = (
                lambda *_args, **_kwargs: {
                    "mode": "official_subtitle_dubbing",
                    "subtitle_language": "en",
                }
            )
            observed = {}

            def run(*_args, **kwargs):
                observed.update(kwargs)
                return {"ok": True, "artifacts": {}}

            service.krillin.run = run

            result = service.localize(
                "candidate-28",
                dry_run=False,
                _allow_audio_rework=True,
            )

            self.assertTrue(result["ok"])
            self.assertEqual(observed["prepared_subtitle"], subtitle)
            self.assertEqual(observed["prepared_background"], background)
            self.assertTrue(result["subtitle_stage"]["reused"])
            self.assertTrue(result["audio_separation_stage"]["reused"])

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
