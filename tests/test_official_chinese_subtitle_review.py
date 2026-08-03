from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import pytest

from transfer_hub import service as service_module
from transfer_hub.config import Settings
from transfer_hub.models import Candidate, LicenseStatus
from transfer_hub.service import TransferService


def _settings(root: Path) -> Settings:
    return Settings(
        root=root,
        database=root / "data.db",
        work_dir=root / "work",
        model_path=root / "model.json",
        minimax_api_key="synthetic-test-key",
    )


def _approved_service(root: Path) -> TransferService:
    service = TransferService(_settings(root))
    service.initialize()
    service.ingest(
        Candidate(
            id="candidate-official-zh",
            source_id="source-official-zh",
            source_url="https://youtube.test/official-zh",
            creator_id="creator-1",
            creator_name="Creator",
            title="Official Chinese subtitle review",
            topic="science",
            published_at=datetime.now(timezone.utc).isoformat(),
            duration_seconds=120,
            license_status=LicenseStatus.AUTHORIZED,
            authorization_ref="contract://test",
        )
    )
    service.store.update_candidate(
        "candidate-official-zh",
        state="approved",
        metadata={
            "native_localization": {
                "subtitle_language": "zh-TW",
            }
        },
    )
    service.krillin.prepare_in_media_source_subtitle = (
        lambda _source_url, _comparison_dir, source_path: source_path
    )
    return service


def _write_srt(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"1\n00:00:00,000 --> 00:00:02,000\n{text}\n",
        encoding="utf-8",
    )
    return path


def _install_semantic_translation(
    service: TransferService,
    review: Callable,
) -> None:
    def plan(cues, *, target_locale):
        service.minimax.last_translation_generation_calls = 1
        return {
            "summary": "Full transcript summary.",
            "terminology": [],
            "speaker_tone": "Clear science narration.",
            "style_rules": ["Use natural concise Chinese."],
            "semantic_sections": [
                {
                    "start_id": cues[0]["id"],
                    "end_id": cues[-1]["id"],
                    "summary": "Complete fixture section.",
                }
            ],
            "semantic_sentences": [
                {"start_id": cue["id"], "end_id": cue["id"]}
                for cue in cues
            ],
        }

    def batch(
        core_cues,
        *,
        context_before,
        context_after,
        global_plan,
        target_locale,
    ):
        return review(core_cues, target_locale=target_locale)

    service.minimax.plan_subtitle_translation_fast = plan
    service.minimax.translate_subtitle_batch = batch


def test_official_chinese_is_reference_input_to_minimax_full_context_review(
    tmp_path: Path,
) -> None:
    service = _approved_service(tmp_path)
    english = _write_srt(tmp_path / "english.srt", "Mathematics is broad.")
    official = _write_srt(tmp_path / "official.zh-TW.srt", "數學非常廣泛。")
    observed: dict = {}

    service.krillin.download_english_subtitle = (
        lambda *_args, **_kwargs: (english, "youtube_official_en")
    )
    service.krillin.download_official_subtitle = (
        lambda *_args, **_kwargs: official
    )

    def review(cues, *, target_locale):
        observed["cues"] = cues
        observed["target_locale"] = target_locale
        service.minimax.last_completion_content = json.dumps(
            {"translations": ["数学非常广泛。"]},
            ensure_ascii=False,
        )
        return [{"id": 1, "text": "数学非常广泛。"}]

    _install_semantic_translation(service, review)

    result = service.translate_subtitles_once("candidate-official-zh")

    assert observed["cues"][0]["text"] == "Mathematics is broad."
    assert all(
        cue["text"] != "數學非常廣泛。" for cue in observed["cues"]
    )
    assert observed["target_locale"] == "zh_cn"
    assert result["generated"] is True
    assert (
        result["source"]
        == "minimax_full_context_from_english_official_comparison"
    )
    assert result["reference_language"] == "zh-TW"
    assert result["official_chinese_subtitle"] == str(official)
    translated = Path(result["translated_subtitle"]).read_text(
        encoding="utf-8"
    )
    assert "数学非常广泛。" in translated
    assert "數學非常廣泛。" not in translated


def test_english_audio_official_chinese_route_uses_generated_minimax_subtitle(
    tmp_path: Path,
) -> None:
    service = _approved_service(tmp_path)
    generated = _write_srt(
        tmp_path / "generated.zh-CN.srt", "数学非常广泛。"
    )
    background = tmp_path / "background.wav"
    background.write_bytes(b"background")
    observed: dict = {}

    service.krillin.resolve_localization_route = lambda *_args, **_kwargs: {
        "mode": "official_subtitle_dubbing",
        "subtitle_language": "zh-TW",
    }

    def translate(candidate_id, *, reference_language):
        observed["translation"] = (candidate_id, reference_language)
        return {
            "translated_subtitle": str(generated),
            "generated": True,
            "source": (
                "minimax_full_context_from_english_official_comparison"
            ),
            "target_locale": "zh_cn",
        }

    service._translate_subtitles_once = translate
    service.separate_audio = lambda _candidate_id: {
        "outputs": {
            "background_preserved": {"path": str(background)},
        }
    }

    def run(
        _source_url,
        _workdir,
        *,
        dry_run,
        prepared_subtitle,
        prepared_background,
        creator_id,
        stage_callback,
    ):
        observed["prepared_subtitle"] = prepared_subtitle
        return {"ok": True, "artifacts": {}}

    service.krillin.run = run

    result = service.localize("candidate-official-zh", dry_run=False)

    assert observed["translation"] == (
        "candidate-official-zh",
        "zh-TW",
    )
    assert observed["prepared_subtitle"] == generated
    assert result["subtitle_stage"]["generated"] is True
    assert (
        result["subtitle_stage"]["source"]
        == "minimax_full_context_from_english_official_comparison"
    )
    assert result["artifacts"]["minimax_contextual_subtitle"] == str(
        generated
    )


def test_native_audio_route_also_reviews_official_chinese_before_render(
    tmp_path: Path,
) -> None:
    service = _approved_service(tmp_path)
    generated = _write_srt(
        tmp_path / "reviewed.zh-CN.srt", "数学非常广泛。"
    )
    final_video = tmp_path / "native-final.mp4"
    final_video.write_bytes(b"video")
    observed: dict = {}
    route = {
        "mode": "native_audio_official_subtitle",
        "subtitle_language": "zh-TW",
        "audio_language": "zh-TW",
    }
    service.krillin.resolve_localization_route = (
        lambda *_args, **_kwargs: route
    )

    def translate(candidate_id, *, reference_language):
        observed["translation"] = (candidate_id, reference_language)
        return {
            "translated_subtitle": str(generated),
            "generated": True,
            "source": (
                "minimax_full_context_from_english_official_comparison"
            ),
            "target_locale": "zh_cn",
        }

    service._translate_subtitles_once = translate

    def run_native(
        _source_url,
        _workdir,
        _route,
        *,
        prepared_subtitle=None,
        dry_run,
        stage_callback,
    ):
        observed["prepared_subtitle"] = prepared_subtitle
        return {
            "ok": True,
            "localization_mode": "native_target",
            "artifacts": {"final_video": str(final_video)},
        }

    service.krillin.run_native_localization = run_native

    result = service.localize("candidate-official-zh", dry_run=False)

    assert observed["translation"] == (
        "candidate-official-zh",
        "zh-TW",
    )
    assert observed["prepared_subtitle"] == generated
    assert result["subtitle_stage"]["generated"] is True
    assert result["artifacts"]["minimax_contextual_subtitle"] == str(
        generated
    )


def test_official_chinese_comparison_hash_is_part_of_translation_checkpoint(
    tmp_path: Path,
) -> None:
    service = _approved_service(tmp_path)
    english = _write_srt(tmp_path / "english.srt", "Mathematics is broad.")
    official = _write_srt(tmp_path / "official.zh-TW.srt", "數學非常廣泛。")
    calls: list[str] = []
    service.krillin.download_english_subtitle = (
        lambda *_args, **_kwargs: (english, "youtube_official_en")
    )
    service.krillin.download_official_subtitle = (
        lambda *_args, **_kwargs: official
    )

    def review(cues, *, target_locale):
        calls.append(cues[0]["text"])
        service.minimax.last_completion_content = json.dumps(
            {"translations": ["数学非常广泛。"]},
            ensure_ascii=False,
        )
        return [{"id": 1, "text": "数学非常广泛。"}]

    _install_semantic_translation(service, review)

    first = service.translate_subtitles_once("candidate-official-zh")
    _write_srt(official, "數學的範圍十分廣泛。")
    second = service.translate_subtitles_once("candidate-official-zh")

    assert calls == ["Mathematics is broad."]
    assert first["input_hash"] != second["input_hash"]
    assert (
        first["official_chinese_sha256"]
        != second["official_chinese_sha256"]
    )
    assert second["cache_hit"] is False
    assert second["batch_cache_hits"] == 1


def _translation_fixture(
    service: TransferService,
    root: Path,
) -> tuple[Path, list[str]]:
    english = _write_srt(root / "english.srt", "Mathematics is broad.")
    official = _write_srt(root / "official.zh-TW.srt", "數學非常廣泛。")
    calls: list[str] = []
    service.krillin.download_english_subtitle = (
        lambda *_args, **_kwargs: (english, "youtube_official_en")
    )
    service.krillin.download_official_subtitle = (
        lambda *_args, **_kwargs: official
    )

    def review(cues, *, target_locale):
        calls.append(target_locale)
        service.minimax.last_completion_content = json.dumps(
            {"translations": ["数学非常广泛。"]},
            ensure_ascii=False,
        )
        return [{"id": 1, "text": "数学非常广泛。"}]

    _install_semantic_translation(service, review)
    return (
        service.settings.work_dir
        / "candidate-official-zh"
        / "subtitle-comparison",
        calls,
    )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda receipt: receipt.update(
            {"protocol": "retired-translation-protocol"}
        ),
        lambda receipt: receipt.pop("english_sha256"),
        lambda receipt: receipt.update({"input_hash": "stale-input"}),
    ],
    ids=("old-protocol", "missing-english-hash", "stale-input-hash"),
)
def test_translation_cache_rejects_receipts_outside_current_policy(
    tmp_path: Path,
    mutate: Callable[[dict], object],
) -> None:
    service = _approved_service(tmp_path)
    workdir, calls = _translation_fixture(service, tmp_path)
    service.translate_subtitles_once("candidate-official-zh")
    receipt_path = workdir / "translation_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    mutate(receipt)
    receipt_path.write_text(
        json.dumps(receipt, ensure_ascii=False),
        encoding="utf-8",
    )

    second = service.translate_subtitles_once("candidate-official-zh")

    assert calls == ["zh_cn"]
    assert second["cache_hit"] is False
    assert second["batch_cache_hits"] == 1


def test_translation_cache_rejects_tampered_translated_srt(
    tmp_path: Path,
) -> None:
    service = _approved_service(tmp_path)
    _, calls = _translation_fixture(service, tmp_path)
    first = service.translate_subtitles_once("candidate-official-zh")
    translated = Path(first["translated_subtitle"])
    _write_srt(translated, "结构合法但已被篡改。")

    second = service.translate_subtitles_once("candidate-official-zh")

    assert calls == ["zh_cn"]
    assert second["cache_hit"] is False
    assert second["batch_cache_hits"] == 1
    assert "数学非常广泛。" in translated.read_text(encoding="utf-8")


def test_failed_parallel_batch_is_regenerated(
    tmp_path: Path,
) -> None:
    service = _approved_service(tmp_path)
    english = _write_srt(tmp_path / "english.srt", "Mathematics is broad.")
    official = _write_srt(tmp_path / "official.zh-TW.srt", "\u53c2\u8003\u5b57\u5e55\u3002")
    calls: list[str] = []
    service.krillin.download_english_subtitle = (
        lambda *_args, **_kwargs: (english, "youtube_official_en")
    )
    service.krillin.download_official_subtitle = (
        lambda *_args, **_kwargs: official
    )

    def review(cues, *, target_locale):
        calls.append(target_locale)
        service.minimax.last_translation_generation_calls = 1
        if len(calls) == 1:
            service.minimax.last_completion_content = '{"translations": ['
            raise RuntimeError("simulated truncated stream")
        service.minimax.last_completion_content = json.dumps(
            {
                "translations": [
                    {"id": 1, "text": "\u6570\u5b66\u975e\u5e38\u5e7f\u6cdb\u3002"}
                ]
            },
            ensure_ascii=False,
        )
        return [
            {"id": 1, "text": "\u6570\u5b66\u975e\u5e38\u5e7f\u6cdb\u3002"}
        ]

    _install_semantic_translation(service, review)

    with pytest.raises(RuntimeError, match="simulated truncated stream"):
        service.translate_subtitles_once("candidate-official-zh")

    result = service.translate_subtitles_once("candidate-official-zh")

    assert calls == ["zh_cn", "zh_cn"]
    assert result["cache_hit"] is False


def test_native_frozen_configuration_and_input_hash_include_subtitle_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _approved_service(tmp_path)
    service.krillin.resolve_localization_route = (
        lambda *_args, **_kwargs: {"mode": "generated_localization"}
    )
    service.krillin.run = lambda *_args, **_kwargs: {
        "ok": True,
        "artifacts": {},
    }
    frozen = service._localization_engine_configuration(
        "native", "native-production"
    )

    assert (
        frozen["subtitle_policy"]
        == "native-source-language-minimax-required"
    )
    assert (
        frozen["subtitle_protocol"]
        == service_module.FULL_CONTEXT_SUBTITLE_PROTOCOL
    )
    assert (
        frozen["semantic_segmentation_version"]
        == "semantic-segmentation-v9-model-boundaries"
    )

    service.localize("candidate-official-zh", dry_run=True)
    first = service.store.latest_stage_receipt(
        "candidate-official-zh", "localize", status="planned"
    )
    monkeypatch.setattr(
        service_module,
        "SUBTITLE_POLICY",
        "native-source-language-minimax-required-v2",
    )
    service.localize("candidate-official-zh", dry_run=True)
    second = service.store.latest_stage_receipt(
        "candidate-official-zh", "localize", status="planned"
    )

    assert first is not None
    assert second is not None
    assert first["input_hash"] != second["input_hash"]
