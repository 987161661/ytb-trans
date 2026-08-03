import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor

import pytest

from transfer_hub.adapters.krillinai import (
    KrillinAIAdapter,
    SourceCaptionUnavailableError,
    YouTubeSubtitleBackpressureError,
)
from transfer_hub.config import Settings
from transfer_hub.dubbing.subtitles import SubtitleCue, format_srt, parse_srt


def test_dubbing_semantic_plan_runs_before_gpu_lease_and_runtime_is_released(
    tmp_path,
) -> None:
    adapter = KrillinAIAdapter(
        Settings(
            root=tmp_path,
            database=tmp_path / "db.sqlite",
            work_dir=tmp_path / "work",
            model_path=tmp_path / "model.json",
        )
    )
    events: list[str] = []

    class FakeDubbing:
        def run(self, *_args, **kwargs):
            events.append("plan")
            kwargs["synthesis_resource_acquire"]()
            events.append("synthesize")
            kwargs["synthesis_resource_release"]()
            return {"ok": True}

        def release_runtime(self):
            events.append("release")
            return {"ok": True, "released": True}

    @contextmanager
    def gpu_guard():
        events.append("lease-enter")
        try:
            yield
        finally:
            events.append("lease-exit")

    adapter.voxcpm_dubbing = FakeDubbing()
    result = adapter._run_dubbing_stage(
        tmp_path / "target.srt",
        tmp_path / "source.srt",
        tmp_path / "video.mp4",
        tmp_path / "speech.wav",
        tmp_path,
        background_audio=None,
        creator_id="creator",
        stage_callback=None,
        resource_guard=gpu_guard,
    )

    assert result["ok"] is True
    assert events == [
        "plan",
        "lease-enter",
        "synthesize",
        "release",
        "lease-exit",
    ]


def test_overlapping_dubbing_jobs_release_shared_runtime_only_once(
    tmp_path,
) -> None:
    adapter = KrillinAIAdapter(
        Settings(
            root=tmp_path,
            database=tmp_path / "db.sqlite",
            work_dir=tmp_path / "work",
            model_path=tmp_path / "model.json",
        )
    )
    releases: list[str] = []
    adapter.voxcpm_dubbing = SimpleNamespace(
        release_runtime=lambda: releases.append("release")
    )

    adapter._retain_voxcpm_runtime()
    adapter._retain_voxcpm_runtime()
    adapter._release_voxcpm_runtime()
    assert releases == []
    adapter._release_voxcpm_runtime()
    assert releases == ["release"]


def test_recovery_synthesis_waits_on_the_same_reservation(
    tmp_path, monkeypatch
) -> None:
    adapter = KrillinAIAdapter(
        Settings(
            root=tmp_path,
            database=tmp_path / "db.sqlite",
            work_dir=tmp_path / "work",
            model_path=tmp_path / "model.json",
        )
    )
    events: list[str] = []

    class Busy(RuntimeError):
        retry_after_seconds = 1

    class Reservation:
        attempts = 0

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            events.append("close")

        def acquire_active(self):
            self.attempts += 1
            events.append(f"acquire-{self.attempts}")
            if self.attempts == 1:
                raise Busy("gpu busy")

        def release_to_idle(self):
            events.append("idle")

    reservation = Reservation()

    class FakeDubbing:
        def run(self, *_args, **kwargs):
            kwargs["synthesis_resource_wait"]()
            kwargs["synthesis_resource_release"]()
            return {"ok": True}

        def release_runtime(self):
            events.append("runtime-release")
            return {"ok": True}

    adapter.voxcpm_dubbing = FakeDubbing()
    monkeypatch.setattr(
        "transfer_hub.adapters.krillinai.time.sleep",
        lambda _seconds: events.append("wait"),
    )

    result = adapter._run_dubbing_stage(
        tmp_path / "target.srt",
        tmp_path / "source.srt",
        tmp_path / "video.mp4",
        tmp_path / "speech.wav",
        tmp_path,
        background_audio=None,
        creator_id="creator",
        stage_callback=None,
        resource_guard=lambda: reservation,
    )

    assert result["ok"] is True
    assert events == [
        "acquire-1",
        "wait",
        "acquire-2",
        "idle",
        "runtime-release",
        "close",
    ]


def test_dubbing_gpu_backpressure_is_not_wrapped_or_counted_as_failure(
    tmp_path, monkeypatch
) -> None:
    executable = tmp_path / "krillin.exe"
    executable.write_bytes(b"")
    adapter = KrillinAIAdapter(
        Settings(
            root=tmp_path,
            database=tmp_path / "db.sqlite",
            work_dir=tmp_path / "work",
            model_path=tmp_path / "model.json",
            krillin_executable=executable,
            audio_separator_enabled=True,
        )
    )
    workdir = tmp_path / "candidate" / "localization"
    (workdir / "audio_separation").mkdir(parents=True)
    (workdir / "audio_separation" / "speech_removed.wav").write_bytes(b"wav")
    background = workdir / "background.wav"
    background.write_bytes(b"wav")

    class DeferredGPU(RuntimeError):
        retry_after_seconds = 15

    deferred = DeferredGPU("gpu is busy")
    monkeypatch.setattr(
        adapter,
        "plan",
        lambda *_args: [["subtitle"], ["separate"], ["dubbing"]],
    )
    monkeypatch.setattr(
        adapter,
        "_prepare_contextual_caption",
        lambda *_args: {"ok": True},
    )
    monkeypatch.setattr(
        adapter,
        "_source_subtitle_path",
        lambda *_args: workdir / "source.srt",
    )
    monkeypatch.setattr(
        adapter,
        "_run_dubbing_stage",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(deferred),
    )

    with pytest.raises(DeferredGPU) as raised:
        adapter.run(
            "https://www.youtube.com/watch?v=fixture",
            workdir,
            dry_run=False,
            prepared_subtitle=workdir / "translated.srt",
            prepared_background=background,
        )

    assert raised.value is deferred


def test_yt_dlp_runtime_discovery_is_safe_when_user_scripts_are_inaccessible(
    monkeypatch,
):
    monkeypatch.setattr("transfer_hub.adapters.krillinai.shutil.which", lambda _: None)

    discovered = KrillinAIAdapter._yt_dlp_executable()

    assert discovered is None or Path(discovered).name in {"yt-dlp", "yt-dlp.exe"}


def test_origin_video_format_prefers_h264_mp4_before_generic_fallback():
    formats = KrillinAIAdapter.ORIGIN_VIDEO_FORMAT.split("/")

    assert formats[0].startswith("bv*[vcodec^=avc1][ext=mp4]")
    assert formats[-1] == "b"


def test_collect_artifacts_exposes_tts_audio_contract(tmp_path):
    tts_audio = tmp_path / "tts_final_audio.wav"
    tts_audio.write_bytes(b"wav")

    artifacts = KrillinAIAdapter._collect_artifacts(tmp_path, {})

    assert artifacts["tts_audio"] == str(tts_audio)


def test_every_media_download_inherits_shared_youtube_runtime_args(
    tmp_path, monkeypatch
):
    adapter = KrillinAIAdapter(
        Settings(
            root=tmp_path,
            database=tmp_path / "db.sqlite",
            work_dir=tmp_path / "work",
            model_path=tmp_path / "model.json",
        )
    )
    adapter._yt_dlp_executable = lambda: "yt-dlp"
    commands = []

    def run(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=1, stderr="fixture failure")

    monkeypatch.setattr("transfer_hub.adapters.krillinai.subprocess.run", run)

    with pytest.raises(RuntimeError, match="source video download failed"):
        adapter.ensure_origin_video(
            "https://www.youtube.com/watch?v=fixture",
            tmp_path / "origin",
        )
    with pytest.raises(RuntimeError, match="official subtitle download failed"):
        adapter.download_official_subtitle(
            "https://www.youtube.com/watch?v=fixture",
            "en",
            tmp_path / "subtitle",
            stem="official",
        )

    shared_args = adapter._youtube_args()
    for command in commands:
        start = command.index(shared_args[0])
        assert command[start : start + len(shared_args)] == shared_args


def test_youtube_runtime_retries_transient_http_and_extractor_failures(
    tmp_path,
) -> None:
    adapter = KrillinAIAdapter(
        Settings(
            root=tmp_path,
            database=tmp_path / "db.sqlite",
            work_dir=tmp_path / "work",
            model_path=tmp_path / "model.json",
        )
    )

    arguments = adapter._youtube_args()

    assert arguments[arguments.index("--retries") + 1] == "10"
    assert arguments[arguments.index("--fragment-retries") + 1] == "10"
    assert arguments[arguments.index("--extractor-retries") + 1] == "10"
    retry_sleeps = [
        arguments[index + 1]
        for index, value in enumerate(arguments)
        if value == "--retry-sleep"
    ]
    assert retry_sleeps == [
        "http:exp=1:20",
        "extractor:exp=1:20",
    ]


def test_parallel_origin_video_consumers_share_one_download(
    tmp_path, monkeypatch
):
    adapter = KrillinAIAdapter(
        Settings(
            root=tmp_path,
            database=tmp_path / "db.sqlite",
            work_dir=tmp_path / "work",
            model_path=tmp_path / "model.json",
        )
    )
    workdir = tmp_path / "candidate" / "localization"
    workdir.mkdir(parents=True)
    adapter._yt_dlp_executable = lambda: "yt-dlp"
    calls = []

    def run(command, **_kwargs):
        calls.append(command)
        (workdir / "origin_video.mp4").write_bytes(b"shared source")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr("transfer_hub.adapters.krillinai.subprocess.run", run)

    with ThreadPoolExecutor(max_workers=2) as executor:
        paths = list(
            executor.map(
                lambda _: adapter.ensure_origin_video(
                    "https://www.youtube.com/watch?v=fixture",
                    workdir,
                ),
                range(2),
            )
        )

    assert paths == [
        workdir / "origin_video.mp4",
        workdir / "origin_video.mp4",
    ]
    assert len(calls) == 1


def test_youtube_runtime_uses_source_neutral_metadata(tmp_path, monkeypatch):
    adapter = KrillinAIAdapter(
        Settings(
            root=tmp_path,
            database=tmp_path / "db.sqlite",
            work_dir=tmp_path / "work",
            model_path=tmp_path / "model.json",
            target_language="zh_cn",
        )
    )
    monkeypatch.setattr(
        "transfer_hub.adapters.krillinai.shutil.which",
        lambda name: r"C:\Program Files\nodejs\node.exe"
        if name == "node"
        else None,
    )

    args = adapter._youtube_args()

    assert args[args.index("--js-runtimes") + 1] == (
        r"node:C:\Program Files\nodejs\node.exe"
    )
    assert "lang=" not in args[args.index("--extractor-args") + 1]


def test_source_caption_selection_prefers_native_original_language_track():
    plan = KrillinAIAdapter.source_caption_from_info(
        {
            "language": "ru",
            "target_language": "zh_cn",
            "subtitles": {},
            "automatic_captions": {
                "en": [{}],
                "ru": [{}],
                "ru-orig": [{}],
                "zh-Hans": [{}],
            },
        }
    )

    assert plan["source_language"] == "ru"
    assert plan["caption_language"] == "ru-orig"
    assert plan["caption_kind"] == "automatic"


def test_source_caption_selection_prefers_native_official_over_automatic():
    plan = KrillinAIAdapter.source_caption_from_info(
        {
            "language": "ja",
            "target_language": "zh_cn",
            "subtitles": {"ja": [{}]},
            "automatic_captions": {"ja-orig": [{}], "en": [{}]},
        }
    )

    assert plan["caption_language"] == "ja"
    assert plan["caption_kind"] == "official"


def test_missing_native_caption_preserves_detected_language_for_asr():
    with pytest.raises(SourceCaptionUnavailableError) as missing:
        KrillinAIAdapter.source_caption_from_info(
            {
                "language": "es",
                "target_language": "zh_cn",
                "subtitles": {},
                "automatic_captions": {},
            }
        )

    assert missing.value.source_language == "es"


def test_source_caption_http_429_is_deferred_without_consuming_retry(
    tmp_path, monkeypatch
):
    adapter = KrillinAIAdapter(
        Settings(
            root=tmp_path,
            database=tmp_path / "db.sqlite",
            work_dir=tmp_path / "work",
            model_path=tmp_path / "model.json",
        )
    )
    adapter._yt_dlp_executable = lambda: "yt-dlp"
    responses = iter(
        [
            SimpleNamespace(
                returncode=0,
                stdout=json.dumps(
                    {
                        "language": "ru",
                        "subtitles": {},
                        "automatic_captions": {"ru-orig": [{}]},
                    }
                ),
                stderr="",
            ),
            SimpleNamespace(
                returncode=1,
                stdout="",
                stderr="HTTP Error 429: Too Many Requests",
            ),
        ]
    )
    monkeypatch.setattr(
        "transfer_hub.adapters.krillinai.subprocess.run",
        lambda *_args, **_kwargs: next(responses),
    )

    with pytest.raises(YouTubeSubtitleBackpressureError) as deferred:
        adapter.download_source_subtitle(
            "https://www.youtube.com/watch?v=fixture",
            tmp_path / "subtitles",
        )

    assert deferred.value.retry_after_seconds == 5 * 60


def test_voxcpm_clips_official_caption_tail_before_freezing_master(
    tmp_path, monkeypatch
):
    adapter = KrillinAIAdapter(
        Settings(
            root=tmp_path,
            database=tmp_path / "db.sqlite",
            work_dir=tmp_path / "work",
                model_path=tmp_path / "model.json",
        )
    )
    workdir = tmp_path / "candidate" / "localization"
    comparison = workdir.parent / "subtitle-comparison"
    comparison.mkdir(parents=True)
    prepared_subtitle = comparison / "minimax_full_context_zh.srt"
    official_source = comparison / "english_official.en.srt"
    prepared_subtitle.write_text(
        format_srt(
            [
                SubtitleCue(1, 0, 900, "正文。"),
                SubtitleCue(2, 900, 1_300, "片尾残留。"),
            ]
        ),
        encoding="utf-8",
    )
    official_source.write_text(
        format_srt(
            [
                SubtitleCue(1, 0, 900, "Body."),
                SubtitleCue(2, 900, 1_300, "Stale caption tail."),
            ]
        ),
        encoding="utf-8",
    )
    origin_video = workdir / "origin_video.mp4"

    def download_origin_video(_source_url, _workdir):
        origin_video.parent.mkdir(parents=True, exist_ok=True)
        origin_video.write_bytes(b"video")
        return origin_video

    monkeypatch.setattr(adapter, "_download_origin_video", download_origin_video)
    monkeypatch.setattr(
        adapter.voxcpm_dubbing.assembler,
        "video_duration_ms",
        lambda _path: 1_000,
    )

    adapter._prepare_contextual_caption(
        "https://www.youtube.com/watch?v=fixture",
        workdir,
        prepared_subtitle,
    )

    frozen = parse_srt(
        (workdir / "target_language_srt.srt").read_text(encoding="utf-8")
    )
    in_media_source = parse_srt(
        (comparison / "english_in_media.en.srt").read_text(encoding="utf-8")
    )
    master = (
        workdir / "chinese_master_script.json"
    ).read_text(encoding="utf-8")

    assert [cue.index for cue in frozen] == [1, 2]
    assert [cue.index for cue in in_media_source] == [1, 2]
    assert in_media_source[-1].end_ms == 1_000
    assert '"cue_count": 2' in master
    assert "片尾残留" in master


def test_voxcpm_clips_only_the_time_that_crosses_media_end():
    cues = [
        SubtitleCue(252, 1_000, 2_000, "Build an in-demand skillset"),
        SubtitleCue(
            253,
            2_000,
            3_000,
            "of our time. The best part? You can try everything Brilliant",
        ),
        SubtitleCue(
            254,
            3_000,
            4_000,
            "has to offer for free for 30 days.",
        ),
        SubtitleCue(255, 3_100, 4_100, "Outside the video."),
    ]

    kept = KrillinAIAdapter._trim_cues_to_media_semantic_boundary(
        cues,
        media_duration_ms=3_100,
    )

    assert [cue.index for cue in kept] == [252, 253, 254]
    assert kept[-1].end_ms == 3_100
    assert kept[-1].text == "has to offer for free for 30 days."


def test_voxcpm_tail_trim_keeps_started_cues_and_clips_the_end() -> None:
    cues = [
        SubtitleCue(41, 90_000, 98_000, "sausage casing. And so this is not"),
        SubtitleCue(42, 95_000, 101_000, "deployed yet, but it is a"),
        SubtitleCue(43, 98_000, 104_000, "concept for a future of surgery"),
        SubtitleCue(44, 101_000, 107_000, "without incisions or pain."),
    ]

    kept = KrillinAIAdapter._trim_cues_to_media_semantic_boundary(
        cues,
        media_duration_ms=104_900,
    )

    assert [cue.index for cue in kept] == [41, 42, 43, 44]
    assert kept[-1].end_ms == 104_900
    assert kept[-1].text == "without incisions or pain."


def test_voxcpm_source_reference_is_reconciled_to_sparse_master_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = KrillinAIAdapter(
        Settings(
            root=tmp_path,
            database=tmp_path / "data.db",
            work_dir=tmp_path / "work",
                model_path=tmp_path / "model.json",
        )
    )
    workdir = tmp_path / "candidate" / "localization"
    comparison = workdir.parent / "subtitle-comparison"
    comparison.mkdir(parents=True)
    prepared_subtitle = comparison / "minimax_full_context_zh.srt"
    source = comparison / "english_spoken_in_media.en.srt"
    prepared_subtitle.write_text(
        format_srt(
            [
                SubtitleCue(1, 0, 900, "第一句。"),
                SubtitleCue(3, 1_800, 2_700, "第三句。"),
            ],
            preserve_indices=True,
        ),
        encoding="utf-8",
    )
    source.write_text(
        format_srt(
            [
                SubtitleCue(1, 0, 900, "First."),
                SubtitleCue(2, 900, 1_800, "Music."),
                SubtitleCue(3, 1_800, 2_700, "Third."),
            ],
            preserve_indices=True,
        ),
        encoding="utf-8",
    )
    origin_video = workdir / "origin_video.mp4"

    def download_origin_video(_source_url, _workdir):
        origin_video.parent.mkdir(parents=True, exist_ok=True)
        origin_video.write_bytes(b"video")
        return origin_video

    monkeypatch.setattr(adapter, "_download_origin_video", download_origin_video)
    monkeypatch.setattr(
        adapter.voxcpm_dubbing.assembler,
        "video_duration_ms",
        lambda _path: 3_000,
    )

    adapter._prepare_contextual_caption(
        "https://www.youtube.com/watch?v=fixture",
        workdir,
        prepared_subtitle,
    )

    reconciled = parse_srt(
        (comparison / "english_in_media.en.srt").read_text(encoding="utf-8")
    )
    frozen = parse_srt(
        (workdir / "target_language_srt.srt").read_text(encoding="utf-8")
    )
    assert [cue.index for cue in reconciled] == [1, 3]
    assert [cue.index for cue in frozen] == [1, 3]


def test_voxcpm_reuses_matching_in_media_subtitle_without_ffprobe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = KrillinAIAdapter(
        Settings(
            root=tmp_path,
            database=tmp_path / "data.db",
            work_dir=tmp_path / "work",
                model_path=tmp_path / "model.json",
        )
    )
    comparison = tmp_path / "candidate" / "subtitle-comparison"
    comparison.mkdir(parents=True)
    source = comparison / "english_official.en.srt"
    prepared = comparison / "english_in_media.en.srt"
    cues = [
        SubtitleCue(1, 0, 1_000, "First."),
        SubtitleCue(2, 1_000, 2_000, "Second."),
    ]
    source.write_text(format_srt(cues, preserve_indices=True), encoding="utf-8")
    prepared.write_text(
        format_srt(cues, preserve_indices=True), encoding="utf-8"
    )
    monkeypatch.setattr(
        adapter,
        "ensure_origin_video",
        lambda *_args, **_kwargs: pytest.fail("matching checkpoint must be reused"),
    )

    result = adapter.prepare_in_media_source_subtitle(
        "https://www.youtube.com/watch?v=fixture",
        comparison,
        source,
    )

    assert result == prepared
