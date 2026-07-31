from __future__ import annotations

import importlib.util
import wave
from pathlib import Path

import numpy as np
import pytest


GATEWAY_PATH = Path(
    r"D:\LocalToolset\audio\runtime\analysis_gateway.py"
)
SENSEVOICE_WORKER_PATH = Path(
    r"D:\LocalToolset\audio\runtime\sensevoice_worker.py"
)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_gateway():
    return load_module(
        GATEWAY_PATH,
        "local_audio_analysis_gateway",
    )


def write_wav(path: Path, samples: np.ndarray, sample_rate: int = 16_000) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(pcm.tobytes())


def test_normalize_turns_marks_only_real_overlap() -> None:
    gateway = load_gateway()
    turns = gateway.normalize_turns(
        [
            {
                "start_sample": 0,
                "end_sample": 16_000,
                "speaker_id": "SPEAKER_00",
                "confidence": 0.9,
            },
            {
                "start_sample": 12_000,
                "end_sample": 28_000,
                "speaker_id": "SPEAKER_01",
                "confidence": 0.8,
            },
            {
                "start_sample": 30_000,
                "end_sample": 40_000,
                "speaker_id": "SPEAKER_00",
                "confidence": 0.9,
            },
        ],
        sample_rate=16_000,
    )

    assert turns[0]["overlap"] is True
    assert turns[1]["overlap"] is True
    assert turns[2]["overlap"] is False
    assert {turn["speaker_id"] for turn in turns} == {
        "speaker_1",
        "speaker_2",
    }


def test_speaker_saturation_requires_explicit_model_signal() -> None:
    gateway = load_gateway()
    four_speakers = [
        {
            "start_sample": index * 16_000,
            "end_sample": (index + 1) * 16_000,
            "speaker_id": f"SPEAKER_0{index}",
        }
        for index in range(4)
    ]

    assert gateway.speaker_limit_saturated(four_speakers, {}) is False
    assert gateway.speaker_limit_saturated(
        four_speakers,
        {"speaker_limit_saturated": True},
    ) is True


def test_long_diarization_windows_stay_below_sortformer_limit() -> None:
    gateway = load_gateway()
    windows = gateway.diarization_windows(
        21 * 60 * 16_000,
        sample_rate=16_000,
        window_seconds=110,
        overlap_seconds=10,
    )

    assert windows[0] == (0, 110 * 16_000)
    assert windows[1] == (100 * 16_000, 210 * 16_000)
    assert windows[-1][1] == 21 * 60 * 16_000
    assert all(
        (end - start) <= 110 * 16_000 for start, end in windows
    )


def test_long_asr_windows_stay_within_verified_server_capacity() -> None:
    gateway = load_gateway()
    windows = gateway.asr_windows(
        16 * 60 * 16_000,
        sample_rate=16_000,
        window_seconds=60,
        overlap_seconds=4,
    )

    assert windows[0] == (0, 60 * 16_000)
    assert windows[1] == (56 * 16_000, 116 * 16_000)
    assert windows[-1][1] == 16 * 60 * 16_000
    assert all((end - start) <= 60 * 16_000 for start, end in windows)


def test_chunked_asr_merges_overlap_at_midpoint_without_duplicates() -> None:
    gateway = load_gateway()
    transcript, words, metadata = gateway.merge_asr_chunks(
        [
            (
                0,
                60_000,
                "甲乙旧",
                [
                    {"text": "甲", "start_ms": 1_000, "end_ms": 2_000},
                    {"text": "乙", "start_ms": 57_000, "end_ms": 58_000},
                    {"text": "旧", "start_ms": 59_000, "end_ms": 60_000},
                ],
            ),
            (
                56_000,
                116_000,
                "乙新丙",
                [
                    {"text": "乙", "start_ms": 1_000, "end_ms": 2_000},
                    {"text": "新", "start_ms": 3_000, "end_ms": 4_000},
                    {"text": "丙", "start_ms": 10_000, "end_ms": 11_000},
                ],
            ),
        ]
    )

    assert transcript == "甲乙新丙"
    assert [item["text"] for item in words] == ["甲", "乙", "新", "丙"]
    assert words[-1]["start_ms"] == 66_000
    assert metadata["transcription_chunk_count"] == 2


def test_long_transcription_isolates_each_asr_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = load_gateway()
    audio = tmp_path / "long.wav"
    write_wav(audio, np.zeros(120 * 16_000, dtype=np.float32))
    calls: list[str] = []

    def offline(
        chunk_path: Path,
        _workdir: Path,
        *,
        language: str,
    ):
        calls.append(f"{chunk_path.name}:{language}")
        with wave.open(str(chunk_path), "rb") as reader:
            duration_ms = round(
                reader.getnframes() * 1000 / reader.getframerate()
            )
        return "字", [
            {
                "text": "字",
                "start_ms": 100,
                "end_ms": min(200, duration_ms),
                "confidence": 0.0,
            }
        ]

    monkeypatch.setattr(gateway, "_run_asr_offline", offline)
    monkeypatch.setattr(
        gateway,
        "_run_asr",
        lambda *_args, **_kwargs: pytest.fail(
            "long transcription must not reuse the persistent ASR server"
        ),
    )

    _transcript, _words, metadata = gateway._transcribe_audio(
        audio,
        tmp_path,
        language="zh",
    )

    assert len(calls) == 3
    assert metadata["transcription_execution"] == (
        "isolated_subprocess_per_chunk"
    )


def test_short_diarization_sets_graph_capacity_above_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = load_gateway()
    audio = tmp_path / "speech.wav"
    write_wav(audio, np.zeros(25 * 16_000, dtype=np.float32))
    commands: list[list[str]] = []

    monkeypatch.setattr(
        gateway,
        "_run",
        lambda command: commands.append([str(value) for value in command]),
    )
    monkeypatch.setattr(
        gateway,
        "_json_payload",
        lambda _path: ([], {}),
    )

    gateway._run_diarization(audio, tmp_path)

    diarization = next(
        command for command in commands if "sortformer_diar" in command
    )
    option_index = diarization.index("--session-option")
    assert diarization[option_index + 1] == "session_len_sec=120"


def test_chunked_diarization_reconciles_speaker_labels_by_overlap() -> None:
    gateway = load_gateway()
    sample_rate = 100
    chunks = [
        (
            0,
            1_100,
            [
                {
                    "speaker_id": "local_a",
                    "start_sample": 0,
                    "end_sample": 1_080,
                }
            ],
        ),
        (
            1_000,
            2_000,
            [
                {
                    "speaker_id": "permuted_b",
                    "start_sample": 0,
                    "end_sample": 1_000,
                }
            ],
        ),
    ]

    turns, metadata = gateway.merge_diarization_chunks(
        chunks,
        sample_rate=sample_rate,
        speaker_limit=4,
    )

    assert metadata["speaker_limit_saturated"] is False
    assert metadata["diarization_chunk_count"] == 2
    assert {turn["speaker_id"] for turn in turns} == {"speaker_1"}
    assert turns == [
        {
            "speaker_id": "speaker_1",
            "start_sample": 0,
            "end_sample": 2_000,
            "confidence": 0.0,
        }
    ]


def test_chunked_diarization_blocks_fifth_global_speaker() -> None:
    gateway = load_gateway()
    chunks = [
        (
            0,
            100,
            [
                {
                    "speaker_id": f"local_{index}",
                    "start_sample": index * 10,
                    "end_sample": index * 10 + 5,
                }
                for index in range(5)
            ],
        )
    ]

    _turns, metadata = gateway.merge_diarization_chunks(
        chunks,
        sample_rate=100,
        speaker_limit=4,
    )

    assert metadata["speaker_limit_saturated"] is True
    assert metadata["detected_global_speaker_count"] == 5


def test_audio_integrity_detects_tail_silence_and_clipping(
    tmp_path: Path,
) -> None:
    gateway = load_gateway()
    sample_rate = 16_000
    voiced = np.sin(
        2 * np.pi * 220 * np.arange(sample_rate // 2) / sample_rate
    ).astype(np.float32)
    samples = np.concatenate(
        [0.25 * voiced, np.zeros(sample_rate // 5, dtype=np.float32)]
    )
    clean = tmp_path / "clean.wav"
    write_wav(clean, samples)

    metrics = gateway.audio_integrity(clean)
    assert metrics["audio_duration_ms"] == pytest.approx(700, abs=2)
    assert metrics["tail_silence_ms"] >= 190
    assert metrics["clipped"] is False

    clipped = tmp_path / "clipped.wav"
    clipped_samples = samples.copy()
    clipped_samples[:500] = 1.0
    write_wav(clipped, clipped_samples)
    assert gateway.audio_integrity(clipped)["clipped"] is True


def test_allowed_audio_path_cannot_escape_configured_roots(
    tmp_path: Path,
) -> None:
    gateway = load_gateway()
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    audio = allowed / "voice.wav"
    write_wav(audio, np.zeros(160, dtype=np.float32))

    assert gateway.resolve_audio_path(audio, (allowed,)) == audio.resolve()
    with pytest.raises(ValueError, match="allowed roots"):
        gateway.resolve_audio_path(audio, (tmp_path / "elsewhere",))


def test_sensevoice_events_replace_source_when_english_is_present() -> None:
    worker = load_module(
        SENSEVOICE_WORKER_PATH,
        "local_sensevoice_worker",
    )
    event = worker.parse_sensevoice_result(
        {
            "text": (
                "<|en|><|HAPPY|><|Laughter|><|woitn|>"
                "that is incredible"
            ),
            "confidence": 0.94,
        },
        start_ms=120,
        end_ms=640,
    )

    assert event["emotion"] == "happy"
    assert event["events"] == [
        {
            "event_type": "laugh",
            "start_ms": 120,
            "end_ms": 640,
            "contains_english": True,
            "confidence": 0.94,
        }
    ]


def test_event_reinsertion_uses_qwen_word_timestamps_as_english_gate() -> None:
    gateway = load_gateway()
    turns, events = gateway._merge_sensevoice(
        [
            {
                "speaker_id": "speaker_1",
                "start_ms": 0,
                "end_ms": 1000,
            }
        ],
        {
            "turns": [
                {
                    "turn_index": 0,
                    "emotion": "happy",
                    "events": [
                        {
                            "event_type": "laugh",
                            "start_ms": 200,
                            "end_ms": 700,
                            "contains_english": False,
                        }
                    ],
                }
            ]
        },
        [
            {
                "text": "really",
                "start_ms": 300,
                "end_ms": 550,
            }
        ],
    )

    assert turns[0]["events"][0]["contains_english"] is True
    assert events[0]["contains_english"] is True


def test_qwen_asr_receives_its_canonical_chinese_language_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = load_gateway()
    observed = {}
    monkeypatch.setattr(gateway, "_ensure_asr_server", lambda: None)

    def fake_http_json(_url, payload, **_kwargs):
        observed.update(payload)
        return {"text": "\u6d4b\u8bd5", "words": []}

    monkeypatch.setattr(gateway, "_http_json", fake_http_json)

    transcript, words = gateway._run_asr(
        tmp_path / "speech.wav",
        tmp_path,
        language="zh",
    )

    assert observed["language"] == "Chinese"
    assert transcript == "\u6d4b\u8bd5"
    assert words == []


def test_qwen_asr_timeout_releases_the_managed_server(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = load_gateway()
    released = []
    monkeypatch.setattr(gateway, "_ensure_asr_server", lambda: None)
    monkeypatch.setattr(
        gateway,
        "_http_json",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(TimeoutError()),
    )
    monkeypatch.setattr(
        gateway,
        "_release_asr_server",
        lambda: released.append(True),
    )

    with pytest.raises(TimeoutError):
        gateway._run_asr(
            tmp_path / "speech.wav",
            tmp_path,
            language="zh",
        )

    assert released == [True]


def test_offline_asr_aligns_transcript_when_cli_omits_word_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = load_gateway()
    audio = tmp_path / "chunk.wav"
    audio.write_bytes(b"wav")

    def fake_run(command):
        text_path = Path(command[command.index("--text-out") + 1])
        text_path.write_text("black hole", encoding="utf-8")

    monkeypatch.setattr(gateway, "_run", fake_run)
    monkeypatch.setattr(
        gateway,
        "_run_alignment",
        lambda path, *, expected_text, language: [
            {
                "text": expected_text,
                "start_ms": 0,
                "end_ms": 500,
                "confidence": 0.0,
            }
        ],
    )

    transcript, words = gateway._run_asr_offline(
        audio,
        tmp_path,
        language="en",
    )

    assert transcript == "black hole"
    assert words == [
        {
            "text": "black hole",
            "start_ms": 0,
            "end_ms": 500,
            "confidence": 0.0,
        }
    ]


def test_forced_aligner_receives_expected_text_and_returns_words(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = load_gateway()
    observed = {}
    monkeypatch.setattr(gateway, "_ensure_asr_server", lambda: None)

    def fake_http_json(_url, payload, **_kwargs):
        observed.update(payload)
        return {
            "words": [
                {
                    "text": "完整",
                    "start_sample": 1600,
                    "end_sample": 6400,
                }
            ]
        }

    monkeypatch.setattr(gateway, "_http_json", fake_http_json)

    words = gateway._run_alignment(
        tmp_path / "speech.wav",
        expected_text="完整",
        language="zh",
    )

    assert observed == {
        "model": "qwen3-forced-aligner-v2",
        "request": {
            "audio": str(tmp_path / "speech.wav"),
            "text": "完整",
            "language": "Chinese",
        },
    }
    assert words == [
        {
            "text": "完整",
            "start_ms": 100,
            "end_ms": 400,
            "confidence": 0.0,
        }
    ]
