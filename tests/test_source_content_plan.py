from transfer_hub.dubbing import (
    DubbingUtterance,
    SourceAudioAnalysis,
    SourceTurn,
    build_source_content_plan,
)


def _utterance(start_ms: int, end_ms: int) -> DubbingUtterance:
    return DubbingUtterance(
        utterance_id="utt-00001",
        cue_ids=(1,),
        speaker_id="speaker_2",
        role="host",
        spoken_text="需要本地化的对白。",
        subtitle_text="需要本地化的对白。",
        original_start_ms=start_ms,
        original_end_ms=end_ms,
        elastic_start_ms=start_ms,
        elastic_end_ms=end_ms,
        emotion="neutral",
        speech_rate=1.0,
        energy=0.5,
        relative_pitch=0.0,
        pause_ms=0,
        cloud_voice_id="voice-a",
        local_voice_ref="host.wav",
    )


def test_untranslated_vocal_performance_is_preserved_around_localized_dialogue() -> None:
    analysis = SourceAudioAnalysis(
        model_versions={"diarization": "sortformer"},
        turns=(
            SourceTurn("performer", 320, 17_360),
            SourceTurn("narrator", 17_360, 35_600),
            SourceTurn("performer", 36_080, 53_910),
        ),
        audio_sha256="source-audio",
    )

    plan = build_source_content_plan(
        analysis,
        (_utterance(17_360, 35_600),),
        video_duration_ms=53_930,
    )

    assert [
        (item.action, item.start_ms, item.end_ms)
        for item in plan.dispositions
    ] == [
        ("preserve", 320, 17_360),
        ("translate", 17_360, 35_600),
        ("preserve", 36_080, 53_910),
    ]
    assert plan.preserved_duration_ms == 34_870
    assert plan.unassigned_vocal_duration_ms == 0


def test_continuous_narration_has_no_preserved_source_voice() -> None:
    analysis = SourceAudioAnalysis(
        model_versions={"diarization": "sortformer"},
        turns=(
            SourceTurn("narrator", 160, 8_800),
            SourceTurn("narrator", 9_200, 12_400),
            SourceTurn("narrator", 12_560, 18_240),
        ),
        audio_sha256="source-audio",
    )

    plan = build_source_content_plan(
        analysis,
        (_utterance(160, 18_240),),
        video_duration_ms=18_500,
    )

    assert all(
        item.action == "translate" for item in plan.dispositions
    )
    assert plan.preserved_duration_ms == 0
    assert plan.unassigned_vocal_duration_ms == 0
