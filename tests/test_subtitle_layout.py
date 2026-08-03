from transfer_hub.dubbing.subtitles import (
    is_display_only_annotation,
    is_non_substantive_dialogue,
    normalize_srt_layout,
    parse_srt,
    reconcile_spoken_cues,
    subtitle_overlap_count,
)
from transfer_hub.dubbing.contracts import SourceAudioAnalysis, SourceTurn


ROLLING_CAPTIONS = """\
1
00:00:00,160 --> 00:00:05,359
对于初学者来说，使用人工智能在线赚钱最轻松的方法是什么

2
00:00:02,639 --> 00:00:07,200
？这是

3
00:00:05,359 --> 00:00:09,599
我被问到最多的问题之一
"""

SEMANTIC_ROLLING_CAPTIONS = ROLLING_CAPTIONS + """\

4
00:00:07,200 --> 00:00:11,599
。说实话，谁不想

5
00:00:09,599 --> 00:00:13,280
用最小的努力赚到丰厚的收入，或者

6
00:00:11,599 --> 00:00:15,200
拥有

7
00:00:13,280 --> 00:00:16,960
在世界任何地方工作的自由呢？我

8
00:00:15,200 --> 00:00:20,000
以前也做过类似的视频。
"""


def test_normalize_srt_layout_removes_rolling_caption_overlap_without_text_loss():
    original = parse_srt(ROLLING_CAPTIONS)
    normalized = parse_srt(normalize_srt_layout(ROLLING_CAPTIONS))

    assert subtitle_overlap_count(original) == 2
    assert subtitle_overlap_count(normalized) == 0
    assert "".join(cue.text for cue in normalized).replace(" ", "") == "".join(
        cue.text for cue in original
    ).replace(" ", "")
    assert all(
        current.end_ms < following.start_ms
        for current, following in zip(normalized, normalized[1:], strict=False)
    )
    assert normalized[0].start_ms == 160
    assert normalized[-1].end_ms == 9599


def test_normalize_srt_layout_resegments_semantic_fragments_at_punctuation():
    original = parse_srt(SEMANTIC_ROLLING_CAPTIONS)
    normalized = parse_srt(normalize_srt_layout(SEMANTIC_ROLLING_CAPTIONS))
    texts = [cue.text for cue in normalized]

    assert "".join(texts).replace(" ", "") == "".join(
        cue.text for cue in original
    ).replace(" ", "")
    assert "这是我被问到最多的问题之一。" in texts
    assert "或者拥有在世界任何地方工作的自由呢？" in texts
    assert "我以前也做过类似的视频。" in texts
    assert all(not text.startswith(("。", "！", "？", "，")) for text in texts)
    assert all(
        not text.endswith(("或者", "因为", "而且", "然后"))
        for text in texts
    )
    assert all(len(text.replace(" ", "")) <= 28 for text in texts)
    assert subtitle_overlap_count(normalized) == 0


def test_normalize_srt_layout_balances_a_short_tail_after_a_hard_wrap():
    source = """\
1
00:00:00,000 --> 00:00:08,000
这是一个没有中间标点而且长度刚好会在接近句尾的位置触发硬切分最终选择了。
"""

    normalized = parse_srt(normalize_srt_layout(source))

    assert len(normalized) == 2
    assert all(len(cue.text) >= 8 for cue in normalized)
    assert all(len(cue.text) <= 28 for cue in normalized)
    assert "".join(cue.text for cue in normalized) == parse_srt(source)[0].text


def test_normalize_srt_layout_keeps_non_speech_events_atomic():
    source = """\
1
00:00:00,000 --> 00:00:04,000
结尾说明

2
00:00:05,000 --> 00:00:06,000
[音乐]

3
00:00:07,000 --> 00:00:08,000
[音乐]

4
00:00:09,000 --> 00:00:09,200
你
"""

    normalized = parse_srt(normalize_srt_layout(source))

    assert [cue.text for cue in normalized] == [
        "结尾说明",
        "[音乐]",
        "[音乐]",
        "你",
    ]


def test_reconcile_spoken_cues_audits_events_and_orphan_tail_caption():
    cues = parse_srt(
        """\
1
00:00:00,000 --> 00:00:01,000
完整讲话。

2
00:00:02,000 --> 00:00:03,000
[音乐]

3
00:00:04,799 --> 00:00:06,880
你
"""
    )
    analysis = SourceAudioAnalysis(
        model_versions={},
        turns=(SourceTurn("speaker_1", 0, 1_000),),
    )

    spoken, audit = reconcile_spoken_cues(
        cues,
        analysis,
        video_duration_ms=5_001,
        max_speaker_gap_ms=3_000,
    )

    assert [cue.text for cue in spoken] == ["完整讲话。"]
    assert [item.mode for item in audit] == [
        "non_speech_event",
        "orphan_tail_caption",
    ]


def test_reconcile_spoken_cues_excludes_annotation_split_across_rolling_cues():
    cues = parse_srt(
        """\
1
00:00:00,000 --> 00:00:01,000
正常台词。

2
00:00:01,000 --> 00:00:02,000
[佩图尼亚在哼歌

3
00:00:02,000 --> 00:00:03,000
/“唱歌”]
"""
    )
    analysis = SourceAudioAnalysis(
        model_versions={},
        turns=(SourceTurn("speaker_1", 0, 3_000),),
    )

    spoken, audit = reconcile_spoken_cues(
        cues,
        analysis,
        video_duration_ms=3_000,
        max_speaker_gap_ms=3_000,
    )

    assert [cue.text for cue in spoken] == ["正常台词。"]
    assert [item.cue_id for item in audit] == [2, 3]
    assert all(item.mode == "non_speech_event" for item in audit)


def test_display_only_annotation_accepts_sound_events_without_taxonomy() -> None:
    assert is_display_only_annotation("[机械声][弹珠碰撞声]") is True
    assert is_display_only_annotation("[弹珠滚动]") is True
    assert is_display_only_annotation("（阴森的音乐）") is True
    assert is_display_only_annotation("(欢快的电子打击乐)") is True
    assert (
        is_display_only_annotation(
            "// 字幕翻译：Wintergatan Writers。欢迎加入 Discord。 //"
        )
        is True
    )
    assert (
        is_display_only_annotation(
            "// 字幕翻译：Wintergatan Writers。欢迎加入 Discord。 //",
            include_slash_wrapped=False,
        )
        is False
    )
    assert is_display_only_annotation("括号外的正常对白") is False


def test_lone_short_interjection_among_music_is_non_substantive() -> None:
    cues = parse_srt(
        "1\n00:00:00,000 --> 00:00:02,000\nHello [Music]\n\n"
        "2\n00:00:03,000 --> 00:00:05,000\n[Music]\n"
    )

    assert is_non_substantive_dialogue(cues) is True
    russian = parse_srt(
        "1\n00:00:00,000 --> 00:00:02,000\nПривет [Музыка]\n\n"
        "2\n00:00:03,000 --> 00:00:05,000\n[Музыка]\n"
    )
    assert is_non_substantive_dialogue(russian) is True


def test_reconcile_spoken_cues_removes_display_only_speaker_label():
    cues = parse_srt(
        """\
1
00:00:00,000 --> 00:00:04,000
平奇：“年轻的绝地武士们，今天你们要面对一场挑战。”
"""
    )
    analysis = SourceAudioAnalysis(
        model_versions={},
        turns=(
            SourceTurn("speaker_1", 0, 500),
            SourceTurn("speaker_2", 500, 4_000),
        ),
    )

    spoken, audit = reconcile_spoken_cues(
        cues,
        analysis,
        video_duration_ms=4_000,
        max_speaker_gap_ms=3_000,
    )

    assert [cue.text for cue in spoken] == [
        "“年轻的绝地武士们，今天你们要面对一场挑战。”"
    ]
    assert spoken[0].start_ms == 500
    assert [item.mode for item in audit] == [
        "display_only_speaker_label"
    ]
    assert audit[0].ownership_start_ms == 500
