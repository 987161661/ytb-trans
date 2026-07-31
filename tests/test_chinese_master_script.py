from __future__ import annotations

import json

import pytest

from transfer_hub.dubbing.master_script import (
    CHINESE_MASTER_SCRIPT_PROTOCOL,
    load_chinese_master_script,
    write_chinese_master_script,
)
from transfer_hub.dubbing.contracts import SubtitleCue


def test_chinese_master_script_is_a_frozen_round_trip(tmp_path) -> None:
    cues = [
        SubtitleCue(1, 0, 1_000, "第一句。"),
        SubtitleCue(2, 1_000, 2_500, "第二句保持原意。"),
    ]
    path = tmp_path / "chinese_master_script.json"

    payload = write_chinese_master_script(cues, path)
    loaded = load_chinese_master_script(path)

    assert loaded == cues
    assert payload["protocol"] == CHINESE_MASTER_SCRIPT_PROTOCOL
    assert payload["semantic_rewrite_allowed"] is False
    assert payload["cue_count"] == 2


def test_chinese_master_script_rejects_mutated_cue_text(tmp_path) -> None:
    path = tmp_path / "chinese_master_script.json"
    write_chinese_master_script(
        [SubtitleCue(1, 0, 1_000, "唯一母稿。")],
        path,
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["cues"][0]["text"] = "后续擅自改写。"
    path.write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="content hash"):
        load_chinese_master_script(path)
