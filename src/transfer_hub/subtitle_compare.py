from __future__ import annotations

from pathlib import Path

from .adapters.audio_cpp import SubtitleCue


def resegment_empty_translations(
    cues: list[SubtitleCue],
    translations: list[dict[str, object]],
) -> tuple[list[dict[str, object]], list[int]]:
    """Redistribute prior translated text across adjacent empty cue slots."""
    cue_by_id = {cue.index: cue for cue in cues}
    ordered_ids = [cue.index for cue in cues]
    text_by_id = {
        int(item["id"]): str(item.get("text") or "").strip()
        for item in translations
    }
    if list(text_by_id) != ordered_ids:
        raise ValueError("translation ids do not match the source cue order")

    resegmented: set[int] = set()
    cursor = 0
    while cursor < len(ordered_ids):
        cue_id = ordered_ids[cursor]
        if text_by_id[cue_id]:
            cursor += 1
            continue
        if cursor == 0:
            raise ValueError("the first translated cue cannot be empty")
        run_end = cursor
        while (
            run_end + 1 < len(ordered_ids)
            and not text_by_id[ordered_ids[run_end + 1]]
        ):
            run_end += 1
        group_ids = ordered_ids[cursor - 1 : run_end + 1]
        combined = text_by_id[group_ids[0]]
        if len(combined) < len(group_ids):
            raise ValueError("not enough translated text to fill empty cue slots")
        durations = [
            max(cue_by_id[item].end_ms - cue_by_id[item].start_ms, 1)
            for item in group_ids
        ]
        pieces = _split_text_by_weights(combined, durations)
        for item, piece in zip(group_ids, pieces, strict=True):
            text_by_id[item] = piece
            resegmented.add(item)
        cursor = run_end + 1

    normalized = [{"id": item, "text": text_by_id[item]} for item in ordered_ids]
    if any(not str(item["text"]).strip() for item in normalized):
        raise ValueError("translated subtitle still contains empty cue text")
    return normalized, sorted(resegmented)


def _split_text_by_weights(text: str, weights: list[int]) -> list[str]:
    if len(weights) == 1:
        return [text.strip()]
    total_weight = sum(weights)
    boundaries = [0]
    for index in range(1, len(weights)):
        remaining = len(weights) - index
        target = round(len(text) * sum(weights[:index]) / total_weight)
        target = max(boundaries[-1] + 1, min(target, len(text) - remaining))
        while (
            target < len(text) - remaining
            and text[target] in "，。！？；：、,.!?;:"
        ):
            target += 1
        boundaries.append(target)
    boundaries.append(len(text))
    return [
        text[boundaries[index] : boundaries[index + 1]].strip()
        for index in range(len(weights))
    ]


def srt_timestamp(milliseconds: int) -> str:
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def write_translated_srt(
    cues: list[SubtitleCue],
    translations: list[dict[str, object]],
    output: Path,
) -> Path:
    translated = {int(item["id"]): str(item["text"]).strip() for item in translations}
    blocks = []
    for cue in cues:
        blocks.append(
            "\n".join(
                [
                    str(cue.index),
                    f"{srt_timestamp(cue.start_ms)} --> {srt_timestamp(cue.end_ms)}",
                    translated[cue.index],
                ]
            )
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    return output


def align_by_largest_overlap(
    source: list[SubtitleCue], comparison: list[SubtitleCue]
) -> dict[int, list[str]]:
    aligned: dict[int, list[str]] = {cue.index: [] for cue in source}
    for other in comparison:
        best: SubtitleCue | None = None
        best_overlap = 0
        for cue in source:
            overlap = max(
                0, min(cue.end_ms, other.end_ms) - max(cue.start_ms, other.start_ms)
            )
            if overlap > best_overlap:
                best, best_overlap = cue, overlap
        if best is not None:
            aligned[best.index].append(other.text)
    return aligned


def write_comparison_markdown(
    source: list[SubtitleCue],
    official: list[SubtitleCue],
    translations: list[dict[str, object]],
    output: Path,
    *,
    title: str = "字幕对比",
) -> Path:
    official_by_source = align_by_largest_overlap(source, official)
    translated = {int(item["id"]): str(item["text"]).strip() for item in translations}

    def cell(value: str) -> str:
        return value.replace("|", r"\|").replace("\r", " ").replace("\n", "<br>")

    lines = [
        f"# 《{title}》字幕对比",
        "",
        "| 时间 | 英文原文 | YouTube 官方 zh | MiniMax-M3 全文上下文译稿 |",
        "|---|---|---|---|",
    ]
    for cue in source:
        time_range = (
            f"{srt_timestamp(cue.start_ms)[:-4]}–"
            f"{srt_timestamp(cue.end_ms)[:-4]}"
        )
        official_text = " ".join(official_by_source.get(cue.index) or [])
        lines.append(
            f"| {time_range} | {cell(cue.text)} | {cell(official_text)} | "
            f"{cell(translated[cue.index])} |"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output
