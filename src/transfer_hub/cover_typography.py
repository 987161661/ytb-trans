from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from .adapters.minimax import MiniMaxClient, MiniMaxTransientError


PROTOCOL = "minimax-m3-local-typography-v2"
RENDERER_PROTOCOL = "pillow-cover-typography-v1"
HEX_COLOR = re.compile(r"^#[0-9A-Fa-f]{6}$")
FONT_PATHS = {
    "yahei_bold": Path(r"C:\Windows\Fonts\msyhbd.ttc"),
    "simhei": Path(r"C:\Windows\Fonts\simhei.ttf"),
    "kaiti": Path(r"C:\Windows\Fonts\simkai.ttf"),
}
ACCENT_TYPES = {"none", "underline", "offset_echo", "corner_brackets"}
TEXTURE_TYPES = {"none", "chalk", "speckle"}


def primary_title_replacement(
    localization_plan: dict[str, Any],
) -> dict[str, Any]:
    changed: list[dict[str, str]] = []
    for item in localization_plan.get("detected_text") or []:
        if not isinstance(item, dict):
            continue
        source = str(item.get("source") or "").strip()
        chinese = str(item.get("chinese") or "").strip()
        if source and chinese and source.casefold() != chinese.casefold():
            changed.append({"source": source, "chinese": chinese})
    if not changed:
        raise ValueError(
            "local typography cover requires a detected source title replacement"
        )
    selected = max(changed, key=lambda item: (len(item["source"]), len(item["chinese"])))
    return {
        **selected,
        "changed_text_count": len(changed),
        "selection_rule": "longest_changed_source_text",
    }


def typography_design_prompt(
    *,
    candidate: dict[str, Any],
    source_title: str,
    chinese_title: str,
    width: int,
    height: int,
    cover_style_summary: str,
) -> str:
    intelligence = (candidate.get("metadata") or {}).get("intelligence") or {}
    context = {
        "source_video_title": candidate.get("title", ""),
        "localized_video_title": intelligence.get("chinese_title", ""),
        "creator": candidate.get("creator_name", ""),
        "topic": candidate.get("topic", ""),
        "content_summary": intelligence.get("intro", ""),
        "source_cover_title": source_title,
        "cover_title_exact": chinese_title,
        "canvas": {"width": width, "height": height},
        "cover_style_summary_from_minimax_vision": cover_style_summary,
    }
    schema = {
        "title_box": {
            "x0_ratio": "number 0..0.85",
            "y0_ratio": "number 0..0.85",
            "x1_ratio": "number 0.15..1",
            "y1_ratio": "number 0.15..1",
        },
        "selected_id": "integer exactly 1, 2, or 3",
        "selection_reason": "20..300 Chinese characters",
        "variants": [
            {
                "id": "integer exactly 1, 2, or 3",
                "name": "2..16 Chinese characters",
                "title": f"must equal {chinese_title}",
                "font_id": "one of yahei_bold, simhei, kaiti",
                "font_size_px": "integer 48..600",
                "letter_spacing_px": "integer -8..60",
                "center_x_ratio": "number 0.05..0.95",
                "center_y_ratio": "number 0.05..0.95",
                "rotation_deg": "number -4..4",
                "fill": {
                    "type": "solid or vertical_gradient",
                    "colors": "one #RRGGBB for solid; two or three for gradient",
                },
                "stroke": {"width_px": "integer 1..20", "color": "#RRGGBB"},
                "shadow": {
                    "offset_x_px": "integer -30..30",
                    "offset_y_px": "integer -30..30",
                    "blur_px": "integer 0..40",
                    "color": "#RRGGBB",
                    "opacity": "number 0..0.85",
                },
                "glow": {
                    "radius_px": "integer 0..40",
                    "color": "#RRGGBB",
                    "opacity": "number 0..0.8",
                },
                "texture": {
                    "type": "one of none, chalk, speckle",
                    "intensity": "number 0..0.18",
                },
                "accent": {
                    "type": "one of none, underline, offset_echo, corner_brackets",
                    "color": "#RRGGBB",
                    "width_px": "integer 1..40",
                    "offset_px": "integer 4..40",
                },
            }
        ],
    }
    return (
        "你是视频封面字体美术指导。MiniMax视觉模型已经观察了原封面；请依据它的风格"
        "摘要和视频主题，为需要替换的"
        f"主标题“{chinese_title}”设计三套可由本地字体引擎精确执行的方案，然后由你自己"
        "选择其中最适合成片封面的一套。不要让用户选择。\n"
        f"视频与标题上下文：{json.dumps(context, ensure_ascii=False)}。\n"
        "请先准确估计原主标题占据的矩形 title_box，使用相对画布的 0..1 坐标；"
        "本地渲染器会把所选方案限制在此框附近。\n"
        "frontend-design 约束：字体从原封面与视频主题推导，不能退化为无设计的默认白字；"
        "三案的差异幅度由你自主决定；如果同一字体骨架或装饰语言最适合，也可以在多案中"
        "保持一致。缩小到 320x180 仍需读清；不得添加其他文案。\n"
        "可用字体只有：yahei_bold（现代粗壮理性）、simhei（方正硬朗几何）、"
        "kaiti（手写粉笔气质，需描边保证可读）。不得输出其他字体。\n"
        "selected_id 必须由你基于原封面风格、主题关联、文字可读性和缩略图对比度自主决定。"
        "标题 title 必须逐字等于给定中文，不得改写。\n"
        f"只返回严格 JSON，不要 Markdown。Schema：{json.dumps(schema, ensure_ascii=False)}"
    )


def request_typography_plan(
    minimax: MiniMaxClient,
    reference: Path,
    *,
    candidate: dict[str, Any],
    source_title: str,
    chinese_title: str,
    cover_style_summary: str,
) -> tuple[dict[str, Any], str]:
    with Image.open(reference) as image:
        width, height = image.size
    prompt = typography_design_prompt(
        candidate=candidate,
        source_title=source_title,
        chinese_title=chinese_title,
        width=width,
        height=height,
        cover_style_summary=cover_style_summary,
    )
    failures: list[str] = []
    raw_responses: list[str] = []
    transient_retries_remaining = 1
    contract_retries_remaining = 1
    contract_error = ""
    attempt = 0
    while True:
        attempt += 1
        active_prompt = prompt
        if contract_error:
            active_prompt += (
                "\n上次 JSON 已生成，但本地排版引擎无法执行。校验错误是："
                f"{contract_error[:600]}。请保留你的设计判断，只修正违反 Schema 的参数；"
                "现在只返回一个完整 JSON 对象，不要分析过程、Markdown、代码围栏"
                "或任何 JSON 之外的文字。"
            )
        try:
            parsed, raw = minimax.generate_json_candidate(
                system=(
                    "你是视频封面字体美术指导和可执行排版参数设计师。"
                    "只能输出严格 JSON，不得输出 Markdown 或解释。"
                ),
                prompt=active_prompt,
                max_completion_tokens=8192,
                temperature=0.15 if contract_error else 0.45,
                timeout_seconds=300,
            )
            raw_responses.append(raw)
        except MiniMaxTransientError as exc:
            failures.append(f"attempt {attempt}: {type(exc).__name__}: {exc}")
            if transient_retries_remaining:
                transient_retries_remaining -= 1
                continue
            break
        try:
            return validate_typography_plan(parsed, chinese_title), raw
        except (ValueError, TypeError, json.JSONDecodeError, RuntimeError) as exc:
            failures.append(f"attempt {attempt}: {type(exc).__name__}: {exc}")
            if contract_retries_remaining:
                contract_retries_remaining -= 1
                contract_error = f"{type(exc).__name__}: {exc}"
                continue
            break
    raise ValueError(
        "MiniMax typography response failed its compact JSON contract: "
        + "; ".join(failures)
        + f"; response_lengths={[len(item) for item in raw_responses]}"
    )


def validate_typography_plan(
    value: Any, expected_title: str
) -> dict[str, Any]:
    required_root = {"title_box", "selected_id", "selection_reason", "variants"}
    allowed_root = required_root | {"design_context"}
    if (
        not isinstance(value, dict)
        or not required_root.issubset(value)
        or not set(value).issubset(allowed_root)
    ):
        raise ValueError("typography plan has an invalid root schema")
    normalized_context = None
    if "design_context" in value:
        context = value["design_context"]
        if not isinstance(context, dict):
            raise ValueError("design_context must be an object")
        normalized_context = {
            "cover_style": _text(
                context.get("cover_style"), "cover_style", 10, 500
            ),
            "theme_connection": _text(
                context.get("theme_connection"), "theme_connection", 10, 500
            ),
            "thumbnail_rule": _text(
                context.get("thumbnail_rule"), "thumbnail_rule", 10, 500
            ),
        }
    title_box = value["title_box"]
    if not isinstance(title_box, dict):
        raise ValueError("title_box must be an object")
    box = {
        "x0_ratio": _number(title_box.get("x0_ratio"), "x0_ratio", 0, 0.85),
        "y0_ratio": _number(title_box.get("y0_ratio"), "y0_ratio", 0, 0.85),
        "x1_ratio": _number(title_box.get("x1_ratio"), "x1_ratio", 0.15, 1),
        "y1_ratio": _number(title_box.get("y1_ratio"), "y1_ratio", 0.15, 1),
    }
    if box["x1_ratio"] - box["x0_ratio"] < 0.12:
        raise ValueError("title_box is too narrow")
    if box["y1_ratio"] - box["y0_ratio"] < 0.08:
        raise ValueError("title_box is too short")
    variants = value["variants"]
    if not isinstance(variants, list) or len(variants) != 3:
        raise ValueError("variants must contain exactly three items")
    normalized: list[dict[str, Any]] = []
    for expected_id, raw in enumerate(variants, 1):
        normalized.append(
            _validate_variant(raw, expected_id, expected_title)
        )
    selected_id = _number(
        value["selected_id"], "selected_id", 1, 3, integer=True
    )
    result = {
        "protocol": PROTOCOL,
        "title_box": box,
        "selected_id": selected_id,
        "selection_reason": _text(
            value["selection_reason"], "selection_reason", 20, 500
        ),
        "variants": normalized,
    }
    if normalized_context is not None:
        result["design_context"] = normalized_context
    return result


class LocalTypographyRenderer:
    protocol = RENDERER_PROTOCOL

    def __init__(self, font_paths: dict[str, Path] | None = None):
        self.font_paths = dict(font_paths or FONT_PATHS)

    def render(
        self,
        clean_plate: Path,
        output: Path,
        *,
        title: str,
        plan: dict[str, Any],
    ) -> dict[str, Any]:
        if not clean_plate.is_file():
            raise FileNotFoundError(f"clean plate does not exist: {clean_plate}")
        selected_id = int(plan["selected_id"])
        variant = next(
            item for item in plan["variants"] if item["id"] == selected_id
        )
        font_path = self.font_paths.get(variant["font_id"])
        if font_path is None or not font_path.is_file():
            raise FileNotFoundError(
                f"configured Chinese font is unavailable: {font_path}"
            )
        with Image.open(clean_plate) as image:
            clean = image.convert("RGB")
        rendered, details = self._render_image(
            clean, title=title, variant=variant, title_box=plan["title_box"]
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        rendered.save(output, format="PNG", optimize=True)
        return {
            "protocol": self.protocol,
            "output": str(output),
            "title": title,
            "selected_id": selected_id,
            "selected_name": variant["name"],
            "font_id": variant["font_id"],
            "font_path": str(font_path),
            "image": {"width": rendered.width, "height": rendered.height},
            **details,
        }

    def _render_image(
        self,
        clean: Image.Image,
        *,
        title: str,
        variant: dict[str, Any],
        title_box: dict[str, float],
    ) -> tuple[Image.Image, dict[str, Any]]:
        scale = 2
        base = clean.convert("RGBA").resize(
            (clean.width * scale, clean.height * scale),
            Image.Resampling.LANCZOS,
        )
        size = base.size
        center = (
            size[0] * variant["center_x_ratio"],
            size[1] * variant["center_y_ratio"],
        )
        font_size = variant["font_size_px"] * scale
        spacing = variant["letter_spacing_px"] * scale
        font_path = self.font_paths[variant["font_id"]]
        mask, bbox = _text_mask(
            size, font_path, font_size, spacing, center, title
        )
        padding = max(8 * scale, variant["stroke"]["width_px"] * scale)
        safe = (
            max(0, round(size[0] * title_box["x0_ratio"]) - padding),
            max(0, round(size[1] * title_box["y0_ratio"]) - padding),
            min(size[0], round(size[0] * title_box["x1_ratio"]) + padding),
            min(size[1], round(size[1] * title_box["y1_ratio"]) + padding),
        )
        fit = min(
            1.0,
            (safe[2] - safe[0]) / max(1, bbox[2] - bbox[0]),
            (safe[3] - safe[1]) / max(1, bbox[3] - bbox[1]),
        )
        if fit < 1.0:
            font_size = max(1, round(font_size * fit))
            spacing = round(spacing * fit)
            mask, bbox = _text_mask(
                size, font_path, font_size, spacing, center, title
            )
        cluster = Image.new("RGBA", size, (0, 0, 0, 0))
        glow = variant["glow"]
        if glow["radius_px"] and glow["opacity"]:
            glow_mask = mask.filter(
                ImageFilter.GaussianBlur(glow["radius_px"] * scale)
            )
            cluster = Image.alpha_composite(
                cluster,
                _solid_layer(
                    size,
                    glow["color"],
                    _opacity_mask(glow_mask, glow["opacity"]),
                ),
            )
        shadow = variant["shadow"]
        if shadow["opacity"]:
            shadow_mask = _offset_mask(
                mask,
                shadow["offset_x_px"] * scale,
                shadow["offset_y_px"] * scale,
            )
            if shadow["blur_px"]:
                shadow_mask = shadow_mask.filter(
                    ImageFilter.GaussianBlur(shadow["blur_px"] * scale)
                )
            cluster = Image.alpha_composite(
                cluster,
                _solid_layer(
                    size,
                    shadow["color"],
                    _opacity_mask(shadow_mask, shadow["opacity"]),
                ),
            )
        accent = variant["accent"]
        ax0, ay0, ax1, ay1 = bbox
        accent_width = accent["width_px"] * scale
        accent_offset = accent["offset_px"] * scale
        accent_rgba = (*_hex_rgb(accent["color"]), 255)
        if accent["type"] == "offset_echo":
            echo = _offset_mask(mask, accent_offset, accent_offset)
            cluster = Image.alpha_composite(
                cluster,
                _solid_layer(
                    size, accent["color"], _opacity_mask(echo, 0.75)
                ),
            )
        else:
            accent_draw = ImageDraw.Draw(cluster)
            if accent["type"] == "underline":
                y = ay1 + accent_offset
                accent_draw.line(
                    (ax0 - accent_offset, y, ax1 + accent_offset, y),
                    fill=accent_rgba,
                    width=accent_width,
                )
                accent_draw.line(
                    (
                        ax1 + accent_offset,
                        y,
                        ax1 + accent_offset - 24 * scale,
                        y - 12 * scale,
                    ),
                    fill=accent_rgba,
                    width=accent_width,
                )
            elif accent["type"] == "corner_brackets":
                length = max(28 * scale, round((ax1 - ax0) * 0.16))
                left, right = ax0 - accent_offset, ax1 + accent_offset
                top, bottom = ay0 - accent_offset, ay1 + accent_offset
                for points in (
                    ((left + length, top), (left, top), (left, top + length)),
                    ((right - length, top), (right, top), (right, top + length)),
                    ((left, bottom - length), (left, bottom), (left + length, bottom)),
                    ((right, bottom - length), (right, bottom), (right - length, bottom)),
                ):
                    accent_draw.line(
                        points,
                        fill=accent_rgba,
                        width=accent_width,
                        joint="curve",
                    )
        stroke = variant["stroke"]
        stroke_radius = stroke["width_px"] * scale
        stroke_mask = mask.filter(ImageFilter.MaxFilter(stroke_radius * 2 + 1))
        stroke_ring = ImageChops.subtract(stroke_mask, mask)
        cluster = Image.alpha_composite(
            cluster, _solid_layer(size, stroke["color"], stroke_ring)
        )
        fill = variant["fill"]
        if fill["type"] == "solid":
            fill_layer = _solid_layer(size, fill["colors"][0], mask)
        else:
            fill_layer = _gradient(size, fill["colors"]).convert("RGBA")
            fill_layer.putalpha(mask)
        cluster = Image.alpha_composite(cluster, fill_layer)
        texture = variant["texture"]
        if texture["type"] != "none" and texture["intensity"] > 0:
            noise = Image.effect_noise(
                size, 36 if texture["type"] == "chalk" else 70
            )
            threshold = 175 if texture["type"] == "chalk" else 215
            speckles = noise.point(
                lambda value: 255 if value > threshold else 0
            )
            speckles = ImageChops.multiply(speckles, mask)
            cluster = Image.alpha_composite(
                cluster,
                _solid_layer(
                    size,
                    "#FFFFFF",
                    _opacity_mask(speckles, texture["intensity"]),
                ),
            )
        if variant["rotation_deg"]:
            cluster = cluster.rotate(
                variant["rotation_deg"],
                resample=Image.Resampling.BICUBIC,
                center=(round(center[0]), round(center[1])),
            )
        output = Image.alpha_composite(base, cluster).resize(
            clean.size, Image.Resampling.LANCZOS
        )
        return output.convert("RGB"), {
            "requested_font_size_px": variant["font_size_px"],
            "rendered_font_size_px": round(font_size / scale, 2),
            "rendered_bbox_2x": list(bbox),
            "safe_box_2x": list(safe),
        }


def _validate_variant(
    raw: Any, expected_id: int, expected_title: str
) -> dict[str, Any]:
    if not isinstance(raw, dict) or raw.get("id") != expected_id:
        raise ValueError("variant ids must be 1, 2, 3 in order")
    if raw.get("title") != expected_title:
        raise ValueError("variant title does not match the localized title")
    font_id = raw.get("font_id")
    if font_id not in FONT_PATHS:
        raise ValueError("font_id is not in the local allowlist")
    fill = raw.get("fill")
    stroke = raw.get("stroke")
    shadow = raw.get("shadow")
    glow = raw.get("glow")
    texture = raw.get("texture")
    accent = raw.get("accent")
    if not all(
        isinstance(item, dict)
        for item in (fill, stroke, shadow, glow, texture, accent)
    ):
        raise ValueError("typography effect blocks must be objects")
    fill_type = str(fill.get("type") or "").strip().lower()
    if fill_type in {"gradient", "vertical-gradient"}:
        fill_type = "vertical_gradient"
    if fill_type not in {"solid", "vertical_gradient"}:
        raise ValueError("invalid fill type")
    colors = fill.get("colors")
    if isinstance(colors, str):
        colors = [colors]
    if not isinstance(colors, list) or not 1 <= len(colors) <= 3:
        raise ValueError("invalid fill color count")
    if fill_type == "solid" and len(colors) > 1:
        fill_type = "vertical_gradient"
    elif fill_type == "vertical_gradient" and len(colors) == 1:
        fill_type = "solid"
    if texture.get("type") not in TEXTURE_TYPES:
        raise ValueError("invalid texture type")
    if accent.get("type") not in ACCENT_TYPES:
        raise ValueError("invalid accent type")
    return {
        "id": expected_id,
        "name": _text(raw.get("name"), "variant.name", 2, 32),
        "title": expected_title,
        "font_id": font_id,
        "font_size_px": _number(
            raw.get("font_size_px"), "font_size_px", 48, 600, integer=True
        ),
        "letter_spacing_px": _number(
            raw.get("letter_spacing_px"),
            "letter_spacing_px",
            -8,
            60,
            integer=True,
        ),
        "center_x_ratio": _number(
            raw.get("center_x_ratio"), "center_x_ratio", 0.05, 0.95
        ),
        "center_y_ratio": _number(
            raw.get("center_y_ratio"), "center_y_ratio", 0.05, 0.95
        ),
        "rotation_deg": _number(
            raw.get("rotation_deg"), "rotation_deg", -4, 4
        ),
        "fill": {
            "type": fill_type,
            "colors": [_color(item, "fill.colors") for item in colors],
        },
        "stroke": {
            "width_px": _number(
                stroke.get("width_px"), "stroke.width_px", 1, 20, integer=True
            ),
            "color": _color(stroke.get("color"), "stroke.color"),
        },
        "shadow": {
            "offset_x_px": _number(
                shadow.get("offset_x_px"),
                "shadow.offset_x_px",
                -30,
                30,
                integer=True,
            ),
            "offset_y_px": _number(
                shadow.get("offset_y_px"),
                "shadow.offset_y_px",
                -30,
                30,
                integer=True,
            ),
            "blur_px": _number(
                shadow.get("blur_px"), "shadow.blur_px", 0, 40, integer=True
            ),
            "color": _color(shadow.get("color"), "shadow.color"),
            "opacity": _number(
                shadow.get("opacity"), "shadow.opacity", 0, 0.85
            ),
        },
        "glow": {
            "radius_px": _number(
                glow.get("radius_px"), "glow.radius_px", 0, 40, integer=True
            ),
            "color": _color(glow.get("color"), "glow.color"),
            "opacity": _number(glow.get("opacity"), "glow.opacity", 0, 0.8),
        },
        "texture": {
            "type": texture["type"],
            "intensity": _number(
                texture.get("intensity"), "texture.intensity", 0, 0.18
            ),
        },
        "accent": {
            "type": accent["type"],
            "color": _color(accent.get("color"), "accent.color"),
            "width_px": _number(
                accent.get("width_px"),
                "accent.width_px",
                0 if accent["type"] == "none" else 1,
                40,
                integer=True,
            ),
            "offset_px": _number(
                accent.get("offset_px"),
                "accent.offset_px",
                0 if accent["type"] == "none" else 4,
                40,
                integer=True,
            ),
        },
    }


def _parse_json(value: str) -> dict[str, Any]:
    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$", "", value.strip(), flags=re.I
    ).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if not match:
            raise ValueError("MiniMax typography response is not JSON")
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("MiniMax typography response must be an object")
    return parsed


def _color(value: Any, field: str) -> str:
    if not isinstance(value, str) or not HEX_COLOR.fullmatch(value):
        raise ValueError(f"{field} must be #RRGGBB")
    return value.upper()


def _number(
    value: Any,
    field: str,
    minimum: float,
    maximum: float,
    *,
    integer: bool = False,
) -> int | float:
    if isinstance(value, str):
        stripped = value.strip()
        try:
            value = int(stripped) if integer else float(stripped)
        except ValueError:
            pass
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric")
    if not minimum <= float(value) <= maximum:
        raise ValueError(f"{field} must be {minimum}..{maximum}")
    if integer and not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    return int(value) if integer else float(value)


def _text(
    value: Any, field: str, minimum: int, maximum: int
) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be text")
    value = value.strip()
    if not minimum <= len(value) <= maximum:
        raise ValueError(f"{field} length must be {minimum}..{maximum}")
    return value


def _hex_rgb(value: str) -> tuple[int, int, int]:
    return tuple(int(value[index : index + 2], 16) for index in (1, 3, 5))


def _opacity_mask(mask: Image.Image, opacity: float) -> Image.Image:
    return mask.point(lambda value: round(value * opacity))


def _offset_mask(mask: Image.Image, dx: int, dy: int) -> Image.Image:
    shifted = Image.new("L", mask.size, 0)
    shifted.paste(mask, (dx, dy))
    return shifted


def _text_mask(
    canvas_size: tuple[int, int],
    font_path: Path,
    font_size: int,
    spacing: int,
    center: tuple[float, float],
    title: str,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    font = ImageFont.truetype(str(font_path), font_size)
    mask = Image.new("L", canvas_size, 0)
    draw = ImageDraw.Draw(mask)
    glyphs: list[tuple[str, tuple[int, int, int, int], int]] = []
    total_width = 0
    top = math.inf
    bottom = -math.inf
    for character in title:
        bbox = draw.textbbox((0, 0), character, font=font)
        width = bbox[2] - bbox[0]
        glyphs.append((character, bbox, width))
        total_width += width
        top = min(top, bbox[1])
        bottom = max(bottom, bbox[3])
    total_width += spacing * (len(glyphs) - 1)
    start_x = round(center[0] - total_width / 2)
    text_height = int(bottom - top)
    origin_y = round(center[1] - text_height / 2 - top)
    x = start_x
    for character, bbox, width in glyphs:
        draw.text((x - bbox[0], origin_y), character, fill=255, font=font)
        x += width + spacing
    rendered_bbox = mask.getbbox()
    if rendered_bbox is None:
        raise RuntimeError("title mask is empty")
    return mask, rendered_bbox


def _gradient(size: tuple[int, int], colors: list[str]) -> Image.Image:
    rgb = [_hex_rgb(color) for color in colors]
    strip = Image.new("RGB", (1, size[1]))
    pixels = strip.load()
    segments = len(rgb) - 1
    for y in range(size[1]):
        position = y / max(size[1] - 1, 1)
        scaled = position * segments
        index = min(int(scaled), segments - 1)
        fraction = scaled - index
        pixels[0, y] = tuple(
            round(
                rgb[index][channel] * (1 - fraction)
                + rgb[index + 1][channel] * fraction
            )
            for channel in range(3)
        )
    return strip.resize(size)


def _solid_layer(
    size: tuple[int, int], color: str, alpha: Image.Image
) -> Image.Image:
    layer = Image.new("RGBA", size, (*_hex_rgb(color), 0))
    layer.putalpha(alpha)
    return layer
