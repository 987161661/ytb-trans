from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from transfer_hub.adapters.minimax import MiniMaxClient, strip_thinking
from transfer_hub.config import load_settings


TITLE = "\u6570\u5b66"
HEX_COLOR = re.compile(r"^#[0-9A-Fa-f]{6}$")
FONT_PATHS = {
    "yahei_bold": Path(r"C:\Windows\Fonts\msyhbd.ttc"),
    "simhei": Path(r"C:\Windows\Fonts\simhei.ttf"),
    "kaiti": Path(r"C:\Windows\Fonts\simkai.ttf"),
}
ACCENT_TYPES = {"none", "underline", "offset_echo", "corner_brackets"}
TEXTURE_TYPES = {"none", "chalk", "speckle"}


def _prompt() -> tuple[str, dict[str, Any]]:
    system = (
        "你是视频封面字体美术指导，同时也是可执行排版参数设计师。"
        "你不能改写标题，也不能输出无法由本地字体引擎复现的抽象指令。"
        "只输出一个严格 JSON 对象，不要 Markdown、解释或代码围栏。"
    )
    payload = {
        "task": "为同一张数学科普视频封面设计三套明显不同、可精确渲染的中文标题加工方案",
        "video": {
            "title_exact": TITLE,
            "localized_title": "14分钟概览数学主干概念",
            "creator": "Science Box",
            "theme": (
                "约14分钟串联数字与方程、几何与三角函数、函数图像、微积分和概率，"
                "属于大众数学通识科普"
            ),
        },
        "cover_observation": {
            "canvas": "1360x768, 16:9",
            "background": "深紫色数学网格，四周是霓虹洋红色公式、几何图形和发光笔触",
            "title_zone": "中央横向净空区域，约 x=90..1270, y=285..515",
            "existing_palette": ["#500641", "#8A0A74", "#FF00D9", "#FF4DE3", "#FFF4FF"],
            "constraints": [
                "保留所有背景、公式、网格和构图，只设计中央标题",
                "不得添加副标题、英文、Logo、水印或新文案",
                "标题必须逐字等于“数学”",
            ],
        },
        "frontend_design_skill_brief": [
            "先从视频主题和原封面视觉语言推导字体性格，避免通用默认样式",
            "字体、颜色和效果必须形成清晰视觉层级，标题是唯一主角",
            "每套方案使用一个具有记忆点的主题化签名效果，其余效果保持克制",
            "颜色要从原封面深紫、霓虹洋红和白色体系出发，可加入一个高对比辅助色",
            "三套方案必须是三种美术方向，不得只是同一方案换色",
            "缩小到320x180时仍要一眼读出“数学”，描边和辉光不得糊成一团",
        ],
        "available_fonts": {
            "yahei_bold": "微软雅雅黑体，粗壮、现代、理性，适合高识别度主标题",
            "simhei": "中易黑体，方正、硬朗，适合几何和结构感",
            "kaiti": "中易楷体，有手写与粉笔气质，适合课堂/公式氛围，但必须用粗描边保证可读性",
        },
        "schema": {
            "design_context": {
                "palette_reason": "20..120个中文字符",
                "thumbnail_rule": "20..100个中文字符",
            },
            "variants": [
                {
                    "id": "integer, exactly 1, 2, or 3",
                    "name": "2..12个中文字符",
                    "concept": "20..100个中文字符",
                    "title": "must equal 数学",
                    "font_id": "one of yahei_bold, simhei, kaiti",
                    "font_size_px": "integer 180..270",
                    "letter_spacing_px": "integer -4..34",
                    "center_x_ratio": "number 0.46..0.54",
                    "center_y_ratio": "number 0.47..0.55",
                    "rotation_deg": "number -3..3",
                    "fill": {
                        "type": "solid or vertical_gradient",
                        "colors": "array of 1 color for solid, 2 or 3 for vertical_gradient; #RRGGBB",
                    },
                    "stroke": {"width_px": "integer 2..14", "color": "#RRGGBB"},
                    "shadow": {
                        "offset_x_px": "integer -20..20",
                        "offset_y_px": "integer -20..20",
                        "blur_px": "integer 0..32",
                        "color": "#RRGGBB",
                        "opacity": "number 0..0.8",
                    },
                    "glow": {
                        "radius_px": "integer 0..30",
                        "color": "#RRGGBB",
                        "opacity": "number 0..0.75",
                    },
                    "texture": {
                        "type": "one of none, chalk, speckle",
                        "intensity": "number 0..0.18",
                    },
                    "accent": {
                        "type": "one of none, underline, offset_echo, corner_brackets",
                        "color": "#RRGGBB",
                        "width_px": "integer 2..14",
                        "offset_px": "integer 6..32",
                    },
                    "thumbnail_reason": "20..100个中文字符",
                }
            ],
        },
        "hard_rules": [
            "variants 必须恰好3项，id依次为1、2、3",
            "三项 font_id 不得全部相同；accent.type 不得全部相同",
            "所有颜色必须是六位十六进制，不得使用透明度后缀",
            "至少一案以原生霓虹洋红为主，至少一案引入冷色高对比辅助色",
            "不得使用红黄渐变、电商促销风、金属3D大字或与数学主题无关的装饰",
            "只输出 JSON",
        ],
    }
    return system, payload


def _color(value: Any, field: str) -> str:
    if not isinstance(value, str) or not HEX_COLOR.fullmatch(value):
        raise ValueError(f"{field} must be #RRGGBB")
    return value.upper()


def _number(
    value: Any, field: str, minimum: float, maximum: float, *, integer: bool = False
) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric")
    if not minimum <= float(value) <= maximum:
        raise ValueError(f"{field} must be {minimum}..{maximum}")
    if integer and not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    return int(value) if integer else float(value)


def _text(value: Any, field: str, minimum: int, maximum: int) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be text")
    value = value.strip()
    if not minimum <= len(value) <= maximum:
        raise ValueError(f"{field} length must be {minimum}..{maximum}")
    return value


def validate_plan(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {"design_context", "variants"}:
        raise ValueError("root schema must contain only design_context and variants")
    context = value["design_context"]
    if not isinstance(context, dict):
        raise ValueError("design_context must be an object")
    validated_context = {
        "palette_reason": _text(context.get("palette_reason"), "palette_reason", 20, 400),
        "thumbnail_rule": _text(context.get("thumbnail_rule"), "thumbnail_rule", 20, 300),
    }
    variants = value["variants"]
    if not isinstance(variants, list) or len(variants) != 3:
        raise ValueError("variants must contain exactly three items")
    validated: list[dict[str, Any]] = []
    for expected_id, raw in enumerate(variants, 1):
        if not isinstance(raw, dict):
            raise ValueError("variant must be an object")
        if raw.get("id") != expected_id:
            raise ValueError("variant ids must be 1, 2, 3 in order")
        if raw.get("title") != TITLE:
            raise ValueError("title must equal 数学")
        font_id = raw.get("font_id")
        if font_id not in FONT_PATHS:
            raise ValueError("font_id is not in the local allowlist")
        fill = raw.get("fill")
        if not isinstance(fill, dict) or fill.get("type") not in {
            "solid",
            "vertical_gradient",
        }:
            raise ValueError("invalid fill")
        fill_colors = fill.get("colors")
        expected_lengths = {1} if fill["type"] == "solid" else {2, 3}
        if not isinstance(fill_colors, list) or len(fill_colors) not in expected_lengths:
            raise ValueError("invalid fill color count")
        stroke = raw.get("stroke")
        shadow = raw.get("shadow")
        glow = raw.get("glow")
        texture = raw.get("texture")
        accent = raw.get("accent")
        if not all(isinstance(item, dict) for item in (stroke, shadow, glow, texture, accent)):
            raise ValueError("effect blocks must be objects")
        if texture.get("type") not in TEXTURE_TYPES:
            raise ValueError("invalid texture type")
        if accent.get("type") not in ACCENT_TYPES:
            raise ValueError("invalid accent type")
        validated.append(
            {
                "id": expected_id,
                "name": _text(raw.get("name"), "name", 2, 12),
                "concept": _text(raw.get("concept"), "concept", 20, 300),
                "title": TITLE,
                "font_id": font_id,
                "font_size_px": _number(
                    raw.get("font_size_px"), "font_size_px", 180, 270, integer=True
                ),
                "letter_spacing_px": _number(
                    raw.get("letter_spacing_px"),
                    "letter_spacing_px",
                    -4,
                    34,
                    integer=True,
                ),
                "center_x_ratio": _number(
                    raw.get("center_x_ratio"), "center_x_ratio", 0.46, 0.54
                ),
                "center_y_ratio": _number(
                    raw.get("center_y_ratio"), "center_y_ratio", 0.47, 0.55
                ),
                "rotation_deg": _number(
                    raw.get("rotation_deg"), "rotation_deg", -3, 3
                ),
                "fill": {
                    "type": fill["type"],
                    "colors": [
                        _color(color, "fill.colors") for color in fill_colors
                    ],
                },
                "stroke": {
                    "width_px": _number(
                        stroke.get("width_px"),
                        "stroke.width_px",
                        2,
                        14,
                        integer=True,
                    ),
                    "color": _color(stroke.get("color"), "stroke.color"),
                },
                "shadow": {
                    "offset_x_px": _number(
                        shadow.get("offset_x_px"),
                        "shadow.offset_x_px",
                        -20,
                        20,
                        integer=True,
                    ),
                    "offset_y_px": _number(
                        shadow.get("offset_y_px"),
                        "shadow.offset_y_px",
                        -20,
                        20,
                        integer=True,
                    ),
                    "blur_px": _number(
                        shadow.get("blur_px"),
                        "shadow.blur_px",
                        0,
                        32,
                        integer=True,
                    ),
                    "color": _color(shadow.get("color"), "shadow.color"),
                    "opacity": _number(
                        shadow.get("opacity"), "shadow.opacity", 0, 0.8
                    ),
                },
                "glow": {
                    "radius_px": _number(
                        glow.get("radius_px"),
                        "glow.radius_px",
                        0,
                        30,
                        integer=True,
                    ),
                    "color": _color(glow.get("color"), "glow.color"),
                    "opacity": _number(glow.get("opacity"), "glow.opacity", 0, 0.75),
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
                        2,
                        14,
                        integer=True,
                    ),
                    "offset_px": _number(
                        accent.get("offset_px"),
                        "accent.offset_px",
                        6,
                        32,
                        integer=True,
                    ),
                },
                "thumbnail_reason": _text(
                    raw.get("thumbnail_reason"), "thumbnail_reason", 20, 300
                ),
            }
        )
    if len({item["font_id"] for item in validated}) < 2:
        raise ValueError("at least two font skeletons are required")
    if len({item["accent"]["type"] for item in validated}) < 2:
        raise ValueError("at least two accent directions are required")
    return {"design_context": validated_context, "variants": validated}


def request_plan(output_dir: Path) -> dict[str, Any]:
    settings = load_settings()
    client = MiniMaxClient(
        api_key=settings.minimax_api_key,
        region=settings.minimax_region,
        model=settings.minimax_model,
        timeout_seconds=max(settings.minimax_timeout_seconds, 120),
        # The local proxy currently drops long MiniMax M3 responses. The China
        # Token Plan endpoint is reachable directly, as already verified by the
        # project's MiniMax vision route.
        https_proxy="",
    )
    system, payload = _prompt()
    errors: list[str] = []
    for attempt in range(2):
        user = json.dumps(payload, ensure_ascii=False)
        if attempt:
            user += (
                "\n上次输出未通过本地校验。请逐字段严格遵守 schema，"
                "标题只能是“数学”，只返回 JSON。"
            )
        content = client._complete(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_completion_tokens=8192,
            temperature=0.55 if not attempt else 0.2,
            timeout_seconds=300,
            stream=True,
            max_attempts=2,
        )
        raw_path = output_dir / f"typography_design.minimax.attempt_{attempt + 1}.txt"
        raw_path.write_text(content, encoding="utf-8")
        try:
            parsed = json.loads(strip_thinking(content))
            return validate_plan(parsed)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            errors.append(f"attempt {attempt + 1}: {type(exc).__name__}: {exc}")
    raise RuntimeError("MiniMax typography design failed validation: " + "; ".join(errors))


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
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    font = ImageFont.truetype(str(font_path), font_size)
    probe = Image.new("L", canvas_size, 0)
    draw = ImageDraw.Draw(probe)
    glyphs: list[tuple[str, tuple[int, int, int, int], int]] = []
    total_width = 0
    top = math.inf
    bottom = -math.inf
    for character in TITLE:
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
    rendered_bbox = probe.getbbox()
    if rendered_bbox is None:
        raise RuntimeError("title mask is empty")
    return probe, rendered_bbox


def _gradient(size: tuple[int, int], colors: list[str]) -> Image.Image:
    rgb = [_hex_rgb(color) for color in colors]
    height = size[1]
    result = Image.new("RGB", size)
    pixels = result.load()
    segments = len(rgb) - 1
    for y in range(height):
        position = y / max(height - 1, 1)
        scaled = position * segments
        index = min(int(scaled), segments - 1)
        fraction = scaled - index
        color = tuple(
            round(rgb[index][channel] * (1 - fraction) + rgb[index + 1][channel] * fraction)
            for channel in range(3)
        )
        for x in range(size[0]):
            pixels[x, y] = color
    return result


def _solid_layer(size: tuple[int, int], color: str, alpha: Image.Image) -> Image.Image:
    layer = Image.new("RGBA", size, (*_hex_rgb(color), 0))
    layer.putalpha(alpha)
    return layer


def render_variant(
    cleanplate: Image.Image, variant: dict[str, Any], output: Path
) -> dict[str, Any]:
    scale = 2
    base = cleanplate.convert("RGBA").resize(
        (cleanplate.width * scale, cleanplate.height * scale),
        Image.Resampling.LANCZOS,
    )
    size = base.size
    center = (
        size[0] * variant["center_x_ratio"],
        size[1] * variant["center_y_ratio"],
    )
    font_size = variant["font_size_px"] * scale
    spacing = variant["letter_spacing_px"] * scale
    mask, bbox = _text_mask(
        size,
        FONT_PATHS[variant["font_id"]],
        font_size,
        spacing,
        center,
    )
    safe = (70 * scale, 270 * scale, 1290 * scale, 525 * scale)
    safe_width = safe[2] - safe[0]
    safe_height = safe[3] - safe[1]
    rendered_width = bbox[2] - bbox[0]
    rendered_height = bbox[3] - bbox[1]
    fit = min(1.0, safe_width / rendered_width, safe_height / rendered_height)
    if fit < 1.0:
        font_size = max(1, round(font_size * fit))
        spacing = round(spacing * fit)
        mask, bbox = _text_mask(
            size,
            FONT_PATHS[variant["font_id"]],
            font_size,
            spacing,
            center,
        )

    cluster = Image.new("RGBA", size, (0, 0, 0, 0))
    glow = variant["glow"]
    if glow["radius_px"] and glow["opacity"]:
        glow_mask = mask.filter(
            ImageFilter.GaussianBlur(glow["radius_px"] * scale)
        )
        cluster = Image.alpha_composite(
            cluster,
            _solid_layer(size, glow["color"], _opacity_mask(glow_mask, glow["opacity"])),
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
                size, shadow["color"], _opacity_mask(shadow_mask, shadow["opacity"])
            ),
        )

    accent = variant["accent"]
    accent_draw = ImageDraw.Draw(cluster)
    ax0, ay0, ax1, ay1 = bbox
    accent_width = accent["width_px"] * scale
    accent_offset = accent["offset_px"] * scale
    accent_rgba = (*_hex_rgb(accent["color"]), 255)
    if accent["type"] == "offset_echo":
        echo = _offset_mask(mask, accent_offset, accent_offset)
        cluster = Image.alpha_composite(
            cluster, _solid_layer(size, accent["color"], _opacity_mask(echo, 0.75))
        )
    elif accent["type"] == "underline":
        y = ay1 + accent_offset
        accent_draw.line(
            (ax0 - accent_offset, y, ax1 + accent_offset, y),
            fill=accent_rgba,
            width=accent_width,
        )
        accent_draw.line(
            (ax1 + accent_offset, y, ax1 + accent_offset - 24 * scale, y - 12 * scale),
            fill=accent_rgba,
            width=accent_width,
        )
    elif accent["type"] == "corner_brackets":
        length = max(28 * scale, round((ax1 - ax0) * 0.16))
        left = ax0 - accent_offset
        right = ax1 + accent_offset
        top = ay0 - accent_offset
        bottom = ay1 + accent_offset
        for points in (
            ((left + length, top), (left, top), (left, top + length)),
            ((right - length, top), (right, top), (right, top + length)),
            ((left, bottom - length), (left, bottom), (left + length, bottom)),
            ((right, bottom - length), (right, bottom), (right - length, bottom)),
        ):
            accent_draw.line(points, fill=accent_rgba, width=accent_width, joint="curve")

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
        fill_rgb = _gradient(size, fill["colors"])
        fill_layer = fill_rgb.convert("RGBA")
        fill_layer.putalpha(mask)
    cluster = Image.alpha_composite(cluster, fill_layer)

    texture = variant["texture"]
    if texture["type"] != "none" and texture["intensity"] > 0:
        noise = Image.effect_noise(size, 36 if texture["type"] == "chalk" else 70)
        threshold = 175 if texture["type"] == "chalk" else 215
        speckles = noise.point(lambda value: 255 if value > threshold else 0)
        speckles = ImageChops.multiply(speckles, mask)
        texture_alpha = _opacity_mask(speckles, texture["intensity"])
        cluster = Image.alpha_composite(
            cluster, _solid_layer(size, "#FFFFFF", texture_alpha)
        )

    if variant["rotation_deg"]:
        cluster = cluster.rotate(
            variant["rotation_deg"],
            resample=Image.Resampling.BICUBIC,
            center=(round(center[0]), round(center[1])),
        )
    composed = Image.alpha_composite(base, cluster).resize(
        cleanplate.size, Image.Resampling.LANCZOS
    )
    composed.convert("RGB").save(output, quality=96)
    return {
        "output": str(output),
        "font_path": str(FONT_PATHS[variant["font_id"]]),
        "rendered_font_size_px": round(font_size / scale, 2),
        "rendered_bbox_2x": list(bbox),
        "safe_box_2x": list(safe),
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }


def create_contact_sheet(outputs: list[Path], destination: Path) -> None:
    width, height = 320, 180
    sheet = Image.new("RGB", (width * 3, height), "#180217")
    for index, path in enumerate(outputs):
        thumbnail = Image.open(path).convert("RGB").resize(
            (width, height), Image.Resampling.LANCZOS
        )
        sheet.paste(thumbnail, (index * width, 0))
    sheet.save(destination, quality=95)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path(
            r"D:\YouTube transfer\work\c9f52f33-43ba-5a93-a81a-c6124992c1f0"
        ),
    )
    parser.add_argument(
        "--cleanplate", default="cover_flux2_klein_cleanplate.png"
    )
    parser.add_argument("--reuse-plan", action="store_true")
    args = parser.parse_args()
    workdir = args.workdir.resolve()
    plan_path = workdir / "typography_design.plan.json"
    if args.reuse_plan and plan_path.exists():
        plan = validate_plan(json.loads(plan_path.read_text(encoding="utf-8")))
    else:
        plan = request_plan(workdir)
        plan_path.write_text(
            json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    cleanplate_path = workdir / args.cleanplate
    cleanplate = Image.open(cleanplate_path).convert("RGB")
    outputs: list[Path] = []
    render_receipts: list[dict[str, Any]] = []
    for variant in plan["variants"]:
        output = workdir / f"cover_typography_variant_{variant['id']:02d}.png"
        render_receipts.append(render_variant(cleanplate, variant, output))
        outputs.append(output)
    contact_sheet = workdir / "cover_typography_contact_sheet_320x180.png"
    create_contact_sheet(outputs, contact_sheet)
    receipt = {
        "protocol": "minimax-typography-design-local-render-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": "MiniMax-M3",
        "skill_brief": "frontend-design",
        "input": str(cleanplate_path),
        "input_sha256": hashlib.sha256(cleanplate_path.read_bytes()).hexdigest(),
        "plan": str(plan_path),
        "renders": render_receipts,
        "thumbnail_contact_sheet": str(contact_sheet),
    }
    (workdir / "typography_design.receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "ok": True,
                "plan": str(plan_path),
                "outputs": [str(path) for path in outputs],
                "contact_sheet": str(contact_sheet),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
