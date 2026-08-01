from __future__ import annotations

import shutil
import subprocess
import sys
import textwrap
import urllib.request
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageColor, ImageDraw, ImageEnhance, ImageFont, ImageOps


class CoverReferenceTransientError(RuntimeError):
    def __init__(self, message: str, *, retry_after_seconds: int = 60):
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


def build_description(candidate: dict[str, Any], short_intro: str | None = None) -> str:
    creator = candidate["creator_name"]
    intelligence = (candidate.get("metadata") or {}).get("intelligence") or {}
    localized_title = str(intelligence.get("chinese_title") or candidate["title"])
    intro = short_intro or f"本期内容围绕“{localized_title}”展开，中文本地化制作便于交流学习。"
    return (
        "本视频为授权内容的中文本地化制作，包含中文配音、字幕、"
        "标题与封面重制。\n"
        f"原作作者：YouTube UP 主 {creator}。\n"
        f"原视频：{candidate['source_url']}\n"
        f"欢迎前往原频道关注并支持作者。\n\n"
        f"内容简介：{intro}\n\n"
        "中文翻译、配音与字幕可能存在误差，请以原视频为准。"
    )


class CoverRenderer:
    def __init__(
        self,
        width: int,
        height: int,
        brand: str,
        accent: str,
        https_proxy: str = "",
    ):
        self.width = width
        self.height = height
        self.brand = brand
        self.accent = ImageColor.getrgb(accent)
        self.https_proxy = https_proxy.strip()

    def render(self, candidate: dict[str, Any], output: Path) -> Path:
        output.parent.mkdir(parents=True, exist_ok=True)
        base = self._background(candidate.get("thumbnail_url", ""))
        base = ImageEnhance.Contrast(base).enhance(1.12)
        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        draw.rectangle((0, 0, self.width, self.height), fill=(4, 10, 24, 105))
        draw.rectangle((0, 0, 28, self.height), fill=(*self.accent, 255))
        draw.rounded_rectangle(
            (78, 72, 360, 140), radius=22, fill=(*self.accent, 235)
        )
        brand_font = self._font(34)
        title_font = self._font(76)
        source_font = self._font(30)
        draw.text((112, 86), self.brand, font=brand_font, fill="white")
        title = "\n".join(textwrap.wrap(candidate["title"], width=18)[:3])
        draw.multiline_text(
            (90, 250), title, font=title_font, fill="white", spacing=24, stroke_width=2
        )
        draw.text(
            (92, self.height - 105),
            f"译自 YouTube · {candidate['creator_name']}",
            font=source_font,
            fill=(230, 235, 245),
        )
        Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB").save(
            output, quality=94
        )
        return output

    def download_reference(self, url: str, output: Path) -> Path:
        if not url:
            raise ValueError("candidate has no thumbnail_url for reference generation")
        try:
            content = self._download_bytes(url, timeout=20)
        except Exception as exc:
            raise CoverReferenceTransientError(
                f"failed to download cover reference image: {exc}"
            ) from exc
        try:
            image = Image.open(BytesIO(content)).convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"invalid cover reference image: {exc}") from exc
        output.parent.mkdir(parents=True, exist_ok=True)
        ImageOps.exif_transpose(image).save(output, format="JPEG", quality=95)
        return output

    def import_reference(self, source: Path, output: Path) -> Path:
        if not source.is_file():
            raise FileNotFoundError(f"cover reference does not exist: {source}")
        try:
            with Image.open(source) as image:
                normalized = ImageOps.exif_transpose(image).convert("RGB")
                if normalized.width < 15 or normalized.height < 15:
                    raise ValueError(
                        f"cover reference is too small: "
                        f"{normalized.width}x{normalized.height}"
                    )
                output.parent.mkdir(parents=True, exist_ok=True)
                normalized.save(output, format="JPEG", quality=95)
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"invalid cover reference image: {exc}") from exc
        return output

    @staticmethod
    def validate_generated(path: Path) -> dict[str, int]:
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                width, height = image.size
        except Exception as exc:
            raise RuntimeError(f"generated cover is not a valid image: {exc}") from exc
        if width < 1280 or height < 720:
            raise RuntimeError(f"generated cover is too small: {width}x{height}")
        return {"width": width, "height": height}

    @staticmethod
    def validate_reference(path: Path) -> dict[str, int]:
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                width, height = image.size
        except Exception as exc:
            raise RuntimeError(f"cover reference is not a valid image: {exc}") from exc
        if width < 15 or height < 15:
            raise RuntimeError(f"cover reference is too small: {width}x{height}")
        return {"width": width, "height": height}

    def _background(self, url: str) -> Image.Image:
        if url:
            try:
                image = Image.open(
                    BytesIO(self._download_bytes(url, timeout=20))
                ).convert("RGB")
                return ImageOps.fit(image, (self.width, self.height))
            except Exception:
                pass
        image = Image.new("RGB", (self.width, self.height), (11, 20, 42))
        draw = ImageDraw.Draw(image)
        for y in range(self.height):
            ratio = y / self.height
            draw.line(
                (0, y, self.width, y),
                fill=(int(11 + 18 * ratio), int(20 + 35 * ratio), int(42 + 48 * ratio)),
            )
        return image

    def _open(
        self,
        request: urllib.request.Request,
        *,
        timeout: float,
    ):
        if not self.https_proxy:
            return urllib.request.urlopen(request, timeout=timeout)
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler(
                {
                    "http": self.https_proxy,
                    "https": self.https_proxy,
                }
            )
        )
        return opener.open(request, timeout=timeout)

    def _download_bytes(self, url: str, *, timeout: float) -> bytes:
        request = urllib.request.Request(
            url, headers={"User-Agent": "Mozilla/5.0"}
        )
        try:
            with self._open(request, timeout=timeout) as response:
                return response.read()
        except Exception:
            curl = shutil.which("curl.exe") if sys.platform == "win32" else None
            if not curl:
                raise
        command = [
            curl,
            "--silent",
            "--show-error",
            "--location",
            "--retry",
            "4",
            "--retry-all-errors",
            "--retry-delay",
            "2",
            "--retry-max-time",
            "60",
            "--max-time",
            str(max(1, int(timeout))),
            "--user-agent",
            "Mozilla/5.0",
        ]
        if self.https_proxy:
            command.extend(["--proxy", self.https_proxy])
        command.append(url)
        creationflags = (
            subprocess.CREATE_NO_WINDOW
            if sys.platform == "win32"
            and hasattr(subprocess, "CREATE_NO_WINDOW")
            else 0
        )
        result = subprocess.run(
            command,
            capture_output=True,
            timeout=max(1, timeout + 10),
            creationflags=creationflags,
        )
        if result.returncode != 0:
            message = result.stderr.decode("utf-8", errors="replace")[-500:]
            raise OSError(
                f"curl.exe exited {result.returncode}: {message}"
            )
        return result.stdout

    @staticmethod
    def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        candidates = (
            Path("C:/Windows/Fonts/msyh.ttc"),
            Path("C:/Windows/Fonts/simhei.ttf"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        )
        for path in candidates:
            if path.exists():
                return ImageFont.truetype(str(path), size)
        return ImageFont.load_default()
