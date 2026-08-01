from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Callable

from .minimax import repair_unescaped_json_string_quotes


VisionTransport = Callable[[Path, str, float], str]


class MiniMaxVisionError(RuntimeError):
    pass


class MiniMaxVisionTransientError(MiniMaxVisionError):
    def __init__(self, message: str, *, retry_after_seconds: int = 60):
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class MiniMaxVisionClient:
    """Calls MiniMax Token Plan's official understand_image MCP tool."""

    def __init__(
        self,
        *,
        api_key: str,
        region: str,
        command: str = "uvx",
        package: str = "minimax-coding-plan-mcp",
        timeout_seconds: float = 120,
        https_proxy: str = "",
        transport: VisionTransport | None = None,
    ):
        self.api_key = api_key.strip()
        self.region = region
        self.command = command
        self.package = package
        self.timeout_seconds = timeout_seconds
        self.https_proxy = https_proxy.strip()
        self.transport = transport or self._mcp_transport

    def localize_cover(
        self,
        reference: Path,
        candidate: dict[str, Any],
        *,
        additional_instruction: str | None = None,
    ) -> dict[str, Any]:
        prompt = self._analysis_prompt(candidate, additional_instruction)
        raw = self.understand_image(reference, prompt)
        return self.parse_cover_plan(raw)

    def parse_cover_plan(self, raw: str) -> dict[str, Any]:
        try:
            parsed = self._parse_json(raw)
            response_format = "json"
        except MiniMaxVisionError:
            repaired = repair_unescaped_json_string_quotes(raw)
            if repaired != raw:
                try:
                    parsed = self._parse_json(repaired)
                    response_format = "repaired_json"
                except MiniMaxVisionError:
                    parsed = self._fallback_plan(raw)
                    response_format = "minimax_text"
            else:
                parsed = self._fallback_plan(raw)
                response_format = "minimax_text"
        detected = parsed.get("detected_text")
        cover_style_summary = parsed.get("cover_style_summary")
        if not isinstance(detected, list):
            raise MiniMaxVisionError("MiniMax cover plan omitted detected_text array")
        normalized: list[dict[str, str]] = []
        for item in detected:
            if not isinstance(item, dict):
                raise MiniMaxVisionError("detected_text entries must be objects")
            source = str(item.get("source") or "").strip()
            chinese = str(item.get("chinese") or "").strip()
            if not source or not chinese:
                raise MiniMaxVisionError(
                    "each detected_text entry requires source and chinese"
                )
            normalized.append({"source": source, "chinese": chinese})
        if not isinstance(cover_style_summary, str) or len(cover_style_summary.strip()) < 30:
            raise MiniMaxVisionError(
                "MiniMax cover plan omitted a usable cover_style_summary"
            )
        final_prompt = cover_style_summary.strip()
        missing = [
            item["chinese"]
            for item in normalized
            if item["chinese"] not in final_prompt
        ]
        if missing:
            quoted = "、".join(f"“{text}”" for text in missing)
            final_prompt += f"\n必须在对应原文字位置准确写入中文：{quoted}。"
        return {
            "protocol": "minimax-cover-localization-v2",
            "detected_text": normalized,
            "cover_style_summary": final_prompt,
            "response_format": response_format,
            "raw_response": raw,
        }

    def understand_image(self, reference: Path, prompt: str) -> str:
        """Run one validated official understand_image call for a domain prompt."""
        if not self.api_key:
            raise MiniMaxVisionError(
                "MiniMax cover analysis requires MINIMAX_API_KEY"
            )
        if not reference.is_file():
            raise FileNotFoundError(f"cover reference does not exist: {reference}")
        if reference.stat().st_size > 20 * 1024 * 1024:
            raise ValueError("MiniMax understand_image accepts images up to 20 MB")
        prompt = prompt.strip()
        if not prompt:
            raise ValueError("MiniMax image prompt cannot be empty")
        return self.transport(reference, prompt, self.timeout_seconds)

    def status(self) -> dict[str, Any]:
        return {
            "configured": bool(self.api_key),
            "region": self.region,
            "command": self.command,
            "package": self.package,
            "https_proxy_configured": bool(self.https_proxy),
        }

    @staticmethod
    def _analysis_prompt(
        candidate: dict[str, Any], additional_instruction: str | None
    ) -> str:
        context = {
            "source_title": str(candidate.get("title") or ""),
            "topic": str(candidate.get("topic") or ""),
            "creator": str(candidate.get("creator_name") or ""),
        }
        extra = (additional_instruction or "").strip()
        return (
            "你是视频封面本地化编辑。请仔细查看输入的原视频封面，识别其中所有可见文字、"
            "主体、人物、构图、配色、光影、字体风格和文字位置。目标不是重新设计封面，"
            "而是在尽量保持原图风格和视觉结构不变的前提下，把图内外语文字自然地本地化"
            "为简体中文。\n"
            f"视频上下文：{json.dumps(context, ensure_ascii=False)}。\n"
            f"补充要求：{extra or '无'}。\n"
            "请只返回严格 JSON，不要 Markdown，结构为："
            '{"detected_text":[{"source":"原文","chinese":"忠实且适合封面的简体中文"}],'
            '"cover_style_summary":"封面视觉风格与文字替换要求的完整中文摘要"}。\n'
            "cover_style_summary 必须明确说明：以输入封面为唯一参考；保持人物身份、表情、"
            "主体、背景、构图、镜头、色彩、光影、图形元素和整体风格不变；只把识别出的"
            "原文字替换为对应中文；中文放回原来的位置并匹配原字体的大小、粗细、颜色、"
            "描边、阴影、倾斜和排版；删除被替换的原文字；不增加新人物、新物体、Logo、"
            "水印、边框或额外文案。提示词中逐项写出原文到中文的替换关系。"
        )

    @staticmethod
    def _parse_json(value: str) -> dict[str, Any]:
        cleaned = re.sub(
            r"^```(?:json)?\s*|\s*```$", "", value.strip(), flags=re.I
        ).strip()
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            match = re.search(r"\{[\s\S]*\}", cleaned)
            if not match:
                raise MiniMaxVisionError(
                    "MiniMax image analysis returned non-JSON content"
                ) from exc
            try:
                parsed = json.loads(match.group(0))
            except json.JSONDecodeError as nested:
                raise MiniMaxVisionError(
                    "MiniMax image analysis returned invalid JSON"
                ) from nested
        if not isinstance(parsed, dict):
            raise MiniMaxVisionError("MiniMax cover plan must be a JSON object")
        return parsed

    @staticmethod
    def _fallback_plan(value: str) -> dict[str, Any]:
        content = value.strip()
        lowered = content.casefold()
        if MiniMaxVisionClient._is_transient_upstream_error(lowered):
            raise MiniMaxVisionTransientError(
                "MiniMax image analysis encountered a transient upstream "
                "transport failure"
            )
        if len(content) < 80:
            raise MiniMaxVisionError(
                "MiniMax image analysis returned content too short to use safely"
            )
        if any(
            marker in lowered
            for marker in (
                "error calling tool",
                "api request failed",
                "unauthorized",
                "invalid api key",
                "internal server error",
                "图片理解失败",
                "调用失败",
                "请求失败",
            )
        ):
            raise MiniMaxVisionError(
                "MiniMax image analysis returned an upstream error"
            )
        if not re.search(r"[\u3400-\u9fff]", content):
            raise MiniMaxVisionError(
                "MiniMax image analysis returned no Chinese localization guidance"
            )
        prompt = (
            f"{content}\n\n"
            "执行约束：以输入的原视频封面为唯一参考，保持人物身份与表情、主体、"
            "背景、构图、镜头、配色、光影、图形元素和整体风格不变。只将分析中"
            "识别出的外语文字替换为对应简体中文，中文必须放回原文字位置并匹配"
            "原字体大小、粗细、颜色、描边、阴影、倾斜和排版；彻底删除被替换的"
            "原文字；不增加新人物、新物体、Logo、水印、边框或额外文案。"
        )
        return {"detected_text": [], "cover_style_summary": prompt}

    @staticmethod
    def _is_transient_upstream_error(value: str) -> bool:
        lowered = value.casefold()
        return any(
            marker in lowered
            for marker in (
                "failed to perform vlm analysis",
                "request failed:",
                "max retries exceeded",
                "sslerror",
                "ssleoferror",
                "connectionerror",
                "connection reset",
                "connection aborted",
                "timed out",
                "timeout",
                "temporary failure",
                "service unavailable",
            )
        )

    def _mcp_transport(self, image: Path, prompt: str, timeout: float) -> str:
        host = (
            "https://api.minimaxi.com"
            if self.region == "cn"
            else "https://api.minimax.io"
        )
        env = os.environ.copy()
        env.update(
            {
                "MINIMAX_API_KEY": self.api_key,
                "MINIMAX_API_HOST": host,
                "MINIMAX_MCP_BASE_PATH": str(image.parent),
                "MINIMAX_API_RESOURCE_MODE": "local",
            }
        )
        if self.https_proxy:
            env.update(
                {
                    "HTTPS_PROXY": self.https_proxy,
                    "HTTP_PROXY": self.https_proxy,
                    "https_proxy": self.https_proxy,
                    "http_proxy": self.https_proxy,
                }
            )
        messages = [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {
                        "name": "transfer-hub",
                        "version": "0.3.0",
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "method": "notifications/initialized",
                "params": {},
            },
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "understand_image",
                    "arguments": {
                        "prompt": prompt,
                        "image_source": str(image.resolve()),
                    },
                },
            },
        ]
        creationflags = (
            subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        )
        command = [self.command]
        if Path(self.command).stem.casefold() == "uvx":
            # minimax-coding-plan-mcp 0.0.4 imports FastMCP from the
            # pre-2.0 Python SDK, but its published dependency has no upper
            # bound. MCP 2.0 removed that module, so keep the official server
            # on its compatible SDK line.
            command.extend(["--with", "mcp>=1.6,<2"])
        command.extend([self.package, "-y"])
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                env=env,
                creationflags=creationflags,
            )
        except OSError as exc:
            raise MiniMaxVisionError(
                f"failed to start MiniMax vision MCP via {self.command}: {exc}"
            ) from exc
        wire = "".join(
            json.dumps(message, ensure_ascii=False) + "\n" for message in messages
        )
        try:
            stdout, stderr = process.communicate(wire, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            process.kill()
            process.communicate()
            raise MiniMaxVisionTransientError(
                f"MiniMax image analysis timed out after {timeout:g}s"
            ) from exc
        response: dict[str, Any] | None = None
        for line in stdout.splitlines():
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            if message.get("id") == 2:
                response = message
        if response is None:
            detail = stderr.strip()[-1000:]
            if self._is_transient_upstream_error(detail):
                raise MiniMaxVisionTransientError(
                    "MiniMax vision MCP encountered a transient upstream "
                    "transport failure"
                )
            raise MiniMaxVisionError(
                f"MiniMax vision MCP returned no tool result: {detail}"
            )
        if response.get("error"):
            detail = str(response["error"])
            if self._is_transient_upstream_error(detail):
                raise MiniMaxVisionTransientError(
                    "MiniMax understand_image encountered a transient "
                    "upstream transport failure"
                )
            raise MiniMaxVisionError(
                f"MiniMax understand_image failed: {detail}"
            )
        result = response.get("result") or {}
        if result.get("isError"):
            detail = str(result.get("content"))
            if self._is_transient_upstream_error(detail):
                raise MiniMaxVisionTransientError(
                    "MiniMax understand_image encountered a transient "
                    "upstream transport failure"
                )
            raise MiniMaxVisionError(
                f"MiniMax understand_image failed: {detail}"
            )
        texts = [
            str(item.get("text") or "")
            for item in result.get("content") or []
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        content = "\n".join(text for text in texts if text).strip()
        if not content:
            raise MiniMaxVisionError("MiniMax understand_image returned no text")
        return content
