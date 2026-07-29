from __future__ import annotations

import base64
import binascii
import time
from pathlib import Path
from typing import Any, Callable

import httpx


DEFAULT_MODEL = "dola-seedream-5-0-pro-260628"
REGION_ENDPOINTS = {
    "cn-beijing": "https://ark.cn-beijing.volces.com/api/v3/images/generations",
    "ap-southeast-1": "https://ark.ap-southeast.bytepluses.com/api/v3/images/generations",
    "eu-west-1": "https://ark.eu-west-1.bytepluses.com/api/v3/images/generations",
}


class SeedreamError(RuntimeError):
    pass


class SeedreamTransientError(SeedreamError):
    pass


Transport = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


def endpoint_for(region: str) -> str:
    try:
        return REGION_ENDPOINTS[region]
    except KeyError as exc:
        allowed = ", ".join(sorted(REGION_ENDPOINTS))
        raise ValueError(
            f"unsupported Seedream region={region!r}; expected one of: {allowed}"
        ) from exc


class SeedreamClient:
    """Small synchronous adapter for BytePlus ModelArk image generation."""

    def __init__(
        self,
        api_key: str,
        *,
        region: str = "ap-southeast-1",
        model: str = DEFAULT_MODEL,
        timeout_seconds: float = 180,
        watermark: bool = False,
        https_proxy: str = "",
        transport: Transport | None = None,
    ):
        self.api_key = api_key
        self.region = region
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.watermark = watermark
        self.https_proxy = https_proxy.strip()
        self.endpoint = endpoint_for(region)
        self._transport = transport or self._http_transport

    def status(self) -> dict[str, Any]:
        return {
            "configured": bool(self.api_key),
            "region": self.region,
            "model": self.model,
            "endpoint": self.endpoint,
            "key_hint": self._key_hint(),
        }

    def generate(
        self,
        *,
        prompt: str,
        output: Path,
        size: str,
        reference_images: list[Path | str] | None = None,
    ) -> dict[str, Any]:
        if not self.api_key:
            raise SeedreamError(
                "Seedream is enabled but ARK_API_KEY is not configured"
            )
        prompt = prompt.strip()
        if not prompt:
            raise ValueError("Seedream prompt cannot be empty")
        references = [
            self._image_input(item) for item in (reference_images or [])
        ]
        if len(references) > 10:
            raise ValueError("Seedream 5.0 Pro accepts at most 10 reference images")

        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "size": size,
            "response_format": "b64_json",
            "output_format": "png",
            "watermark": self.watermark,
        }
        if references:
            payload["image"] = references[0] if len(references) == 1 else references

        response = self._request(payload)
        data = response.get("data")
        if not isinstance(data, list) or len(data) != 1:
            raise SeedreamError("Seedream response did not contain exactly one image")
        image = data[0]
        if not isinstance(image, dict):
            raise SeedreamError("Seedream returned an invalid image object")
        if image.get("error"):
            raise SeedreamError(
                "Seedream image generation failed: "
                f"{self._error_message(image['error'])}"
            )
        encoded = image.get("b64_json")
        if not isinstance(encoded, str) or not encoded:
            raise SeedreamError("Seedream response omitted b64_json image data")
        try:
            content = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise SeedreamError("Seedream returned invalid base64 image data") from exc
        if not content:
            raise SeedreamError("Seedream returned an empty image")

        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(content)
        return {
            "output": str(output),
            "model": response.get("model") or self.model,
            "created": response.get("created"),
            "size": image.get("size") or size,
            "output_format": image.get("output_format") or "png",
            "reference_images": len(references),
            "usage": response.get("usage") or {},
        }

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        for attempt in range(2):
            try:
                result = self._transport(
                    self.endpoint, headers, payload, self.timeout_seconds
                )
                if not isinstance(result, dict):
                    raise SeedreamError("Seedream returned a non-object response")
                if result.get("error"):
                    raise SeedreamError(
                        "Seedream request failed: "
                        f"{self._error_message(result['error'])}"
                    )
                return result
            except SeedreamTransientError:
                if attempt:
                    raise
                time.sleep(0.25)
        raise AssertionError("unreachable")

    def _http_transport(
        self,
        endpoint: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: float,
    ) -> dict[str, Any]:
        try:
            with httpx.Client(
                proxy=self.https_proxy or None,
                trust_env=False,
                timeout=httpx.Timeout(timeout, connect=min(timeout, 30)),
            ) as client:
                response = client.post(endpoint, headers=headers, json=payload)
        except httpx.TransportError as exc:
            raise SeedreamTransientError(f"Seedream transport failed: {exc}") from exc
        if response.status_code in {408, 409, 429} or response.status_code >= 500:
            raise SeedreamTransientError(
                f"Seedream HTTP {response.status_code}: {response.text[:500]}"
            )
        if response.status_code >= 400:
            raise SeedreamError(
                f"Seedream HTTP {response.status_code}: {response.text[:1000]}"
            )
        try:
            return response.json()
        except ValueError as exc:
            raise SeedreamError("Seedream returned non-JSON content") from exc

    @staticmethod
    def _image_input(value: Path | str) -> str:
        if isinstance(value, str) and value.startswith(("http://", "https://", "data:")):
            return value
        path = Path(value)
        if not path.is_file():
            raise FileNotFoundError(f"Seedream reference image does not exist: {path}")
        suffix = path.suffix.lower().lstrip(".")
        mime = "jpeg" if suffix in {"jpg", "jpeg"} else suffix
        if mime not in {"jpeg", "png", "webp", "bmp", "tiff", "gif", "heic", "heif"}:
            raise ValueError(f"unsupported Seedream reference image format: {path.suffix}")
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:image/{mime};base64,{encoded}"

    def _key_hint(self) -> str:
        if not self.api_key:
            return ""
        return f"••••{self.api_key[-4:]}"

    @staticmethod
    def _error_message(error: Any) -> str:
        if not isinstance(error, dict):
            return str(error)
        return f"{error.get('code', 'unknown')}: {error.get('message', error)}"
