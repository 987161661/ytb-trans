from __future__ import annotations

import hashlib
import json
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
from PIL import Image


class ComfyUICoverError(RuntimeError):
    pass


class ComfyUICoverClient:
    """Generate a text-free cover plate with the local Flux 2 Klein workflow."""

    protocol = "comfyui-flux2-klein-cleanplate-v2-16x9"

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8188",
        timeout_seconds: float = 1200,
        unet: str = "flux-2-klein-base-4b.safetensors",
        clip: str = "qwen_3_4b.safetensors",
        vae: str = "flux2-vae.safetensors",
        steps: int = 20,
        target_width: int = 1280,
        target_height: int = 720,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = max(30.0, float(timeout_seconds))
        self.unet = unet
        self.clip = clip
        self.vae = vae
        self.steps = max(1, int(steps))
        self.target_width = max(640, int(target_width))
        self.target_height = max(360, int(target_height))

    def status(self) -> dict[str, Any]:
        try:
            with httpx.Client(trust_env=False, timeout=5) as client:
                response = client.get(f"{self.base_url}/system_stats")
            ready = response.is_success
        except httpx.HTTPError:
            ready = False
        return {
            "configured": bool(self.base_url),
            "ready": ready,
            "base_url": self.base_url,
            "protocol": self.protocol,
            "unet": self.unet,
            "clip": self.clip,
            "vae": self.vae,
            "steps": self.steps,
            "target_width": self.target_width,
            "target_height": self.target_height,
        }

    def generate_clean_plate(
        self,
        reference: Path,
        output: Path,
        *,
        source_texts: list[str],
    ) -> dict[str, Any]:
        if not reference.is_file():
            raise FileNotFoundError(f"cover reference does not exist: {reference}")
        normalized = [text.strip() for text in source_texts if text.strip()]
        if not normalized:
            raise ValueError("clean-plate generation requires source text to remove")
        digest = hashlib.sha256(reference.read_bytes()).hexdigest()
        suffix = reference.suffix.lower() or ".png"
        upload_name = f"transfer-hub-{digest[:16]}{suffix}"
        seed = int(
            hashlib.sha256(
                (digest + "\n" + "\n".join(normalized)).encode("utf-8")
            ).hexdigest()[:15],
            16,
        )
        prompt = self._clean_plate_prompt(normalized)
        client_id = f"transfer-hub-{uuid.uuid4()}"
        timeout = httpx.Timeout(
            self.timeout_seconds,
            connect=min(self.timeout_seconds, 30),
        )
        try:
            with httpx.Client(trust_env=False, timeout=timeout) as client:
                uploaded = self._upload(client, reference, upload_name)
                workflow = self.build_workflow(
                    uploaded_image=uploaded,
                    prompt=prompt,
                    seed=seed,
                )
                queued = client.post(
                    f"{self.base_url}/prompt",
                    json={"prompt": workflow, "client_id": client_id},
                )
                queued.raise_for_status()
                prompt_id = str(queued.json().get("prompt_id") or "").strip()
                if not prompt_id:
                    raise ComfyUICoverError("ComfyUI omitted prompt_id")
                image_info = self._wait_for_output(client, prompt_id)
                rendered = client.get(
                    f"{self.base_url}/view",
                    params={
                        "filename": image_info["filename"],
                        "subfolder": image_info.get("subfolder", ""),
                        "type": image_info.get("type", "output"),
                    },
                )
                rendered.raise_for_status()
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(rendered.content)
                try:
                    client.post(
                        f"{self.base_url}/free",
                        json={"unload_models": True, "free_memory": True},
                        timeout=10,
                    )
                except httpx.HTTPError:
                    pass
        except httpx.HTTPError as exc:
            raise ComfyUICoverError(f"ComfyUI cover request failed: {exc}") from exc
        try:
            with Image.open(output) as image:
                image.verify()
            with Image.open(output) as image:
                width, height = image.size
        except (OSError, ValueError) as exc:
            raise ComfyUICoverError("ComfyUI returned an invalid image") from exc
        if width < 640 or height < 360:
            raise ComfyUICoverError(
                f"ComfyUI clean plate is too small: {width}x{height}"
            )
        return {
            "protocol": self.protocol,
            "output": str(output),
            "prompt_id": prompt_id,
            "source_texts": normalized,
            "prompt": prompt,
            "seed": seed,
            "model": {
                "unet": self.unet,
                "clip": self.clip,
                "vae": self.vae,
                "steps": self.steps,
            },
            "image": {"width": width, "height": height},
            "target": {
                "width": self.target_width,
                "height": self.target_height,
            },
        }

    def build_workflow(
        self, *, uploaded_image: str, prompt: str, seed: int
    ) -> dict[str, Any]:
        return {
            "1": {
                "class_type": "LoadImage",
                "inputs": {"image": uploaded_image},
            },
            "2": {
                "class_type": "ImageScaleToTotalPixels",
                "inputs": {
                    "image": ["1", 0],
                    "upscale_method": "nearest-exact",
                    "megapixels": 1.0,
                    "resolution_steps": 1,
                },
            },
            "3": {
                "class_type": "GetImageSize",
                "inputs": {"image": ["2", 0]},
            },
            "4": {
                "class_type": "UNETLoader",
                "inputs": {
                    "unet_name": self.unet,
                    "weight_dtype": "default",
                },
            },
            "5": {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": self.clip,
                    "type": "flux2",
                    "device": "default",
                },
            },
            "6": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": self.vae},
            },
            "7": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": prompt, "clip": ["5", 0]},
            },
            "8": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": "", "clip": ["5", 0]},
            },
            "9": {
                "class_type": "VAEEncode",
                "inputs": {"pixels": ["2", 0], "vae": ["6", 0]},
            },
            "10": {
                "class_type": "ReferenceLatent",
                "inputs": {"conditioning": ["7", 0], "latent": ["9", 0]},
            },
            "11": {
                "class_type": "ReferenceLatent",
                "inputs": {"conditioning": ["8", 0], "latent": ["9", 0]},
            },
            "12": {
                "class_type": "EmptyFlux2LatentImage",
                "inputs": {
                    "width": self.target_width,
                    "height": self.target_height,
                    "batch_size": 1,
                },
            },
            "13": {
                "class_type": "RandomNoise",
                "inputs": {"noise_seed": seed},
            },
            "14": {
                "class_type": "CFGGuider",
                "inputs": {
                    "model": ["4", 0],
                    "positive": ["10", 0],
                    "negative": ["11", 0],
                    "cfg": 5.0,
                },
            },
            "15": {
                "class_type": "KSamplerSelect",
                "inputs": {"sampler_name": "euler"},
            },
            "16": {
                "class_type": "Flux2Scheduler",
                "inputs": {
                    "steps": self.steps,
                    "width": self.target_width,
                    "height": self.target_height,
                },
            },
            "17": {
                "class_type": "SamplerCustomAdvanced",
                "inputs": {
                    "noise": ["13", 0],
                    "guider": ["14", 0],
                    "sampler": ["15", 0],
                    "sigmas": ["16", 0],
                    "latent_image": ["12", 0],
                },
            },
            "18": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["17", 0], "vae": ["6", 0]},
            },
            "19": {
                "class_type": "SaveImage",
                "inputs": {
                    "images": ["18", 0],
                    "filename_prefix": "transfer-hub/cover_cleanplate",
                },
            },
        }

    def _upload(
        self, client: httpx.Client, reference: Path, upload_name: str
    ) -> str:
        with reference.open("rb") as handle:
            response = client.post(
                f"{self.base_url}/upload/image",
                files={"image": (upload_name, handle, self._mime(reference))},
                data={"type": "input", "subfolder": "transfer-hub", "overwrite": "true"},
            )
        response.raise_for_status()
        payload = response.json()
        name = str(payload.get("name") or upload_name)
        subfolder = str(payload.get("subfolder") or "transfer-hub").strip("/")
        return f"{subfolder}/{name}" if subfolder else name

    def _wait_for_output(
        self, client: httpx.Client, prompt_id: str
    ) -> dict[str, Any]:
        deadline = time.monotonic() + self.timeout_seconds
        while time.monotonic() < deadline:
            response = client.get(f"{self.base_url}/history/{prompt_id}")
            response.raise_for_status()
            history = response.json().get(prompt_id)
            if not history:
                time.sleep(0.5)
                continue
            status = history.get("status") or {}
            if status.get("status_str") == "error":
                messages = status.get("messages") or []
                raise ComfyUICoverError(
                    "ComfyUI clean-plate workflow failed: "
                    + json.dumps(messages[-2:], ensure_ascii=False)[:2000]
                )
            images = (
                (history.get("outputs") or {}).get("19", {}).get("images") or []
            )
            if images and isinstance(images[0], dict):
                return images[0]
            if status.get("completed"):
                raise ComfyUICoverError(
                    "ComfyUI completed without a clean-plate image"
                )
            time.sleep(0.5)
        raise ComfyUICoverError(
            f"ComfyUI clean-plate generation timed out after "
            f"{self.timeout_seconds:g}s"
        )

    @staticmethod
    def _clean_plate_prompt(source_texts: list[str]) -> str:
        quoted = ", ".join(json.dumps(text, ensure_ascii=False) for text in source_texts)
        return (
            "Edit only the original title text regions in the reference image. "
            f"Completely erase these exact title strings: {quoted}. "
            "Leave no replacement text and no fake glyphs. Reconstruct the background "
            "naturally through the cleared title regions. Preserve every person, object, "
            "formula, diagram, grid line, color, glow, texture, and all other pixels as "
            "closely as possible. The final image must contain no large replacement title "
            "and no new text."
        )

    @staticmethod
    def _mime(path: Path) -> str:
        suffix = path.suffix.lower()
        return {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".webp": "image/webp",
        }.get(suffix, "application/octet-stream")
