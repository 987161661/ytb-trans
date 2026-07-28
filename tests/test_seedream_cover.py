from __future__ import annotations

import base64
import json
import urllib.request
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import httpx
from PIL import Image

from transfer_hub.adapters.minimax_vision import MiniMaxVisionClient
from transfer_hub.adapters import minimax_vision
from transfer_hub.adapters.seedream import (
    DEFAULT_MODEL,
    SeedreamClient,
    SeedreamTransientError,
    endpoint_for,
)
from transfer_hub.config import Settings, load_settings
from transfer_hub.models import Candidate, LicenseStatus
from transfer_hub.preprocess import CoverRenderer
from transfer_hub.service import TransferService


def image_b64(size: tuple[int, int] = (1280, 720)) -> str:
    buffer = BytesIO()
    Image.new("RGB", size, (44, 70, 110)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def test_seedream_pro_request_uses_reference_without_unsupported_fields(
    tmp_path: Path,
) -> None:
    reference = tmp_path / "reference.png"
    Image.new("RGB", (1280, 720), (20, 40, 80)).save(reference)
    calls = []

    def transport(endpoint, headers, payload, timeout):
        calls.append((endpoint, headers, payload, timeout))
        return {
            "model": DEFAULT_MODEL,
            "created": 123,
            "data": [{"b64_json": image_b64(), "size": "1920x1080"}],
            "usage": {"generated_images": 1, "input_images": 1},
        }

    output = tmp_path / "generated.png"
    result = SeedreamClient(
        "secret-key", transport=transport
    ).generate(
        prompt="Create a 16:9 cover background",
        output=output,
        size="1920x1080",
        reference_images=[reference],
    )

    assert output.is_file()
    assert result["reference_images"] == 1
    assert calls[0][0] == endpoint_for("ap-southeast-1")
    assert calls[0][1]["Authorization"] == "Bearer secret-key"
    assert calls[0][2]["model"] == DEFAULT_MODEL
    assert calls[0][2]["image"].startswith("data:image/png;base64,")
    assert calls[0][2]["response_format"] == "b64_json"
    assert calls[0][2]["output_format"] == "png"
    assert "stream" not in calls[0][2]
    assert "sequential_image_generation" not in calls[0][2]
    assert "guidance_scale" not in calls[0][2]


def test_seedream_china_region_uses_volcengine_ark_endpoint() -> None:
    assert endpoint_for("cn-beijing") == (
        "https://ark.cn-beijing.volces.com/api/v3/images/generations"
    )


def test_seedream_retries_one_transient_failure(tmp_path: Path) -> None:
    attempts = 0

    def transport(_endpoint, _headers, _payload, _timeout):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise SeedreamTransientError("temporary 429")
        return {"data": [{"b64_json": image_b64()}]}

    SeedreamClient("key", transport=transport).generate(
        prompt="cover",
        output=tmp_path / "generated.png",
        size="1920x1080",
    )
    assert attempts == 2


def test_seedream_http_transport_uses_configured_https_proxy(
    tmp_path: Path, monkeypatch
) -> None:
    observed: dict = {}

    class Response:
        status_code = 200
        text = ""

        @staticmethod
        def json():
            return {"data": [{"b64_json": image_b64()}]}

    class Client:
        def __init__(self, **kwargs):
            observed.update(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        @staticmethod
        def post(_endpoint, **_kwargs):
            return Response()

    monkeypatch.setattr(httpx, "Client", Client)
    SeedreamClient(
        "key",
        https_proxy="http://127.0.0.1:7890",
    ).generate(
        prompt="cover",
        output=tmp_path / "generated.png",
        size="1920x1080",
    )

    assert observed["proxy"] == "http://127.0.0.1:7890"


def test_cover_reference_download_uses_configured_https_proxy(
    tmp_path: Path, monkeypatch
) -> None:
    image = BytesIO()
    Image.new("RGB", (1280, 720), (20, 40, 80)).save(image, format="JPEG")
    observed: dict = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        @staticmethod
        def read():
            return image.getvalue()

    class Opener:
        @staticmethod
        def open(_request, timeout):
            observed["timeout"] = timeout
            return Response()

    def build_opener(handler):
        observed["proxies"] = handler.proxies
        return Opener()

    monkeypatch.setattr(urllib.request, "build_opener", build_opener)
    renderer = CoverRenderer(
        1920,
        1080,
        "brand",
        "#00A1D6",
        "http://127.0.0.1:7890",
    )
    renderer.download_reference(
        "https://img.example/cover.jpg",
        tmp_path / "cover.jpg",
    )

    assert observed["proxies"] == {
        "http": "http://127.0.0.1:7890",
        "https": "http://127.0.0.1:7890",
    }


def test_network_https_proxy_loads_from_config(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        '[app]\ndatabase = "data.db"\n'
        '[network]\nhttps_proxy = "http://127.0.0.1:7890"\n',
        encoding="utf-8",
    )

    assert (
        load_settings(config_path).network_https_proxy
        == "http://127.0.0.1:7890"
    )


def test_minimax_vision_plan_preserves_style_and_localizes_text(
    tmp_path: Path,
) -> None:
    reference = tmp_path / "origin.jpg"
    Image.new("RGB", (1280, 720), (10, 30, 60)).save(reference)
    observed = {}

    def vision_transport(image, prompt, timeout):
        observed.update({"image": image, "prompt": prompt, "timeout": timeout})
        return """{
          "detected_text": [
            {"source": "HOW BLACK HOLES BEND LIGHT", "chinese": "黑洞如何弯曲光"}
          ],
          "seedream_prompt": "以输入封面为唯一参考，保持人物、黑洞、构图、配色、光影和字体风格不变。只将原位置的 HOW BLACK HOLES BEND LIGHT 替换为“黑洞如何弯曲光”，匹配原文字号、颜色、描边和排版，删除原英文，不添加其他内容。"
        }"""

    result = MiniMaxVisionClient(
        api_key="key",
        region="cn",
        transport=vision_transport,
    ).localize_cover(
        reference,
        {
            "title": "How black holes bend light",
            "topic": "physics",
            "creator_name": "Science",
        },
        additional_instruction="中文要简洁。",
    )

    assert observed["image"] == reference
    assert "尽量保持原图风格" in observed["prompt"]
    assert "只把识别出的原文字替换为对应中文" in observed["prompt"]
    assert "中文要简洁" in observed["prompt"]
    assert result["detected_text"][0]["chinese"] == "黑洞如何弯曲光"
    assert "黑洞如何弯曲光" in result["seedream_prompt"]


def test_minimax_mcp_uses_official_image_source_argument(
    tmp_path: Path, monkeypatch
) -> None:
    reference = tmp_path / "origin.jpg"
    Image.new("RGB", (1280, 720), (10, 30, 60)).save(reference)
    captured = {}

    class FakeProcess:
        def __init__(self, *args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs

        def communicate(self, wire, timeout):
            captured["wire"] = wire
            captured["timeout"] = timeout
            result = {
                "jsonrpc": "2.0",
                "id": 2,
                "result": {
                    "content": [{"type": "text", "text": '{"ok":true}'}],
                    "isError": False,
                },
            }
            return json.dumps(result) + "\n", ""

    monkeypatch.setattr(minimax_vision.subprocess, "Popen", FakeProcess)
    client = MiniMaxVisionClient(api_key="key", region="cn")
    content = client._mcp_transport(reference, "analyze", 30)
    messages = [json.loads(line) for line in captured["wire"].splitlines()]
    arguments = messages[2]["params"]["arguments"]

    assert content == '{"ok":true}'
    assert arguments["image_source"] == str(reference.resolve())
    assert "image_url" not in arguments


def test_minimax_vision_accepts_detailed_chinese_text_plan(
    tmp_path: Path,
) -> None:
    reference = tmp_path / "origin.jpg"
    Image.new("RGB", (1280, 720), (10, 30, 60)).save(reference)
    prose = (
        "原封面采用深色背景，右侧是人物半身像，左侧有白色粗体英文标题。"
        "请将标题 THE FUTURE OF AI 替换成“人工智能的未来”，保持原标题的"
        "位置、字号、粗细、白色描边和投影不变。人物身份、表情、背景、构图、"
        "光影和其余视觉元素全部保持不变，不添加其他文字。"
    )
    result = MiniMaxVisionClient(
        api_key="key",
        region="cn",
        transport=lambda _image, _prompt, _timeout: prose,
    ).localize_cover(reference, {"title": "The future of AI"})

    assert result["response_format"] == "minimax_text"
    assert result["detected_text"] == []
    assert "人工智能的未来" in result["seedream_prompt"]
    assert "以输入的原视频封面为唯一参考" in result["seedream_prompt"]


def test_prepare_generates_ai_cover_and_reuses_receipt(tmp_path: Path) -> None:
    settings = Settings(
        root=tmp_path,
        database=tmp_path / "data.db",
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
        minimax_api_key="minimax-test-key",
        cover_ai_enabled=True,
        cover_seedream_api_key="test-key",
        cover_width=1920,
        cover_height=1080,
    )
    service = TransferService(settings)
    service.initialize()
    item = Candidate(
        id="candidate-cover",
        source_id="source-cover",
        source_url="https://youtube.example/watch?v=cover",
        creator_id="creator",
        creator_name="Science Creator",
        title="How black holes bend light",
        topic="physics",
        published_at=datetime.now(timezone.utc).isoformat(),
        license_status=LicenseStatus.AUTHORIZED,
        authorization_ref="contract://cover",
    )
    service.ingest(item)
    reference = tmp_path / "reference.png"
    Image.new("RGB", (1280, 720), (10, 30, 60)).save(reference)
    seedream_calls = 0
    vision_calls = 0
    observed_seedream_prompt = ""

    def vision_transport(_image, _prompt, _timeout):
        nonlocal vision_calls
        vision_calls += 1
        return """{
          "detected_text": [
            {"source": "HOW BLACK HOLES BEND LIGHT", "chinese": "黑洞如何弯曲光"}
          ],
          "seedream_prompt": "以输入封面为唯一参考，保持黑洞主体、背景、构图、配色、光影和字体风格不变，只把 HOW BLACK HOLES BEND LIGHT 替换为“黑洞如何弯曲光”，放在原位置并匹配原字体大小、颜色、描边和排版；删除原英文，不添加新物体、Logo、水印或额外文案。"
        }"""

    def transport(_endpoint, _headers, payload, _timeout):
        nonlocal seedream_calls, observed_seedream_prompt
        seedream_calls += 1
        observed_seedream_prompt = payload["prompt"]
        return {
            "model": DEFAULT_MODEL,
            "data": [{"b64_json": image_b64(), "size": "1920x1080"}],
            "usage": {"generated_images": 1, "input_images": 1},
        }

    service.minimax_vision.transport = vision_transport
    service.seedream._transport = transport
    first = service.prepare(
        item.id,
        cover_prompt="突出黑洞和弯曲的星光。",
        cover_reference=str(reference),
    )
    second = service.generate_cover(
        item.id,
        prompt="突出黑洞和弯曲的星光。",
        reference_image=str(reference),
    )

    assert Path(first["cover"]).is_file()
    assert first["cover_generation"]["provider"] == "seedream"
    assert Path(first["cover_generation"]["prompt"]).is_file()
    assert Path(first["cover_generation"]["generated"]).is_file()
    assert Path(first["cover_generation"]["reference"]).name == "origin_cover.jpg"
    assert Path(first["cover_generation"]["localization_plan"]).is_file()
    assert first["cover_generation"]["detected_text"] == [
        {
            "source": "HOW BLACK HOLES BEND LIGHT",
            "chinese": "黑洞如何弯曲光",
        }
    ]
    assert "黑洞如何弯曲光" in observed_seedream_prompt
    assert first["cover"].endswith("cover.png")
    assert second["cached"] is True
    assert vision_calls == 1
    assert seedream_calls == 1
    assert service.store.artifacts(item.id)["cover"] == first["cover"]


def test_ai_cover_requires_original_reference(tmp_path: Path) -> None:
    settings = Settings(
        root=tmp_path,
        database=tmp_path / "data.db",
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
        minimax_api_key="minimax-test-key",
        cover_ai_enabled=True,
        cover_seedream_api_key="seedream-test-key",
    )
    service = TransferService(settings)
    service.initialize()
    item = Candidate(
        id="candidate-no-cover",
        source_id="source-no-cover",
        source_url="https://youtube.example/watch?v=no-cover",
        creator_id="creator",
        creator_name="Science Creator",
        title="No thumbnail",
        topic="science",
        published_at=datetime.now(timezone.utc).isoformat(),
        license_status=LicenseStatus.AUTHORIZED,
        authorization_ref="contract://cover",
    )
    service.ingest(item)

    try:
        service.generate_cover(item.id)
    except ValueError as exc:
        assert "requires the original thumbnail" in str(exc)
    else:
        raise AssertionError("AI cover generation should require an original cover")


def test_existing_downloaded_reference_is_reused_after_later_stage_failure(
    tmp_path: Path,
) -> None:
    settings = Settings(
        root=tmp_path,
        database=tmp_path / "data.db",
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
        minimax_api_key="minimax-test-key",
        cover_ai_enabled=True,
        cover_seedream_api_key="seedream-test-key",
    )
    service = TransferService(settings)
    service.initialize()
    item = Candidate(
        id="candidate-recovery",
        source_id="source-recovery",
        source_url="https://youtube.example/watch?v=recovery",
        creator_id="creator",
        creator_name="Science Creator",
        title="Recovery",
        topic="science",
        thumbnail_url="https://img.example/original.jpg",
        published_at=datetime.now(timezone.utc).isoformat(),
        license_status=LicenseStatus.AUTHORIZED,
        authorization_ref="contract://cover",
    )
    service.ingest(item)
    workdir = settings.work_dir / item.id
    workdir.mkdir(parents=True)
    reference = workdir / "origin_cover.jpg"
    Image.new("RGB", (1280, 720), (10, 30, 60)).save(reference)
    service.cover.download_reference = lambda *_args: (_ for _ in ()).throw(
        AssertionError("cached original cover should not be downloaded again")
    )
    service.minimax_vision.transport = lambda *_args: (_ for _ in ()).throw(
        RuntimeError("stop after reference recovery")
    )

    try:
        service.generate_cover(item.id)
    except RuntimeError as exc:
        assert "stop after reference recovery" in str(exc)
    else:
        raise AssertionError("test should stop after confirming reference reuse")
