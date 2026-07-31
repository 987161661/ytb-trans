from __future__ import annotations

import base64
import json
import urllib.request
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import httpx
import pytest
from PIL import Image

from transfer_hub.adapters.comfyui_cover import ComfyUICoverClient
from transfer_hub.adapters.minimax import MiniMaxClient, MiniMaxTransientError
from transfer_hub.adapters.minimax_vision import (
    MiniMaxVisionClient,
    MiniMaxVisionTransientError,
)
from transfer_hub.adapters import minimax_vision
from transfer_hub.adapters.seedream import (
    DEFAULT_MODEL,
    SeedreamClient,
    SeedreamTransientError,
    endpoint_for,
)
from transfer_hub.config import Settings, load_settings
from transfer_hub.cover_typography import (
    LocalTypographyRenderer,
    primary_title_replacement,
    request_typography_plan,
    validate_typography_plan,
)
from transfer_hub.models import Candidate, LicenseStatus
from transfer_hub.preprocess import CoverReferenceTransientError, CoverRenderer
from transfer_hub.service import TransferService


def image_b64(size: tuple[int, int] = (1280, 720)) -> str:
    buffer = BytesIO()
    Image.new("RGB", size, (44, 70, 110)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def typography_plan(title: str = "数学") -> dict:
    variants = []
    for variant_id, (font, accent, color) in enumerate(
        (
            ("yahei_bold", "offset_echo", "#FF00D9"),
            ("simhei", "corner_brackets", "#00E5FF"),
            ("kaiti", "underline", "#FFF4FF"),
        ),
        1,
    ):
        variants.append(
            {
                "id": variant_id,
                "name": f"方案{variant_id}",
                "concept": "结合原封面配色与数学主题形成清晰的标题视觉方向。",
                "title": title,
                "font_id": font,
                "font_size_px": 220,
                "letter_spacing_px": 12,
                "center_x_ratio": 0.5,
                "center_y_ratio": 0.52,
                "rotation_deg": 0,
                "fill": {"type": "solid", "colors": [color]},
                "stroke": {"width_px": 6, "color": "#FFFFFF"},
                "shadow": {
                    "offset_x_px": 4,
                    "offset_y_px": 6,
                    "blur_px": 10,
                    "color": "#30002A",
                    "opacity": 0.5,
                },
                "glow": {
                    "radius_px": 16,
                    "color": color,
                    "opacity": 0.4,
                },
                "texture": {"type": "none", "intensity": 0},
                "accent": {
                    "type": accent,
                    "color": color,
                    "width_px": 5,
                    "offset_px": 16,
                },
                "thumbnail_reason": "粗笔画与高对比描边保证缩略图仍可快速读清标题。",
            }
        )
    return {
        "design_context": {
            "cover_style": "深紫背景配合霓虹洋红数学公式，具有理性与赛博感。",
            "theme_connection": "字体结构和坐标装饰直接呼应数学与函数图像主题。",
            "thumbnail_rule": "高对比描边和克制辉光保证小尺寸下仍能读清。",
        },
        "title_box": {
            "x0_ratio": 0.1,
            "y0_ratio": 0.36,
            "x1_ratio": 0.9,
            "y1_ratio": 0.68,
        },
        "selected_id": 2,
        "selection_reason": "第二案以冷色坐标框对抗暖紫背景，主题联系最直接且缩略图对比度最高。",
        "variants": variants,
    }


def test_typography_request_keeps_transport_retry_separate_from_contract_repair(
    tmp_path: Path,
) -> None:
    reference = tmp_path / "reference.png"
    Image.new("RGB", (1280, 720), (20, 40, 80)).save(reference)
    invalid = typography_plan("数学")
    invalid["variants"][0]["font_size_px"] = 601
    calls: list[dict] = []

    class FakeMiniMax:
        def generate_json_candidate(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise MiniMaxTransientError("empty stream")
            if len(calls) == 2:
                return invalid, json.dumps(invalid, ensure_ascii=False)
            valid = typography_plan("数学")
            return valid, json.dumps(valid, ensure_ascii=False)

    plan, _raw = request_typography_plan(
        FakeMiniMax(),
        reference,
        candidate={"title": "All of mathematics", "topic": "mathematics"},
        source_title="All of mathematics",
        chinese_title="数学",
        cover_style_summary="深色数学封面",
    )

    assert plan["variants"][0]["font_size_px"] == 220
    assert len(calls) == 3
    assert "校验错误是：ValueError: font_size_px must be 48..600" in calls[2]["prompt"]
    assert "只修正违反 Schema 的参数" in calls[2]["prompt"]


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


def test_seedream_retries_remote_protocol_disconnect(
    tmp_path: Path, monkeypatch
) -> None:
    attempts = 0

    class Response:
        status_code = 200
        text = ""

        @staticmethod
        def json():
            return {"data": [{"b64_json": image_b64()}]}

    class Client:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        @staticmethod
        def post(endpoint, **_kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                request = httpx.Request("POST", endpoint)
                raise httpx.RemoteProtocolError(
                    "Server disconnected without sending a response.",
                    request=request,
                )
            return Response()

    monkeypatch.setattr(httpx, "Client", Client)
    SeedreamClient("key").generate(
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
    assert observed["trust_env"] is False


def test_seedream_direct_transport_ignores_system_proxy(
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
    SeedreamClient("key").generate(
        prompt="cover",
        output=tmp_path / "generated.png",
        size="1920x1080",
    )

    assert observed["proxy"] is None
    assert observed["trust_env"] is False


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


def test_cover_reference_download_falls_back_to_windows_curl(
    tmp_path: Path, monkeypatch
) -> None:
    image = BytesIO()
    Image.new("RGB", (1280, 720), (20, 40, 80)).save(image, format="JPEG")
    observed = {}
    renderer = CoverRenderer(
        1920,
        1080,
        "brand",
        "#00A1D6",
        "http://127.0.0.1:7890",
    )
    monkeypatch.setattr(
        renderer,
        "_open",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            OSError("SSL unexpected EOF")
        ),
    )
    monkeypatch.setattr(
        "transfer_hub.preprocess.sys.platform",
        "win32",
    )
    monkeypatch.setattr(
        "transfer_hub.preprocess.shutil.which",
        lambda name: "curl.exe",
    )

    def run(command, **_kwargs):
        observed["command"] = command
        return type(
            "Result",
            (),
            {"returncode": 0, "stdout": image.getvalue(), "stderr": b""},
        )()

    monkeypatch.setattr("transfer_hub.preprocess.subprocess.run", run)

    output = renderer.download_reference(
        "https://img.example/cover.jpg",
        tmp_path / "cover.jpg",
    )

    assert output.is_file()
    assert "--retry-all-errors" in observed["command"]
    assert "http://127.0.0.1:7890" in observed["command"]


def test_cover_reference_network_failure_is_deferred_not_permanent(
    tmp_path: Path, monkeypatch
) -> None:
    renderer = CoverRenderer(1920, 1080, "brand", "#00A1D6")
    monkeypatch.setattr(
        renderer,
        "_download_bytes",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            OSError("SSL unexpected EOF")
        ),
    )

    with pytest.raises(CoverReferenceTransientError) as caught:
        renderer.download_reference(
            "https://img.example/cover.jpg",
            tmp_path / "cover.jpg",
        )

    assert caught.value.retry_after_seconds == 60


def test_minimax_vision_repairs_unescaped_quotes_without_losing_detected_text(
    tmp_path: Path,
) -> None:
    reference = tmp_path / "reference.jpg"
    Image.new("RGB", (1280, 720), (20, 40, 80)).save(
        reference, format="JPEG"
    )
    raw = (
        '{"detected_text":[{"source":"Can You Evolve to FLY?",'
        '"chinese":"人类能进化出飞行能力吗？"}],'
        '"seedream_prompt":"只将英文"Can You Evolve to FLY?"替换为'
        '"人类能进化出飞行能力吗？"，保持人物、背景、构图、配色、'
        '光影、字体大小、描边、阴影和排版不变，不增加其他内容。"}'
    )
    client = MiniMaxVisionClient(
        api_key="configured-secret",
        region="cn",
        transport=lambda *_args: raw,
    )

    result = client.localize_cover(
        reference,
        {
            "title": "Could Humans Evolve Flight?",
            "topic": "biology",
            "creator_name": "Creator",
        },
    )

    assert result["response_format"] == "repaired_json"
    assert result["detected_text"] == [
        {
            "source": "Can You Evolve to FLY?",
            "chinese": "人类能进化出飞行能力吗？",
        }
    ]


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


def test_cover_https_proxy_can_bypass_global_proxy(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        '[app]\ndatabase = "data.db"\n'
        '[network]\nhttps_proxy = "http://127.0.0.1:7890"\n'
        '[cover]\nhttps_proxy = ""\n',
        encoding="utf-8",
    )

    settings = load_settings(config_path)

    assert settings.network_https_proxy == "http://127.0.0.1:7890"
    assert settings.cover_seedream_https_proxy == ""


def test_cover_typography_settings_are_explicit_and_default_off(
    tmp_path: Path,
) -> None:
    default_path = tmp_path / "default.toml"
    enabled_path = tmp_path / "enabled.toml"
    default_path.write_text("[app]\ndatabase='data.db'\n", encoding="utf-8")
    enabled_path.write_text(
        "[app]\ndatabase='data.db'\n"
        "[cover_typography]\n"
        "enabled=true\n"
        "comfyui_url='http://127.0.0.1:8288/'\n"
        "steps=17\n",
        encoding="utf-8",
    )

    assert load_settings(default_path).cover_typography_enabled is False
    enabled = load_settings(enabled_path)
    assert enabled.cover_typography_enabled is True
    assert enabled.cover_comfyui_url == "http://127.0.0.1:8288"
    assert enabled.cover_comfyui_steps == 17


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
    assert captured["args"][0] == [
        "uvx",
        "--with",
        "mcp>=1.6,<2",
        "minimax-coding-plan-mcp",
        "-y",
    ]
    assert arguments["image_source"] == str(reference.resolve())
    assert "image_url" not in arguments


def test_minimax_mcp_passes_configured_proxy_to_child_environment(
    tmp_path: Path, monkeypatch
) -> None:
    reference = tmp_path / "origin.jpg"
    Image.new("RGB", (1280, 720), (10, 30, 60)).save(reference)
    captured = {}

    class FakeProcess:
        def __init__(self, *args, **kwargs):
            captured["env"] = kwargs["env"]

        def communicate(self, wire, timeout):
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
    client = MiniMaxVisionClient(
        api_key="key",
        region="cn",
        https_proxy="http://127.0.0.1:7890",
    )

    assert client._mcp_transport(reference, "analyze", 30) == '{"ok":true}'
    assert captured["env"]["HTTPS_PROXY"] == "http://127.0.0.1:7890"
    assert captured["env"]["HTTP_PROXY"] == "http://127.0.0.1:7890"
    assert captured["env"]["https_proxy"] == "http://127.0.0.1:7890"
    assert captured["env"]["http_proxy"] == "http://127.0.0.1:7890"


def test_minimax_vision_classifies_official_vlm_tls_failure_as_transient() -> None:
    raw = (
        "Failed to perform VLM analysis: Request failed: "
        "HTTPSConnectionPool(host='api.minimaxi.com', port=443): "
        "Max retries exceeded with url: /v1/coding_plan/vlm "
        "(Caused by SSLError(SSLEOFError(8, "
        "'EOF occurred in violation of protocol (_ssl.c:1017)')))"
    )

    with pytest.raises(MiniMaxVisionTransientError) as caught:
        MiniMaxVisionClient(api_key="key", region="cn").parse_cover_plan(raw)

    assert caught.value.retry_after_seconds == 60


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


def test_local_typography_contract_selects_minimax_choice_and_renders(
    tmp_path: Path,
) -> None:
    plan = validate_typography_plan(typography_plan(), "数学")
    clean = tmp_path / "clean.png"
    output = tmp_path / "cover.png"
    Image.new("RGB", (1280, 720), (72, 4, 62)).save(clean)

    result = LocalTypographyRenderer().render(
        clean, output, title="数学", plan=plan
    )

    assert output.is_file()
    assert Image.open(output).size == (1280, 720)
    assert result["selected_id"] == 2
    assert result["selected_name"] == "方案2"
    assert result["font_id"] == "simhei"


def test_typography_contract_preserves_multicolor_and_wide_accent_intent() -> None:
    raw = typography_plan()
    raw["variants"][0]["fill"] = {
        "type": "solid",
        "colors": ["#FFF4FF", "#FF00D9"],
    }
    raw["variants"][0]["accent"]["width_px"] = 24

    normalized = validate_typography_plan(raw, "数学")

    first = normalized["variants"][0]
    assert first["fill"]["type"] == "vertical_gradient"
    assert first["fill"]["colors"] == ["#FFF4FF", "#FF00D9"]
    assert first["accent"]["width_px"] == 24


def test_typography_contract_accepts_zero_sized_disabled_accent() -> None:
    raw = typography_plan()
    raw["variants"][0]["accent"] = {
        "type": "none",
        "color": "#000000",
        "width_px": 0,
        "offset_px": 0,
    }

    normalized = validate_typography_plan(raw, "数学")

    assert normalized["variants"][0]["accent"]["type"] == "none"
    assert normalized["variants"][0]["accent"]["width_px"] == 0
    assert normalized["variants"][0]["accent"]["offset_px"] == 0


def test_typography_contract_allows_minimax_to_converge_on_one_visual_direction() -> None:
    raw = typography_plan()
    for variant in raw["variants"]:
        variant["font_id"] = "yahei_bold"
        variant["accent"] = {
            "type": "underline",
            "color": "#FFCC00",
            "width_px": 8,
            "offset_px": 12,
        }

    normalized = validate_typography_plan(raw, "数学")

    assert {item["font_id"] for item in normalized["variants"]} == {
        "yahei_bold"
    }
    assert {item["accent"]["type"] for item in normalized["variants"]} == {
        "underline"
    }


def test_typography_contract_normalizes_minimax_scalar_color_and_numbers() -> None:
    raw = typography_plan()
    raw["title_box"]["x0_ratio"] = "0.1"
    raw["variants"][0]["font_size_px"] = "220"
    raw["variants"][0]["fill"] = {
        "type": "solid",
        "colors": "#FFF4FF",
    }

    normalized = validate_typography_plan(raw, "数学")

    assert normalized["title_box"]["x0_ratio"] == 0.1
    assert normalized["variants"][0]["font_size_px"] == 220
    assert normalized["variants"][0]["fill"]["colors"] == ["#FFF4FF"]


def test_primary_title_and_comfyui_workflow_are_deterministic() -> None:
    replacement = primary_title_replacement(
        {
            "detected_text": [
                {"source": "x", "chinese": "x"},
                {"source": "MATHEMATICS", "chinese": "数学"},
            ]
        }
    )
    client = ComfyUICoverClient(steps=17)
    workflow = client.build_workflow(
        uploaded_image="transfer-hub/origin.jpg",
        prompt="remove title",
        seed=123,
    )

    assert replacement["source"] == "MATHEMATICS"
    assert replacement["chinese"] == "数学"
    assert workflow["1"]["inputs"]["image"] == "transfer-hub/origin.jpg"
    assert workflow["13"]["inputs"]["noise_seed"] == 123
    assert workflow["16"]["inputs"]["steps"] == 17
    assert workflow["12"]["inputs"]["width"] == 1280
    assert workflow["12"]["inputs"]["height"] == 720
    assert workflow["16"]["inputs"]["width"] == 1280
    assert workflow["16"]["inputs"]["height"] == 720
    assert workflow["19"]["class_type"] == "SaveImage"


def test_primary_title_returns_none_when_detected_text_does_not_change() -> None:
    assert (
        primary_title_replacement(
            {
                "detected_text": [
                    {"source": "2025", "chinese": "2025"},
                    {"source": "2026", "chinese": "2026"},
                ]
            }
        )
        is None
    )


def test_generate_cover_preserves_source_when_no_text_needs_localization(
    tmp_path: Path,
) -> None:
    settings = Settings(
        root=tmp_path,
        database=tmp_path / "data.db",
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
        minimax_api_key="minimax-test-key",
        cover_ai_enabled=True,
        cover_typography_enabled=True,
    )
    service = TransferService(settings)
    service.initialize()
    item = Candidate(
        id="candidate-no-cover-text-change",
        source_id="source-no-cover-text-change",
        source_url="https://youtube.example/watch?v=no-cover-text-change",
        creator_id="creator",
        creator_name="Science Creator",
        title="The humans are not real",
        topic="technology",
        published_at=datetime.now(timezone.utc).isoformat(),
        license_status=LicenseStatus.AUTHORIZED,
        authorization_ref="contract://cover",
    )
    service.ingest(item)
    reference = tmp_path / "reference.png"
    Image.new("RGB", (480, 360), (21, 42, 63)).save(reference)
    vision_calls = 0
    clean_calls = 0

    def vision_transport(_image, _prompt, _timeout):
        nonlocal vision_calls
        vision_calls += 1
        return json.dumps(
            {
                "detected_text": [
                    {"source": "2025", "chinese": "2025"},
                    {"source": "2026", "chinese": "2026"},
                ],
                "seedream_prompt": (
                    "保留原封面的全部人物、年份标签、构图、颜色和视觉元素，"
                    "不添加或删除任何内容。"
                ),
            },
            ensure_ascii=False,
        )

    def clean_plate(*_args, **_kwargs):
        nonlocal clean_calls
        clean_calls += 1
        raise AssertionError("clean plate generation must be skipped")

    service.minimax_vision.transport = vision_transport
    service.comfyui_cover.generate_clean_plate = clean_plate

    first = service.generate_cover(item.id, reference_image=str(reference))
    second = service.generate_cover(item.id, reference_image=str(reference))

    assert first["provider"] == "source-cover-preserved"
    assert first["protocol"] == "source-cover-no-text-change-v1"
    assert first["localization_required"] is False
    assert first["reason"] == "no_translatable_text"
    assert first["primary_replacement"] is None
    assert first["image"] == {"width": 1280, "height": 960}
    assert second["cached"] is True
    assert vision_calls == 1
    assert clean_calls == 0
    with Image.open(first["cover"]) as generated:
        assert generated.getpixel((0, 0)) == (21, 42, 63)


def test_generate_cover_uses_minimax_selected_local_typography_and_caches(
    tmp_path: Path,
) -> None:
    settings = Settings(
        root=tmp_path,
        database=tmp_path / "data.db",
        work_dir=tmp_path / "work",
        model_path=tmp_path / "model.json",
        minimax_api_key="minimax-test-key",
        cover_ai_enabled=True,
        cover_typography_enabled=True,
    )
    service = TransferService(settings)
    service.initialize()
    item = Candidate(
        id="candidate-local-type",
        source_id="source-local-type",
        source_url="https://youtube.example/watch?v=local-type",
        creator_id="creator",
        creator_name="Science Creator",
        title="All of mathematics",
        topic="mathematics",
        published_at=datetime.now(timezone.utc).isoformat(),
        license_status=LicenseStatus.AUTHORIZED,
        authorization_ref="contract://cover",
    )
    service.ingest(item)
    reference = tmp_path / "reference.png"
    Image.new("RGB", (1280, 720), (72, 4, 62)).save(reference)
    vision_calls = 0
    clean_calls = 0

    def vision_transport(_image, prompt, _timeout):
        nonlocal vision_calls
        vision_calls += 1
        return json.dumps(
            {
                "detected_text": [
                    {"source": "MATHEMATICS", "chinese": "数学"}
                ],
                "seedream_prompt": (
                    "以输入封面为唯一参考，保持背景、构图、配色和图形不变，"
                    "只把 MATHEMATICS 替换成数学并删除原英文，不添加其他内容。"
                ),
            },
            ensure_ascii=False,
        )

    def m3_transport(_endpoint, _headers, _payload, _timeout):
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            typography_plan(), ensure_ascii=False
                        )
                    }
                }
            ],
            "base_resp": {"status_code": 0},
        }

    def clean_plate(reference_path, output, *, source_texts):
        nonlocal clean_calls
        clean_calls += 1
        Image.open(reference_path).save(output)
        return {
            "protocol": service.comfyui_cover.protocol,
            "output": str(output),
            "source_texts": source_texts,
            "prompt_id": "fake-prompt",
        }

    service.minimax_vision.transport = vision_transport
    service.minimax = MiniMaxClient(
        api_key="minimax-test-key",
        region="cn",
        transport=m3_transport,
    )
    service.comfyui_cover.generate_clean_plate = clean_plate
    first = service.generate_cover(
        item.id, reference_image=str(reference)
    )
    second = service.generate_cover(
        item.id, reference_image=str(reference)
    )

    assert Path(first["cover"]).is_file()
    assert first["provider"] == "minimax+comfyui+local-font"
    assert first["selected_typography_id"] == 2
    assert first["selected_typography_name"] == "方案2"
    assert first["primary_replacement"]["chinese"] == "数学"
    assert second["cached"] is True
    assert vision_calls == 1
    assert clean_calls == 1
