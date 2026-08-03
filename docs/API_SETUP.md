# API、凭据与封面运行环境

状态基线：**2026-08-01**。真实 Key、Cookie 和账号会话只保存在本机，不应写入本文、
`config.toml`、日志、截图或 Git。

## 凭据读取顺序

YouTube 和 MiniMax 都优先读取配置所指向的环境变量，其次读取当前 Windows 用户的
系统凭据库；主环境没有 `keyring` 时才使用当前用户绑定的 DPAPI 文件
`data/credentials.dpapi.json`。

状态和就绪接口只显示脱敏信息，不返回 Key 或 Cookie。保存凭据后应重新启动长期运行
的 Web/Worker 进程，避免旧进程继续持有过期环境。

## YouTube Data API v3

本项目只读取公开视频、频道和搜索元数据，API Key 即可；不代表项目获得了视频内容
的转载权。

官方入口：

- [YouTube Data API 概览](https://developers.google.com/youtube/v3/getting-started)
- [YouTube Data API 参考](https://developers.google.com/youtube/v3/docs)
- [Google Cloud API Library](https://console.cloud.google.com/apis/library/youtube.googleapis.com)
- [Google Cloud Credentials](https://console.cloud.google.com/apis/credentials)

配置示例：

```toml
[youtube]
api_key_env = "YOUTUBE_DATA_API_KEY"
region_code = "US"
relevance_language = "zh-Hans"
max_results = 25
```

推荐保存与验证：

```powershell
transfer-hub youtube-save-key
transfer-hub youtube-status
transfer-hub youtube-probe
```

临时环境变量：

```powershell
$env:YOUTUBE_DATA_API_KEY = "你的 Key"
```

删除本机凭据：

```powershell
transfer-hub youtube-delete-key
```

主题发现和视频雷达需要官方 API。关注频道发现没有 Key 时可以尝试 `yt-dlp`，但这不是
所有搜索功能的等价替代。

## MiniMax

必须同时确认区域和 Key 产品：

- `region = "cn"`：中国区；`region = "global"`：国际区；
- `credential_product = "token_plan"` 或 `pay_as_you_go`；两类 Key 不可互换。

官方入口：

- [MiniMax API 前置准备](https://platform.minimaxi.com/docs/guides/quickstart-preparation)
- [Token Plan 概要](https://platform.minimaxi.com/docs/token-plan/intro)
- [中国区 OpenAI 兼容接口](https://platform.minimaxi.com/docs/api-reference/text-chat-openai)
- [国际区 OpenAI 兼容接口](https://platform.minimax.io/docs/api-reference/text-chat-openai)

配置示例：

```toml
[minimax]
enabled = true
region = "cn"
credential_product = "token_plan"
api_key_env = "MINIMAX_API_KEY"
model = "MiniMax-M3"
timeout_seconds = 60
max_transient_attempts = 6
```

保存、验证和删除：

```powershell
transfer-hub minimax-save-key
transfer-hub minimax-status
transfer-hub minimax-probe
transfer-hub minimax-delete-key
```

临时注入：

```powershell
$env:MINIMAX_API_KEY = "你的 Key"
```

`minimax-probe` 会执行一个小型真实生成请求并验证结构契约，可能消耗少量额度。只
保存 Key 或只成功获取模型列表不代表生产生成可用。

MiniMax 当前用于：选题 Agent、候选标题/简介、视频雷达展示标题、字幕翻译、发音或
语义配音计划、封面视觉理解和排版选择。各阶段有独立输入哈希，不能把一个阶段的结果
当作另一个阶段的正式产物。

## 视频雷达标题翻译

`youtube.radar` 每批最多翻译 8 个标题。只有完整、顺序一致的批次才写入候选元数据：

```text
metadata.radar_title_translation
  protocol = youtube-radar-title-zh-cn-v1
  title_zh = ...
  display_scope = youtube_radar_only
```

失败批次记录错误并在后续扫描时重试。候选 `title` 不变；正常制作始终从原始 YouTube
标题和完整字幕重新生成 B 站物料。

## MiniMax + ComfyUI 封面链路

AI 封面生产路径：

1. 下载原始缩略图为 `origin_cover.jpg`；
2. MiniMax `understand_image` 识别文字、主体、构图和风格；
3. 本机 ComfyUI/Flux 只清除需要替换的原文字；
4. MiniMax 生成并选择三套中文排版；
5. Pillow 使用本机中文字体确定性渲染；
6. 校验尺寸、文件和输入指纹后注册正式 `cover`。

示例配置：

```toml
[cover]
width = 1920
height = 1080
brand = "知识译站"
accent = "#00A1D6"
ai_enabled = true

[cover_typography]
comfyui_url = "http://127.0.0.1:8188"
timeout_seconds = 1200
unet = "flux-2-klein-base-4b.safetensors"
clip = "qwen_3_4b.safetensors"
vae = "flux2-vae.safetensors"
steps = 20

[minimax]
vision_command = "uvx"
vision_package = "minimax-coding-plan-mcp"
vision_timeout_seconds = 120
```

生成：

```powershell
transfer-hub generate-cover <candidate-id>
transfer-hub generate-cover <candidate-id> `
  --reference "D:\references\style.png" `
  --prompt "只做中文本地化，不改变人物、构图和配色"
```

API：

```http
POST /candidates/{candidate_id}/cover
Content-Type: application/json

{
  "prompt": "只做中文本地化，不改变人物、构图和配色",
  "reference_image": "D:\\references\\style.png"
}
```

没有显式参考图时使用候选 `thumbnail_url`；两者都不存在时明确失败，不允许退化成无关
文生图。视觉理解、清底、排版和最终渲染分别缓存，后段失败不会重跑哈希匹配的前段。

## B 站会话

B 站登录不使用上述 API Key。控制台通过以下入口管理本机登录会话：

- `GET /settings/bilibili-auth`；
- `POST /settings/bilibili-auth/start`；
- `GET /settings/bilibili-auth/qr`；
- `GET /bilibili/publisher/status`；
- `POST /bilibili/publisher/probe`。

二维码和 Cookie 不应复制进文档。发布探针可能访问外部服务，真实投稿仍要求
`app.publish_enabled=true` 和完整质量门禁。

## 一次性就绪检查

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m transfer_hub.cli readiness
```

同等 API 为 `GET /readiness`。就绪只说明技术依赖可用，不证明内容授权有效。
