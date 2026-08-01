# API 申请与安全配置

## YouTube Data API v3

本项目当前只读取公开视频和频道元数据，使用 API Key 即可，不需要 OAuth。

官方入口：

1. [YouTube Data API v3 入门](https://developers.google.com/youtube/v3/getting-started)
2. [在 Google Cloud 启用 YouTube Data API v3](https://console.cloud.google.com/apis/library/youtube.googleapis.com)
3. [创建 API Key](https://console.cloud.google.com/apis/credentials)
4. [API 参考](https://developers.google.com/youtube/v3/docs)

操作步骤：

1. 登录 Google Cloud Console，新建或选择项目。
2. 在 API Library 中启用 `YouTube Data API v3`。
3. 进入 Credentials，创建 API Key。
4. 给 Key 增加 API 限制，只允许调用 YouTube Data API v3。
5. 如果部署服务器有固定出口 IP，再增加 IP 地址限制。
6. 使用项目命令将密钥保存到 Windows 凭据存储：

```powershell
transfer-hub youtube-save-key
```

验证：

```powershell
transfer-hub youtube-status
transfer-hub youtube-probe
```

项目优先使用系统 `keyring`；当主环境尚未安装 `keyring` 时，使用当前 Windows
用户绑定的 DPAPI 加密文件 `data/credentials.dpapi.json`。不要把 Key 写入
`config.toml`、截图、日志或 Git 仓库。

## MiniMax

官方入口：

- [中国区 API Key 前置准备](https://platform.minimaxi.com/docs/guides/quickstart-preparation)
- [中国区 Token Plan 快速接入](https://platform.minimaxi.com/docs/token-plan/quickstart)
- [中国区 OpenAI 兼容对话接口](https://platform.minimaxi.com/docs/api-reference/text-chat-openai)
- [国际区 OpenAI 兼容对话接口](https://platform.minimax.io/docs/api-reference/text-chat-openai)

接入前必须确认两个值：

1. 账户区域：`cn`（中国区）或 `global`（国际区）。
2. Key 产品：`token_plan` 或 `pay_as_you_go`。两类 Key 不互通。

编辑本地 `config.toml`：

```toml
[minimax]
enabled = true
region = "cn"
credential_product = "token_plan"
api_key_env = "MINIMAX_API_KEY"
model = "MiniMax-M3"
timeout_seconds = 60
```

推荐使用 Windows 凭据库保存新密钥，命令会隐藏输入：

```powershell
transfer-hub minimax-save-key
```

也可以只在当前终端临时注入：

```powershell
$env:MINIMAX_API_KEY = "你的 Key"
```

环境变量优先于凭据库。删除凭据库中的 Key：

```powershell
transfer-hub minimax-delete-key
```

先检查脱敏状态，再执行真实生成探针：

```powershell
transfer-hub minimax-status
transfer-hub minimax-probe
```

探针通过后，才对候选运行智能体：

```powershell
transfer-hub enrich <candidate-id>
transfer-hub prepare <candidate-id>
```

`minimax-probe` 与生产使用同一个 `/v1/chat/completions` 适配器，发送一个小型真实
生成请求，并要求结果满足 `OK` 契约。模型列表成功或仅保存配置不算接入成功。

## MiniMax + 本机 ComfyUI 视频封面本地化

AI 封面只有一条生产路径：

1. 下载候选视频的原始缩略图并保存为 `origin_cover.jpg`；
2. MiniMax Token Plan 官方 `understand_image` 识别图内文字与视觉风格，输出结构化中文化方案；
3. 本机 ComfyUI/Flux 仅清除待替换的原文，生成 `cover_cleanplate.png`；
4. MiniMax 根据原封面设计三套中文排版并选择最优方案；
5. 本地 Pillow 使用已配置的系统中文字体确定性渲染 `cover.png`；
6. 校验尺寸和文件有效性后，将它注册为候选的正式 `cover` 产物。

这条路径不依赖第二套远端图片生成接口。MiniMax 图片理解和排版设计共用 Token Plan
凭据；图像清底和最终文字渲染都在本机完成。

1. 在启动服务的同一终端注入 MiniMax Key：

```powershell
$env:MINIMAX_API_KEY = "你的 MiniMax Token Plan Key"
```

2. 启动本机 ComfyUI，并编辑本地 `config.toml`：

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
enabled = true
region = "cn"
credential_product = "token_plan"
api_key_env = "MINIMAX_API_KEY"
model = "MiniMax-M3"
vision_command = "uvx"
vision_package = "minimax-coding-plan-mcp"
vision_timeout_seconds = 120
```

3. 对已入库候选生成或重新生成封面：

```powershell
transfer-hub generate-cover <candidate-id>
transfer-hub generate-cover <candidate-id> `
  --reference "D:\references\style.png" `
  --prompt "只做中文本地化，不改变人物、构图、配色和字体风格"
```

智能体也可以调用本项目 API：

```http
POST /candidates/{candidate_id}/cover
Content-Type: application/json

{
  "prompt": "只做中文本地化，不改变人物、构图、配色和字体风格",
  "reference_image": "D:\\references\\style.png"
}
```

不传 `reference_image` 时，系统使用候选记录中的 `thumbnail_url`；两者都为空时
直接失败，不允许退化为文生图。最终产物包括 `origin_cover.jpg`、
`cover_localization_plan.json`、`cover_cleanplate.png`、`cover_typography_plan.json`、
`cover.png` 和 `cover_generation.json`。视觉分析、清底、排版设计和最终渲染分别按输入
指纹缓存；后一个阶段失败时不会重复执行已完成且指纹匹配的前置阶段。启用 AI 封面但
缺少 MiniMax Key、ComfyUI 不可用、参考图下载失败或生成结果无效时，阶段会明确失败并
写入运行回执，不会静默切换到另一套历史生成器。

官方参考：

- https://platform.minimaxi.com/docs/guides/token-plan-mcp-guide
