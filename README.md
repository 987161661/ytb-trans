# YouTube → Bilibili Transfer Hub

新增的 B 站账号/视频去重验证、软剔除规则与使用命令见
[`docs/DEDUPE.md`](docs/DEDUPE.md)。

可视化管理后台、TrendRadar 热点适配、智能预加工 Agent 和租约任务队列见
[`docs/PRODUCTION_ARCHITECTURE.md`](docs/PRODUCTION_ARCHITECTURE.md)。
20 条关注来源 + 10 条同主题拓展的随机选题批次、Pi/MiniMax 选题编辑智能体、评分缓存和反馈权重见
[`docs/TOPIC_SELECTION.md`](docs/TOPIC_SELECTION.md)。

面向**自有、明确授权或许可证允许转载演绎**内容的自动化工作台。系统把
KrillinAI 和 social-auto-upload 当作可替换组件，提供候选发现、12 小时表现预测、
中文本地化、封面/简介预加工、人工审批、B 站发布和结果反馈闭环。

> 新安装默认关闭发布。启用完整生产任务后，系统可以自动发布，但每条视频仍必须同时
> 满足：合法授权状态、`authorization_ref` 非空、人工批准、当前质量门禁通过和
> `app.publish_enabled=true`。

## 当前纵向切片

```text
关注博主 / 主题热门雷达
          ↓
候选视频 + 来源元数据 + 授权状态
          ↓
12 小时播放/点赞/评论预测（样本不足时明确使用 baseline）
          ↓
获取原封面 → MiniMax 视觉分析/选案 → 本机 ComfyUI 清底 → 本地中文字体渲染
          ↓
原作声明/内容简介
          ↓
人工审批
          ↓
MiniMax-M3 全文翻译 → BS-RoFormer 保留 BGM/SFX
          ↓
MiniMax Speech 2.8 语义段落配音 → KrillinAI 中文字幕渲染
          ↓
social-auto-upload: Bilibili upload-video
          ↓
发布 12 小时后抓取指标 → 计算 SMAPE/成功率 → 重新训练 MLP
```

B 站投稿由本机 `biliup` 运行时执行。发布预检会校验最终视频、封面、简介、
登录会话和投稿参数；真实投稿固定使用自制类型 `copyright=1`，并在简介保留原始
YouTube 链接写入 `source`。后台不会把 Cookie 内容返回给浏览器。

每次本地化和发布都会保存输入哈希、开始/结束时间、状态和响应收据。KrillinAI
适配器只调用下载、配音和渲染三个明确阶段。

## 目录

- `src/transfer_hub/discovery.py`：关注博主与 YouTube 热门主题雷达。
- `src/transfer_hub/predictor.py`：可审计的 NumPy 多输出 MLP。
- `src/transfer_hub/preprocess.py`：原封面获取、图片校验、模板回退和转载简介。
- `src/transfer_hub/adapters/minimax_vision.py`：MiniMax 原封面理解与中文化编辑方案。
- `src/transfer_hub/adapters/comfyui_cover.py`：本机 ComfyUI/Flux 原文清除与干净底图生成。
- `src/transfer_hub/cover_typography.py`：MiniMax 三案选型与确定性中文字体渲染。
- `src/transfer_hub/adapters/`：两个上游组件的防腐层。
- `src/transfer_hub/storage.py`：SQLite 队列、产物、预测、实绩和运行收据。
- `components/KrillinAI`：视频下载、中文 TTS 与字幕渲染组件；生产字幕由
  MiniMax-M3 全文翻译阶段生成后再交给它。
- `components/social-auto-upload`：Bilibili 登录及投稿组件。

## 安装

Windows PowerShell：

```powershell
.\scripts\bootstrap.ps1
```

也可以只安装主控层：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
Copy-Item config.example.toml config.toml
.\.venv\Scripts\transfer-hub.exe init
```

主题雷达需要设置 YouTube Data API 密钥：

```powershell
$env:YOUTUBE_DATA_API_KEY = "..."
```

密钥只从环境变量读取，不要写进仓库。关注博主有 `channel_id` 且配置 API Key
时使用官方 API；否则尝试使用本机 `yt-dlp` 读取频道列表。

## 使用

导入4个默认观察频道（生物、物理、数学、AI）：

```powershell
transfer-hub list-creator-presets
transfer-hub seed-creator-presets
```

这些预置全部是 `license_status=unknown`，只能进入候选观察和分析，不能发布。

添加一个获得书面转载和译制授权的频道：

```powershell
transfer-hub add-creator `
  --name "Example Science" `
  --url "https://www.youtube.com/@ExampleScience/videos" `
  --channel-id "UCxxxxxxxx" `
  --topics "物理,天文,科普" `
  --license-status authorized `
  --authorization-ref "contracts/example-science-2026.pdf"
```

发现候选：

```powershell
transfer-hub discover-followed
transfer-hub discover-topic "space science explainer"
transfer-hub list-candidates
```

预加工、审批并检查真实命令计划：

```powershell
transfer-hub prepare <candidate-id> --intro "本期解释黑洞信息悖论的核心争议。"
transfer-hub approve <candidate-id>
transfer-hub localize <candidate-id>
```

安装并配置 KrillinAI 后，增加 `--execute` 执行本地化。完成产物检查后，发布命令
默认仍为 dry-run：

```powershell
transfer-hub localize <candidate-id> --execute
transfer-hub publish <candidate-id>
```

确认账号、标题、封面、简介、授权和成片均无误后，把 `config.toml` 的
`publish_enabled` 改为 `true`，再显式执行：

```powershell
transfer-hub publish <candidate-id> --execute
```

如果上传输出没有返回 BV 号，可手动绑定：

```powershell
transfer-hub bind-publication <candidate-id> --bvid BVxxxxxxxxxx
transfer-hub monitor-once
```

建议用 Windows 任务计划程序每 10–15 分钟运行 `scripts/run-monitor.ps1`。
只有发布已满 12 小时的稿件才会被采集；达到 `prediction_min_samples` 后自动训练。
后台指标中的“预测成功”定义为播放、点赞、评论三项平均 SMAPE 不超过
`prediction_success_smape`（默认 30%），不是笼统的“爆款准确率”。

启动 API：

```powershell
.\.venv\Scripts\uvicorn.exe transfer_hub.api:app --reload
```

Swagger：`http://127.0.0.1:8765/docs`

YouTube API 与 MiniMax 的官方申请入口、区域和密钥配置见
[`docs/API_SETUP.md`](docs/API_SETUP.md)。分阶段改进计划见
[`docs/IMPROVEMENT_PLAN.md`](docs/IMPROVEMENT_PLAN.md)。

## 预测边界

当前特征包括源站播放/点赞/评论、视频年龄、时长、标题长度、主题命中和互动率。
模型输出 B 站发布后 12 小时播放、点赞和评论。少于 20 条真实回填数据时采用低置信度
基线，不伪装成神经网络结论。生产扩展时建议增加账号历史表现、发布时间、分区、
封面嵌入、标题嵌入和节假日特征，并使用按时间切分的离线验证集，避免数据泄漏。

## 尚需账号侧配置

- KrillinAI 的 LLM、转写和 TTS provider 配置。
- social-auto-upload 的 Bilibili 扫码登录账号。
- YouTube Data API Key（仅热门主题雷达需要）。
- 每个来源的授权证明或许可链接。

这些凭据和人工登录无法安全地预置在项目骨架中。
