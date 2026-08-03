# YouTube → Bilibili Transfer Hub

面向自有内容、明确授权内容或许可证允许转载演绎内容的本地自动化工作台。它把
YouTube 候选发现、20+10 同主题选题、B 站去重、中文字幕、中文配音、封面和简介、
质量门禁、B 站投稿以及发布后反馈组织成可审计、可恢复的生产链路。

当前状态基线：**2026-08-03**。完整文档入口见
[`docs/README.md`](docs/README.md)。

## 当前真实行为

控制台提供运行总览、链路监控、视频雷达、博主管理、模块插件、模块测试和运行依赖
页面。模块插件页左侧只列模块名、版本和冲突标记；点选后展示该模块负责什么、不能做
什么、如何验证，以及接口和精确依赖。底层同时提供结构化 Agent 契约，任何依赖冲突
都会阻断相关生产入口。视频雷达每次进入会重新洗牌，主要展示未关注频道的视频，并支持：

- 查看 MiniMax 翻译的中文展示标题、原始标题和 YouTube 发布日期；
- 将视频加入候选制作队列；
- 将频道加入关注清单，并以明确的操作者动作更新应用内授权状态。

雷达中文标题保存在 `metadata.radar_title_translation`，作用域固定为
`youtube_radar_only`。候选的 `title` 始终是原始 YouTube 标题；进入选题、智能文案、
本地化和投稿链路时不会复用雷达中文标题。

运行总览的“启动持续产出”会创建或复用一个高优先级 `production.campaign`，默认
目标为持续产出，直到取消或遇到必须人工处理的阻断。Campaign 现在是短周期调度器，
默认维持 `WIP=5`：先完成五条候选的选片和评分，其中一条作为当前生产焦点、其余四条
形成可持续补位的预备窗口。任一候选离开在途集合后，Campaign 会在下一次短 tick 优先
补选、评分并恢复五条窗口。它把候选拆成独立、可恢复的 `candidate.production.dag` 根任务，让多条
视频位于不同制作阶段。每个候选再物化为持久化阶段 DAG：初始审批 → 本地化 →
全文标题分析 → 封面/简介并行 → 最终审批 → 质检 → 发布。单条视频内部仍保留以下并行：

- MiniMax 字幕语义批次并行；
- 中文字幕与 BS-RoFormer 音轨分离并行；
- 封面与简介并行；
- 单视频内部的语音片段合成并行。

Worker 默认启动 5 个消费槽。GPU 分轨、视频级配音/渲染和 ComfyUI 封面共享 20 GiB
显存预算：默认分别申报 8、12、8 GiB，只要活动任务申报值合计不超过预算即可并行；
超预算的任务停留在当前阶段延期排队且不消耗重试次数。B 站发布仍使用独立单路租约。取消
Campaign 会级联取消仍在排队或运行的候选及阶段任务。上游失败会阻断下游，修复并
重试上游后下游自动恢复排队。配置和后续细粒度拆分计划见
[`docs/IMPROVEMENT_PLAN.md`](docs/IMPROVEMENT_PLAN.md)。

## 生产链路

```text
关注频道 + YouTube 同主题扩展 + 可选 TrendRadar 灵感源
  → 20 条关注来源 + 10 条同主题新来源统一评分
  → B 站去重、授权与自动/人工审批门禁
  → 中文字幕翻译 ─┐
                   ├→ 配音 → 混音 → 渲染
     音轨分离 ─────┘
  → 标题制作 → 封面与简介并行生成
  → 成片质量门禁 → B 站发布 → 下一轮选题
```

示例配置默认 `publish_enabled=false`、`unattended_mode=false` 和
`embedded_worker=false`。本机 `config.toml` 可以不同；点击产出循环前应查看
“运行依赖”页面，因为同时开启无人值守和发布后会产生真实外部投稿。

发布仍受以下硬门禁约束：

- 候选具有可接受的授权状态和非空 `authorization_ref`；
- 候选通过审批门禁；`unattended_mode=true` 时可由系统执行自动审批，但仍检查授权
  和去重；
- 当前本地化、封面、简介和成片质量门禁通过；
- `app.publish_enabled=true`，发布插件和 B 站登录会话就绪。

应用内的 `user-confirmed://watchlist-entry/...` 回执表示操作者在控制台确认了授权
状态，不替代合同、许可证或法律判断。

## 模块边界

历史 `storage.py` 与 `dubbing/voxcpm.py` 现在都只是兼容导入门面：SQLite 的表族实现位于 `persistence/`，VoxCPM 的契约、规划、客户端、校验与流水线实现位于独立的 `dubbing/voxcpm_*` 模块。新代码不得再向这两个门面加入业务规则。

运行时通过 `TransferHubCompositionRoot` 装配插件和应用用例。正式能力边界包括：

- `ContentSource`：YouTube、TrendRadar；
- `DuplicateDetector`：B 站与本地去重；
- `ContentIntelligence`：MiniMax 标题、简介、标签及雷达标题翻译；
- `CoverProducer`：MiniMax 视觉理解 + ComfyUI 清底 + Pillow 中文排版；
- `SubtitleTranslator`：可恢复的 MiniMax 字幕翻译；
- `AudioSeparator`：BS-RoFormer；
- `VideoLocalization`：新任务只允许 `youtome` 与 `youdub`；退役的 `native` 仅保留持久旧任务恢复适配；
- `Publisher`、`MetricsCollector`、`PerformanceModel`、`FeedbackDataProvider`、`FeedbackAnalyst`。

组合根通过显式 `TransferHubDependencies` 对象图装配应用模块；候选、重复证据、产物、
任务和播放策略分别有窄仓储接口。持久任务目录按发现、本地化、生产、反馈四类 registrar
组合。创作者授权、发现/雷达、去重、候选入队/评分/审批/包装、字幕、分轨、本地化、
20+10 选题、活动状态和发布均由独立应用模块拥有。`TransferService` 仅保留旧脚本与旧
持久任务所需的转发入口；Web、CLI、插件和新生产 DAG 直接调用模块。

本地化运行控制器和本地化质检现在分别以
`LocalizationApplication`、`LocalizationQualityApplication` 存在。内部模块另由
`InternalModuleCatalog` 管理，仅使用 `x.y.z` 内部语义版本；质量模块精确依赖语义切分
模块版本。切分实现升级而质检规则尚未复核时，系统会显示版本冲突，并拒绝本地化、
质检、单条生产和连续生产入队。

默认本地化引擎可通过 `PUT /settings/localization-engine` 在 `youtome` 与 `youdub` 间
持久切换。切换只影响新生产 DAG；已经开始的运行继续使用冻结的引擎、profile、配置
指纹和 YouToMe 内部模块锁。

模块装配台区分精确版本依赖与架构关系。`dependencies` 冲突会阻断执行；`contains`、
`implements`、`selects`、`orchestrates` 用于表达包含、实现选择和调度关系。YouToMe 与
YouDub 以正式引擎卡显示，YouToMe 的六个内部模块在清单中按包含关系缩进。

多阶段编排仍由应用用例负责，不被伪装成一个浅插件。详细边界见
[`docs/MODULAR_ARCHITECTURE.md`](docs/MODULAR_ARCHITECTURE.md)。

## 安装与启动

Windows PowerShell：

```powershell
.\scripts\bootstrap.ps1
```

脚本创建主虚拟环境、安装项目和开发依赖、准备运行工具、尝试构建 KrillinAI CLI、
安装 social-auto-upload，并在缺少本机配置时复制安全示例。

初始化或检查：

```powershell
.\.venv\Scripts\transfer-hub.exe init
.\.venv\Scripts\transfer-hub.exe readiness
```

启动控制台和独立 Worker：

```powershell
.\scripts\run-dashboard.ps1
.\scripts\run-worker.ps1
```

也可以使用 `启动管理后台.cmd` 和 `启动任务工作器.cmd`。控制台地址：
`http://127.0.0.1:8765/`；OpenAPI：`http://127.0.0.1:8765/docs`。

生产部署建议保持 `embedded_worker=false`，分别守护 Web 与 Worker。单进程本地调试
才使用内嵌 Worker。

## 凭据与依赖

YouTube 与 MiniMax Key 推荐保存到当前 Windows 用户的凭据库：

```powershell
transfer-hub youtube-save-key
transfer-hub minimax-save-key
transfer-hub youtube-status
transfer-hub minimax-status
transfer-hub youtube-probe
transfer-hub minimax-probe
```

环境变量 `YOUTUBE_DATA_API_KEY` 和 `MINIMAX_API_KEY` 优先于凭据库。不要把真实 Key、
Cookie 或授权材料提交到 Git。B 站通过控制台登录页维护本机会话。

配置与官方申请入口见 [`docs/API_SETUP.md`](docs/API_SETUP.md)。

## 常用手工命令

```powershell
transfer-hub list-creators
transfer-hub list-candidates
transfer-hub select-topic-batch
transfer-hub dedupe-all
transfer-hub prepare <candidate-id>
transfer-hub approve <candidate-id>
transfer-hub localize <candidate-id> --execute
transfer-hub publish <candidate-id>             # dry-run
transfer-hub publish <candidate-id> --execute   # 真实投稿，需发布开关
transfer-hub list-jobs
transfer-hub monitor-once
```

完整命令以 `transfer-hub --help` 和各子命令 `--help` 为准。

面向编码智能体的故障回归入口见
[`docs/MODULE_TESTING.md`](docs/MODULE_TESTING.md)。它把故障库产物冻结为只用于评估的黄金样例，隔离运行单个模块，并以 JSON 回执和退出码报告结果；它不是生产重试入口。

## 测试

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m pytest
```

真实 MiniMax、YouTube、ComfyUI、音频模型和 B 站投稿属于外部集成，不会因为单元测试
通过就自动视为就绪；运行前仍应检查 `/readiness`。
