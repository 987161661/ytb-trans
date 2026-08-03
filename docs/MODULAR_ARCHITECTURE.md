# 模块化架构

状态基线：**2026-08-04**。

## 分层

```text
FastAPI / CLI / Worker
        ↓
TransferHubCompositionRoot
        ↓
TransferTaskCatalog + application use cases
        ↓
PluginRegistry / per-run localization engine registry
        ↓
InternalModuleCatalog（内部契约与精确版本装配）
        ↓
YouTube · MiniMax · ComfyUI · BS-RoFormer · VoxCPM
KrillinAI · YouDub · social-auto-upload · Bilibili
```

`TransferHubCompositionRoot` 负责装配主服务、队列、任务处理器和叶子能力插件。
`TransferTaskCatalog` 把持久任务类型映射到插件调用或多阶段应用用例。任务执行器只
依赖处理器映射，不直接知道 MiniMax、TrendRadar 或发布客户端。

多阶段生产编排不是插件。`production.campaign`、`candidate.production.dag`、阶段任务和本地化用例
负责状态转换、阶段顺序、缓存、门禁和恢复；插件只提供可替换的叶子能力。

## P0 模块化（已落地）

本阶段先切断最容易继续放大耦合的四条边界，并保持现有 SQLite 表、任务类型和外部行为兼容：

```text
TransferHubCompositionRoot
  -> TransferHubDependencies（显式运行时对象图）
  -> TransferService（兼容门面）
       -> CandidateIntelligenceApplication
       -> CreatorWatchlistApplication
       -> CandidateQueueApplication / CandidateScoringApplication
       -> CandidateApprovalApplication / CandidatePackagingApplication
       -> DiscoveryApplication / DuplicateScreeningApplication
       -> CoverProductionApplication
       -> CandidatePreparationApplication
       -> SubtitleTranslationApplication / AudioSeparationApplication
       -> LocalizationWorkflowApplication
       -> TopicSelectionApplication
       -> ProductionCampaignApplication
       -> PublicationApplication

TransferTaskCatalog
  -> DiscoveryTaskRegistrar
  -> LocalizationTaskRegistrar
  -> ProductionTaskRegistrar
  -> FeedbackTaskRegistrar

Application services
  -> CandidateCreatorRepository
  -> ArtifactReceiptRepository
  -> JobResourceRepository
  -> PlaybackStrategyRepository
  -> SelectionBatchRepository
  -> DuplicateEvidenceRepository
  -> PublicationAnalyticsRepository
  -> Store adapters -> SQLite
```

- 默认运行时对象统一在 `runtime/dependencies.py` 构造，`TransferService` 接收已装配依赖；直接构造服务的旧调用仍有兼容入口。
- 持久化仍使用同一 SQLite 数据库，但候选/博主、产物/回执、任务/资源、播放/策略分别通过窄仓储接口访问，业务用例不必依赖完整 `Store` API。
- `TransferTaskCatalog` 只负责组合；四个 registrar 分别拥有发现、翻译/本地化、生产、反馈任务映射，新增任务不再继续扩大单文件。
- MiniMax 候选分析与雷达标题翻译进入 `CandidateIntelligenceApplication`，模块自行拥有哈希、文件缓存和结果落库，不再通过服务回调访问这些细节。
- `CoverProductionApplication` 完整拥有策略提示词、原图获取、MiniMax 视觉理解、ComfyUI 清底、本地字体排版、缓存、产物回执和审批失效。`TransferService` 只保留兼容入口。
- `CandidatePreparationApplication` 拥有去重、语义增强、产物准备的阶段编排，以及本地化验收预检；调用方只需使用 `preprocess` 或 `prepare_for_localization_acceptance`。
- `TopicSelectionApplication` 拥有严格 20+10 候选冻结、主客观评分、模型缓存、恢复、赢家提交和新博主自动关注；外部接口只有 `create_batch`。
- `PublicationApplication` 拥有发布门禁、投稿计划/执行、BVID 绑定、指标快照、旧 12 小时兼容监控与模型训练反馈。真实上传仍由可替换发布 Adapter 执行。
- 插件适配器只暴露能力，不再承载上述用例语义。
- 缓存指纹、产物回执和既有任务名称保持不变。本阶段验证只使用本地假实现，没有触发 MiniMax、GPU 渲染或真实发布。

## 正式能力边界

| Capability | 当前实现 |
|---|---|
| `content_source` | `youtube.content-source`、`trendradar.content-source` |
| `duplicate_detector` | `bilibili.duplicate-detector`、`local.duplicate-detector` |
| `content_intelligence` | `minimax.content-intelligence` |
| `cover_producer` | `transfer-hub.cover-producer` |
| `subtitle_translator` | `minimax.subtitle-translator` |
| `audio_separator` | `bs-roformer.audio-separator` |
| `video_localization` | 新任务使用 `youtome`、`youdub`，按运行冻结；`native` 已退役，仅供持久旧任务恢复 |
| `publisher` | `bilibili-publisher` |
| `metrics_collector` | `bilibili-metrics` |
| `performance_model` | `engagement-performance-model` |
| `feedback_data_provider` | `transfer-hub.feedback-data-provider` |
| `feedback_analyst` | `minimax.feedback-analyst` |

## 发布反馈分析与策略调权

该子系统现在按四个 seam 组织：

```text
FeedbackDataProvider
  -> FeedbackAnalyst plugin
  -> StrategyCompiler (deterministic core)
  -> StrategyProfileProvider
  -> scoring / title / cover
```

- `transfer-hub.feedback-data-provider` 是正式数据插件；其内置 Adapter `StoreFeedbackDataProvider` 独占从 SQLite 组装冻结证据的查询细节，协调器只依赖其单一 `build` interface。
- `minimax.feedback-analyst` 是正式插件能力，可通过组合根白名单替换。插件只提交分析和建议，不能直接改权重。
- `StrategyCompiler` 是确定性核心模块，负责置信度门槛、调整幅度、20% challenger 上限和禁止修改发布策略等护栏。
- `StrategyProfileManager` 只负责版本、人工审批、激活与可逆 rollout；持久化通过 `StrategyRepository` interface 访问。
- 评分链路通过 `StrategyContext` 请求类型化分配，标题和封面通过 `StrategyAssignment` 读取同一份持久化策略上下文，不再分别解析任意 metadata 字典。
- 分析缓存指纹冻结证据、分析协议、插件 ID/版本和模型；替换分析插件或模型后不会误复用旧结果。

每个插件描述符包含 ID、版本、能力、可用 profile、配置 Schema、产物 Schema 和健康
状态。全局注册表只接受白名单 ID；测试或部署只能用相同 ID 替换内置实现，避免任务
载荷任意加载代码。

## 内部模块契约与版本门禁

外部 `PluginRegistry` 负责可替换的叶子适配器；内部 `InternalModuleCatalog` 负责进程内
业务模块装配，两者不能混用。每个内部模块声明：

- `module_id` 和仅供内部使用的 `x.y.z` 版本；
- 接口 ID 与接口版本；
- 输入、输出契约及各自版本；
- 对其他内部模块的精确版本依赖及依赖原因。
- 模块种类、真实包含父级，以及 `contains`、`implements`、`selects`、`orchestrates`
  架构关系；这些关系不会冒充精确版本依赖；
- 面向操作者的能力说明：负责什么、明确不负责什么、如何验证及应查看的证据；
- 面向智能体的结构化 `agent_contract`：`can`、`cannot`、`verify`、输入输出、精确依赖和
  `block_execution` 冲突策略和结构化架构关系。

依赖解析会报告缺失、版本不匹配和循环依赖。冲突不会让控制台失效，但会阻止本地化、
质检、单条生产或连续生产开始。`GET /modules` 和 `/dashboard.modules` 返回相同诊断快照。
控制台模块页直接读取轻量的 `GET /modules`，不等待播放反馈、雷达或生产总览聚合完成；
左侧只作为模块名、版本和冲突标记的索引；真实属于引擎内部的模块按包含关系缩进。
点选后在信息区展开能力卡、验证方法、架构关系和技术契约。

语义切分的安装版本定义在 `dubbing/semantic_speech.py` 实现附近；本地化质检在自己的
契约中固定期望版本。因此切分规则升级只会先改变切分模块版本，质检在完成规则复核并
发布新版本前保持冲突状态，避免旧质检误读新切分输出。

### 两级注册表

叶子能力在组合根的全局 `PluginRegistry` 中注册。端到端本地化引擎则在每次运行时
创建只允许当前选定实现的小型注册表。新任务入口只接受 `youtome`/`youdub`；`native`
不再出现在配置、接口、命令行或模块装配台，仅由持久旧任务显式进入恢复适配。每次运行冻结：

- 引擎 ID 与版本；
- profile；
- 配置指纹；
- 输入哈希；
- 质量门禁版本。
- YouToMe 内部六个模块槽位的 provider ID、provider 版本、接口版本、产物 Schema 和
  模块锁指纹。

因此活动运行中不能自动切换引擎，也不会把一个引擎的缓存误当作另一个引擎的结果。
`PUT /settings/localization-engine` 可在 `youtome` 与 `youdub` 间持久切换默认值；切换只
影响尚未物化的新生产 DAG。DAG 会把引擎和 profile 写入阶段任务，重试不会跟随后来
变化的全局默认值。跨引擎检查点不兼容时，必须保留原运行并创建新的本地化运行。

## 本地化引擎

`VideoLocalizationEngine` 的统一输入包含候选、源地址、语言、工作目录、profile、
幂等键和检查点；统一必选产物是：

- `final_video`；
- `target_subtitle`；
- `engine_receipt`。

`YoutomeLocalizationEngine` 封装 Transfer Hub 自有模块化链路：源输入、并行语义字幕、
语义切分、BS-RoFormer、VoxCPM 和 KrillinAI/FFmpeg。当前字幕翻译与音频分离 provider
可注入替换；源输入、语义切分、配音和渲染先作为具名内置槽冻结，尚未开放外部 provider
注入。所有选择都会在运行开始时写入不可变模块锁；活动运行不会跟随全局默认值热切换。旧的
`NativeLocalizationEngine` 只用于恢复改名前已经冻结的 `native` 运行。

`YouDubLocalizationEngine` 通过独立机器接口控制 YouDub，保存外部任务 ID、轮询
检查点、取消结果、产物清单和 SHA-256。它不会继承主环境依赖，也不会在失败时静默
切回 YouToMe。

通用 `LocalizationQualityGate` 检查引擎级文件、哈希、音视频流、字幕结构、时长和回执；
引擎专属检查再验证 YouToMe 模块锁或 YouDub 外部任务证据。质量检查只接受或拒绝，
不重写产物语义。
候选级确定性质检、缓存复核和质量回执由独立
`LocalizationQualityApplication` 管理；VoxCPM、无字幕旁路和时间轴证据规则由
`LocalizationQualityEvidenceValidator` 管理。`TransferService` 只保留旧私有方法的
兼容转发入口。

## 字幕翻译模块

字幕插件负责候选级下载、缓存、SRT 渲染、回执和产物注册。YouToMe 引擎当前只保留：

- `parallel-semantic`：当前生产默认；共享语义计划，最多 32 cue/批，默认 4 路并行；

模型、协议和并发数都进入输入哈希。详细契约见
[`SUBTITLE_TRANSLATION.md`](SUBTITLE_TRANSLATION.md)。

## 数据与恢复

SQLite 保存领域状态和持久任务，重要表包括：

- `jobs`、`job_events`：租约队列和任务事件；
- `stage_receipts`：候选级阶段结果；
- `localization_runs`：冻结配置、检查点和引擎运行状态；
- `artifact_versions`：不可变产物和哈希；
- `artifacts`：通过门禁后的当前产物投影；
- `selection_batches`、`candidate_selection_scores`：20+10 选题和评分缓存；
- `dedupe_checks`、预测和发布后结果表。

恢复原则是只重跑输入哈希变化或失败的最小阶段。昂贵成功产物在版本和哈希匹配时
继续复用。

## 收尾迁移后的边界

- 历史 `storage.py` 已退化为稳定导入门面。SQLite schema、连接管理以及候选、反馈、选题、本地化、故障库、模块测试、任务控制、资源租约、任务生命周期和雷达数据分别由 `persistence/` 下的领域适配器拥有；组合后的 `Store` 仅是基础设施 Adapter。
- 历史 `dubbing/voxcpm.py` 已退化为稳定导入门面。VoxCPM 契约、语义/参考规划、环回服务客户端、声学与结构校验、流水线内部步骤和顶层编排分别位于独立模块。旧脚本和已持久化任务仍可从原路径导入同名符号。
- 新业务代码应依赖仓储 interface 或具体应用模块；兼容门面只服务旧脚本、旧测试和持久化任务恢复，不能继续承载新规则。

- `TransferService` 不再拥有创作者授权、发现、雷达、去重、候选入队/评分/审批/包装、字幕翻译、音频分离、本地化引擎运行、活动候选状态或发布规则；这些规则分别由上表应用模块拥有。服务中同名方法只为旧脚本和已持久化任务转发，不是业务模块。
- Web、CLI、插件注册和新生产 DAG 已直接调用应用模块。`LegacyProductionCompatibility` 只用于恢复升级前已经持久化的同步任务；新任务不会进入该路径。
- 仓储 seam 覆盖候选/博主、重复证据、产物/回执、任务/资源、播放/策略、选题批次和发布分析。SQLite 仍由一个 `Store` 连接与迁移适配器统一管理；这是基础设施实现，不再作为新业务用例的依赖入口。
- `LocalizationWorkflowApplication` 负责引擎选择、冻结、旁路与恢复；字幕翻译和音频分离是独立依赖，不再是服务类中的私有步骤。
- 兼容入口可以在确认没有旧队列和外部旧脚本后删除；删除它不应影响 API、CLI、插件或新 DAG。
- `ProductionCampaignScheduler` 已把长 Campaign 改成短 tick，并以父子任务维持跨视频
  `WIP=5`（一条当前焦点、四条预备候选，缺位自动补齐）；`CandidateProductionDag`
  已物化粗粒度阶段 DAG。
- SQLite 队列支持多个 Worker 原子抢占，`ResourceLeaseManager` 提供有界跨进程资源
  租约和 20 GiB GPU 加权预算，`job_dependencies` 提供通用成功依赖、阻断传播、恢复
  释放和环检测。
- YouToMe 引擎内部仍通过 KrillinAI Adapter 汇聚下载、配音和渲染细节。

当前已是可运行的粗粒度 DAG；字幕、语义切分、分轨、配音和渲染已具有独立内部契约，
但仍在一个候选级本地化任务中执行，尚未全部物化为可由不同 Worker 独立领取的持久化
子任务。

## 故障驱动的模块回归

`quality.module-regression` 是独立的评估模块。它读取故障库快照，把输入产物冻结到版本化测试集，在隔离目录中只调用一个当前模块实现，并保存逐例结果。它不修改生产候选、不触发发布，也不把“重新跑整条生产线”冒充模块测试。编码智能体应使用稳定 CLI 或 HTTP 契约，不需要为每次模块升级重新编写样例整理脚本。完整用法见 [`MODULE_TESTING.md`](MODULE_TESTING.md)。

## 凭据隔离

API Key 优先从环境变量读取，其次使用当前 Windows 用户的凭据库或 DPAPI 文件。
YouDub 启动器只向子进程环境注入所需凭据，不覆盖其 `.env`、SQLite、Cookie 或密码。
浏览器状态接口只返回脱敏就绪信息。

端到端验收命令：

```powershell
$env:PYTHONPATH = "src"
python -m transfer_hub.cli --config config.toml `
  accept-localization-engines `
  --report work/acceptance/modular-refactor-v1.json
```

该命令会真实生成本地成片但不发布；运行前应确认算力、模型与授权候选范围。
