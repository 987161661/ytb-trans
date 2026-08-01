# Transfer Hub 模块化架构

## 运行时边界

`TransferHubCompositionRoot` 是 API、CLI 和 Worker 的唯一组合根。领域内核不依赖具体平台，只保存候选、授权、状态机、任务运行、产物版本和质量结果。

```text
API / CLI / Worker
        |
TransferHubCompositionRoot
        |
PluginRegistry + application use cases
        |
ContentSource / DuplicateDetector / ContentIntelligence
CoverProducer / VideoLocalizationEngine
Publisher / MetricsCollector / PerformanceModel
```

Worker 只依赖 `TaskExecutor` 的任务处理器映射；`TaskExecutor` 不再持有
`TransferService`、TrendRadar 或任何模型客户端。`TransferTaskCatalog` 在组合根中把
持久化任务类型装配为插件调用或应用用例：可替换的叶子能力必须从
`PluginRegistry` 解析，多阶段编排继续由应用用例负责，不能把编排伪装成浅插件。

当前正式能力包括内容源、去重、内容智能、封面、字幕翻译、音轨分离、端到端本地化、
发布、指标采集和表现模型。组合根允许以相同 `plugin_id` 注入替代 Adapter；替换后
Worker、队列和任务代码无需修改。昂贵的预加工与本地化运行会把所选插件 ID、版本、
策略参数和配置指纹纳入输入哈希或冻结配置，替换 Adapter 不会错误复用旧产物。

插件描述符固定 `plugin_id`、版本、能力、配置 Schema、产物 Schema 和健康检查。注册表使用白名单；本地化任务开始后冻结引擎 ID、引擎版本、profile、配置指纹和质量门禁版本，运行中不允许切换引擎。

## 端到端本地化引擎

`VideoLocalizationEngine` 是原生链路和 YouDub 的共同替换边界：

- `NativeLocalizationEngine` 封装目标音轨探测、字幕、MiniMax 全文翻译、BS-RoFormer、Dubbing V2、KrillinAI/FFmpeg 和标准回执。
- `YouDubLocalizationEngine` 通过本机机器接口控制独立的 YouDub 进程，持久化外部任务 ID，支持幂等创建、检查点恢复、取消、产物清单和 SHA-256 接管。
- 两个引擎都只返回标准产物，不直接修改候选状态、Store 或发布配置。
- 引擎失败不会静默切换到另一个引擎。

统一必选产物为 `final_video`、`target_subtitle` 和 `engine_receipt`。通用质量门禁检查文件、哈希、音视频流、字幕结构、时长和回执；引擎检查器再验证 Native Dubbing V2 或 YouDub 专属证据。质量检查器只能接受或拒绝产物。

## 字幕翻译模块

字幕翻译具有独立的 `SubtitleTranslationEngine` Interface 和两个 Adapter：

- `WholeTranscriptTranslationEngine`：完整语义翻译；失败后由应用用例进入可恢复语义批次；
- `TokenSegmentParallelTranslationEngine`：全文决定语义边界，按目标 token 预算分段并并行翻译。

两者返回统一的引擎 ID、版本、译文、分段和可测量调用次数。下载字幕、缓存、SRT
渲染、产物晋升和运行回执仍由候选级字幕翻译插件负责。生产策略由
`[subtitle_translation].strategy` 选择；策略、token 预算和并发数进入输入哈希，切换
配置不会错误复用旧缓存。

## 数据、任务与恢复

SQLite 在保留旧表和旧读取路径的基础上，只增不删：

- `schema_migrations`：记录增量迁移。
- `localization_runs`：保存冻结配置、输入哈希、检查点、外部任务 ID、状态和结果。
- `artifact_versions`：保存不可变产物版本和哈希；只有质量门禁通过后才投影到现有 `artifacts` 表。

Worker 使用处理器注册表分发任务，并保留租约、心跳、幂等键、取消和失败恢复。API 同步调用、CLI 和后台任务经过同一本地化用例。

## 凭据保全

验收前会对项目配置、DPAPI 文件、Windows 凭据、YouDub 设置与 Cookie、Bilibili Cookie 和有效 API Key 生成不含明文的清单，并在仓库外创建当前 Windows 用户可解密的 DPAPI 快照：

```text
%LOCALAPPDATA%\TransferHub\credential-backups\<date>-<snapshot-id>\
  credentials.dpapi
```

快照会流式解密验证并与当前凭据指纹比较。验收后若发现漂移，系统只恢复清单中明确配置的凭据目标并停止运行。配置迁移不从示例配置覆盖现有配置。

YouDub 不需要重复录入 Key。启动器只在创建 YouDub 子进程时从现有 Windows 凭据存储加载 MiniMax Key，并通过进程环境注入；不会写入或替换 YouDub 的 `.env`、密码、SQLite 设置或 Cookie。

## 无人值守验收

在仓库根目录运行：

```powershell
$env:PYTHONPATH = "src"
python -m transfer_hub.cli --config config.toml `
  accept-localization-engines `
  --report work/acceptance/modular-refactor-v1.json
```

命令按固定随机种子从已授权候选中生成两个 Native 和两个 YouDub 成片，最多尝试八个不同候选。它不读取标准输入、不启动登录浏览器、不显示二维码、不改变发布开关，也不调用 Bilibili 发布。

只有以下条件同时满足时命令才返回成功：

- 四个不同候选的最终 MP4、目标字幕和引擎回执存在。
- 两个 Native 和两个 YouDub 运行分别固定到各自引擎版本。
- 通用门禁和引擎专属门禁全部通过。
- 输入与产物 SHA-256 完整，版本化产物已晋升。
- 发布数为零，凭据前后指纹一致。
