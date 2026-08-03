# 生产控制台与任务编排

状态基线：**2026-08-03**。本文描述当前已经运行的控制平面，不把后续并行化方案写成
现状。

## 控制台页面

控制台位于 `http://127.0.0.1:8765/`，包含：

- 运行总览：系统状态、生产计数、最近任务和产出循环入口；
- 链路监控：按候选/任务展示阶段证据和第一个阻断；
- 视频雷达：探索未关注频道、显示 MiniMax 中文标题与发布日期；
- 博主管理：观察清单、启用状态、频道统计和应用内授权状态；
- 模块插件：内部模块、接口输入输出、版本、精确依赖和冲突原因；
- 任务队列：排队、运行、重试、死信、取消和事件；
- 运行依赖：YouTube、MiniMax、音频、封面、发布组件及凭据就绪度。

## “启动产出循环”的准确含义

按钮调用：

```http
POST /jobs/production-campaigns
Content-Type: application/json

{}
```

系统会复用已有的排队中或运行中的 `production.campaign`，否则创建优先级为 100 的
新任务。它是短周期 fan-out/fan-in 调度器：每次 tick 对账已发布数量和在制子任务，
再把窗口补到 `production_campaign_wip`。默认是**持续产出模式**，直到操作者取消任务
或遇到必须人工处理的授权/硬阻断。维护和测试仍可显式传入 `target_count` 运行有限批次。

API 在创建本地化、单条生产或连续生产任务前先校验内部模块目录。缺失依赖、精确版本
不匹配或循环依赖返回 HTTP 409，任务不会进入队列。控制台和 `/modules` 仍保持可用，
以便定位要求版本、已安装版本和冲突原因。

每个候选由 `candidate.production.dag` 物化以下依赖图：

```text
初始审批 → 本地化（字幕/分轨/配音/混音/渲染） → 全字幕标题分析
                                                 ├→ 封面生成 ─┐
                                                 └→ 简介声明 ─┤
                                                              ↓
                                         最终审批 → 质量门禁 → B站发布
```

选题仍来自严格 20+10 批次，发布必须返回有效 BV 号。最终审批位于封面和简介之后，
因为这两个阶段会改变发布物料并使旧审批失效。调度器下一次 tick 汇合发布结果并补充
新的在制候选。

20+10 批次由 `TopicSelectionApplication` 管理；发布、BVID 绑定、指标采集和兼容监控由
`PublicationApplication` 管理。发布模块把远端投稿视为外部副作用：无 BV 号的模糊结果
记录为 `result_unknown`，限流记录为 `deferred`，只有取得或对账恢复有效 BV 号后才把候选
标记为已发布。底层 `SocialAutoUploadAdapter` 负责投稿前后远端稿件对账与重复上传防护。

系统按源视频语言选择原生人工字幕或 `*-orig` 自动字幕；没有原生字幕时按检测到的
语言执行本地 ASR。仍然没有可本地化对话的来源会被软拒绝，调度器会补充下一个候选。
其他硬错误只让对应候选子任务重试或死信，不会阻塞已经在制的其他候选。来自同主题
扩展池的最高分新频道会自动关注并取得应用内自动生产授权回执，直接进入生产，不再
停在 `awaiting_authorization`。

### 当前并发边界

Campaign 默认允许 5 条视频同时在途，Worker 默认有 5 个独立消费槽；这对应一条当前
生产焦点和四条已经完成选片评分的预备候选，缺位后由下一次 Campaign tick 补齐。候选和每个
阶段都是持久化队列项，Worker 崩溃后仍按租约、依赖状态和阶段回执恢复。单条视频
内部继续支持：

- 字幕翻译的 MiniMax 语义批次；
- 中文字幕与音轨分离；
- 封面与简介；
- 配音实现内部的片段级任务。

共享的重资源不是无限并发。分轨、配音渲染和封面生成统一申请 `gpu.primary` 的加权
SQLite 租约，总预算默认 20 GiB，三个阶段默认分别申报 8、12、8 GiB。组合申报值不
超过 20 GiB 时可以并行，超过预算则 deferred 排队且不消耗任务重试次数。
`bilibili.publish` 继续使用独立的单路租约。
当前已经是粗粒度阶段 DAG；字幕准备、音轨分离、配音、混音和渲染仍封装在本地化
复合阶段中，以保留不同音轨/字幕组合的真实路由。进一步拆分计划列在
[`IMPROVEMENT_PLAN.md`](IMPROVEMENT_PLAN.md) 中。

## 队列与恢复

所有后台工作进入 SQLite 租约队列。当前任务类型包括：

```text
radar.scan                 youtube.radar
discovery.followed         discovery.topic
dedupe.all                 selection.batch
candidate.preprocess       candidate.subtitle_compare
candidate.audio_separate   candidate.localize
candidate.production       candidate.production.dag
candidate.production.stage.*
production.campaign
monitor.once
```

队列支持：

- 幂等键：重复提交返回已有任务；
- 原子抢占：`BEGIN IMMEDIATE` 确保一个任务只被一个 Worker 领取；
- 租约与心跳：长任务持续续租，Worker 退出后过期任务可重新排队；
- 有界重试：可恢复异常指数退避，确定性参数/权限错误直接停止；
- DAG 依赖：只有全部前置任务成功后阶段才能被领取；上游终态失败会把下游标为
  `blocked`，重试上游时自动重新释放后代任务；
- 环检测：重复提交不能向现有图中引入循环依赖；
- 协作式取消：外部子进程不一定立即终止，但失去租约的迟到结果不会覆盖状态；
- Campaign 级联取消：停止调度器的同时取消仍在排队或运行的候选子任务；
- 资源租约：跨线程、跨进程限制 GPU、ComfyUI 和发布临界区；
- 任务与阶段事件：保存开始、成功、失败、重试、取消和丢弃结果。

常用接口：

- `GET /jobs`、`GET /jobs/metrics`、`GET /jobs/{job_id}`；
- `POST /jobs/{job_id}/retry`、`POST /jobs/{job_id}/cancel`；
- `GET /pipeline/monitor`、`GET /readiness`。
- `GET /production/control`：读取持久化生产暂停状态；
- `POST /production/pause`、`POST /production/resume`：暂停或恢复新生产任务的领取；
- `POST /production/clear`：暂停调度并取消全部活动生产任务，保留候选、产物和历史。

`POST /jobs/run-once` 仍保留为运维接口，但控制台产出按钮不再调用它。

### 配音协议迁移与批量返工

`candidate.production.audio_rework.batch` 管理旧配音协议的批量返工。它只物化不超过
`production_campaign_queue_limit`（默认 8）条
`candidate.production.audio_rework`，完成一条后再补一条。返工只重新生成配音规划、
TTS 音频、混音和含新音轨的本地成片；源视频、字幕翻译、分离音轨、标题、封面和简介
继续复用。批次不会修改已发布平台的远端稿件，也不会触发重复投稿。

## 审批、授权与真实发布

示例配置采用安全默认值：

```toml
[app]
publish_enabled = false
unattended_mode = false
embedded_worker = false

[tasks]
lease_seconds = 900
worker_concurrency = 5
production_localization_concurrency = 4
production_campaign_wip = 5
campaign_tick_seconds = 5

[resources]
gpu_memory_budget_gib = 20
gpu_audio_separation_gib = 8
gpu_dubbing_render_gib = 12
gpu_cover_generation_gib = 8
```

调度采用 `finish-line-first-v1`：越接近发布的阶段优先级越高，避免已经完成质检的
视频被新一轮长配音任务长期压住。默认最多同时运行 4 个本地化复合阶段，为封面、
质检和发布等收尾任务保留至少 1 个 Worker 槽；GPU 阶段仍继续受 20 GiB 资源租约
约束。

本机配置可能不同，必须从 `/readiness` 或控制台确认。行为区别如下：

- `unattended_mode=false`：候选必须先人工调用审批入口；
- `unattended_mode=true`：生产任务可以自动执行审批，但仍要求授权状态、授权引用和
  去重门禁通过；
- `publish_enabled=false`：任何真实发布调用都会被拒绝；
- 两者同时为 `true` 且发布组件就绪时，产出循环会真实投稿。

视频雷达的“关注并授权”是操作者明确点击后执行的动作，会生成应用内
`user-confirmed://watchlist-entry/...` 回执并同步同频道候选。自动选题发现的新频道
如果成为最高分赢家，则会自动关注并生成
`user-directed://automatic-production/...` 回执；该回执记录自动化策略，不替代合同
或许可证。

## 视频雷达

YouTube 视频雷达可抓取关注频道和热门品类作为数据源，但呈现层主要筛选未关注、未
进入终态且未在制作队列中的频道视频，并在每次进入页面时重新洗牌。

雷达扫描会：

1. 获取候选元数据和真实 `published_at`；
2. 可选执行 B 站去重；
3. 按最多 8 条一批调用 MiniMax 翻译展示标题；
4. 只把翻译完整且有发布日期的条目作为雷达卡片候选。

展示翻译固定存入 `metadata.radar_title_translation`，不会覆盖候选原始 `title`。

## 启动方式

推荐分别守护 Web 与 Worker：

```powershell
.\scripts\run-dashboard.ps1
.\scripts\run-worker.ps1
```

也可使用：

```powershell
.\scripts\open-dashboard.ps1
```

后者会探测健康状态，必要时隐藏启动服务并打开浏览器。生产环境建议使用 Windows
服务、NSSM 或其他进程管理器守护 Web 和 Worker，并保持
`app.embedded_worker=false`。独立 Worker 和内嵌 Worker 都读取 `worker_concurrency`；
CLI 也可用 `worker --concurrency N` 临时覆盖。`embedded_worker=true` 只适合单机调试
或当前明确接受 Web 进程执行长任务的场景。

启动前检查：

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m transfer_hub.cli readiness
```

## 第三方组件边界

- TrendRadar：独立 GPL-3.0 进程；主控只读其 SQLite/JSON 输出。
- KrillinAI：CLI 下载/渲染适配与原生链路的一部分。
- social-auto-upload：B 站登录和投稿适配。
- YouDub：独立虚拟环境和机器接口，可作为显式选择的本地化引擎。

第三方版本记录在 `COMPONENTS.lock`。主项目不把上游组件文档当作自己的当前运行
说明。
