# 文档索引与当前状态

本目录描述 `youtube-bilibili-transfer-hub` 当前实现。状态基线为
**2026-08-03**，代码版本以仓库当前分支为准。若文档、示例配置和本机
`config.toml` 不一致，按以下优先级判断：

1. 当前代码、数据库迁移和自动化测试；
2. 本机 `config.toml` 与 `GET /readiness`；
3. `config.example.toml` 的安全新装默认值；
4. 本目录中的设计说明；
5. 带日期的历史审计快照。

不要从 `config.example.toml` 推断当前机器是否会真实投稿。它有意默认关闭无人值守和
发布；实际运行状态应在控制台“运行依赖”页或 `GET /readiness` 中确认。

## 按任务阅读

| 目的 | 文档 |
|---|---|
| 第一次安装、启动和理解完整链路 | [`../README.md`](../README.md)、[`PRODUCTION_ARCHITECTURE.md`](PRODUCTION_ARCHITECTURE.md) |
| 理解插件边界和两套本地化引擎 | [`MODULAR_ARCHITECTURE.md`](MODULAR_ARCHITECTURE.md) |
| 编码智能体从故障库构建黄金样例并运行模块回归 | [`MODULE_TESTING.md`](MODULE_TESTING.md) |
| 配置 YouTube、MiniMax 和封面链路 | [`API_SETUP.md`](API_SETUP.md) |
| 理解视频雷达与 20+10 选题 | [`TOPIC_SELECTION.md`](TOPIC_SELECTION.md) |
| 理解字幕翻译策略 | [`SUBTITLE_TRANSLATION.md`](SUBTITLE_TRANSLATION.md) |
| 理解当前原生 VoxCPM 配音 | [`VOXCPM_NATIVE.md`](VOXCPM_NATIVE.md) |
| 配置 BS-RoFormer 音轨分离 | [`AUDIO_SEPARATION.md`](AUDIO_SEPARATION.md) |
| 解释链路监控和故障证据 | [`PIPELINE_MONITOR.md`](PIPELINE_MONITOR.md) |
| B 站去重规则 | [`DEDUPE.md`](DEDUPE.md) |
| TrendRadar 可选集成 | [`TRENDRADAR_INTEGRATION.md`](TRENDRADAR_INTEGRATION.md) |
| 已完成事项与后续并行化路线 | [`IMPROVEMENT_PLAN.md`](IMPROVEMENT_PLAN.md) |

`PROJECT_AUDIT_2026-07-27.md` 是历史快照，仅用于追溯当日问题，不是当前运行手册。

## 当前关键事实

- 控制台地址为 `http://127.0.0.1:8765/`。
- 控制台“模块插件”页和 `GET /modules` 显示内部模块、接口契约、`x.y.z` 版本及精确
  依赖；任何缺失、版本漂移或循环依赖都会阻断相关生产入口。
- “启动持续产出”会创建或复用一个 `production.campaign`，默认持续运行并不断
  选题、制作和发布；取消任务或遇到必须人工处理的阻断后才停止。维护/测试时仍可
  通过 `target_count` 指定有限批次。
- Campaign 已改为短调度 tick，并以独立 `candidate.production.dag` 根任务维持默认
  `WIP=5`：一条当前焦点加四条已完成选片评分的预备候选，缺位后优先补齐。候选内部
  使用通用依赖表拆成审批、本地化、标题、封面/简介、最终审批、质检和发布阶段；Worker
  默认有 5 个消费槽，GPU 任务共享 20 GiB 加权预算，发布仍是独立单路资源。
- 视频雷达主要展示未关注频道。MiniMax 中文标题只用于雷达显示；候选记录和正式
  制作始终保留并使用原始 YouTube 标题。
- 雷达卡片的“关注并授权”是明确的操作者动作，会更新该频道及同频道候选的应用内
  授权状态。自动选题发现的新频道成为最高分赢家时，会自动关注并生成自动生产授权
  回执，不因等待人工授权阻断无人值守链路。
- 正式本地化按视频源语言选择原生人工字幕或 `*-orig` 自动字幕；缺少原生字幕时按
  检测到的语言执行本地 ASR。YouTube 字幕 429 会延期排队且不消耗重试次数。
- `youtome` 是示例配置的默认模块化本地化引擎；`youdub` 是可选择、可恢复的另一套
  引擎，不是自动失败回退。`native` 仅用于恢复改名前冻结的历史运行。
- YouToMe 内部冻结字幕翻译、语义切分、分轨、配音和渲染模块版本；当前配音使用
  `voxcpm-reference-aligned-v2`。YouDub 仍可作为完整本地化引擎显式选择。

## 文档维护约定

- “已实现”只能描述当前代码路径；构想统一放入路线图并标为“未实现”。
- 所有会触发外部投稿的命令必须明确写出前置开关和门禁。
- 显示字段与生产字段必须分开描述，尤其是雷达中文标题。
- 第三方组件文档保留在各自 `components/<name>/` 目录；本目录只记录 Transfer Hub
  的集成契约，不改写上游项目的历史设计文档。
