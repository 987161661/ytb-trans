# 编码智能体模块测试

“模块测试”页是面向编码智能体的故障驱动回归工作台。它把生产中已经发生过的问题转成可重复使用的测试输入，让智能体在修改翻译、语义切分或质量校验模块后，能用固定命令回答两个问题：旧故障是否已经修复，以及本次改动是否让既有样例重新失败。

它与生产重试严格分开：黄金样例只用于评估，测试运行不会改变候选状态、不会重新加入生产队列，也不会调用发布模块。

## 固定工作流

1. 读取故障库和当前可测试模块。
2. 选择归属于同一个模块的故障，冻结为黄金测试集。
3. 修改模块后，只回放该模块。
4. 读取逐例 JSON 回执；失败时查看错误、输入哈希和隔离输出。
5. 修复后重复运行同一测试集。测试集保留创建时模块版本，运行记录当前模块版本，因此可以识别版本漂移。

```powershell
transfer-hub module-test-list --module localization.semantic-segmentation --status open
transfer-hub module-test-build --module localization.semantic-segmentation --fault <fault-id> --name "semantic-boundary-v2"
transfer-hub module-test-suite <suite-id>
transfer-hub module-test-run <suite-id> --execute
transfer-hub module-test-show <run-id>
```

`module-test-run --execute` 全部通过时退出码为 `0`，任一黄金样例失败时退出码为 `1`，所以编码智能体和 CI 可以直接把它作为门禁。去掉 `--execute` 会创建持久任务并交给 Worker 执行；这种方式适合耗时测试，但需要 Worker 正在运行。

## HTTP 契约

```http
GET /module-tests
POST /module-tests/suites
GET /module-tests/suites/{suite_id}
POST /module-tests/suites/{suite_id}/runs
GET /module-tests/runs/{run_id}
```

构建测试集的请求体：

```json
{
  "name": "subtitle-translation-v3",
  "module_id": "localization.subtitle-translation",
  "fault_ids": ["fault-id-1", "fault-id-2"]
}
```

`GET /module-tests` 支持 `module_id` 和 `status` 查询参数。每条故障会返回 `artifact_kinds`、`fixture_ready` 和 `fixture_missing`，智能体无需遍历工作目录就能筛出可直接回放的内容。响应中的 `agent_contract` 字段是机器可读的协议入口，包含 schema 版本、固定工作流、隔离不变量、CLI/HTTP 命令和退出码。编码智能体应优先读取这个字段，不应解析页面文案。

## 当前真实回放适配器

| 模块 | 回放方式 | 外部资源 |
|---|---|---|
| `localization.subtitle-translation` | 使用冻结源字幕调用当前 MiniMax 批量翻译核心，并校验 cue 归属 | MiniMax，可能耗时并产生调用成本 |
| `localization.semantic-segmentation` | 使用冻结的源/中文字幕运行当前语义边界规划并检查文本守恒 | 本地、无模型调用 |
| `quality.localization` | 对冻结产物重新执行当前质量证据校验 | 本地、只读 |

其他模块的故障仍会显示并可用于统计，但在接入真实隔离适配器前不能运行。系统会明确禁用或报错，不会以空测试冒充通过。

## 黄金样例和证据

测试集保存在 `work/module-tests/datasets/<suite-id>/<case-id>/`。`case.json` 包含：

- 原故障、候选和失败阶段快照；
- 冻结产物路径、大小和 SHA-256；
- 缺失产物清单；
- 归一化的历史失败指纹；
- 测试协议和冻结时间。

同一磁盘上优先使用硬链接，不能硬链接时才复制，避免重复占用大量视频和音频空间。测试输出写入 `work/module-tests/runs/<run-id>/<case-id>/`，不会覆盖黄金输入。

每个结果都会记录测试前后的生产候选 SHA-256。只要候选发生变化，即使模块断言本身通过，测试也会被强制标记为失败。这是隔离证明，不是由适配器自行填写的乐观标志。

## 维护约定

- 新模块接入时必须实现真实适配器、声明所需产物并增加至少一个故障样例测试。
- 适配器只能读取冻结输入并写隔离运行目录；不得调用候选更新、生产重试或发布接口。
- 模块输出发生有意变更时新建或明确升级测试集，不要静默覆盖旧黄金样例。
- 生产故障根因归属不确定时先修正 `infer_fault_module` 的规则和测试，再批量构建测试集。

## 中文配音回归

`localization.dubbing` 提供两个分层 profile：

- `preflight`：冻结源字幕、中文字幕、中文主脚本、源人声、背景音和原视频；复用正式语义边界、发音规划、连续表演块与媒体边界逻辑，但不生成音频。普通中文确定性直通，只有数字、公式、拉丁/希腊符号等书面记号调用 MiniMax。
- `full-audio`：在隔离目录中运行 VoxCPM、ASR/强制对齐、时间轴调度和最终音轨组装，不混流、不渲染、不发布。开始前同时检查持久 GPU 租约和 `nvidia-smi` 当前显存；预计总量超过 `[resources].gpu_memory_budget_gib` 时立即失败，不启动模型。

推荐先对全部故障运行预检，再按故障类别抽代表样本做真实音频：

```powershell
transfer-hub module-test-build --module localization.dubbing --profile preflight --fault <fault-id> --name "dubbing-preflight-v1"
transfer-hub module-test-run <suite-id> --execute

transfer-hub module-test-build --module localization.dubbing --profile full-audio --fault <fault-id> --name "dubbing-audio-v1"
transfer-hub module-test-run <suite-id> --execute
```

中断或失败的运行可以用 `transfer-hub module-test-resume <run-id>` 继续，已通过样例不会重跑，失败样例会覆盖原结果。发音规划遇到长度截断或无效 JSON 时，只对当前失败批次递归缩批，不重做已完成批次。只有一个短语气词、其余均为展示音效标记的字幕会返回 `recommended_outcome=bypass_dubbing`；这类视频应走无实质对白旁路，而不是强迫 TTS 生成不稳定的极短音频。
