# 选题编辑智能体与 10×2 候选批次

## 目标

每个新的自动生产轮次先创建一个独立选题批次：

1. 从所有已启用的关注 YouTube UP 主中，用批次种子随机打乱；
2. 依次选择能提供至少 2 条未被选中稿件的 10 位 UP 主；
3. 每位 UP 主随机选择 2 条，得到恰好 20 条唯一稿件；
4. 对 20 条稿件统一评分；
5. 最高且未被硬阻断的稿件退出候选池，进入下一生产阶段；
6. 其余 19 条携带完整评分收据留在候选池。

随机种子、10 位 UP、20 条稿件、评分版本、工具事件和最终排名均写入
`selection_batches`。同一评分版本下，候选再次被随机抽中时复用
`candidate_selection_scores` 中的分数；评分算法或反馈权重版本变化后自动生成新
版本，不复用旧分。

## 评分

初始权重来自产品规则：

| 分项 | 范围 | 权重 | 负责方 |
|---|---:|---:|---|
| 时长（5–15 分钟满分） | 0–100 | 10% | 程序 |
| YouTube 表现 | 0–100 | 10% | 程序 |
| B 站原创/撞车机会 | 0–100 | 10% | 程序 |
| 受众广度 | -100–100 | 20% | Pi/MiniMax |
| 时效性 | -100–100 | 20% | Pi/MiniMax |
| 题材与传播性 | -100–100 | 30% | Pi/MiniMax |

YouTube 表现保存播放、点赞、评论、UP 粉丝数、日均播放、互动率和播放/粉丝比等
原始特征。B 站项保存 `clear`、`localization_opportunity`、`review`、
`duplicate` 或 `error` 及匹配证据。

政治/时事由选题编辑标记后，题材分强制为 -100 并硬阻断。已确认撞车或无法获得
去重事实的稿件同样不能成为赢家。这些门禁独立于加权总分。

## Pi Agent

选题编辑位于 `components/pi-selection-agent`，直接使用：

- `@earendil-works/pi-agent-core`
- `@earendil-works/pi-ai`
- Pi 内置的 `minimax-cn` / `minimax` provider

实现遵循 Pi 的原生 Agent 模式：状态化多轮工具循环、并行只读工具、调用前后钩子、
事件流审计，以及用 `terminate: true` 的 `submit_scores` 工具提交最终结构化结果。

工具集：

- `inspect_candidate`：查看单条完整候选证据；
- `compare_candidates`：对 2–10 条做横向校准；
- `search_recent_news`：从 GDELT 查询时效证据；
- `search_wikipedia`：查询稳定背景和受众上下文；
- `submit_scores`：一次性提交全部 20 条主观分。

智能体没有 shell、文件写入或任意 URL 抓取能力。网络工具域名固定，外部文本在提示
词中被声明为不可信证据。每轮最多 48 次工具调用、10 个模型回合；最终工具必须单独
调用并覆盖全部 20 个候选。历史缓存分在 Node 和 Python 两侧均校验为不可变。

Pi 的构建依据：

- [Pi Agent Core README](https://github.com/earendil-works/pi/blob/main/packages/agent/README.md)
- [Pi AI provider documentation](https://github.com/earendil-works/pi/blob/main/packages/ai/README.md)
- [Pi structured-output terminating tool example](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/examples/extensions/structured-output.ts)

## 授权门禁

选题雷达从所有已启用的关注 UP 主中抽样，避免未授权 UP 形同虚设；评分本身不受授权
状态干扰。若最高分稿件尚未授权：

- 它仍按产品规则成为本批赢家并退出候选池；
- 批次进入 `awaiting_authorization`；
- 生产活动停在授权门禁，不会静默改选低分稿件，也不会绕过授权；
- UP 主登记授权后，原生产活动可从该候选继续。

## B 站反馈

每条评分收据保存全部 6 个分项、原始客观特征、主观理由、证据引用、权重和评分
版本。12 小时 B 站播放、点赞、评论通过候选 ID 与这些参数连接。

`SelectionWeightCalibrator` 在至少 20 条有效反馈后，以初始权重为先验，对
`log1p(播放 + 10×点赞 + 20×评论)` 做带正则的权重校准。新权重会生成新的反馈
版本，因此旧缓存不会污染新算法；政治/时事和撞车硬门禁不参与权重学习，也不会被
反馈模型取消。

## 操作

```powershell
transfer-hub select-topic-batch
transfer-hub select-topic-batch --seed audit-seed
transfer-hub list-selection-batches
transfer-hub list-selection-scores
```

API：

- `POST /selection/batches`
- `GET /selection/batches`
- `GET /selection/scores`

生产活动会自动调用同一批次入口，无需先手工执行上述命令。
