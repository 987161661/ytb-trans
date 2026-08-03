# B 站去重验证

状态基线：**2026-08-01**。去重是生产硬门禁之一，但只代表当前公开搜索证据，不能
替代转载授权或法律判断。

去重阶段只读取 B 站公开网页搜索结果，不登录、不发布，也不删除本地数据。所谓“剔除”采用可恢复的软剔除：

- 命中 B 站官方账号或同名账号：把关注博主的 `enabled` 设为 `false`，并把该博主尚未发布的候选视频标记为 `rejected`。
- 命中已搬运视频：把该候选视频标记为 `rejected`。
- 证据不足但相似：标记为 `review`，不会自动剔除。
- 搜索超时、验证码或接口异常：标记为 `error`，不会自动剔除。

每次检查都会写入 SQLite 的 `dedupe_checks` 表，并在对象的
`metadata.dedupe` 中保存最新结果，包括 B 站链接、BV 号或 MID、置信度、规则、查询词和检查时间。

## 匹配规则

博主自动剔除门槛为置信度 `>= 0.95`，目前只有以下证据可以通过：

1. B 站官方认证说明包含 YouTube 博主名；
2. B 站用户名与 YouTube 博主名规范化后完全一致；
3. 用户名包含博主名，同时简介或认证存在“官方 / official”身份信号。

视频自动剔除门槛同样为 `>= 0.95`：

1. B 站标题或简介包含原 YouTube 视频 ID 或完整链接；
2. 标题几乎完全一致；
3. 高标题相似度再加原作者名或时长佐证；
4. 标题、作者和时长三项联合命中。

标题单独模糊相似不会自动剔除。

## 使用

```powershell
# 批量检查所有启用博主和所有待发候选
transfer-hub dedupe-all

# 单独检查
transfer-hub dedupe-creator <creator-id>
transfer-hub dedupe-candidate <candidate-id>

# 查看审计记录
transfer-hub list-dedupe-checks
```

API：

- `POST /dedupe/run`
- `POST /dedupe/creators/{creator_id}`
- `POST /dedupe/candidates/{candidate_id}`
- `GET /dedupe/checks`

手工链路建议在发现后、预加工前运行 `dedupe-all`。视频雷达和正式选题/生产入口也会
调用同一去重能力；`review`、`duplicate` 或 `error` 都不会被当作安全放行。

由于公开搜索可能出现验证码、限流或索引延迟，`clear` 只表示本次搜索未找到高置信度
证据，不构成“B 站绝对不存在”的证明。去重错误应重试或人工复核，不应降低阈值绕过。
