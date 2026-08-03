# TrendRadar 可选集成

状态基线：**2026-08-01**。TrendRadar 已记录在 `COMPONENTS.lock`，并以独立
GPL-3.0 组件安装在 `components/TrendRadar`。它是可选热点灵感源，不是控制台
“视频雷达”的唯一或主要实现；视频雷达直接使用 YouTube 数据源。

主项目不导入、复制或修改 TrendRadar Python 模块，只读取它输出的 SQLite、JSON 或
JSONL 文件。

## 安装与采集

```powershell
.\scripts\install-trendradar.ps1
.\scripts\install-trendradar.ps1 -SkipSync -RunOnce
```

已安装时第一条命令用于明确刷新，不应在普通 Transfer Hub 启动时自动修改上游版本。
升级后应更新 `COMPONENTS.lock` 并运行适配器契约测试。

可信镜像：

```powershell
.\scripts\install-trendradar.ps1 `
  -RepositoryUrl "https://your-trusted-mirror/TrendRadar.git"
```

安装脚本不会关闭 TLS 校验。代理或证书失败时应修复网络或使用明确可信镜像。

## 数据契约

示例配置：

```toml
[radar]
database_glob = "components/TrendRadar/output/news/**/*.db"
topics = ["生物", "物理", "数学", "人工智能", "AI"]
max_items = 100
```

适配器从同一位置探测 SQLite、JSON 和 JSONL，按修改时间选择最新兼容输入；最新文件
损坏或 Schema 不兼容时记录诊断并回退上一份兼容文件。

当前 SQLite 适配支持 `news_items` 与 `platforms` 联表，也兼容常见标题、链接、来源和
排名字段。SQLite 始终使用只读、`query_only` 连接。单个 JSON 输入上限 50 MiB。

## 状态与任务

- `radar.scan` / `POST /jobs/radar`：读取 TrendRadar 输出；
- `youtube.radar` / `POST /jobs/youtube-radar`：直接扫描 YouTube，包含雷达标题翻译；
- `GET /readiness`：显示 TrendRadar 文件连接状态，但其不可用不会自动替代 YouTube
  视频雷达。

状态字段：

- `ready`：存在兼容输入；
- `missing`：glob 未匹配；
- `incompatible`：文件存在但均不可读取；
- `selected_input` / `input_format`：实际输入；
- `schema` / `diagnostics`：识别结果和跳过原因。

## 排障

1. `missing`：确认上游至少采集一次，并核对 `radar.database_glob`。
2. `incompatible`：查看诊断；保留原文件，为新 Schema 增加适配测试后再扩展。
3. 文件占用：只读 SQLite 通常可并行；上游正在替换文件时适配器会尝试上一份。
4. 视频雷达没有卡片：优先检查 YouTube、MiniMax 标题翻译、发布日期和未关注过滤，
   不要只检查 TrendRadar。
