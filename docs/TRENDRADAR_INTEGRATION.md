# TrendRadar 集成与排障

主项目把 [TrendRadar](https://github.com/sansan0/TrendRadar) 当作独立的
GPL-3.0 程序运行。两者只通过只读 SQLite/JSON 文件交换数据；主项目不导入、
复制或修改 TrendRadar 的 Python 模块。

## 安装与首次采集

```powershell
.\scripts\install-trendradar.ps1
```

脚本使用 TrendRadar 官方当前推荐的 `uv sync`。克隆或依赖同步完成后，先检查
`components/TrendRadar/config/config.yaml`，再执行一次采集：

```powershell
.\scripts\install-trendradar.ps1 -SkipSync -RunOnce
```

如果已经有可信的内部镜像，可显式传入地址：

```powershell
.\scripts\install-trendradar.ps1 `
  -RepositoryUrl "https://your-trusted-mirror/TrendRadar.git"
```

安装脚本不会关闭 TLS 证书校验。若克隆失败，应修复系统时间、代理或证书链，
或者显式使用可信镜像，不要使用 `http.sslVerify=false`。

## 数据契约

默认配置读取：

```text
components/TrendRadar/output/**/*.db
```

适配器会从相同路径自动探测 `.json` 和 `.jsonl` 导出。输入按修改时间排序，
优先使用最新的兼容文件；若最新文件损坏或 schema 不兼容，会记录诊断并回退到
上一份兼容文件。

官方当前 SQLite schema 的核心表是：

- `news_items(title, platform_id, rank, url, mobile_url, ...)`
- `platforms(id, name, ...)`

适配器会联表取得平台名称，并在 `url` 为空时回退到 `mobile_url`。为兼容旧版或
第三方导出，也支持常见的标题、链接、来源和排名列名。

JSON/JSONL 条目可使用以下常见字段：

- 标题：`title`、`name`、`headline`、`text`
- 链接：`url`、`link`、`href`、`mobile_url`
- 来源：`platform`、`source`、`feed_name`、`site`、`platform_name`
- 排名：`rank`、`position`、`order_num`、`sort`、`index`

JSON 可为条目数组，也可按平台分组，例如：

```json
{
  "weibo": {
    "items": [
      {
        "title": "示例热点",
        "url": "https://example.com/item",
        "rank": 1
      }
    ]
  }
}
```

单个 JSON 文件上限为 50 MiB，避免状态检查意外载入无限大的导出文件。

## 状态诊断

管理 API 返回的 `radar.status` 包含：

- `state=ready`：已找到兼容输入；
- `state=missing`：glob 没匹配到输出；
- `state=incompatible`：存在文件，但都无法识别或读取；
- `selected_input` / `input_format`：实际采用的文件与格式；
- `schema`：识别出的表、字段和平台联表情况；
- `diagnostics`：被跳过的新文件及原因。

SQLite 始终以 `mode=ro` 和 `query_only` 打开，因此适配器不会改变上游数据库。

## 常见问题

1. `state=missing`
   - 确认 TrendRadar 至少成功采集过一次；
   - 检查 `config.toml` 的 `radar.database_glob`；
   - Docker 部署时确认 `output` 已挂载到主项目可见路径。
2. `state=incompatible`
   - 查看 `diagnostics` 中的文件名和 schema 错误；
   - 保留原文件并导出 JSON，或为新 schema 增加适配测试后再扩展映射。
3. 文件被占用
   - SQLite 使用只读连接，通常可与 TrendRadar 并行；
   - 若上游正在替换文件，任务会跳过异常文件并尝试上一份有效输出。
