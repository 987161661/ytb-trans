# 生产控制台纵向切片

## 已实现

管理后台把以下操作统一为可审计任务：

```text
TrendRadar 信号扫描 ─┐
关注博主/主题发现 ───┼─> SQLite 租约队列 ─> Worker
B站去重 ─────────────┤                      ├─> 阶段回执
候选智能预加工 ──────┘                      └─> 重试/死信
```

任务表支持：

- 幂等键：重复提交返回同一个任务；
- 原子抢占：`BEGIN IMMEDIATE` 保证单个任务只被一个 Worker 获得；
- 租约：Worker 异常退出后，过期任务自动回到队列；
- 有界重试：瞬时错误指数退避，确定性契约错误直接进入死信；
- 事件日志：排队、开始、租约过期、重试、成功、死信和人工重试均可追溯。

智能预加工 `preprocess-agent-v7-single-cover-path` 固定执行：

1. B站视频去重门禁；
2. 下载并缓存完整原字幕；
3. MiniMax-M3 通读完整字幕，生成最终中文标题、简介和标签；
4. 获取原视频封面；
5. MiniMax `understand_image` 识别原文字并生成保留原风格的中文化方案；
6. 本机 ComfyUI/Flux 清除原文，MiniMax 设计并选择三套排版之一，本地字体渲染中文；
7. 保存封面和转载说明，供后续视频制作及发布直接使用；
8. 保存输入哈希和阶段回执。

去重出现 `review`、`duplicate` 或 `error` 都会阻断预加工，不会把查询失败当成安全。

## TrendRadar 边界

[TrendRadar](https://github.com/sansan0/TrendRadar) 以 GPL-3.0 独立组件运行。
主控不复制、导入或修改其代码，只读取它生成的 SQLite 数据库。默认路径：

```text
components/TrendRadar/output/**/*.db
```

适配器会寻找包含标题和链接列的内容表，再把信号标准化、按榜单位置和关注主题评分后写入
`radar_items`。上游升级只影响适配器，不影响任务队列或候选模型。

安装：

```powershell
.\scripts\install-trendradar.ps1
```

当前机器在克隆 GitHub 时出现 TLS 握手失败，因此组件目录尚未下载；适配器、测试夹具和安装脚本已完成。

## 启动

分别运行 Web 进程和 Worker：

```powershell
.\scripts\run-dashboard.ps1
.\scripts\run-worker.ps1
```

打开 `http://127.0.0.1:8765/`。

生产配置默认 `app.embedded_worker=false`，Web 后台不会在进程内再启动第二个
Worker。后台与 Worker 必须分别守护；只有单进程开发调试时才临时启用内嵌 Worker。

生产部署应由 Windows 服务、NSSM 或进程管理器分别守护 Web 与 Worker。
`candidate.production` 和 `production.campaign` 会在完整质量门禁通过后自动进入发布；
授权状态、授权证明、人工批准、当前质量门禁和 `publish_enabled` 仍是硬门禁。

## 运维检查

启动前可执行只读检查：

```powershell
$env:PYTHONPATH = "src"
python -m transfer_hub.cli readiness
```

后台同时提供：

- `GET /readiness`：YouTube、MiniMax-M3、MiniMax Speech 2.8、KrillinAI、
  social-auto-upload、B站登录、TrendRadar、BS-RoFormer、SQLite 和本地工具的
  就绪状态；不会返回密钥或 Cookie 内容；
- `GET /jobs/metrics`：队列状态、可领取/延迟任务、过期租约、重试次数与最近 24 小时结果；
- `GET /jobs/{job_id}`：任务、汇总和完整事件回执；
- `POST /jobs/{job_id}/retry` 与 `POST /jobs/{job_id}/cancel`：人工恢复操作。

Worker 会在长任务执行期间自动续租。任务被取消或租约被其他 Worker 回收后，旧 Worker 的迟到结果
不会覆盖当前状态，而是记录为丢弃事件。运行中取消是协作式取消：外部命令本身不会被强制杀死，
但其结果不会再提交到已取消任务。

中文配音使用 `speaker-aware-elastic-dubbing-v2`。本地 8081 分析服务先完成最多
4 位说话人的分离、韵律/事件提取和逐段语音回验；随后以同一份
`dubbing_script.json` 驱动 MiniMax Speech 2.8 合成、弹性时间轴调度和
`dubbing_subtitle.srt` 生成。生产路径禁止缩写、裁剪有声帧或混用提供方；
IndexTTS2 仅能作为整条视频级 fallback。生产配置可将 V2 设为 `production`；
示例配置仍默认 `shadow`，切换前必须完成授权素材的多角色盲听验收。具体契约、时间轴门禁和恢复方式见
[`MINIMAX_TTS.md`](MINIMAX_TTS.md)。
