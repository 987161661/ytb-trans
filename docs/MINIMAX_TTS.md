# 中文配音 V2 与 MiniMax Speech 2.8

当前中文配音协议为 `speaker-aware-elastic-dubbing-v2`。翻译仍生成
`target_language_srt.srt`，但它只作为配音脚本输入和审计依据；最终渲染字幕
必须读取根据合格语音对齐生成的 `dubbing_subtitle.srt`。

```text
target_language_srt.srt + speech_removed.wav
  -> 127.0.0.1:8081 说话人、韵律、情绪与事件分析
  -> cue reconciliation（滚动窗、边界侵入和转场归属）
  -> dubbing_script.json（字符守恒、最多 4 人、归属审计）
  -> MiniMax Speech 2.8 系统音色
  -> Qwen3 ASR + Forced Aligner 逐段回验
  -> 弹性时间轴（不裁音，后处理仅 0.97x–1.03x）
  -> dubbing_subtitle.srt + tts_final_audio.wav
  -> 背景侧链混音与 KrillinAI 字幕渲染
```

## 不可变约束

- 不调用任何语义缩写或二次改写接口。
- MiniMax 只接收中文文本、系统 `voice_id` 和合成参数，不接收源音频。
- 只在原文标点处拆分，`spoken_text` 拼接后必须与输入字幕字符守恒。
- 每段 CER 不高于 2%；数字、英文/缩写和译文中以引号或书名号标出的中文
  专有名词必须全部出现；尾字必须对齐且保留至少 80ms。
- 回验失败只允许按标点拆小后重试一次；仍失败立即阻断。
- 不裁剪合成语音；只在无声边界补静音。
- 一条成片只允许一个提供方。云端中途失败时本次运行结束，下一次运行从头使用
  IndexTTS2。

## 自动 cue reconciliation

字幕 cue 的显示窗口可能覆盖下一条字幕或下一位说话人的开头。脚本构建前会先
计算不与下一 cue 重复的归属窗口，再按下列顺序处理：

1. 下一说话人侵入不超过 200ms：整条归给主要说话人。
2. 原文有足够标点：按标点和实际话轮拆分，字符完全守恒。
3. 无标点但某位说话人覆盖率不低于 60%：整条归给该说话人，并记录置信度。
4. 接近五五开的转场：只有当前起始说话人与前一 cue 一致、下一 cue 已切换时，
   才按连续性归属。
5. 孤立五五开、A-B-A 插话或没有本地话轮：继续阻断，不猜测角色。

每个决定写入 `dubbing_script.json.cue_reconciliations`，包含显示窗、归属窗、
各说话人覆盖毫秒数、决策模式、最终角色和置信度。当前质量门禁版本为
`speech-integrity-gate-v2.2`，不会复用 v2.1 的脚本或音频缓存。

## 多角色选声

发言总时长最多者为 `host`，只按创作者 ID 持久化 MiniMax 系统
`voice_id`，不保存声纹或说话人嵌入。嘉宾按首次出现顺序分配
`guest_1`～`guest_3`。云端音色池与 4 个 Qwen3 合成本地参考声按配置顺序
构成声学范围一一配对，因此整视频 fallback 也会保持相近的高低音范围。

## 关键配置

```toml
[dubbing_v2]
protocol = "speaker-aware-elastic-dubbing-v2"
rollout_mode = "shadow"
quality_gate_version = "speech-integrity-gate-v2.2"
speaker_limit = 4
max_drift_seconds = 3.0
post_tempo_min = 0.97
post_tempo_max = 1.5
asr_max_cer = 0.02
tts_concurrency = 4
tts_rpm = 30
primary_provider = "minimax-speech-2.8"
fallback_provider = "indextts2"
analysis_url = "http://127.0.0.1:8081"
```

Production now freezes `chinese_master_script.json` before dubbing. Subtitle
layout and the dubbing script are deterministic projections of that file; the
former batched spoken-text rewrite/review stage has been removed from the
production path. The active throughput limits are 4 concurrent requests and
30 request starts per minute, with local post-tempo adaptation up to a 1.5x
intelligibility safety ceiling; the scheduler uses only the minimum required
tempo, so a normal timing correction does not require synthesizing the whole
film again.

`rollout_mode = "shadow"` 时配音可以生成和验收，但发布入口会明确拒绝该产物。
获得真实多角色视频的授权盲听验收后，才允许切换为 `production`。

## 产物

- `source_audio_analysis.json`
- `speaker_cast.json`
- `dubbing_script.json`
- `dubbing_validation.json`
- `dubbing_subtitle.srt`
- `dubbing_run_receipt.json`
- `tts_final_audio.wav`

缓存哈希包含协议、质量门禁、分析模型、提供方、音色、文本、韵律参数和源音频
哈希。云端与 fallback 使用不同目录和 `provider_run_id`，不会串用缓存。

## 状态与探测

- `GET /audio-tts/status`：检查 MiniMax、8081 分析服务和 8080 fallback。
- `POST /audio-tts/probe`：真实生成一条短语音，会消耗少量额度。

MiniMax Key 继续从 Windows 凭据管理器读取，不写入配置、日志或回执。
