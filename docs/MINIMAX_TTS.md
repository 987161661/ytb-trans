# MiniMax TTS 接入

当前本地化链路为：

```text
yt-dlp 英文字幕
  -> MiniMax-M3 全文单次翻译
  -> 确定性按英文 SRT 时间轴回切与校验
  -> BS-RoFormer 移除英文旁白并保留 BGM/SFX
  -> 按完整句、停顿和时长规划语义配音段落
  -> MiniMax Speech 2.8 按段生成连续中文 WAV
  -> FFmpeg 按段落边界对齐，混合背景轨与中文人声并限幅
  -> KrillinAI 烧录中文字幕
```

生产链路不再直接采用 YouTube 官方中文作为目标字幕。官方中文存在时只生成质量
对照文本；MiniMax 全文译稿经过编号、非空文本和时间轴一致性校验后，才会写入
`target_language_srt.srt`。字幕阶段按英文内容哈希、模型和协议版本缓存，配音失败
后的重试不会重复消耗全文翻译调用。

## 凭据

MiniMax TTS 复用 `[minimax]` 中的区域和已保存在 Windows 凭据管理器中的
Token Plan Key。项目配置、日志、API 状态和运行收据均不保存原始 Key。

中国区使用：

```text
https://api.minimaxi.com/v1/t2a_v2
```

## 配置

```toml
[krillinai]
tts_provider = "minimax-tts"
tts_voice = "male-qn-qingse"

[minimax_tts]
model = "speech-2.8-hd"
voice_id = "male-qn-qingse"
speed = 1.0
volume = 1.0
pitch = 0
timeout_seconds = 120
chunk_min_seconds = 6.0
chunk_target_seconds = 14.0
chunk_max_seconds = 22.0
chunk_gap_ms = 800
tempo_min = 0.92
tempo_max = 1.08
```

生产配置只启用 MiniMax TTS。IndexTTS2 适配器仅作为代码级兼容层保留，不进入
就绪门禁、组件锁或默认配置。

## 验证接口

- `GET /audio-tts/status`：只检查安全配置状态，不消耗额度。
- `POST /audio-tts/probe`：真实生成一句中文并保存到
  `work/_probes/minimax_tts_probe.wav`，会消耗少量语音字符。

生产字幕保持原 SRT 切片不变，但配音会将相邻字幕合并为 6–22 秒的语义段落。
每段只请求一次 TTS；所需变速超过 `1.08x` 时，MiniMax-M3 只允许进行一次等义
压缩，仍超限则显式失败。每次运行保存 `dubbing_chunk_plan.json` 和
`minimax_tts_receipt.json`，记录字幕范围、输入哈希、模型、音色、时长、变速、
缓存和重试，不记录 Key。
