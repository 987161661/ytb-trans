# IndexTTS2 整视频备用链路

IndexTTS2 不参与正常主链路，也不是 MiniMax 的基类。它是
`speaker-aware-elastic-dubbing-v2` 的整条视频级 fallback，实现中立的
`TTSProvider` 边界。

## 降级规则

- MiniMax 预检不可用：本次运行从第一段开始只使用 IndexTTS2。
- MiniMax 中途失败：保存已成功的云端分段缓存，写入
  `fallback_required=true` 的中断回执并结束。
- 下一次运行复用原 `source_audio_analysis.json`、`speaker_cast.json` 和
  `dubbing_script.json`，但用新的 `provider_run_id` 重新生成整条视频。
- 禁止在同一条成片中混用 MiniMax 与 IndexTTS2 片段。
- IndexTTS2 生成的每段仍必须经过同一 Qwen3 ASR/Forced Aligner 质量门禁。

## 合成参考音限制

IndexTTS2 只允许克隆本机 Qwen3 CustomVoice 预生成的四套合成声音：

```text
D:\LocalToolset\audio\runtime\synthetic_voices\host.wav
D:\LocalToolset\audio\runtime\synthetic_voices\guest_1.wav
D:\LocalToolset\audio\runtime\synthetic_voices\guest_2.wav
D:\LocalToolset\audio\runtime\synthetic_voices\guest_3.wav
```

同目录 `manifest.json` 必须声明：

```json
{
  "source_audio_used": false,
  "contains_real_person_embedding": false
}
```

8080 网关还会核对每个 WAV 的绝对路径与 SHA-256。真人参考音、历史声纹文件或
清单外路径会被直接拒绝。

生成参考音：

```powershell
cd D:\LocalToolset\audio\runtime
.\provision-synthetic-voices.ps1
```

## 服务

```powershell
cd D:\LocalToolset\audio\runtime
.\start-index-tts2.ps1
.\test-index-tts2.ps1
```

服务只监听 `127.0.0.1:8080`，提供：

- `GET /health`
- `GET /v1/models`
- `POST /v1/audio/speech`

项目配置只保留连接信息；旧的逐字幕生成、强制加速、语义缩写和裁音配置均已
移除。

```toml
[audio_cpp]
base_url = "http://127.0.0.1:8080"
model = "index-tts2"
language = "zh"
timeout_seconds = 300
```
