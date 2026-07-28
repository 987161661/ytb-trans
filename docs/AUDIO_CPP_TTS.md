# IndexTTS2 本地语音接入（兼容层，不进入生产）

> 当前生产配置使用 MiniMax Speech 2.8 语义段落配音。本页仅记录仍保留在代码中的
> 兼容适配器，不属于默认安装、就绪门禁或端到端生产链路。

主项目通过 `D:\LocalToolset\audio` 中的 OpenAI 兼容网关调用 IndexTTS2，不把模型实现
耦合进 KrillinAI。网关直接复用 `D:\tts` 已安装并验证的 CUDA/PyTorch 模型和环境，
不重复下载 10 GiB 权重。英文字幕由 yt-dlp 获取，MiniMax-M3 完成全文上下文翻译，
主控按原 SRT 时间轴确定性回切；KrillinAI 负责视频下载和最终字幕渲染，中间 TTS
阶段由主控替换：

```text
yt-dlp English SRT -> MiniMax-M3 full-context translation
  -> target_language_srt.srt
  -> audio.cpp POST /v1/audio/speech（逐字幕生成）
  -> 按 SRT 时间轴对齐 tts_final_audio.wav
  -> video_with_tts.mp4
  -> KrillinAI render-horizontal
```

## 服务

音频服务运行目录：

```text
D:\LocalToolset\audio\runtime
```

启动和烟测：

```powershell
cd D:\LocalToolset\audio\runtime
.\start-index-tts2.ps1
.\test-index-tts2.ps1
```

启动脚本使用 `D:\tts\venv` 加载 `D:\tts\models_cache\IndexTTS-2`。服务只监听
`127.0.0.1:8080`。模型 ID 为 `index-tts2`，语音接口为
`POST http://127.0.0.1:8080/v1/audio/speech`，默认响应为 WAV。

## 主项目配置

```toml
[krillinai]
tts_provider = "index-tts2"
tts_voice = "index-tts2"

[audio_cpp]
base_url = "http://127.0.0.1:8080"
model = "index-tts2"
voice_ref = "D:/tts/references/__hearme_8s.wav"
reference_text = ""
language = "zh"
timeout_seconds = 300
```

IndexTTS2 必须提供参考人声 WAV。长任务按字幕逐条生成，每条成功结果会先落盘；
Worker 心跳会持续续租，失败后只需重试本地化任务。当前实现会把过长语音加速到字幕槽位，
把较短语音补静音，再生成独立的 TTS 音轨，不覆盖原视频文件。

运行状态：

```powershell
$env:PYTHONPATH = "src"
python -m transfer_hub.cli readiness
```

也可访问 `GET /audio-tts/status`。状态接口只返回服务、模型和参考音频是否可用，
不会返回密钥或音频内容。
