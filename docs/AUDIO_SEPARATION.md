# 人声与背景声分离

状态基线：**2026-08-03**。这是 YouToMe 本地化引擎的正式插件阶段
`bs-roformer.audio-separator`；YouDub 引擎拥有自己的内部产物契约。

## 当前生产候选

项目使用 `audio-separator==0.44.5`，首选 `instrumental_clean` 预设。该预设组合：

- `mel_band_roformer_instrumental_fv7z_gabox.ckpt`
- `bs_roformer_instrumental_resurrection_unwa.ckpt`
- `uvr_max_spec` 合成算法

输入视频先提取为 44.1 kHz 双声道 WAV，再输出：

- `background_preserved.wav`：用于与中文配音混音的背景轨
- `speech_removed.wav`：被移除的人声，供人工抽检
- `audio_separator_receipt.json`：版本、模型、耗时、GPU、结构验证和语义验收状态

首个 30 秒垂直切片必须满足：

1. 两个输出均可读取、非静音、无非有限采样。
2. 输出时长与输入误差不超过 0.1 秒。
3. `background_preserved.wav` 中原英文旁白残留足够低。
4. BGM、环境声和音效没有明显宽带噪声或水下感。

第 3、4 项必须试听，结构检查不能替代语义质量。

## 选型证据

- [audio-separator 0.44.5](https://pypi.org/project/audio-separator/0.44.5/) 支持 Python 3.12、CUDA、CLI/Python API、模型缓存与长音频分块。
- [官方模型与预设文档](https://github.com/nomadkaraoke/python-audio-separator) 提供 BS/Mel-Band RoFormer 和 `instrumental_clean`。
- [Mel-Band RoFormer 论文](https://arxiv.org/abs/2310.01809) 报告其在 MUSDB18HQ 上优于 BS-RoFormer。
- 原 [Demucs](https://github.com/facebookresearch/demucs) 仓库已明确停止维护，不作为主路线。

## 已弃用路线

SAM Audio Base 的 Windows 兼容运行产生噪声音轨，完整 WSL 官方环境也没有形成
可复现的生产依赖。该路线的项目内模型、环境、源码和安装脚本已从工程清理；
生产代码只保留 BS-RoFormer。

## 生产工作流

启用 `[audio_separator].enabled=true` 时，该阶段是 YouToMe 本地化的固定阶段，不是可
静默跳过的降级选项：

```text
origin_video.mp4
  -> audio_separation/background_preserved.wav
  -> VoxCPM 中文配音总轨
  -> FFmpeg amix + alimiter
  -> video_with_tts.mp4
  -> KrillinAI 中文字幕渲染
```

中文字幕准备与音轨分离在同一候选内并行，但两者共享一次受候选锁保护的源视频下载，
不会让两个 `yt-dlp` 同时争用 `.part` 文件。

阶段版本为 `bs-roformer-instrumental-clean-v1`。输入视频 SHA-256、模型清单
SHA-256、预设、CUDA 运行时、耗时和输出指标均记录在
`audio_separator_receipt.json`。相同输入和阶段版本重试时复用完整输出；配音或字幕渲染
失败不会导致分离阶段重跑。

FFmpeg shim 存放在共享的 `work/audio_separator_runtime/bin`，不再为每个候选
复制一份运行时。

后台把该环节记录为 `audio_separate`，产物类型为 `background_audio`、
`removed_speech` 和 `audio_separation_receipt`。可通过
`POST /jobs/candidates/{candidate_id}/audio-separation` 单独重试。

生产子任务通过 SQLite 的 `gpu.primary` 加权租约申报默认 8 GiB，与配音渲染和封面
共同受 20 GiB 总预算约束。预算足够时分轨可以与其他低占用 GPU 工作并行；预算不足时
任务会延期而不是争抢显卡。独立手工调用底层脚本不受该队列租约保护。
