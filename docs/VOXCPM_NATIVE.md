# YouToMe VoxCPM 参考音对齐配音

状态基线：**2026-08-03**。YouToMe 引擎当前唯一的配音协议是
`voxcpm-reference-aligned-v3-continuous-performance`，服务地址默认为
`127.0.0.1:8090`。

## 输入与语义边界

发音规划协议为 `minimax-pronunciation-plan-v15-targeted-notation`：普通中文直接复用冻结文本，只有数字、公式、拉丁/希腊符号等需要书面转口语的单元才调用 MiniMax，单批最多 16 个单元；长度截断或无效 JSON 会触发当前批次递归缩批。行内 `[音乐]`、`（掌声）` 等展示标记在朗读层确定性删除，但屏幕字幕不变。只有一个短语气词且其余字幕全为音效标记的视频归为 `non_substantive_dialogue`，跳过翻译、配音与渲染。

VoxCPM 链路从同一份冻结的 `chinese_master_script.json` 同时派生配音文本和滚动字幕。
当前主脚本协议是 `chinese-master-script-v2-semantic-map`。

它不执行人物编号、情绪选声或 MiniMax 系统音色分配。每个中文语义句优先使用其对应
英文原声切片作为本地参考；参考过短、过静或验证失败时，可按配置选择时间上最近、
质量合格的参考，并记录替换证据。

全文翻译阶段已经由 MiniMax 完成语义理解并冻结中文主脚本。配音阶段不再为断句重复
调用 MiniMax：本地安全编译器默认只在完整句末建立朗读边界，超过 VoxCPM 容量时才在
标点或安全 cue 边界拆分。编译器禁止 cue 内词中断点，也禁止 `M｜理论`、`AI｜模型`
这类跨 cue 的中英混合词断点；全程不改写、删减或移动冻结文本。

片尾如果出现紧贴媒体结束、持续不超过 500 ms、与前文相隔至少 3 秒且自身没有句末
标点的单词/单字自动字幕残片，系统会记录为 `incomplete_trailing_fragment` 并跳过配音。
带完整句末标点的短句不会被该规则排除。

## 当前执行顺序

1. 按 cue ID 和语义句映射源字幕与中文主脚本；
2. 根据真实媒体时长排除超过音视频尾部的陈旧字幕；
3. 在本地生成并缓存冻结文本的句末边界与容量安全断点；
4. 提取每个语义句的原始人声参考并验证时长/RMS；
5. 先把全部首轮 VoxCPM 合成请求成批提交；
6. 首轮音频齐备后逐句执行 ASR、强制对齐、尾部、静音、削波、术语和中文音素 CER
   验证；
7. 只对失败句执行同参考重试或有界参考替换，不重生成已通过句；
8. 执行弹性时间轴、语义连续性和声学边缘静音门禁；
9. 生成 `tts_final_audio.wav`、`dubbing_subtitle.srt`，与保留背景混音并渲染视频。

运行回执记录
`execution_strategy=continuous-performance-blocks-first-pass-v2` 和参考提取、首轮合成、
验证恢复、组装混音各阶段耗时。

## 连续表演块与固定音色

配音不再按每个短句独立起声。系统先完成整条源音轨的匿名说话人识别，为每个说话人
选择并冻结唯一参考锚点，再把同一说话人、时间连续的完整语义单元编译为约 12–24 秒
的表演块。每个表演块只调用一次 VoxCPM；块内字幕仍按可读长度滚动拆分。

该设计通过减少独立生成边界来预防音色漂移，不使用“检测音色不一致后重新生成”的
策略。漏字、尾音和时间越界等确定性故障仍可执行原有的有界恢复。表演计划协议为
`speaker-anchored-performance-blocks-v1`，时间轴协议为
`continuous-performance-assembly-v4`。

## 服务行为

VoxCPM 服务启动时不加载模型；第一次合成请求加载模型，之后常驻并复用 Prompt Cache。
`POST /v1/release` 是显式释放边界。

每个请求携带目标语义句时长。服务按时长计算有上限的音频 token 预算，只生成一个首轮
候选；ASR 验证、同参考重试和参考替换由流水线统一控制，避免嵌套重试指数放大。

## 配置

```toml
[dubbing]
asr_max_cer = 0.02
tail_margin_ms = 80

[voxcpm]
base_url = "http://127.0.0.1:8090"
python = "components/YouDub-webui/.venv/Scripts/python.exe"
server_script = "scripts/voxcpm_native_server.py"
model_dir = "components/YouDub-webui/data/modelscope/OpenBMB__VoxCPM2"
startup_timeout_seconds = 120
request_timeout_seconds = 600
min_reference_ms = 1200
min_reference_rms = 100.0
max_continuation_gap_ms = 1200
reference_rms_threshold = 2500.0
speaker_reference_fallback = true
cfg_value = 2.0
inference_timesteps = 20
```

代码拥有当前质量门禁版本；配置只保留可调的运行参数。
`production`。

## 缓存与恢复

- 参考音切片有输入哈希 sidecar；
- 发音计划按语义批次保存；
- 合成 WAV 和验证结果按句保存输入/输出哈希；
- 首轮批量提交只复用完全匹配的合成结果；
- 失败句可以更换参考，已通过句、主脚本、分轨和渲染输入不重做；
- 完整运行只有在运行哈希和全部必选产物同时匹配时才跳过。

主要产物：

- `chinese_master_script.json`；
- 发音/语义计划及参考音清单；
- 逐句合成和验证回执；
- `voxcpm_validation.json`；
- `dubbing_subtitle.srt`；
- `tts_final_audio.wav`；
- `dubbing_run_receipt.json`。

## 状态与探针

- `GET /audio-tts/status`：当前协议、VoxCPM 与分析服务状态；
- `POST /audio-tts/probe`：对 VoxCPM 协议执行活动提供方健康探针。

状态可用不等于整条视频已通过听感验收；真实上线仍应检查代表性授权样本。
