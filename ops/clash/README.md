# Clash 生产网络与恢复预案

## 紧急恢复联网

若规则模式导致 ChatGPT/Codex 无法联网，请打开 PowerShell，运行：

```powershell
powershell -ExecutionPolicy Bypass -File "D:\YouTube transfer\ops\clash\restore-safe-network.ps1"
```

脚本会恢复变更前的 Clash 配置，切回全局模式，依次选择已验证候选节点，并验证
ChatGPT 可访问性。脚本不保存或显示 Clash 控制密钥。

也可以直接双击同目录下的 `restore-safe-network.cmd`。窗口会保留执行结果，便于在
Codex 已经断线时独立恢复。

## 旧透明适配器

生产网络保留现代 `Clash` TUN 透明网络层。旧 `cfw-tap` 仅在确认现代适配器处于
启用状态后才可禁用。若需要清理，请以管理员身份运行：

```powershell
powershell -ExecutionPolicy Bypass -File "D:\YouTube transfer\ops\clash\disable-legacy-cfw-tap-admin.ps1"
```

该脚本不会禁用现代 `Clash` 适配器。
