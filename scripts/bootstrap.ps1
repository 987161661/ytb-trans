$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

if (-not (Test-Path ".venv")) {
    python -m venv .venv
}

& ".venv/Scripts/python.exe" -m pip install --upgrade pip
& ".venv/Scripts/python.exe" -m pip install -e ".[dev]"
& ".venv/Scripts/python.exe" "scripts/prepare_runtime_tools.py"

if (Get-Command go -ErrorAction SilentlyContinue) {
    Push-Location "components/KrillinAI"
    go build -o "build/krillinai-cli.exe" ./cmd/cli
    Pop-Location
} else {
    Write-Warning "Go is not installed. KrillinAI CLI build was skipped."
}

Push-Location "components/social-auto-upload"
& "$ProjectRoot/.venv/Scripts/python.exe" -m pip install -e .
Pop-Location

if (-not (Test-Path "config.toml")) {
    Copy-Item "config.example.toml" "config.toml"
}

& ".venv/Scripts/transfer-hub.exe" init
Write-Output "Bootstrap complete. Run: .venv/Scripts/transfer-hub.exe status"
