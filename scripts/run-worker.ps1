$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    $Python = (Get-Command python).Source
}
$env:PYTHONPATH = Join-Path $ProjectRoot "src"
Set-Location $ProjectRoot
& $Python -m transfer_hub.cli worker --poll-seconds 2
