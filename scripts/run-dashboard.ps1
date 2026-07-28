param(
    [switch]$Preflight
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Candidates = @(
    (Join-Path $ProjectRoot ".venv\Scripts\python.exe"),
    "D:\tts\venv\Scripts\python.exe",
    (Join-Path $ProjectRoot ".venv-audio-separator\Scripts\python.exe")
)
$Python = $null
$ErrorActionPreference = "Continue"
foreach ($Candidate in $Candidates) {
    if (-not (Test-Path -LiteralPath $Candidate)) {
        continue
    }
    & $Candidate -c "import fastapi, httpx, PIL, requests, uvicorn" 2>$null
    if ($LASTEXITCODE -eq 0) {
        $Python = $Candidate
        break
    }
}
$ErrorActionPreference = "Stop"
if (-not $Python) {
    throw "No Python environment contains the dashboard runtime dependencies."
}
$env:PYTHONPATH = Join-Path $ProjectRoot "src"
Set-Location $ProjectRoot
Write-Host "Dashboard runtime: $Python"
Write-Host "Dashboard URL: http://127.0.0.1:8765/"
if ($Preflight) {
    exit 0
}
& $Python -m uvicorn transfer_hub.api:app --host 127.0.0.1 --port 8765
