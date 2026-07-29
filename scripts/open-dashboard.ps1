param(
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$DashboardUrl = "http://127.0.0.1:8765/"
$HealthUrl = "${DashboardUrl}health"
$ServiceScript = Join-Path $PSScriptRoot "dashboard_service.py"
$LogPath = Join-Path $ProjectRoot "work\dashboard-service.log"
$env:NO_PROXY = "localhost,127.0.0.1"

function Test-DashboardHealth {
    try {
        $Response = Invoke-RestMethod `
            -Uri $HealthUrl `
            -Method Get `
            -TimeoutSec 2 `
            -UseBasicParsing
        return [bool]$Response.ok
    }
    catch {
        return $false
    }
}

function Find-DashboardPython {
    $Candidates = @(
        (Join-Path $ProjectRoot ".venv\Scripts\python.exe"),
        "D:\tts\venv\Scripts\python.exe",
        (Join-Path $ProjectRoot ".venv-audio-separator\Scripts\python.exe")
    )
    $SystemPython = Get-Command python -ErrorAction SilentlyContinue
    if ($SystemPython) {
        $Candidates += $SystemPython.Source
    }

    foreach ($Candidate in $Candidates | Select-Object -Unique) {
        if (-not (Test-Path -LiteralPath $Candidate)) {
            continue
        }
        & $Candidate -c "import fastapi, httpx, PIL, requests, uvicorn" 2>$null
        if ($LASTEXITCODE -eq 0) {
            return $Candidate
        }
    }
    throw "No Python environment contains the dashboard runtime dependencies."
}

if (-not (Test-DashboardHealth)) {
    $Python = Find-DashboardPython
    Write-Host "Starting YouTube localization dashboard..." -ForegroundColor Cyan
    $Process = Start-Process `
        -FilePath $Python `
        -ArgumentList "`"$ServiceScript`"" `
        -WorkingDirectory $ProjectRoot `
        -WindowStyle Hidden `
        -PassThru

    $Ready = $false
    for ($Attempt = 0; $Attempt -lt 40; $Attempt++) {
        Start-Sleep -Milliseconds 500
        if ($Process.HasExited) {
            break
        }
        if (Test-DashboardHealth) {
            $Ready = $true
            break
        }
    }
    if (-not $Ready) {
        throw "Dashboard failed to start. Check the log: $LogPath"
    }
}

if (-not $NoBrowser) {
    Start-Process $DashboardUrl
}
Write-Host "Dashboard ready: $DashboardUrl" -ForegroundColor Green
