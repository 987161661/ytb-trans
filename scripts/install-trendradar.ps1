param(
    [string]$RepositoryUrl = "https://github.com/sansan0/TrendRadar.git",
    [switch]$SkipSync,
    [switch]$RunOnce
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Target = Join-Path $ProjectRoot "components\TrendRadar"

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "git is required. Install Git for Windows, reopen PowerShell, and retry."
}

if (-not (Test-Path -LiteralPath $Target)) {
    try {
        git clone --depth 1 $RepositoryUrl $Target
    }
    catch {
        throw @"
TrendRadar clone failed: $($_.Exception.Message)
The installer does not disable TLS verification. Check the system clock, proxy,
certificate chain, or pass a trusted mirror with -RepositoryUrl, then retry.
"@
    }
}

if (-not (Test-Path -LiteralPath (Join-Path $Target "pyproject.toml"))) {
    throw "The target exists but is not a recognizable TrendRadar checkout: $Target"
}

$Uv = Get-Command uv -ErrorAction SilentlyContinue
if (-not $Uv) {
    $Python = Get-Command python -ErrorAction SilentlyContinue
    if (-not $Python) {
        throw "uv or Python is required. Install uv from https://docs.astral.sh/uv/ and retry."
    }
    Write-Output "uv was not found; installing it for the current user with pip."
    & $Python.Source -m pip install --user uv
    if ($LASTEXITCODE -ne 0) {
        throw "uv bootstrap failed. Install uv from https://docs.astral.sh/uv/ and retry."
    }
    $UvCommand = @($Python.Source, "-m", "uv")
}
else {
    $UvCommand = @($Uv.Source)
}

function Invoke-Uv {
    param([string[]]$Arguments)
    if ($UvCommand.Count -eq 1) {
        & $UvCommand[0] @Arguments
    }
    else {
        & $UvCommand[0] $UvCommand[1] $UvCommand[2] @Arguments
    }
    if ($LASTEXITCODE -ne 0) {
        throw "uv command failed: uv $($Arguments -join ' ')"
    }
}

Push-Location $Target
try {
    if (-not $SkipSync) {
        Invoke-Uv -Arguments @("sync")
    }
    if ($RunOnce) {
        Invoke-Uv -Arguments @("run", "python", "-m", "trendradar")
    }
}
finally {
    Pop-Location
}

$Outputs = @(
    Get-ChildItem -LiteralPath (Join-Path $Target "output") -Recurse -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Extension -in @(".db", ".sqlite", ".sqlite3", ".json", ".jsonl") }
)

Write-Output "TrendRadar is installed as a separate GPL-3.0 component: $Target"
if ($Outputs.Count -gt 0) {
    $Latest = $Outputs | Sort-Object LastWriteTime | Select-Object -Last 1
    Write-Output "Latest readable output candidate: $($Latest.FullName)"
}
elseif (-not $RunOnce) {
    Write-Output "No output exists yet. After configuring TrendRadar, run:"
    Write-Output "  .\scripts\install-trendradar.ps1 -SkipSync -RunOnce"
}
