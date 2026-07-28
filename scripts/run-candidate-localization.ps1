param(
    [Parameter(Mandatory = $true)]
    [string]$CandidateId
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot ".venv-audio-separator\Scripts\python.exe"
$runner = Join-Path $PSScriptRoot "run_candidate_localization.py"
$logDir = Join-Path (Join-Path $projectRoot "work") $CandidateId
$log = Join-Path $logDir "localization-run.log"

New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$env:PYTHONPATH = Join-Path $projectRoot "src"
Set-Location -LiteralPath $projectRoot

$ErrorActionPreference = "Continue"
& $python $runner $CandidateId 2>&1 |
    Tee-Object -FilePath $log -Append
$exitCode = $LASTEXITCODE
exit $exitCode
