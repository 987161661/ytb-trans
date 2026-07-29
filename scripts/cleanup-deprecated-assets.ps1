param(
    [switch]$WhatIf
)

$ErrorActionPreference = "Stop"
$projectRoot = (Split-Path -Parent $PSScriptRoot)
$projectRoot = (Resolve-Path -LiteralPath $projectRoot).Path.TrimEnd("\")

$relativeTargets = @(
    ".hf-home",
    ".git-publish",
    ".venv-sam-audio",
    ".test-tmp",
    ".pytest_cache",
    ".ruff_cache",
    "download.log",
    "native-detection-test",
    "workfolder",
    "work\sam_audio_setup",
    "work\sam_audio_official",
    "work\vertical-slice-demo",
    "work\_probes",
    "work\pytest-pipeline-0244789a72b7451ea827bb76b88534fe",
    "work\pytest-pipeline-focus-agent",
    "work\89fe7a8c-0ed9-57fd-803e-3abedc9ea411\localization\sam_audio_base_smoke",
    "work\89fe7a8c-0ed9-57fd-803e-3abedc9ea411\localization\audio_separator_runtime",
    "work\89fe7a8c-0ed9-57fd-803e-3abedc9ea411\localization\minimax_tts_segments"
)

$targets = @()
foreach ($relative in $relativeTargets) {
    $candidate = Join-Path $projectRoot $relative
    if (-not (Test-Path -LiteralPath $candidate)) {
        continue
    }
    $resolved = (Resolve-Path -LiteralPath $candidate).Path
    if (-not $resolved.StartsWith(
        $projectRoot + "\",
        [System.StringComparison]::OrdinalIgnoreCase
    )) {
        throw "Refusing target outside project: $resolved"
    }
    $targets += $resolved
}

foreach ($scope in @("src", "tests", "scripts")) {
    $scopePath = Join-Path $projectRoot $scope
    if (-not (Test-Path -LiteralPath $scopePath)) {
        continue
    }
    $targets += Get-ChildItem -LiteralPath $scopePath -Directory `
        -Filter "__pycache__" -Recurse -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty FullName
}

$acceptancePath = Join-Path $projectRoot "work\acceptance"
if (Test-Path -LiteralPath $acceptancePath) {
    $targets += Get-ChildItem -LiteralPath $acceptancePath -File -Force |
        Where-Object {
            $_.Name -like "native-regression-20260729*" -or
            $_.Name -like "indextts2-gateway.*.log"
        } |
        Select-Object -ExpandProperty FullName
}

$targets = $targets | Sort-Object -Unique
$totalBytes = 0L
$removedCount = 0
$failures = @()
foreach ($target in $targets) {
    $totalBytes += (
        Get-ChildItem -LiteralPath $target -File -Recurse `
            -ErrorAction SilentlyContinue |
        Measure-Object -Property Length -Sum
    ).Sum
    Write-Host "$(if ($WhatIf) { 'Would remove' } else { 'Removing' }): $target"
    if (-not $WhatIf) {
        try {
            Remove-Item -LiteralPath $target -Recurse -Force -ErrorAction Stop
            $removedCount += 1
        }
        catch {
            $failures += [pscustomobject]@{
                Target = $target
                Error = $_.Exception.Message
            }
            Write-Warning "Could not remove ${target}: $($_.Exception.Message)"
        }
    }
}

Write-Host ""
Write-Host (
    "$(if ($WhatIf) { 'Cleanup preview' } else { 'Cleanup completed' }). " +
    "{0} targets, approximately {1:N2} GB." `
        -f $targets.Count, ($totalBytes / 1GB)
) -ForegroundColor Green

if (-not $WhatIf) {
    Write-Host "Removed: $removedCount. Failed: $($failures.Count)."
    if ($failures.Count -gt 0) {
        $failures | Format-Table -AutoSize
    }
}
