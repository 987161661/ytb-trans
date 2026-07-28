param(
    [string]$InputMedia = "",
    [string]$OutputDirectory = "",
    [switch]$PreflightOnly
)

$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$pythonBase = "C:\Program Files\Python312\python.exe"
$venvDirectory = Join-Path $projectRoot ".venv-audio-separator"
$venvPython = Join-Path $venvDirectory "Scripts\python.exe"
$logDirectory = Join-Path $projectRoot "work\audio_separator_setup"
$logPath = Join-Path $logDirectory "setup-and-run.log"
$freezePath = Join-Path $logDirectory "pip-freeze.txt"
$modelDirectory = Join-Path $projectRoot "work\audio_separator_models"
$downloadChecksPath = Join-Path $modelDirectory "download_checks.json"
$downloadChecksUrl = "https://raw.githubusercontent.com/TRvlvr/application_data/main/filelists/download_checks.json"
$pypiIndex = "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple"
$torchIndex = "https://download.pytorch.org/whl/cu128"
$audioSeparatorWheelHash = "9db7d8ded987a74aec9d96be949b49c9068def69823abb59cabb6e6f88679ae7"
$audioSeparatorWheelUrl = "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/packages/24/44/7ff4a4a0f4b95af529b6d92132661e04199d8c10de049c96ec3691edb14d/audio_separator-0.44.5-py3-none-any.whl"
$wheelhouseDirectory = Join-Path $projectRoot "work\audio_separator_wheelhouse"
$audioSeparatorWheel = Join-Path $wheelhouseDirectory "audio_separator-0.44.5-py3-none-any.whl"
$uvVersion = "0.11.32"
$uvDirectory = Join-Path $projectRoot "work\tools\uv-$uvVersion"
$uvArchive = Join-Path $uvDirectory "uv-0.11.32-py3-none-win_amd64.zip"
$uvExe = Join-Path $uvDirectory "uv.exe"
$uvArchiveUrl = "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/packages/57/60/a645cca710448004268b7731c4dc6fc7d084a7c620fc73ecc2127cb61661/uv-0.11.32-py3-none-win_amd64.whl"
$uvArchiveHash = "855632ee1d2a8491986efa54c562b806cd32477761889a1e13624b519d98a45e"

if (-not $InputMedia) {
    $InputMedia = Join-Path $projectRoot "work\89fe7a8c-0ed9-57fd-803e-3abedc9ea411\localization\origin_video.mp4"
}
if (-not $OutputDirectory) {
    $OutputDirectory = Join-Path $projectRoot "work\89fe7a8c-0ed9-57fd-803e-3abedc9ea411\localization\bs_roformer_smoke"
}

New-Item -ItemType Directory -Force -Path $logDirectory | Out-Null
New-Item -ItemType Directory -Force -Path $modelDirectory | Out-Null
New-Item -ItemType Directory -Force -Path $wheelhouseDirectory | Out-Null
New-Item -ItemType Directory -Force -Path $uvDirectory | Out-Null
if (Test-Path -LiteralPath $logPath -PathType Leaf) {
    $archivedLog = Join-Path $logDirectory "setup-and-run-$(Get-Date -Format 'yyyyMMdd-HHmmss-fff').log"
    Move-Item -LiteralPath $logPath -Destination $archivedLog
}
Start-Transcript -Path $logPath | Out-Null

function Get-VerifiedDownload {
    param(
        [Parameter(Mandatory = $true)][string]$Url,
        [Parameter(Mandatory = $true)][string]$Destination,
        [Parameter(Mandatory = $true)][string]$Sha256,
        [string]$Proxy = ""
    )

    if (Test-Path -LiteralPath $Destination -PathType Leaf) {
        $existingHash = (Get-FileHash -LiteralPath $Destination -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($existingHash -eq $Sha256.ToLowerInvariant()) {
            Write-Host "Verified cached download: $Destination" -ForegroundColor Green
            return
        }
        $invalidPath = "$Destination.invalid-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
        Move-Item -LiteralPath $Destination -Destination $invalidPath
        Write-Host "Preserved invalid download: $invalidPath" -ForegroundColor Yellow
    }

    $curlArguments = @(
        "--fail",
        "--location",
        "--retry", "5",
        "--retry-all-errors",
        "--retry-delay", "2",
        "--connect-timeout", "20",
        "--max-time", "1800",
        "--output", $Destination
    )
    if ($Proxy) {
        $curlArguments += @("--proxy", $Proxy)
    } else {
        $curlArguments += @("--noproxy", "*")
    }
    $curlArguments += $Url
    & curl.exe @curlArguments
    if ($LASTEXITCODE -ne 0) {
        throw "curl/Schannel download failed: $Url"
    }
    $actualHash = (Get-FileHash -LiteralPath $Destination -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualHash -ne $Sha256.ToLowerInvariant()) {
        throw "SHA-256 mismatch for $Destination. Expected $Sha256, got $actualHash."
    }
    Write-Host "Verified SHA-256: $Destination" -ForegroundColor Green
}

function Set-PytorchTransportRoute {
    param(
        [Parameter(Mandatory = $true)][ValidateSet("direct", "proxy")][string]$Route,
        [string]$Proxy = ""
    )

    if ($Proxy) {
        $env:HTTP_PROXY = $Proxy
        $env:HTTPS_PROXY = $Proxy
        $env:http_proxy = $Proxy
        $env:https_proxy = $Proxy
    } else {
        Remove-Item Env:HTTP_PROXY -ErrorAction SilentlyContinue
        Remove-Item Env:HTTPS_PROXY -ErrorAction SilentlyContinue
        Remove-Item Env:http_proxy -ErrorAction SilentlyContinue
        Remove-Item Env:https_proxy -ErrorAction SilentlyContinue
    }

    $noProxyHosts = @("localhost", "127.0.0.1", "mirrors.tuna.tsinghua.edu.cn")
    if ($Route -eq "direct") {
        $noProxyHosts += @("download.pytorch.org", "download-r2.pytorch.org")
    }
    $env:NO_PROXY = $noProxyHosts -join ","
    $env:no_proxy = $env:NO_PROXY
}

function Test-PytorchMetadataRoute {
    param(
        [Parameter(Mandatory = $true)][string]$Route,
        [Parameter(Mandatory = $true)][string]$UvExecutable,
        [Parameter(Mandatory = $true)][string]$PythonExecutable
    )

    Write-Host "Testing PyTorch CDN route '$Route' with uv dry-run..." -ForegroundColor Yellow
    $env:UV_NO_CACHE = "1"
    $previousErrorActionPreference = $ErrorActionPreference
    $routeExitCode = 1
    try {
        $ErrorActionPreference = "Continue"
        $routeOutput = & $UvExecutable pip install `
            --dry-run `
            --python $PythonExecutable `
            --index-url $torchIndex `
            "torch==2.7.0+cu128" 2>&1
        $routeExitCode = $LASTEXITCODE
        foreach ($outputLine in $routeOutput) {
            Write-Host $outputLine.ToString()
        }
    } finally {
        $ErrorActionPreference = $previousErrorActionPreference
        Remove-Item Env:UV_NO_CACHE -ErrorAction SilentlyContinue
    }
    if ($routeExitCode -eq 0) {
        Write-Host "PyTorch CDN route '$Route' passed full TLS metadata validation." -ForegroundColor Green
        return $true
    }
    Write-Host "PyTorch CDN route '$Route' failed." -ForegroundColor Yellow
    return $false
}

function Test-DownloadChecks {
    param([Parameter(Mandatory = $true)][string]$Path)

    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return $false
    }
    try {
        $payload = Get-Content -Raw -LiteralPath $Path | ConvertFrom-Json
        $requiredKeys = @(
            "vr_download_list",
            "mdx_download_list",
            "demucs_download_list",
            "mdx_download_vip_list",
            "mdx23c_download_list",
            "roformer_download_list",
            "mdx23c_download_vip_list"
        )
        foreach ($requiredKey in $requiredKeys) {
            if (-not ($payload.PSObject.Properties.Name -contains $requiredKey)) {
                return $false
            }
        }
        return $true
    } catch {
        return $false
    }
}

function Get-OfficialDownloadChecks {
    param([string]$Proxy = "")

    if (Test-DownloadChecks -Path $downloadChecksPath) {
        $hash = (Get-FileHash -LiteralPath $downloadChecksPath -Algorithm SHA256).Hash.ToLowerInvariant()
        Write-Host "Validated cached official download_checks.json: $hash" -ForegroundColor Green
        return
    }
    if (Test-Path -LiteralPath $downloadChecksPath -PathType Leaf) {
        $invalidPath = "$downloadChecksPath.invalid-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
        Move-Item -LiteralPath $downloadChecksPath -Destination $invalidPath
        Write-Host "Preserved invalid model registry: $invalidPath" -ForegroundColor Yellow
    }

    $partialPath = "$downloadChecksPath.part"
    Remove-Item -LiteralPath $partialPath -ErrorAction SilentlyContinue
    $routes = @("direct")
    if ($Proxy) {
        $routes += "proxy"
    }
    foreach ($route in $routes) {
        Write-Host "Fetching official model registry over '$route' TLS route..." -ForegroundColor Yellow
        $arguments = @(
            "--fail",
            "--location",
            "--retry", "3",
            "--retry-all-errors",
            "--retry-delay", "2",
            "--connect-timeout", "20",
            "--max-time", "180",
            "--output", $partialPath
        )
        if ($route -eq "proxy") {
            $arguments += @("--proxy", $Proxy)
        } else {
            $arguments += @("--noproxy", "*")
        }
        $arguments += $downloadChecksUrl
        & curl.exe @arguments
        if ($LASTEXITCODE -eq 0 -and (Test-DownloadChecks -Path $partialPath)) {
            Move-Item -LiteralPath $partialPath -Destination $downloadChecksPath
            $hash = (Get-FileHash -LiteralPath $downloadChecksPath -Algorithm SHA256).Hash.ToLowerInvariant()
            Write-Host "Official model registry validated: $hash" -ForegroundColor Green
            return
        }
        Remove-Item -LiteralPath $partialPath -ErrorAction SilentlyContinue
    }
    throw "The official audio-separator model registry failed schema validation over every TLS route."
}

function Set-HuggingFaceTransportRoute {
    param(
        [Parameter(Mandatory = $true)][ValidateSet("direct", "proxy")][string]$Route,
        [string]$Proxy = ""
    )

    Set-PytorchTransportRoute -Route "proxy" -Proxy $Proxy
    if ($Route -eq "direct") {
        $env:NO_PROXY = (
            $env:NO_PROXY,
            "huggingface.co",
            "hf.co",
            ".huggingface.co",
            ".xethub.hf.co"
        ) -join ","
        $env:no_proxy = $env:NO_PROXY
    }
}

function Invoke-ModelAssetPrefetch {
    param([string]$Proxy = "")

    $routes = @()
    if ($Proxy) {
        $routes += "proxy"
    }
    $routes += "direct"
    $prefetchScript = Join-Path $projectRoot "scripts\prefetch_audio_separator_models.py"
    $env:HF_XET_NUM_CONCURRENT_RANGE_GETS = "4"
    $env:HF_HUB_DOWNLOAD_TIMEOUT = "600"
    $env:HF_HUB_ETAG_TIMEOUT = "60"

    foreach ($route in $routes) {
        Set-HuggingFaceTransportRoute -Route $route -Proxy $Proxy
        Write-Host "Downloading verified model assets over Hugging Face '$route' route..." -ForegroundColor Yellow
        $previousErrorActionPreference = $ErrorActionPreference
        $prefetchExitCode = 1
        try {
            $ErrorActionPreference = "Continue"
            & $venvPython $prefetchScript --model-dir $modelDirectory
            $prefetchExitCode = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $previousErrorActionPreference
        }
        if ($prefetchExitCode -eq 0) {
            Write-Host "All pinned model assets passed integrity validation." -ForegroundColor Green
            return
        }
        Write-Host "Hugging Face '$route' route failed; any valid Xet chunks remain resumable." -ForegroundColor Yellow
    }
    throw "Pinned Hugging Face model assets failed download or integrity validation over every TLS route."
}

try {
    Write-Host "Audio Separator + BS-RoFormer isolated setup and smoke test" -ForegroundColor Cyan
    Write-Host "Runner revision: audio-separator-0.44.5-2026-07-27" -ForegroundColor Cyan
    Write-Host "Project: $projectRoot"
    Write-Host "Log: $logPath"

    if (-not (Test-Path -LiteralPath $pythonBase -PathType Leaf)) {
        throw "Python 3.12 runtime not found: $pythonBase"
    }
    if (-not (Test-Path -LiteralPath $InputMedia -PathType Leaf)) {
        throw "Input video not found: $InputMedia"
    }

    $localProxy = ""
    if (Test-NetConnection -ComputerName "127.0.0.1" -Port 7890 -InformationLevel Quiet -WarningAction SilentlyContinue) {
        $localProxy = "http://127.0.0.1:7890"
        Write-Host "Validated local HTTPS transport proxy: $localProxy" -ForegroundColor Green
    } else {
        Write-Host "Local proxy 127.0.0.1:7890 is unavailable; overseas downloads will use direct TLS." -ForegroundColor Yellow
    }
    Remove-Item Env:ALL_PROXY -ErrorAction SilentlyContinue
    Remove-Item Env:all_proxy -ErrorAction SilentlyContinue
    if ($localProxy) {
        $env:HTTP_PROXY = $localProxy
        $env:HTTPS_PROXY = $localProxy
        $env:http_proxy = $localProxy
        $env:https_proxy = $localProxy
    } else {
        Remove-Item Env:HTTP_PROXY -ErrorAction SilentlyContinue
        Remove-Item Env:HTTPS_PROXY -ErrorAction SilentlyContinue
        Remove-Item Env:http_proxy -ErrorAction SilentlyContinue
        Remove-Item Env:https_proxy -ErrorAction SilentlyContinue
    }
    $env:NO_PROXY = "localhost,127.0.0.1,mirrors.tuna.tsinghua.edu.cn"
    $env:no_proxy = $env:NO_PROXY
    $env:PIP_DISABLE_PIP_VERSION_CHECK = "1"
    $env:UV_CONCURRENT_DOWNLOADS = "1"
    $env:UV_CONCURRENT_BUILDS = "1"
    $env:UV_HTTP_TIMEOUT = "300"

    Write-Host "[1/5] Bootstrapping verified PyPI wheels from TUNA via direct curl/Schannel..." -ForegroundColor Yellow
    Get-VerifiedDownload `
        -Url $uvArchiveUrl `
        -Destination $uvArchive `
        -Sha256 $uvArchiveHash
    if (-not (Test-Path -LiteralPath $uvExe -PathType Leaf)) {
        Expand-Archive -LiteralPath $uvArchive -DestinationPath $uvDirectory -Force
        $extractedUvExe = Get-ChildItem -LiteralPath $uvDirectory -Filter "uv.exe" -File -Recurse |
            Where-Object { $_.FullName -ne $uvExe } |
            Select-Object -First 1
        if ($extractedUvExe) {
            Copy-Item -LiteralPath $extractedUvExe.FullName -Destination $uvExe
        }
    }
    if (-not (Test-Path -LiteralPath $uvExe -PathType Leaf)) {
        throw "uv.exe was not present in the verified official archive."
    }
    $installedUvVersion = (& $uvExe --version)
    if ($LASTEXITCODE -ne 0 -or $installedUvVersion -notmatch "^uv $([regex]::Escape($uvVersion))(\s|$)") {
        throw "Unexpected uv version: $installedUvVersion"
    }
    Get-VerifiedDownload `
        -Url $audioSeparatorWheelUrl `
        -Destination $audioSeparatorWheel `
        -Sha256 $audioSeparatorWheelHash
    Write-Host "[1/5] uv $uvVersion and audio-separator wheel verified." -ForegroundColor Green

    if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
        Write-Host "[2/5] Creating isolated Python environment..." -ForegroundColor Yellow
        & $pythonBase -m venv $venvDirectory
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to create the audio-separator virtual environment."
        }
    } else {
        Write-Host "[2/5] Reusing isolated Python environment." -ForegroundColor Green
    }

    Write-Host "[3/5] Validating the exact PyTorch CDN route..." -ForegroundColor Yellow
    Set-PytorchTransportRoute -Route "direct" -Proxy $localProxy
    $pytorchRoute = "direct"
    $pytorchRoutePassed = Test-PytorchMetadataRoute `
        -Route $pytorchRoute `
        -UvExecutable $uvExe `
        -PythonExecutable $venvPython
    if (-not $pytorchRoutePassed -and $localProxy) {
        Set-PytorchTransportRoute -Route "proxy" -Proxy $localProxy
        $pytorchRoute = "proxy"
        $pytorchRoutePassed = Test-PytorchMetadataRoute `
            -Route $pytorchRoute `
            -UvExecutable $uvExe `
            -PythonExecutable $venvPython
    }
    if (-not $pytorchRoutePassed) {
        throw "Both direct and validated local-proxy routes failed the official PyTorch metadata TLS request."
    }

    Write-Host "[3/5] Installing with uv over the validated '$pytorchRoute' PyTorch route..." -ForegroundColor Yellow
    & $uvExe pip install `
        --python $venvPython `
        --index-url $pypiIndex `
        --extra-index-url $torchIndex `
        "torch==2.7.0+cu128" `
        "torchvision==0.22.0+cu128" `
        $audioSeparatorWheel `
        "onnxruntime-gpu>=1.17" `
        "imageio-ffmpeg>=0.6,<1" `
        "huggingface_hub[hf-xet]==1.24.0"
    if ($LASTEXITCODE -ne 0) {
        throw "uv failed to resolve or install the pinned audio-separator runtime."
    }
    & $venvPython -m pip check
    if ($LASTEXITCODE -ne 0) {
        throw "pip check found an inconsistent audio-separator environment."
    }
    & $venvPython -m pip freeze | Set-Content -LiteralPath $freezePath -Encoding UTF8

    Write-Host "[4/5] Validating exact package version and CUDA..." -ForegroundColor Yellow
    & $venvPython -c "import importlib.metadata as m, torch, torchvision; assert m.version('audio-separator') == '0.44.5'; assert torch.__version__ == '2.7.0+cu128', torch.__version__; assert torchvision.__version__ == '0.22.0+cu128', torchvision.__version__; assert torch.cuda.is_available(), 'PyTorch CUDA unavailable'; print('audio-separator', m.version('audio-separator')); print('torch', torch.__version__, 'cuda', torch.version.cuda); print('torchvision', torchvision.__version__); print('gpu', torch.cuda.get_device_name(0))"
    if ($LASTEXITCODE -ne 0) {
        throw "The pinned runtime installed, but PyTorch cannot use CUDA."
    }

    if ($PreflightOnly) {
        Write-Host "Preflight completed; separation was not invoked." -ForegroundColor Green
        return
    }

    Write-Host "[5/6] Prefetching and verifying the pinned model supply chain..." -ForegroundColor Yellow
    Get-OfficialDownloadChecks -Proxy $localProxy
    Invoke-ModelAssetPrefetch -Proxy $localProxy

    Write-Host "[6/6] Separating the 30-second clip with verified cached models..." -ForegroundColor Yellow
    & $venvPython (Join-Path $projectRoot "scripts\audio_separator_smoke.py") `
        --input $InputMedia `
        --output-dir $OutputDirectory `
        --model-dir $modelDirectory `
        --preset "instrumental_clean" `
        --start 0 `
        --duration 30
    if ($LASTEXITCODE -ne 0) {
        throw "BS-RoFormer smoke test failed. See the receipt for the exact stage."
    }

    Write-Host ""
    Write-Host "BS-RoFormer smoke test completed." -ForegroundColor Green
    Write-Host "Background: $(Join-Path $OutputDirectory 'background_preserved.wav')"
    Write-Host "Removed speech: $(Join-Path $OutputDirectory 'speech_removed.wav')"
    exit 0
} catch {
    Write-Host ""
    Write-Host $_.Exception.Message -ForegroundColor Red
    Write-Host "Full log: $logPath" -ForegroundColor Yellow
    exit 1
} finally {
    Stop-Transcript | Out-Null
}
