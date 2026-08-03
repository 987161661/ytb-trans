$ErrorActionPreference = 'Stop'

$clashConfig = Join-Path $env:USERPROFILE '.config\clash\config.yaml'
$profileDir = Join-Path $env:USERPROFILE '.config\clash\profiles'
$backupDir = Join-Path $profileDir '_codex_backup_20260730_0715'
$backupList = Join-Path $backupDir 'list.yml'
$backupProfile = Join-Path $backupDir '1777815207287.yml'
$liveList = Join-Path $profileDir 'list.yml'
$clashApp = 'D:\app\Clash for Windows_0.20.39 汉化版\Clash for Windows.exe'

function Read-ClashSetting {
    param(
        [Parameter(Mandatory)][string]$Name
    )

    $line = Get-Content -LiteralPath $clashConfig |
        Where-Object { $_ -match "^\s*$([regex]::Escape($Name))\s*:" } |
        Select-Object -First 1
    if (-not $line) {
        throw "Missing Clash setting: $Name"
    }

    $value = ($line -split ':', 2)[1].Trim()
    return $value.Trim([char]39).Trim([char]34)
}

function Invoke-ClashApi {
    param(
        [Parameter(Mandatory)][ValidateSet('GET', 'PUT', 'PATCH')][string]$Method,
        [Parameter(Mandatory)][string]$Path,
        [hashtable]$Body
    )

    $arguments = @{
        Method      = $Method
        Uri         = "$script:controller$Path"
        Headers     = $script:headers
        TimeoutSec  = 8
        ErrorAction = 'Stop'
    }
    if ($Body) {
        $arguments.ContentType = 'application/json'
        $arguments.Body = $Body | ConvertTo-Json -Compress
    }
    Invoke-RestMethod @arguments
}

if (-not (Test-Path -LiteralPath $clashConfig)) {
    throw "Clash config not found: $clashConfig"
}
if (-not (Test-Path -LiteralPath $backupList)) {
    throw "Rollback profile list not found: $backupList"
}
if (-not (Test-Path -LiteralPath $backupProfile)) {
    throw "Rollback profile not found: $backupProfile"
}

# Restore persistent state first so the next CFW start is safe even if its API is down.
Copy-Item -LiteralPath $backupList -Destination $liveList -Force

$controllerAddress = Read-ClashSetting -Name 'external-controller'
$secret = Read-ClashSetting -Name 'secret'
$script:controller = "http://$controllerAddress"
$script:headers = @{}
if ($secret) {
    $script:headers.Authorization = "Bearer $secret"
}

try {
    Invoke-ClashApi -Method PUT -Path '/configs?force=true' -Body @{ path = $backupProfile } | Out-Null
} catch {
    Write-Warning 'Clash API is unavailable. Persistent state is restored; starting CFW.'
    if (Test-Path -LiteralPath $clashApp) {
        Start-Process -FilePath $clashApp -WindowStyle Hidden
    }
    throw 'Wait for Clash to start, then run this script again.'
}

Invoke-ClashApi -Method PATCH -Path '/configs' -Body @{ mode = 'global' } | Out-Null

function Decode-Utf8Base64 {
    param([Parameter(Mandatory)][string]$Value)
    return [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($Value))
}

# Names are encoded so this recovery script remains Windows PowerShell 5 / ANSI safe.
$candidates = @(
    '8J+HufCfh7x85Y+w5rm+LUlFUEwgMDM=',
    '8J+Hr/Cfh7V85pel5pysLeS4rei9rCAwMQ==',
    '8J+HufCfh7x85Y+w5rm+LUlFUEwgMDE=',
    '8J+HuvCfh7h8576O5Zu9LUlFUEwgMDI='
) | ForEach-Object { Decode-Utf8Base64 -Value $_ }
$browserUa = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/127.0 Safari/537.36'
$workingNode = $null

foreach ($node in $candidates) {
    try {
        $encodedGroup = [uri]::EscapeDataString('GLOBAL')
        Invoke-ClashApi -Method PUT -Path "/proxies/$encodedGroup" -Body @{ name = $node } | Out-Null
        $response = Invoke-WebRequest -Uri 'https://chatgpt.com/' -UserAgent $browserUa -TimeoutSec 12 -UseBasicParsing
        if ($response.StatusCode -in 200, 302) {
            $workingNode = $node
            break
        }
    } catch {
        continue
    }
}

if (-not $workingNode) {
    throw 'Original config and Global mode were restored, but no candidate passed ChatGPT validation.'
}

Write-Host "Safe network restored in Global mode. Selected: $workingNode" -ForegroundColor Green
