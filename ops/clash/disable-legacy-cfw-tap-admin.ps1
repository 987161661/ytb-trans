$ErrorActionPreference = 'Stop'

$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = [Security.Principal.WindowsPrincipal]::new($identity)
$isAdmin = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)

if (-not $isAdmin) {
    throw 'Run this script from an elevated PowerShell session.'
}

$legacyAdapter = Get-NetAdapter -Name 'cfw-tap' -ErrorAction SilentlyContinue
if (-not $legacyAdapter) {
    Write-Host 'Legacy cfw-tap adapter was not found. No action needed.' -ForegroundColor Green
    exit 0
}

$modernAdapter = Get-NetAdapter -Name 'Clash' -ErrorAction SilentlyContinue
if (-not $modernAdapter -or $modernAdapter.Status -ne 'Up') {
    throw 'Modern Clash adapter is not Up. Refusing to disable cfw-tap.'
}

Disable-NetAdapter -Name 'cfw-tap' -Confirm:$false
Write-Host 'Legacy cfw-tap disabled; modern Clash transparent adapter remains enabled.' -ForegroundColor Green
