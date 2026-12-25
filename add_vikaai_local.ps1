$hostsPath = "C:\Windows\System32\drivers\etc\hosts"
$entry = "127.0.0.1   vikaai.local"

$principal = New-Object Security.Principal.WindowsPrincipal(
    [Security.Principal.WindowsIdentity]::GetCurrent()
)
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Start-Process powershell -Verb RunAs -ArgumentList @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$PSCommandPath`""
    )
    exit
}

$content = Get-Content -Path $hostsPath -Raw -ErrorAction Stop
if ($content -match "(?m)^\s*127\.0\.0\.1\s+vikaai\.local\s*$") {
    Write-Host "Уже есть: $entry"
} else {
    Add-Content -Path $hostsPath -Value "`r`n# Vika AI`r`n$entry"
    Write-Host "Добавлено: $entry"
}

try {
    ipconfig /flushdns | Out-Null
    Write-Host "DNS-кэш очищен."
} catch {}

Write-Host ""
Write-Host "Откройте: http://vikaai.local:8765/"
Read-Host "Нажмите Enter, чтобы закрыть окно"
