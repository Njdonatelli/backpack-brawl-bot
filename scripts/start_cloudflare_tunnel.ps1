<#
.SYNOPSIS
  Ensure the BBB Game Boy Cloudflare Tunnel daemon is running via Windows Task Scheduler
  (outside Antigravity's Job Object so it survives session restarts and stays online continuously).
#>
param(
    [string]$LocalUrl = "http://127.0.0.1:8766",
    [switch]$Restart
)

$ErrorActionPreference = "Stop"
$Repo = "C:\Users\nicol\GitHub\backpack-brawl-bot"
$Py = Join-Path $Repo ".venv\Scripts\python.exe"
$Script = Join-Path $Repo "scripts\run_cloudflare_tunnel.py"
$TaskName = "BBB Cloudflare Tunnel"

if ($Restart) {
    Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    Get-CimInstance Win32_Process |
        Where-Object {
            ($_.Name -like "python*" -and $_.CommandLine -match "run_cloudflare_tunnel\.py") -or
            ($_.Name -like "cloudflared*" -and $_.CommandLine -match "127\.0\.0\.1:8766")
        } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Milliseconds 500
}

$act = New-ScheduledTaskAction `
    -Execute "$env:WINDIR\System32\conhost.exe" `
    -Argument "--headless `"$Py`" `"$Script`" --local-url $LocalUrl" `
    -WorkingDirectory $Repo
$trg = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 15)
$set = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -DontStopIfGoingOnBatteries `
    -AllowStartIfOnBatteries `
    -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -MultipleInstances IgnoreNew

Register-ScheduledTask `
    -TaskName $TaskName `
    -Description "Keep BBB Game Boy Cloudflare Tunnel connected and registered to bbb-gameboy Worker" `
    -Action $act `
    -Trigger $trg `
    -Settings $set `
    -Force | Out-Null

Start-ScheduledTask -TaskName $TaskName
Start-Sleep -Seconds 3

$proc = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match "run_cloudflare_tunnel\.py" } | Select-Object -First 1
$cf = Get-CimInstance Win32_Process | Where-Object { $_.Name -like "cloudflared*" -and $_.CommandLine -match "127\.0\.0\.1:8766" } | Select-Object -First 1
Write-Output "Task='$TaskName' PyPID=$($proc.ProcessId) CfPID=$($cf.ProcessId)"
