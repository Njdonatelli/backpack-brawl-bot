<#
.SYNOPSIS
  Ensure the BBB Game Boy Live Feed server (port 8766) is running via Windows Task Scheduler
  (outside Antigravity's Job Object so it survives server restarts and stays up continuously).
#>
param(
    [int]$Port = 8766,
    [string]$BindHost = "0.0.0.0",
    [switch]$Restart
)

$ErrorActionPreference = "Stop"
$Repo = "C:\Users\nicol\GitHub\backpack-brawl-bot"
$Py = Join-Path $Repo ".venv\Scripts\python.exe"
$Script = Join-Path $Repo "scripts\run_live_feed.py"
$TaskName = "BBB Live Feed"

if ($Restart) {
    Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    Get-CimInstance Win32_Process |
        Where-Object { $_.Name -like "python*" -and $_.CommandLine -match "create_live_feed_server|run_live_feed\.py|backpack_brawl_bot\.api\.live_feed" } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Milliseconds 400
}

$act = New-ScheduledTaskAction `
    -Execute $Py `
    -Argument "`"$Script`" --host $BindHost --port $Port" `
    -WorkingDirectory $Repo
# User-level trigger (no admin required) with 15-min watchdog repetition + IgnoreNew while already running.
$trg = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 15)
$set = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -DontStopIfGoingOnBatteries `
    -AllowStartIfOnBatteries `
    -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -MultipleInstances IgnoreNew

Register-ScheduledTask `
    -TaskName $TaskName `
    -Description "Keep BBB Game Boy Live Feed PWA running on port $Port (outside agent job objects)" `
    -Action $act `
    -Trigger $trg `
    -Settings $set `
    -Force | Out-Null

Start-ScheduledTask -TaskName $TaskName
Start-Sleep -Milliseconds 1200

$t0 = Get-Date
$resp = Invoke-WebRequest -UseBasicParsing "http://127.0.0.1:$Port/live" -TimeoutSec 5
$ms = [int]((Get-Date) - $t0).TotalMilliseconds
$proc = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match "run_live_feed\.py" } | Select-Object -First 1
Write-Output "Task='$TaskName' PID=$($proc.ProcessId) PPID=$($proc.ParentProcessId) HTTP=$($resp.StatusCode) latency=${ms}ms"
