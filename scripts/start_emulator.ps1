<#
.SYNOPSIS
  Ensure the Android AVD (`medium_phone`) runs headless on software GL (`swiftshader_indirect`)
  via Windows Task Scheduler — completely off the NVIDIA RTX 3080 (preventing Optimus/RDP
  display-driver deadlocks) and outside Antigravity's Job Object (surviving server restarts).
#>
param(
    [ValidatePattern('^[A-Za-z0-9._-]+$')]
    [string]$Avd = "medium_phone",
    [ValidateRange(5554, 5682)]
    [int]$Port = 5554,
    [ValidateSet("swiftshader_indirect", "auto", "host", "off", "guest")]
    [string]$GpuMode = "swiftshader_indirect",
    [switch]$Restart,
    [switch]$WaitForBoot
)

$ErrorActionPreference = "Stop"
$SdkRoot = Join-Path $env:LOCALAPPDATA "Android\Sdk"
$EmulatorExe = Join-Path $SdkRoot "emulator\emulator.exe"
$PathAdb = (Get-Command adb -ErrorAction SilentlyContinue).Source
$AdbExe = if ($PathAdb) { $PathAdb } else { Join-Path $SdkRoot "platform-tools\adb.exe" }
$TaskName = "BBB Emulator"
$Serial = "emulator-$Port"

if (-not (Test-Path $EmulatorExe)) {
    throw "Android emulator not found at $EmulatorExe"
}

if ($Restart) {
    Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if (Test-Path $AdbExe) {
        try {
            $killProc = Start-Process -FilePath $AdbExe -ArgumentList @("-s", $Serial, "emu", "kill") `
                -WindowStyle Hidden -PassThru -ErrorAction SilentlyContinue
            if ($killProc -and -not $killProc.WaitForExit(4000)) {
                try { $killProc.Kill() } catch {}
            }
        } catch {}
    }
    for ($i = 0; $i -lt 12; $i++) {
        $alive = Get-CimInstance Win32_Process |
            Where-Object { $_.Name -match "^(emulator|qemu-system)" -and $_.CommandLine -match "-port\s+$Port\b" }
        if (-not $alive) { break }
        Start-Sleep -Milliseconds 500
    }
    Get-CimInstance Win32_Process |
        Where-Object { $_.Name -match "^(emulator|qemu-system)" -and $_.CommandLine -match "-port\s+$Port\b" } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Milliseconds 500
}

$emuArgs = "-avd $Avd -port $Port -gpu $GpuMode -memory 3072 -no-snapshot -no-window -no-audio -no-boot-anim"
$act = New-ScheduledTaskAction `
    -Execute "$env:WINDIR\System32\conhost.exe" `
    -Argument "--headless `"$EmulatorExe`" $emuArgs" `
    -WorkingDirectory (Split-Path $EmulatorExe -Parent)

# User-level trigger (no admin required) with 15-min watchdog + IgnoreNew while already running.
$trg = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 15)
$set = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -DontStopIfGoingOnBatteries `
    -AllowStartIfOnBatteries `
    -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -MultipleInstances IgnoreNew

Register-ScheduledTask `
    -TaskName $TaskName `
    -Description "Keep Android AVD $Avd ($Serial) running headless on $GpuMode (off dGPU, outside agent job objects)" `
    -Action $act `
    -Trigger $trg `
    -Settings $set `
    -Force | Out-Null

Start-ScheduledTask -TaskName $TaskName
Start-Sleep -Seconds 2

$booted = $false
if ($WaitForBoot -and (Test-Path $AdbExe)) {
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    for ($i = 0; $i -lt 60; $i++) {
        $prop = (& $AdbExe -s $Serial shell getprop sys.boot_completed 2>$null)
        if ("$prop".Trim() -eq "1") {
            $booted = $true
            break
        }
        Start-Sleep -Seconds 2
    }
    if ($booted) {
        # Post-boot SwiftShader hygiene + PM-037: disable window/transition animations, stop idle launcher,
        # and throttle Google Play Store background auto-updates (YouTube/Docs/Music dex2oat storms eat
        # ~1 GB swap and push load_5m>15 behind Unity; leaves Play Games/GMS cloud-save auth intact).
        & $AdbExe -s $Serial shell "settings put global window_animation_scale 0; settings put global transition_animation_scale 0; settings put global animator_duration_scale 0; settings put global stay_on_while_plugged_in 3; cmd bluetooth_manager disable; cmd appops set com.android.vending RUN_IN_BACKGROUND ignore; cmd appops set com.android.vending RUN_ANY_IN_BACKGROUND ignore; cmd appops set com.google.android.apps.photos RUN_IN_BACKGROUND ignore; cmd appops set com.google.android.apps.photos RUN_ANY_IN_BACKGROUND ignore; cmd appops set com.google.android.googlequicksearchbox RUN_IN_BACKGROUND ignore; cmd appops set com.google.android.googlequicksearchbox RUN_ANY_IN_BACKGROUND ignore; am force-stop com.spocky.projengmenu; am force-stop com.android.vending; am force-stop com.google.android.apps.photos; am force-stop com.google.android.googlequicksearchbox; am force-stop com.google.android.youtube; am force-stop com.google.android.apps.docs; am force-stop com.google.android.apps.youtube.music" 2>$null | Out-Null
    }
    $ErrorActionPreference = $prevEap
}

$proc = Get-CimInstance Win32_Process |
    Where-Object { $_.Name -like "qemu-system*" -and $_.CommandLine -match "-port\s+$Port\b" } |
    Select-Object -First 1
Write-Output "Task='$TaskName' Serial=$Serial GPU=$GpuMode PID=$($proc.ProcessId) PPID=$($proc.ParentProcessId) Booted=$booted"
