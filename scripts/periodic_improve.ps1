<#
.SYNOPSIS
  Periodic offline-model tuning for backpack-brawl-bot (run by Windows Task Scheduler).

.DESCRIPTION
  Every run: mines completed live logs -> recalibrates the simulator -> runs the architecture/data
  audit -> runs a regression-gated offline strategy sweep (data/optimized_strategies.json is only
  replaced when the simulated win rate does not drop). Weekly (or with -WikiRefresh): refreshes
  wiki.gg item data into runs/wiki_refresh/ and audits rarity-page coverage.

  Safe alongside a live `bbb run`: runs at BelowNormal CPU priority and uses 4 sweep workers
  (instead of 12) while a live run is active, so shop-turn timing is not starved.
  New strategies take effect on the next `bbb run` launch.
#>
param(
    [ValidateSet("ColabSync", "Local")]
    [string]$Mode = "ColabSync",
    [switch]$WikiRefresh,
    [string]$Hero = "ronan",
    [string]$Rank = "gold",
    [int]$NMatches = 24
)

$ErrorActionPreference = "Stop"
$Repo = "C:\Users\nicol\GitHub\backpack-brawl-bot"
$Py = Join-Path $Repo ".venv\Scripts\python.exe"
$LogDir = Join-Path $Repo "runs\auto_improve"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Log = Join-Path $LogDir "auto_improve_$Stamp.log"
$Lock = Join-Path $LogDir ".lock"

function Write-Log([string]$Msg) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Msg"
    Add-Content -Path $Log -Value $line -Encoding UTF8
}

# One pipeline at a time; verify PID in lock is alive, otherwise reclaim stale lock immediately.
if (Test-Path $Lock) {
    $rawPid = (Get-Content $Lock -ErrorAction SilentlyContinue | Select-Object -First 1)
    $lockPid = 0
    if ([int]::TryParse("$rawPid".Trim(), [ref]$lockPid) -and (Get-Process -Id $lockPid -ErrorAction SilentlyContinue)) {
        $age = (Get-Date) - (Get-Item $Lock).LastWriteTime
        Write-Log "SKIP: previous pipeline (PID $lockPid) still running ($([int]$age.TotalMinutes) min)"
        exit 0
    }
    Write-Log "Reclaiming stale lock (PID '$rawPid' not running)"
}
Set-Content -Path $Lock -Value $PID

function Invoke-Step([string]$Name, [string[]]$PyArgs) {
    Write-Log "START $Name :: $($PyArgs -join ' ')"
    $out = Join-Path $LogDir "step_$Stamp.out"
    $err = Join-Path $LogDir "step_$Stamp.err"
    $p = Start-Process -FilePath $Py -ArgumentList $PyArgs -WorkingDirectory $Repo -NoNewWindow -PassThru `
        -RedirectStandardOutput $out -RedirectStandardError $err
    $null = $p.Handle
    try { $p.PriorityClass = [System.Diagnostics.ProcessPriorityClass]::BelowNormal } catch { Write-Log "WARN: could not lower priority" }
    if (-not $p.WaitForExit(3600000)) {
        try { $p.Kill($true) } catch { $p.Kill() }
        throw "Step $Name timed out after 60m"
    }
    Get-Content $out, $err -ErrorAction SilentlyContinue | Add-Content -Path $Log -Encoding UTF8
    Remove-Item $out, $err -ErrorAction SilentlyContinue
    Write-Log "END $Name exit=$($p.ExitCode)"
    return $p.ExitCode
}

try {
    if ($Mode -eq "ColabSync") {
        Write-Log "mode=ColabSync hero=$Hero rank=$Rank"
        $code = Invoke-Step "colab_tuning_sync" @("scripts\colab_tuning_sync.py", "sync",
            "--hero", $Hero, "--rank", $Rank)
    } else {
        $live = Get-CimInstance Win32_Process | Where-Object { $_.Name -eq "bbb.exe" -and $_.CommandLine -match "\brun\b" }
        $workers = if ($live) { 4 } else { 12 }
        Write-Log "mode=Local live_bot_running=$([bool]$live) workers=$workers hero=$Hero rank=$Rank n_matches=$NMatches"

        $code = Invoke-Step "auto_improve" @("scripts\auto_improve.py", "--hero", $Hero, "--rank", $Rank,
            "--n-matches", "$NMatches", "--workers", "$workers")
    }

    $isSunday = (Get-Date).DayOfWeek -eq [DayOfWeek]::Sunday
    if ($WikiRefresh -or ($isSunday -and (Get-Date).Hour -lt 6)) {
        $wikiDir = Join-Path $Repo "runs\wiki_refresh"
        New-Item -ItemType Directory -Force -Path $wikiDir | Out-Null
        Invoke-Step "wiki_ingest" @("scripts\ingest_wikigg_items.py", "--items-out", "$wikiDir\wikigg_items.json",
            "--recipes-out", "$wikiDir\wikigg_recipes.json") | Out-Null
        Invoke-Step "wiki_rarity_audit" @("scripts\audit_wiki_rarity_pages.py", "--items", "$wikiDir\wikigg_items.json",
            "--out", "$Repo\runs\audits\wiki_rarity_coverage.json") | Out-Null
        Write-Log "Wiki refresh written to $wikiDir (review diff before replacing data\wikigg_items.json)"
    }
    exit $code
}
finally {
    Remove-Item $Lock -ErrorAction SilentlyContinue
    # Keep the newest 60 logs.
    Get-ChildItem $LogDir -Filter "auto_improve_*.log" | Sort-Object LastWriteTime -Descending |
        Select-Object -Skip 60 | Remove-Item -ErrorAction SilentlyContinue
}
