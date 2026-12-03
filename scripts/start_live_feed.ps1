<#
.SYNOPSIS
  Start (or restart) the BBB Game Boy Live Feed server on port 8766 as a detached background process.
#>
param(
    [int]$Port = 8766,
    [string]$BindHost = "0.0.0.0"
)

$ErrorActionPreference = "Stop"
$Repo = "C:\Users\nicol\GitHub\backpack-brawl-bot"
$Py = Join-Path $Repo ".venv\Scripts\python.exe"
$LogDir = Join-Path $Repo "runs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$OutLog = Join-Path $LogDir "live_feed_server.out.log"
$ErrLog = Join-Path $LogDir "live_feed_server.err.log"

# Stop any prior instance bound to create_live_feed_server.
Get-CimInstance Win32_Process |
    Where-Object { $_.CommandLine -match "create_live_feed_server" } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep -Milliseconds 400

$pyCode = "from backpack_brawl_bot.api import create_live_feed_server, get_lan_ip; " +
    "srv = create_live_feed_server(host='$BindHost', port=$Port); " +
    "lan = get_lan_ip(); " +
    "print('LOCAL: http://127.0.0.1:$Port/live', flush=True); " +
    "print(f'LAN:   http://{lan}:$Port/live', flush=True); " +
    "srv.serve_forever()"

$p = Start-Process -FilePath $Py `
    -ArgumentList @("-c", $pyCode) `
    -WorkingDirectory $Repo `
    -WindowStyle Hidden `
    -RedirectStandardOutput $OutLog `
    -RedirectStandardError $ErrLog `
    -PassThru

Start-Sleep -Milliseconds 900
$t0 = Get-Date
$resp = Invoke-WebRequest -UseBasicParsing "http://127.0.0.1:$Port/live" -TimeoutSec 5
$ms = [int]((Get-Date) - $t0).TotalMilliseconds
Write-Output "PID=$($p.Id) HTTP=$($resp.StatusCode) latency=${ms}ms"
Get-Content $OutLog -ErrorAction SilentlyContinue
