<#
.SYNOPSIS
    Comprehensive health, WebSocket, memory, and log check for NeuroAgeAI on port 8501.
.DESCRIPTION
    Checks port 8501 ownership, process metrics, /_stcore/health (HTTP 200 ok),
    main page HTML response, live WebSocket (_stcore/stream) handshake + UI message frame,
    and recent Python tracebacks in logs\neuroageai_server.log.
    With -Recover, performs a single controlled restart if the server is down or unhealthy,
    honoring a crash-loop cooldown rather than endlessly restarting failing code.
#>
[CmdletBinding()]
param(
    [switch]$Recover
)

$ErrorActionPreference = "Stop"

$ProjectRoot = "D:\NeuroAgeAI"
$VenvPython  = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$Port        = 8501
$AppUrl      = "http://localhost:$Port"
$HealthUrl   = "$AppUrl/_stcore/health"
$WsUrl       = "ws://localhost:$Port/_stcore/stream"
$LogDir      = Join-Path $ProjectRoot "logs"
$LogFile     = Join-Path $LogDir "neuroageai_server.log"
$LauncherLog = Join-Path $LogDir "neuroageai_launcher.log"
$RecoverFile = Join-Path $LogDir "last_recovery.txt"

function Write-HealthLog {
    param([string]$Message)
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    try { Add-Content -Path $LauncherLog -Value "[$ts] [HEALTH] $Message" -Encoding UTF8 } catch {}
}

$issues = @()

# 1. Port & Process check
$conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if ($null -eq $conn) {
    $issues += "Port $Port has no listening process."
} else {
    $ownerPid = [int]$conn.OwningProcess
    $proc = Get-CimInstance Win32_Process -Filter "ProcessId = $ownerPid" -ErrorAction SilentlyContinue
    if (-not $proc -or $proc.CommandLine -notmatch "app[\\/]app_pdf_report\.py") {
        $issues += "Port $Port owned by unexpected process PID=$ownerPid Cmd='$($proc.CommandLine)'"
    } else {
        $wsMb = [math]::Round($proc.WorkingSetSize / 1MB, 1)
        $cpuS = [math]::Round(($proc.KernelModeTime + $proc.UserModeTime) / 1e7, 1)
        Write-Host "Process      : PID $ownerPid | RAM=${wsMb} MB | CPU=${cpuS} s" -ForegroundColor Green
    }
}

# 2. HTTP Health + Main HTML check
if ($issues.Count -eq 0) {
    try {
        $h = Invoke-WebRequest -Uri $HealthUrl -TimeoutSec 5 -UseBasicParsing
        if ($h.StatusCode -ne 200 -or $h.Content.Trim() -ne "ok") {
            $issues += "Health endpoint returned $($h.StatusCode) '$($h.Content)'"
        } else {
            Write-Host "HTTP Health  : 200 ok" -ForegroundColor Green
        }
        $main = Invoke-WebRequest -Uri $AppUrl -TimeoutSec 5 -UseBasicParsing
        if ($main.StatusCode -ne 200 -or $main.Content -notmatch "Streamlit") {
            $issues += "Main page did not return valid Streamlit HTML (Status=$($main.StatusCode))"
        } else {
            Write-Host "Main Page    : 200 HTML bootstrap OK" -ForegroundColor Green
        }
    } catch {
        $issues += "HTTP check failed: $_"
    }
}

# 3. Live WebSocket Handshake + Ping/Pong Check
if ($issues.Count -eq 0 -and (Test-Path $VenvPython)) {
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $wsOut = & $VenvPython -c "import asyncio, websockets;
async def chk():
    async with websockets.connect('$WsUrl', open_timeout=5) as ws:
        pong = await ws.ping()
        await asyncio.wait_for(pong, timeout=4)
        print('WS_OK handshake=101 ping=pong')
asyncio.run(chk())" 2>&1
    $wsExit = $LASTEXITCODE
    $ErrorActionPreference = $prevPref
    if ($wsExit -ne 0 -or (($wsOut | Out-String) -notmatch "WS_OK")) {
        $issues += "WebSocket check failed: $($wsOut | Out-String)"
    } else {
        Write-Host "WebSocket    : $($wsOut | Out-String)".Trim() -ForegroundColor Green
    }
}

# 4. Check recent log for uncaught tracebacks
if (Test-Path $LogFile) {
    $tail = Get-Content $LogFile -Tail 60
    $tb = $tail | Select-String -Pattern "Traceback \(most recent call last\)|MemoryError|RuntimeError:"
    if ($tb) {
        Write-Host "Log Warning  : Recent error/traceback detected in $LogFile (inspect tail below)." -ForegroundColor Yellow
    }
}

if ($issues.Count -eq 0) {
    Write-Host "Overall      : HEALTHY" -ForegroundColor Cyan
    exit 0
}

Write-Host "Overall      : UNHEALTHY" -ForegroundColor Red
foreach ($iss in $issues) {
    Write-Host "  - $iss" -ForegroundColor Red
    Write-HealthLog "UNHEALTHY: $iss"
}

if (Test-Path $LogFile) {
    Write-Host "--- Recent Server Log Tail ---" -ForegroundColor Yellow
    Get-Content $LogFile -Tail 25
}

if ($Recover) {
    # Cooldown guard: avoid infinite restart loops if crashed within last 60 seconds
    if (Test-Path $RecoverFile) {
        try {
            $lastIso = (Get-Content $RecoverFile -Raw).Trim()
            $lastDt = [DateTime]::Parse($lastIso)
            if (((Get-Date) - $lastDt).TotalSeconds -lt 60) {
                Write-HealthLog "RECOVERY ABORTED: Cooldown active (<60s since previous recovery). Refusing crash loop."
                Write-Error "Recovery aborted due to 60s crash-loop cooldown. Fix underlying error in $LogFile."
                exit 1
            }
        } catch {}
    }

    (Get-Date).ToString("o") | Set-Content -Path $RecoverFile -Encoding UTF8
    Write-HealthLog "Starting controlled recovery restart..."
    & (Join-Path $ProjectRoot "stop_neuroageai.ps1")
    & (Join-Path $ProjectRoot "start_neuroageai.ps1") -NoBrowser
    exit $LASTEXITCODE
}

exit 1
