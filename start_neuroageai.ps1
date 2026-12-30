<#
.SYNOPSIS
    Persistent launcher for NeuroAgeAI Streamlit application on http://localhost:8501.
.DESCRIPTION
    Starts D:\NeuroAgeAI\app\app_pdf_report.py using the project's virtual environment
    independently of any parent terminal or Antigravity agent background task.
    Verifies Python, Streamlit, port 8501 ownership, startup readiness, and /_stcore/health.
#>
[CmdletBinding()]
param(
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"

$ProjectRoot = "D:\NeuroAgeAI"
$VenvPython  = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$AppEntry    = "app\app_pdf_report.py"
$AppFullPath = Join-Path $ProjectRoot $AppEntry
$Port        = 8501
$AppUrl      = "http://localhost:$Port"
$HealthUrl   = "$AppUrl/_stcore/health"
$LogDir      = Join-Path $ProjectRoot "logs"
$LogFile     = Join-Path $LogDir "neuroageai_server.log"
$LauncherLog = Join-Path $LogDir "neuroageai_launcher.log"
$PidFile     = Join-Path $LogDir "neuroageai_server.pid"

New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
Set-Location $ProjectRoot

function Write-LogLine {
    param([string]$Message)
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $line = "[$ts] [LAUNCHER] $Message"
    try { Add-Content -Path $LauncherLog -Value $line -Encoding UTF8 } catch {}
}

function Get-PortListener {
    param([int]$TargetPort)
    return Get-NetTCPConnection -LocalPort $TargetPort -State Listen -ErrorAction SilentlyContinue |
        Select-Object -First 1
}

function Get-NeuroAgeProcesses {
    Get-CimInstance Win32_Process | Where-Object {
        ($_.Name -match "^(python|cmd|streamlit)") -and
        ($_.ProcessId -ne $PID) -and
        ($_.CommandLine -match "app[\\/]app_pdf_report\.py")
    }
}

Write-Host "============================================================" -ForegroundColor DarkYellow
Write-Host " NeuroAgeAI Server Launcher" -ForegroundColor Yellow
Write-Host "============================================================" -ForegroundColor DarkYellow
Write-Host "Project Root : $ProjectRoot"
Write-Host "Python Venv  : $VenvPython"
Write-Host "Entry Point  : $AppFullPath"
Write-Host "Server Log   : $LogFile"

# 1. Verify virtual environment Python and entrypoint
if (-not (Test-Path $VenvPython)) {
    $msg = "Virtual environment Python not found at: $VenvPython"
    Write-LogLine "ERROR: $msg"
    Write-Error $msg
    exit 1
}
if (-not (Test-Path $AppFullPath)) {
    $msg = "Application entry point not found at: $AppFullPath"
    Write-LogLine "ERROR: $msg"
    Write-Error $msg
    exit 1
}

# 2. Verify Streamlit installation inside .venv
$stVersion = & $VenvPython -m streamlit --version 2>&1
if ($LASTEXITCODE -ne 0) {
    $msg = "Streamlit verification failed in .venv: $stVersion"
    Write-LogLine "ERROR: $msg"
    Write-Error $msg
    exit 1
}
Write-Host "Streamlit    : $stVersion"

# 3. Check whether port 8501 is already occupied
$existingConn = Get-PortListener -TargetPort $Port
if ($null -ne $existingConn) {
    $ownerPid = [int]$existingConn.OwningProcess
    $ownerProc = Get-CimInstance Win32_Process -Filter "ProcessId = $ownerPid" -ErrorAction SilentlyContinue
    $ownerCmd = if ($ownerProc) { [string]$ownerProc.CommandLine } else { "" }
    $ownerName = if ($ownerProc) { [string]$ownerProc.Name } else { "Unknown" }

    if ($ownerCmd -match "app[\\/]app_pdf_report\.py" -and $ownerCmd -match "streamlit") {
        try {
            $health = Invoke-WebRequest -Uri $HealthUrl -TimeoutSec 5 -UseBasicParsing
            if ($health.StatusCode -eq 200 -and ($health.Content.Trim() -eq "ok")) {
                @{
                    pid        = $ownerPid
                    port       = $Port
                    command    = $ownerCmd
                    started_at = (Get-Date).ToString("o")
                } | ConvertTo-Json | Set-Content -Path $PidFile -Encoding UTF8
                Write-Host "Status       : NeuroAgeAI is already running cleanly (PID $ownerPid, Health 200 ok)." -ForegroundColor Green
                Write-Host "Application  : $AppUrl" -ForegroundColor Cyan
                if (-not $NoBrowser) {
                    Start-Process $AppUrl | Out-Null
                }
                exit 0
            }
        } catch {
            Write-Warning "Port $Port is bound by NeuroAgeAI PID $ownerPid, but health check failed: $_"
            Write-Host "Run .\stop_neuroageai.ps1 before relaunching." -ForegroundColor Yellow
            exit 1
        }
    }

    $msg = "Port $Port is already in use by an unrelated process: PID=$ownerPid Name=$ownerName Cmd='$ownerCmd'. Aborting without terminating unknown process."
    Write-LogLine "ERROR: $msg"
    Write-Error $msg
    exit 1
}

# Clean any stale non-listening duplicate NeuroAgeAI processes only if port 8501 was free
$staleProcs = @(Get-NeuroAgeProcesses)
if ($staleProcs.Count -gt 0) {
    foreach ($sp in $staleProcs) {
        Write-LogLine "Cleaning orphan non-listening NeuroAgeAI process PID=$($sp.ProcessId)"
        Stop-Process -Id $sp.ProcessId -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Milliseconds 500
}

# 4. Launch Streamlit completely detached from parent shell / Job Object via WMI Win32_Process.Create
Write-LogLine "Launching NeuroAgeAI via .venv Python ($VenvPython -u -m streamlit run $AppEntry --server.port $Port --server.headless true --server.fileWatcherType none)"

$innerCmd = "cmd.exe /c `"set PYTHONUNBUFFERED=1&& set PYTHONFAULTHANDLER=1&& `"$VenvPython`" -u -m streamlit run $AppEntry --server.port $Port --server.headless true --server.fileWatcherType none >> `"$LogFile`" 2>&1`""
$launchPid = $null
try {
    $cimRes = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine      = $innerCmd
        CurrentDirectory = $ProjectRoot
    }
    if ($cimRes.ReturnValue -ne 0) {
        throw "Win32_Process.Create returned non-zero code $($cimRes.ReturnValue)"
    }
    $launchPid = [int]$cimRes.ProcessId
} catch {
    Write-LogLine "WARN: WMI detached launch failed ($_); falling back to Start-Process."
    $sp = Start-Process -FilePath "cmd.exe" `
        -ArgumentList "/c", "set PYTHONUNBUFFERED=1&& set PYTHONFAULTHANDLER=1&& `"$VenvPython`" -u -m streamlit run $AppEntry --server.port $Port --server.headless true --server.fileWatcherType none >> `"$LogFile`" 2>&1" `
        -WorkingDirectory $ProjectRoot `
        -WindowStyle Hidden `
        -PassThru
    $launchPid = $sp.Id
}

# 5. Wait for port listener, health endpoint (200 ok), and main page response
$ready = $false
$serverPid = $null
$deadline = (Get-Date).AddSeconds(25)

while ((Get-Date) -lt $deadline) {
    Start-Sleep -Milliseconds 700
    $conn = Get-PortListener -TargetPort $Port
    if ($null -ne $conn) {
        $serverPid = [int]$conn.OwningProcess
        try {
            $health = Invoke-WebRequest -Uri $HealthUrl -TimeoutSec 3 -UseBasicParsing
            $mainPage = Invoke-WebRequest -Uri $AppUrl -TimeoutSec 3 -UseBasicParsing
            if ($health.StatusCode -eq 200 -and $health.Content.Trim() -eq "ok" -and $mainPage.StatusCode -eq 200) {
                $ready = $true
                break
            }
        } catch {
            # Continue polling until deadline
        }
    }
}

if (-not $ready) {
    $errTail = if (Test-Path $LogFile) { (Get-Content $LogFile -Tail 25) -join "`n" } else { "(no log file produced)" }
    Write-LogLine "ERROR: Startup timed out after 25s waiting for $HealthUrl."
    Write-Error "NeuroAgeAI failed to become healthy within 25 seconds.`n--- Recent server log ---`n$errTail"
    exit 1
}

$serverProc = Get-CimInstance Win32_Process -Filter "ProcessId = $serverPid" -ErrorAction SilentlyContinue
$pidRecord = [ordered]@{
    pid         = $serverPid
    launcher_id = $launchPid
    port        = $Port
    python_exe  = if ($serverProc) { $serverProc.ExecutablePath } else { $VenvPython }
    command     = if ($serverProc) { $serverProc.CommandLine } else { "" }
    started_at  = (Get-Date).ToString("o")
}
$pidRecord | ConvertTo-Json | Set-Content -Path $PidFile -Encoding UTF8

Write-LogLine "READY: Server listening on port $Port (PID $serverPid), health=200 ok"
Write-Host "Server PID   : $serverPid (detached)" -ForegroundColor Green
Write-Host "Health Check : HTTP 200 ok ($HealthUrl)" -ForegroundColor Green
Write-Host "Application  : $AppUrl" -ForegroundColor Cyan

if (-not $NoBrowser) {
    Start-Process $AppUrl | Out-Null
}
exit 0
