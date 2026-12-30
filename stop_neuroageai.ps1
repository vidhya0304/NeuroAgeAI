<#
.SYNOPSIS
    Safely stops only the verified NeuroAgeAI Streamlit server on port 8501.
.DESCRIPTION
    Identifies NeuroAgeAI processes via logs\neuroageai_server.pid and port 8501 ownership,
    verifies the command line matches app\app_pdf_report.py under streamlit, and stops only
    those processes without affecting unrelated Python or IDE processes.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"

$ProjectRoot = "D:\NeuroAgeAI"
$Port        = 8501
$LogDir      = Join-Path $ProjectRoot "logs"
$LogFile     = Join-Path $LogDir "neuroageai_server.log"
$LauncherLog = Join-Path $LogDir "neuroageai_launcher.log"
$PidFile     = Join-Path $LogDir "neuroageai_server.pid"

New-Item -ItemType Directory -Path $LogDir -Force | Out-Null

function Write-LogLine {
    param([string]$Message)
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    try { Add-Content -Path $LauncherLog -Value "[$ts] [STOPPER] $Message" -Encoding UTF8 } catch {}
}

$targetPids = New-Object System.Collections.Generic.HashSet[int]

# 1. Inspect port 8501 owner first
$conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if ($null -ne $conn) {
    $ownerPid = [int]$conn.OwningProcess
    $proc = Get-CimInstance Win32_Process -Filter "ProcessId = $ownerPid" -ErrorAction SilentlyContinue
    if ($proc -and $proc.CommandLine -match "app[\\/]app_pdf_report\.py") {
        [void]$targetPids.Add($ownerPid)
        if ($proc.ParentProcessId) {
            $parent = Get-CimInstance Win32_Process -Filter "ProcessId = $($proc.ParentProcessId)" -ErrorAction SilentlyContinue
            if ($parent -and $parent.CommandLine -match "app[\\/]app_pdf_report\.py") {
                [void]$targetPids.Add([int]$parent.ProcessId)
                if ($parent.ParentProcessId) {
                    $grand = Get-CimInstance Win32_Process -Filter "ProcessId = $($parent.ParentProcessId)" -ErrorAction SilentlyContinue
                    if ($grand -and $grand.Name -match "^cmd" -and $grand.CommandLine -match "app[\\/]app_pdf_report\.py") {
                        [void]$targetPids.Add([int]$grand.ProcessId)
                    }
                }
            }
        }
    } elseif ($proc) {
        Write-Warning "Port $Port is held by an unrelated process (PID=$ownerPid, Name=$($proc.Name)). Leaving it untouched."
    }
}

# 2. Check PID file if present
if (Test-Path $PidFile) {
    try {
        $rec = Get-Content $PidFile -Raw | ConvertFrom-Json
        if ($rec.pid) {
            $p = Get-CimInstance Win32_Process -Filter "ProcessId = $($rec.pid)" -ErrorAction SilentlyContinue
            if ($p -and $p.CommandLine -match "app[\\/]app_pdf_report\.py") {
                [void]$targetPids.Add([int]$rec.pid)
            }
        }
    } catch {
        # Ignore malformed PID file
    }
}

# 3. Also match any verified NeuroAgeAI Streamlit Python/cmd processes
$verifiedProcs = Get-CimInstance Win32_Process | Where-Object {
    ($_.Name -match "^(python|cmd|streamlit)") -and
    ($_.ProcessId -ne $PID) -and
    ($_.CommandLine -match "app[\\/]app_pdf_report\.py") -and
    ($_.CommandLine -match "streamlit")
}
foreach ($vp in $verifiedProcs) {
    [void]$targetPids.Add([int]$vp.ProcessId)
}

if ($targetPids.Count -eq 0) {
    if (Test-Path $PidFile) { Remove-Item $PidFile -Force -ErrorAction SilentlyContinue }
    Write-Host "No running NeuroAgeAI Streamlit server found on port $Port." -ForegroundColor Yellow
    exit 0
}

foreach ($tpid in $targetPids) {
    try {
        $info = Get-CimInstance Win32_Process -Filter "ProcessId = $tpid" -ErrorAction SilentlyContinue
        if ($info) {
            Stop-Process -Id $tpid -Force -ErrorAction SilentlyContinue
            Write-Host "Stopped NeuroAgeAI process PID $tpid ($($info.Name))." -ForegroundColor Green
            Write-LogLine "Stopped PID=$tpid Name=$($info.Name)"
        }
    } catch {
        Write-Warning "Failed to stop PID $tpid : $_"
    }
}

Start-Sleep -Milliseconds 600
if (Test-Path $PidFile) { Remove-Item $PidFile -Force -ErrorAction SilentlyContinue }

$remaining = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($null -eq $remaining) {
    Write-Host "Port $Port is now free." -ForegroundColor Green
    Write-LogLine "Port $Port verified free after shutdown."
    exit 0
} else {
    Write-Warning "Port $Port still has a listener (PID $($remaining.OwningProcess))."
    exit 1
}
