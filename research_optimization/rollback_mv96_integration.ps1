<#
.SYNOPSIS
    Safe Rollback Script for NeuroAgeAI MV96 Integration.
.DESCRIPTION
    Restores exact original production files from the timestamped backup directory
    D:\NeuroAgeAI\backups\pre_mv96_integration_20261218_220434\, verifies restored
    SHA256 hashes against BACKUP_MANIFEST.json, preserves all research artifacts,
    and never deletes the backup directory.
#>
$ErrorActionPreference = "Stop"

$BackupDir = "D:\NeuroAgeAI\backups\pre_mv96_integration_20261218_220434"
$ManifestPath = Join-Path $BackupDir "BACKUP_MANIFEST.json"

if (-not (Test-Path $ManifestPath)) {
    Write-Error "Backup manifest not found at: $ManifestPath"
    exit 1
}

$entries = Get-Content $ManifestPath -Raw | ConvertFrom-Json
$restored = 0

foreach ($e in $entries) {
    if ($e.backup_path -eq "(preserved_in_place)") {
        if (-not (Test-Path $e.original_path)) {
            Write-Warning "Preserved checkpoint missing: $($e.original_path)"
        }
        continue
    }
    if (-not (Test-Path $e.backup_path)) {
        Write-Error "Backup file missing: $($e.backup_path)"
        exit 1
    }
    Copy-Item -Path $e.backup_path -Destination $e.original_path -Force
    $actualHash = (Get-FileHash -Path $e.original_path -Algorithm SHA256).Hash
    if ($actualHash -ne $e.sha256) {
        Write-Error "SHA256 verification failed after restoring $($e.original_path): expected $($e.sha256), got $actualHash"
        exit 1
    }
    Write-Host "[OK] Restored & verified SHA256: $($e.original_path)" -ForegroundColor Green
    $restored++
}

Write-Host "`nRollback complete ($restored production files restored & verified). Research files and backup directory preserved." -ForegroundColor Cyan
