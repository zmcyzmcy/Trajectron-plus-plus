param(
    [switch]$Apply
)

$ErrorActionPreference = "Stop"

$ScriptPath = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptPath "..")
$SnapshotRoot = Join-Path $RepoRoot "snapshots\calibrated_risk_attention_v1"
$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$BackupRoot = Join-Path $RepoRoot "snapshots\restore_backup_$Timestamp"

$Paths = @(
    "configs\train_int_ee_me.json",
    "configs\train_risk_attention_only_int_ee_me_calibrated.json",
    "configs\train_full_dranet_no_risk_loss_int_ee_me.json",
    "configs\train_full_dranet_stable_int_ee_me_calibrated.json",
    "checkpoints\baseline_int_ee_me_best.pt",
    "checkpoints\baseline_int_ee_me_last.pt",
    "checkpoints\risk_attention_only_int_ee_me_calibrated_best.pt",
    "checkpoints\risk_attention_only_int_ee_me_calibrated_last.pt",
    "checkpoints\full_dranet_no_risk_loss_int_ee_me_best.pt",
    "checkpoints\full_dranet_stable_int_ee_me_calibrated_best.pt",
    "results\baseline_int_ee_me",
    "results\risk_attention_only_int_ee_me_calibrated",
    "results\full_dranet_no_risk_loss_int_ee_me",
    "results\full_dranet_stable_int_ee_me_calibrated",
    "results\summary_general.csv",
    "results\summary_high_risk.csv",
    "results\summary_attention.csv",
    "AQM_CALIBRATION_REPORT.md",
    "AQM_CALIBRATED_ABLATION_REPORT.md",
    "UPDATED_RESULTS_TABLES_CALIBRATED.md",
    "THIRD_PRIORITY_ACCEPTANCE_REPORT.md",
    "THIRD_PRIORITY_RESULTS_TABLES.md",
    "THIRD_PRIORITY_WORK_PLAN.md",
    "logs\risk_attention_only_int_ee_me_calibrated_20epoch.log"
)

if (-not (Test-Path $SnapshotRoot)) {
    throw "Snapshot directory not found: $SnapshotRoot"
}

Write-Host "Snapshot: $SnapshotRoot"
if ($Apply) {
    Write-Host "Mode: APPLY. Existing same-name files/directories will be backed up to $BackupRoot before overwrite."
    New-Item -ItemType Directory -Force -Path $BackupRoot | Out-Null
} else {
    Write-Host "Mode: DRY-RUN. No files will be copied. Pass -Apply to restore."
}

$missing = @()
$planned = @()

foreach ($rel in $Paths) {
    $src = Join-Path $SnapshotRoot $rel
    $dst = Join-Path $RepoRoot $rel

    if (-not (Test-Path $src)) {
        $missing += $rel
        continue
    }

    $planned += $rel
    Write-Host "RESTORE $rel"

    if (-not $Apply) {
        continue
    }

    $dstParent = Split-Path $dst -Parent
    New-Item -ItemType Directory -Force -Path $dstParent | Out-Null

    if (Test-Path $dst) {
        $backupDst = Join-Path $BackupRoot $rel
        $backupParent = Split-Path $backupDst -Parent
        New-Item -ItemType Directory -Force -Path $backupParent | Out-Null
        Copy-Item -Path $dst -Destination $backupDst -Recurse -Force
    }

    if ((Get-Item $src).PSIsContainer) {
        New-Item -ItemType Directory -Force -Path $dst | Out-Null
        Copy-Item -Path (Join-Path $src "*") -Destination $dst -Recurse -Force
    } else {
        Copy-Item -Path $src -Destination $dst -Force
    }
}

Write-Host "Planned restore entries: $($planned.Count)"
Write-Host "Missing snapshot entries: $($missing.Count)"
if ($missing.Count -gt 0) {
    Write-Host "Missing list:"
    $missing | ForEach-Object { Write-Host "  $_" }
}

if ($Apply) {
    Write-Host "Restore completed. Backup directory: $BackupRoot"
} else {
    Write-Host "Dry-run completed. Re-run with -Apply to restore."
}
