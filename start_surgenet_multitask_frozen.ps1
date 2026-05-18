$ErrorActionPreference = "Stop"

$CodeRoot = "E:\project\SurgeNet_Project\code\SurgeNet-main"
$Python = "C:\Users\Today\anaconda3\envs\surgenet_stable_py311\python.exe"
$OuterLogDir = Join-Path $CodeRoot ".logs\surgenet_cholect50_multitask"
$RunName = "fold1_frozen_multitask_bg"

New-Item -ItemType Directory -Force -Path $OuterLogDir | Out-Null

$Stdout = Join-Path $OuterLogDir "${RunName}_stdout.log"
$Stderr = Join-Path $OuterLogDir "${RunName}_stderr.log"
$PidFile = Join-Path $OuterLogDir "${RunName}.pid"
$OutRoot = Join-Path $OuterLogDir $RunName
$InitCheckpoint = Join-Path $OuterLogDir "fold1_frozen_multitask\best.pt"

$Args = @(
    "train_cholect50_surgenet_multitask.py",
    "--fold", "1",
    "--epochs", "20",
    "--batch-size", "32",
    "--freeze-backbone",
    "--pos-weight",
    "--patience", "6",
    "--log-interval", "100",
    "--out-root", $OutRoot
)

if (Test-Path $InitCheckpoint) {
    $Args += @("--init-checkpoint", $InitCheckpoint)
}

Write-Host "Starting SurgeNet multi-task frozen diagnostic..."
Write-Host "Estimated remaining time: 10-12 hours for 20 epochs, less if early stopping triggers."
Write-Host "Initial checkpoint: $(if (Test-Path $InitCheckpoint) { $InitCheckpoint } else { 'none' })"
Write-Host "Stdout: $Stdout"
Write-Host "Stderr: $Stderr"
Write-Host "Out root: $OutRoot"
Write-Host "Command: $Python $($Args -join ' ')"

$Process = Start-Process `
    -FilePath $Python `
    -ArgumentList $Args `
    -WorkingDirectory $CodeRoot `
    -RedirectStandardOutput $Stdout `
    -RedirectStandardError $Stderr `
    -WindowStyle Hidden `
    -PassThru

$Process.Id | Out-File -FilePath $PidFile -Encoding ascii
Write-Host "Started PID: $($Process.Id)"
