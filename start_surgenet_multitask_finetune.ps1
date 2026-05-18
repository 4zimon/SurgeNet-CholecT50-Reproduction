$ErrorActionPreference = "Stop"

$CodeRoot = "E:\project\SurgeNet_Project\code\SurgeNet-main"
$Python = "C:\Users\Today\anaconda3\envs\surgenet_stable_py311\python.exe"
$LogRoot = Join-Path $CodeRoot ".logs\surgenet_cholect50_multitask"
$RunName = "fold1_finetune_after_frozen_bg"
$OutRoot = Join-Path $LogRoot $RunName
$FrozenBest = Join-Path $LogRoot "fold1_frozen_multitask_bg\fold1_frozen_multitask\best.pt"
$Stdout = Join-Path $LogRoot "${RunName}_stdout.log"
$Stderr = Join-Path $LogRoot "${RunName}_stderr.log"
$PidFile = Join-Path $LogRoot "${RunName}.pid"

if (-not (Test-Path $FrozenBest)) {
    throw "Frozen best checkpoint not found: $FrozenBest"
}

New-Item -ItemType Directory -Force -Path $OutRoot | Out-Null

$Args = @(
    "train_cholect50_surgenet_multitask.py",
    "--fold", "1",
    "--epochs", "30",
    "--batch-size", "16",
    "--accum-steps", "2",
    "--lr", "1e-4",
    "--backbone-lr", "1e-5",
    "--pos-weight",
    "--patience", "8",
    "--log-interval", "100",
    "--init-checkpoint", $FrozenBest,
    "--out-root", $OutRoot
)

Write-Host "Starting SurgeNet multi-task fine-tune..."
Write-Host "Estimated time: 8-16 hours, less if early stopping triggers."
Write-Host "Init checkpoint: $FrozenBest"
Write-Host "Stdout: $Stdout"
Write-Host "Stderr: $Stderr"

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
