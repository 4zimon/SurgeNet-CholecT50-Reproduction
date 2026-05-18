$ErrorActionPreference = "Stop"

$CodeRoot = "E:\project\SurgeNet_Project\code\SurgeNet-main"
$Python = "C:\Users\Today\anaconda3\envs\surgenet_stable_py311\python.exe"
$LogRoot = Join-Path $CodeRoot ".logs\surgenet_cholect50_multitask"
$RunName = "fold1_finetune_stable_no_posweight_bg"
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
    "--epochs", "25",
    "--batch-size", "16",
    "--accum-steps", "2",
    "--lr", "5e-5",
    "--backbone-lr", "2e-6",
    "--weight-decay", "1e-3",
    "--dropout", "0.2",
    "--patience", "6",
    "--log-interval", "100",
    "--init-checkpoint", $FrozenBest,
    "--out-root", $OutRoot
)

Write-Host "Starting stable SurgeNet multi-task fine-tune..."
Write-Host "Estimated time: 5-10 hours, less if early stopping triggers."
Write-Host "Changes: no pos_weight, lower LR, higher dropout/weight decay, patience=6."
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
