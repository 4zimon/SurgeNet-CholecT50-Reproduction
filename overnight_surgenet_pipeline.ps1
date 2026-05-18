$ErrorActionPreference = "Stop"

$CodeRoot = "E:\project\SurgeNet_Project\code\SurgeNet-main"
$Python = "C:\Users\Today\anaconda3\envs\surgenet_stable_py311\python.exe"
$LogRoot = Join-Path $CodeRoot ".logs\surgenet_cholect50_multitask"
$FrozenRun = "fold1_frozen_multitask_bg"
$FrozenPidFile = Join-Path $LogRoot "${FrozenRun}.pid"
$FrozenBest = Join-Path $LogRoot "$FrozenRun\fold1_frozen_multitask\best.pt"
$FineTuneRun = "fold1_finetune_after_frozen_bg"
$FineTuneOutRoot = Join-Path $LogRoot $FineTuneRun

Write-Host "Overnight SurgeNet pipeline started: $(Get-Date)"
Write-Host "Stage 1: wait for current frozen diagnostic to finish."
Write-Host "Stage 2: start fine-tuning from frozen best checkpoint."
Write-Host "Fine-tune estimate: 8-16 hours, less if early stopping triggers."

if (Test-Path $FrozenPidFile) {
    $FrozenPid = [int](Get-Content $FrozenPidFile -Raw)
    while ($true) {
        $Proc = Get-Process -Id $FrozenPid -ErrorAction SilentlyContinue
        if (-not $Proc) {
            Write-Host "Frozen process PID=$FrozenPid finished: $(Get-Date)"
            break
        }
        Write-Host "Waiting for frozen process PID=$FrozenPid CPU=$($Proc.CPU) time=$(Get-Date)"
        Start-Sleep -Seconds 300
    }
} else {
    Write-Host "Frozen PID file not found; continuing to fine-tune stage."
}

if (-not (Test-Path $FrozenBest)) {
    Write-Host "Frozen best checkpoint not found: $FrozenBest"
    Write-Host "Abort fine-tune stage."
    exit 1
}

New-Item -ItemType Directory -Force -Path $FineTuneOutRoot | Out-Null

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
    "--out-root", $FineTuneOutRoot
)

Write-Host "Starting fine-tune stage: $(Get-Date)"
Write-Host "Command: $Python $($Args -join ' ')"
& $Python $Args
Write-Host "Fine-tune stage finished: $(Get-Date)"
