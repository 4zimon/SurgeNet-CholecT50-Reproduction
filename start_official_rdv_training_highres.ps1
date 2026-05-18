$ErrorActionPreference = "Stop"

$CodeRoot = "E:\project\SurgeNet_Project\code\SurgeNet-main"
$RdvRoot = Join-Path $CodeRoot "external\rendezvous_pytorch"
$Python = "C:\Users\Today\anaconda3\envs\surgenet_stable_py311\python.exe"
$DataDir = Join-Path $CodeRoot ".prepared\rdv_cholect50_official_format"
$RunVersion = 20260515
$OuterLogDir = Join-Path $CodeRoot ".logs\rdv_official_training"

New-Item -ItemType Directory -Force -Path $OuterLogDir | Out-Null

$Stdout = Join-Path $OuterLogDir "run_${RunVersion}_stdout.log"
$Stderr = Join-Path $OuterLogDir "run_${RunVersion}_stderr.log"
$PidFile = Join-Path $OuterLogDir "run_${RunVersion}.pid"

$Args = @(
    "run.py",
    "-t",
    "-e",
    "--dataset_variant", "cholect50",
    "--data_dir", $DataDir,
    "--epochs", "180",
    "--batch", "64",
    "--hr_output",
    "--num_workers", "0",
    "--version", "$RunVersion",
    "-l", "1e-2", "1e-3", "1e-4"
)

Write-Host "Starting official RDV high-resolution diagnostic/full run..."
Write-Host "Estimated time to epoch 10: 8-12 hours if batch 64 fits."
Write-Host "Estimated full 180 epochs: 5-7 days on one RTX 5070 Ti."
Write-Host "If CUDA OOM appears, stop and retry with batch 32."
Write-Host "Working directory: $RdvRoot"
Write-Host "Python: $Python"
Write-Host "Version: $RunVersion"
Write-Host "Stdout: $Stdout"
Write-Host "Stderr: $Stderr"
Write-Host "RDV log dir: $(Join-Path $RdvRoot "__checkpoint__\run_$RunVersion")"
Write-Host "Command: $Python $($Args -join ' ')"

$Process = Start-Process `
    -FilePath $Python `
    -ArgumentList $Args `
    -WorkingDirectory $RdvRoot `
    -RedirectStandardOutput $Stdout `
    -RedirectStandardError $Stderr `
    -WindowStyle Hidden `
    -PassThru

$Process.Id | Out-File -FilePath $PidFile -Encoding ascii
Write-Host "Started PID: $($Process.Id)"
