$ErrorActionPreference = "Stop"

$CodeRoot = "E:\project\SurgeNet_Project\code\SurgeNet-main"
$RdvRoot = Join-Path $CodeRoot "external\rendezvous_pytorch"
$Python = "C:\Users\Today\anaconda3\envs\surgenet_stable_py311\python.exe"
$DataDir = Join-Path $CodeRoot ".prepared\rdv_cholect50_official_format"
$RunVersion = 20260512
$ResumeEpoch = 32
$ResumeBenchmark = "0.08567"
$OuterLogDir = Join-Path $CodeRoot ".logs\rdv_official_training"

New-Item -ItemType Directory -Force -Path $OuterLogDir | Out-Null

$Stdout = Join-Path $OuterLogDir "run_${RunVersion}_resume_stdout.log"
$Stderr = Join-Path $OuterLogDir "run_${RunVersion}_resume_stderr.log"
$PidFile = Join-Path $OuterLogDir "run_${RunVersion}.pid"

$Args = @(
    "run.py",
    "-t",
    "-e",
    "--dataset_variant", "cholect50",
    "--data_dir", $DataDir,
    "--epochs", "100",
    "--batch", "32",
    "--num_workers", "0",
    "--version", "$RunVersion",
    "--start_epoch", "$ResumeEpoch",
    "--resume_benchmark", "$ResumeBenchmark"
)

Write-Host "Resuming official RDV training..."
Write-Host "Working directory: $RdvRoot"
Write-Host "Version: $RunVersion"
Write-Host "Resume epoch: $ResumeEpoch"
Write-Host "Resume benchmark: $ResumeBenchmark"
Write-Host "Stdout: $Stdout"
Write-Host "Stderr: $Stderr"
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
