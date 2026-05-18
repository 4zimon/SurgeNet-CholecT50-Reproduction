$ErrorActionPreference = "Stop"

$CodeRoot = "E:\project\SurgeNet_Project\code\SurgeNet-main"
$LogRoot = Join-Path $CodeRoot ".logs\surgenet_cholect50_multitask"
$RunName = "overnight_surgenet_pipeline"

New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null

$Stdout = Join-Path $LogRoot "${RunName}_stdout.log"
$Stderr = Join-Path $LogRoot "${RunName}_stderr.log"
$PidFile = Join-Path $LogRoot "${RunName}.pid"

$Process = Start-Process `
    -FilePath "powershell" `
    -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ".\overnight_surgenet_pipeline.ps1") `
    -WorkingDirectory $CodeRoot `
    -RedirectStandardOutput $Stdout `
    -RedirectStandardError $Stderr `
    -WindowStyle Hidden `
    -PassThru

$Process.Id | Out-File -FilePath $PidFile -Encoding ascii
Write-Host "Started overnight pipeline PID: $($Process.Id)"
Write-Host "Stdout: $Stdout"
Write-Host "Stderr: $Stderr"
