$ErrorActionPreference = "SilentlyContinue"

$CodeRoot = "E:\project\SurgeNet_Project\code\SurgeNet-main"
$LogRoot = Join-Path $CodeRoot ".logs\surgenet_cholect50_multitask"
$RunName = "fold1_finetune_stable_no_posweight_bg"
$PidFile = Join-Path $LogRoot "${RunName}.pid"
$Stdout = Join-Path $LogRoot "${RunName}_stdout.log"
$Stderr = Join-Path $LogRoot "${RunName}_stderr.log"
$Report = Join-Path $LogRoot "$RunName\fold1_finetune_multitask\report.md"

if (Test-Path $PidFile) {
    $PidValue = [int](Get-Content $PidFile -Raw)
    $Proc = Get-Process -Id $PidValue
    if ($Proc) {
        Write-Host "RUNNING PID=$PidValue CPU=$($Proc.CPU) WorkingSetGB=$([math]::Round($Proc.WorkingSet64 / 1GB, 2))"
    } else {
        Write-Host "NOT RUNNING PID=$PidValue"
    }
} else {
    Write-Host "No pid file: $PidFile"
}

Write-Host "`n--- stdout tail ---"
if (Test-Path $Stdout) { Get-Content $Stdout -Tail 80 } else { Write-Host "stdout not created yet." }

Write-Host "`n--- stderr tail ---"
if (Test-Path $Stderr) { Get-Content $Stderr -Tail 80 } else { Write-Host "stderr not created yet." }

Write-Host "`n--- report tail ---"
if (Test-Path $Report) { Get-Content $Report -Tail 40 } else { Write-Host "report not created yet: $Report" }
