$ErrorActionPreference = "SilentlyContinue"

$CodeRoot = "E:\project\SurgeNet_Project\code\SurgeNet-main"
$OuterLogDir = Join-Path $CodeRoot ".logs\surgenet_cholect50_multitask"
$RunName = "fold1_frozen_multitask_bg"
$PidFile = Join-Path $OuterLogDir "${RunName}.pid"
$Stdout = Join-Path $OuterLogDir "${RunName}_stdout.log"
$Stderr = Join-Path $OuterLogDir "${RunName}_stderr.log"
$ReportRoot = Join-Path $OuterLogDir "$RunName\fold1_frozen_multitask"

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
if (Test-Path $Stdout) { Get-Content $Stdout -Tail 80 } else { Write-Host "stdout not created yet: $Stdout" }

Write-Host "`n--- stderr tail ---"
if (Test-Path $Stderr) { Get-Content $Stderr -Tail 60 } else { Write-Host "stderr not created yet: $Stderr" }

Write-Host "`n--- current report ---"
$Report = Join-Path $ReportRoot "report.md"
if (Test-Path $Report) { Get-Content $Report -Tail 40 } else { Write-Host "report not created yet: $Report" }
