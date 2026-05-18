$ErrorActionPreference = "SilentlyContinue"

$CodeRoot = "E:\project\SurgeNet_Project\code\SurgeNet-main"
$LogRoot = Join-Path $CodeRoot ".logs\surgenet_cholect50_multitask"
$RunName = "overnight_surgenet_pipeline"
$PidFile = Join-Path $LogRoot "${RunName}.pid"
$Stdout = Join-Path $LogRoot "${RunName}_stdout.log"
$Stderr = Join-Path $LogRoot "${RunName}_stderr.log"
$FineTuneReport = Join-Path $LogRoot "fold1_finetune_after_frozen_bg\fold1_finetune_multitask\report.md"
$FrozenReport = Join-Path $LogRoot "fold1_frozen_multitask_bg\fold1_frozen_multitask\report.md"

if (Test-Path $PidFile) {
    $PidValue = [int](Get-Content $PidFile -Raw)
    $Proc = Get-Process -Id $PidValue
    if ($Proc) {
        Write-Host "PIPELINE RUNNING PID=$PidValue CPU=$($Proc.CPU) WorkingSetGB=$([math]::Round($Proc.WorkingSet64 / 1GB, 2))"
    } else {
        Write-Host "PIPELINE NOT RUNNING PID=$PidValue"
    }
} else {
    Write-Host "No pid file: $PidFile"
}

Write-Host "`n--- pipeline stdout tail ---"
if (Test-Path $Stdout) { Get-Content $Stdout -Tail 80 }

Write-Host "`n--- pipeline stderr tail ---"
if (Test-Path $Stderr) { Get-Content $Stderr -Tail 80 }

Write-Host "`n--- frozen report tail ---"
if (Test-Path $FrozenReport) { Get-Content $FrozenReport -Tail 35 } else { Write-Host "No frozen report yet." }

Write-Host "`n--- fine-tune report tail ---"
if (Test-Path $FineTuneReport) { Get-Content $FineTuneReport -Tail 35 } else { Write-Host "No fine-tune report yet." }
