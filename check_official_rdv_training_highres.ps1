$ErrorActionPreference = "SilentlyContinue"

$CodeRoot = "E:\project\SurgeNet_Project\code\SurgeNet-main"
$RdvRoot = Join-Path $CodeRoot "external\rendezvous_pytorch"
$RunVersion = 20260515
$OuterLogDir = Join-Path $CodeRoot ".logs\rdv_official_training"
$PidFile = Join-Path $OuterLogDir "run_${RunVersion}.pid"
$Stdout = Join-Path $OuterLogDir "run_${RunVersion}_stdout.log"
$Stderr = Join-Path $OuterLogDir "run_${RunVersion}_stderr.log"
$RdvLogDir = Join-Path $RdvRoot "__checkpoint__\run_${RunVersion}"
$RdvLog = Get-ChildItem -Path $RdvLogDir -Filter *.log | Sort-Object LastWriteTime -Descending | Select-Object -First 1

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
if (Test-Path $Stdout) { Get-Content $Stdout -Tail 60 } else { Write-Host "stdout not created yet: $Stdout" }

Write-Host "`n--- stderr tail ---"
if (Test-Path $Stderr) { Get-Content $Stderr -Tail 80 } else { Write-Host "stderr not created yet: $Stderr" }

Write-Host "`n--- official RDV log tail ---"
if ($RdvLog) {
    Write-Host $RdvLog.FullName
    Get-Content $RdvLog.FullName -Tail 100
} else {
    Write-Host "RDV log not created yet: $RdvLogDir"
}
