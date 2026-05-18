$ErrorActionPreference = "SilentlyContinue"

$CodeRoot = "E:\project\SurgeNet_Project\code\SurgeNet-main"
$RdvRoot = Join-Path $CodeRoot "external\rendezvous_pytorch"
$RunVersion = 20260512
$OuterLogDir = Join-Path $CodeRoot ".logs\rdv_official_training"
$PidFile = Join-Path $OuterLogDir "run_${RunVersion}.pid"
$Stdout = Join-Path $OuterLogDir "run_${RunVersion}_stdout.log"
$Stderr = Join-Path $OuterLogDir "run_${RunVersion}_stderr.log"
$RdvLog = Join-Path $RdvRoot "__checkpoint__\run_${RunVersion}\rendezvous_l8_cholectcholect50_k0_batchnorm_lowres.log"

if (Test-Path $PidFile) {
    $PidValue = [int](Get-Content $PidFile -Raw)
    $Proc = Get-Process -Id $PidValue
    if ($Proc) {
        Write-Host "RUNNING PID=$PidValue CPU=$($Proc.CPU)"
    } else {
        Write-Host "NOT RUNNING PID=$PidValue"
    }
} else {
    Write-Host "No pid file: $PidFile"
}

Write-Host "`n--- stdout tail ---"
if (Test-Path $Stdout) { Get-Content $Stdout -Tail 40 }

Write-Host "`n--- stderr tail ---"
if (Test-Path $Stderr) { Get-Content $Stderr -Tail 40 }

Write-Host "`n--- official RDV log tail ---"
if (Test-Path $RdvLog) { Get-Content $RdvLog -Tail 80 } else { Write-Host "RDV log not created yet: $RdvLog" }
