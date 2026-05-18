param(
    [string]$EnvName = "surgenet_stable",
    [string]$PythonVersion = "3.11"
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$script = Join-Path $PSScriptRoot "install_pytorch.ps1"
if (-not (Test-Path $script)) {
    throw "Missing installer: $script"
}

& powershell -NoProfile -ExecutionPolicy Bypass -File $script -EnvName $EnvName -PythonVersion $PythonVersion -ProjectRoot $PSScriptRoot
if ($LASTEXITCODE -ne 0) {
    throw "install_pytorch.ps1 failed"
}
