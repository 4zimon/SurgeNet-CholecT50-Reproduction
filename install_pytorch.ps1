param(
    [string]$EnvName = "surgenet_stable",
    [string]$PythonVersion = "3.11",
    [string]$ProjectRoot = $PSScriptRoot,
    [int]$Retries = 3
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

function Write-Step {
    param([string]$Message)
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Clear-NetworkProxy {
    Write-Step "Clearing proxy variables"
    $names = @(
        "HTTP_PROXY", "HTTPS_PROXY", "FTP_PROXY", "ALL_PROXY", "NO_PROXY",
        "http_proxy", "https_proxy", "ftp_proxy", "all_proxy", "no_proxy",
        "PIP_PROXY", "pip_proxy"
    )

    foreach ($name in $names) {
        Remove-Item "Env:$name" -ErrorAction SilentlyContinue
        [Environment]::SetEnvironmentVariable($name, $null, "User")
        try { [Environment]::SetEnvironmentVariable($name, $null, "Machine") } catch {}
    }
}

function Invoke-Retry {
    param(
        [scriptblock]$Command,
        [string]$Name,
        [int]$MaxRetries = 3
    )

    for ($i = 1; $i -le $MaxRetries; $i++) {
        Write-Host "[$i/$MaxRetries] $Name"
        & $Command
        if ($LASTEXITCODE -eq 0) {
            return
        }
        if ($i -lt $MaxRetries) {
            Start-Sleep -Seconds ([Math]::Min(20, 5 * $i))
        }
    }

    throw "$Name failed after $MaxRetries attempts"
}

function Get-CondaCommand {
    $cmd = Get-Command conda.bat -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }

    $cmd = Get-Command conda.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }

    $cmd = Get-Command conda -ErrorAction Stop
    if ($cmd.CommandType -eq "Application") { return $cmd.Source }

    $base = @(& conda info --base | Where-Object { $_ -and ([string]$_).Trim().Length -gt 0 } | Select-Object -Last 1)
    if ($base) {
        $candidate = Join-Path ([string]$base[0]).Trim() "condabin\conda.bat"
        if (Test-Path $candidate) { return $candidate }
    }

    return "conda"
}

function Get-CondaBase {
    param([string]$Conda)
    $lines = @(& $Conda info --base)
    if ($LASTEXITCODE -ne 0) { throw "conda info --base failed" }
    $base = [string]($lines | Where-Object { $_ -and ([string]$_).Trim().Length -gt 0 } | Select-Object -Last 1)
    $base = $base.Trim()
    if (-not (Test-Path $base)) { throw "Invalid conda base: $base" }
    return $base
}

function Get-PythonExe {
    param(
        [string]$CondaBase,
        [string]$Name
    )
    $exe = Join-Path $CondaBase "envs\$Name\python.exe"
    if (-not (Test-Path $exe)) { throw "Missing environment Python: $exe" }
    return $exe
}

function Reset-CondaEnv {
    param(
        [string]$Conda,
        [string]$CondaBase,
        [string]$Name,
        [string]$PyVersion,
        [int]$MaxRetries
    )

    Write-Step "Recreating conda env: $Name / Python $PyVersion"
    $envPath = Join-Path $CondaBase "envs\$Name"

    if (Test-Path $envPath) {
        try {
            Invoke-Retry -Name "conda remove existing env path" -MaxRetries $MaxRetries -Command {
                & $Conda env remove -p $envPath -y
            }
        } catch {
            Write-Host "Existing env removal was blocked; reusing and repairing env path: $envPath" -ForegroundColor Yellow
        }

        if (Test-Path $envPath) {
            try {
                Remove-Item -LiteralPath $envPath -Recurse -Force -ErrorAction Stop
                $global:LASTEXITCODE = 0
            } catch {
                Write-Host "Manual env folder cleanup was blocked; continuing with existing env." -ForegroundColor Yellow
                $global:LASTEXITCODE = 0
                return
            }
        }
    }

    Invoke-Retry -Name "conda create env path" -MaxRetries $MaxRetries -Command {
        & $Conda create -p $envPath "python=$PyVersion" -y
    }
}

function Resolve-UsableEnv {
    param(
        [string]$Conda,
        [string]$CondaBase,
        [string]$Name,
        [string]$PyVersion,
        [int]$MaxRetries
    )

    $candidates = @(
        $Name,
        "$Name`_py311",
        "$Name`_fresh",
        "surgenet_cuda128"
    )

    foreach ($candidate in $candidates) {
        Reset-CondaEnv -Conda $Conda -CondaBase $CondaBase -Name $candidate -PyVersion $PyVersion -MaxRetries $MaxRetries
        $pythonPath = Join-Path $CondaBase "envs\$candidate\python.exe"
        if (Test-Path $pythonPath) {
            return [PSCustomObject]@{
                Name = $candidate
                Python = $pythonPath
            }
        }
        Write-Host "Env candidate unusable, trying next: $candidate" -ForegroundColor Yellow
    }

    throw "Could not create a usable Python $PyVersion environment"
}

function Invoke-Pip {
    param(
        [string]$Python,
        [string[]]$ArgsList,
        [string]$Name,
        [int]$MaxRetries
    )

    Invoke-Retry -Name $Name -MaxRetries $MaxRetries -Command {
        & $Python -m pip @ArgsList
    }
}

function Get-IndexHtml {
    param([string]$Url)
    return (Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 30).Content
}

function Find-WheelLinks {
    param(
        [string]$BaseUrl,
        [string]$AbiTag = "cp311",
        [string]$Platform = "win_amd64"
    )

    $packages = @("torch", "torchvision", "torchaudio")
    $links = @()

    foreach ($pkg in $packages) {
        $url = "$BaseUrl/$pkg/"
        try {
            $html = Get-IndexHtml -Url $url
            $pattern = "($pkg-[^`"'<>\s]+(?:\+cu128)?-$AbiTag-$AbiTag-[^`"'<>\s]*$Platform\.whl)"
            $matchList = @([regex]::Matches($html, $pattern, "IgnoreCase") | ForEach-Object { $_.Groups[1].Value } | Sort-Object -Unique)
            if ($matchList.Count -gt 0) {
                $wheel = [string]($matchList | Select-Object -Last 1)
                if ($wheel -match "^https?://") {
                    $links += $wheel
                } else {
                    $links += "$url$wheel"
                }
            } else {
                $links += "$url  # no $AbiTag $Platform wheel found"
            }
        } catch {
            $links += "$url  # index fetch failed"
        }
    }

    return $links
}

function Print-ManualLinks {
    param([string]$BaseUrl)

    Write-Step "Manual wheel download links / package pages"
    Write-Host "Index: $BaseUrl"
    Write-Host "Package pages:"
    Write-Host "$BaseUrl/torch/"
    Write-Host "$BaseUrl/torchvision/"
    Write-Host "$BaseUrl/torchaudio/"

    $links = Find-WheelLinks -BaseUrl $BaseUrl -AbiTag "cp311" -Platform "win_amd64"
    Write-Host "Resolved cp311 win_amd64 candidates:"
    foreach ($link in $links) { Write-Host $link }
}

function Verify-Environment {
    param([string]$Python)

    Write-Step "Verifying PyTorch CUDA"
    & $Python -c "import sys, torch; print('python=', sys.version); print('torch=', torch.__version__); print('torch_cuda=', torch.version.cuda); print('cuda_available=', torch.cuda.is_available()); print('device=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None); assert sys.version_info[:2] == (3, 11); assert torch.version.cuda == '12.8'; assert torch.cuda.is_available()"
    if ($LASTEXITCODE -ne 0) { throw "PyTorch CUDA verification failed" }

    Write-Step "Verifying project imports"
    Push-Location $ProjectRoot
    try {
        & $Python -c "import timm; from metaformer import caformer_s18; print('project_imports_ok')"
        if ($LASTEXITCODE -ne 0) { throw "Project import verification failed" }
    } finally {
        Pop-Location
    }
}

function Install-5070TiEnvironment {
    Clear-NetworkProxy

    $conda = Get-CondaCommand
    $condaBase = Get-CondaBase -Conda $conda

    $envInfo = Resolve-UsableEnv -Conda $conda -CondaBase $condaBase -Name $EnvName -PyVersion $PythonVersion -MaxRetries $Retries
    $script:EnvName = $envInfo.Name
    $python = $envInfo.Python
    $cu128Index = "https://download.pytorch.org/whl/cu128"

    Write-Step "Using Python"
    Write-Host $python

    Invoke-Pip -Python $python -Name "pip bootstrap" -MaxRetries $Retries -ArgsList @(
        "install", "--upgrade", "--no-cache-dir", "pip", "setuptools", "wheel"
    )

    Print-ManualLinks -BaseUrl $cu128Index

    try {
        Invoke-Pip -Python $python -Name "install torch cu128" -MaxRetries $Retries -ArgsList @(
            "install", "--upgrade", "--force-reinstall", "--no-cache-dir",
            "torch", "torchvision", "torchaudio",
            "--index-url", $cu128Index
        )
    } catch {
        Print-ManualLinks -BaseUrl $cu128Index
        throw
    }

    Invoke-Pip -Python $python -Name "install project deps" -MaxRetries $Retries -ArgsList @(
        "install", "--upgrade", "--no-cache-dir",
        "timm", "pillow", "tqdm", "opencv-python", "numpy", "scipy", "scikit-learn", "matplotlib", "einops"
    )

    Verify-Environment -Python $python
}

$logDir = Join-Path $PSScriptRoot ".logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logFile = Join-Path $logDir ("install_5070ti_env_{0}.log" -f (Get-Date -Format "yyyyMMdd_HHmmss"))

Start-Transcript -Path $logFile -Force | Out-Null
try {
    Install-5070TiEnvironment
    Write-Step "DONE"
    Write-Host "Environment: $EnvName"
    Write-Host "Log: $logFile"
} finally {
    Stop-Transcript | Out-Null
}
