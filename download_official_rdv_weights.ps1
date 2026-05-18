$ErrorActionPreference = "Stop"

$BaseUrl = "https://s3.unistra.fr/camma_public/github/rendezvous"
$OutDir = "E:\project\SurgeNet_Project\weights"

$Files = @(
    "rendezvous_l8_cholect50_crossval_k1_layernorm_lowres.pth",
    "rendezvous_l8_cholect50_crossval_k2_layernorm_lowres.pth",
    "rendezvous_l8_cholect50_crossval_k3_layernorm_lowres.pth",
    "rendezvous_l8_cholect50_crossval_k4_layernorm_lowres.pth",
    "rendezvous_l8_cholect50_crossval_k5_layernorm_lowres.pth"
)

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

foreach ($Name in $Files) {
    $Path = Join-Path $OutDir $Name
    if ((Test-Path $Path) -and ((Get-Item $Path).Length -gt 1000000)) {
        Write-Host "EXISTS $Name $((Get-Item $Path).Length)"
        continue
    }

    $Url = "$BaseUrl/$Name"
    $TmpPath = "$Path.tmp"
    if (Test-Path $TmpPath) {
        Remove-Item -LiteralPath $TmpPath -Force
    }

    Write-Host "DOWNLOADING $Url"
    Invoke-WebRequest -Uri $Url -OutFile $TmpPath -UseBasicParsing
    Move-Item -LiteralPath $TmpPath -Destination $Path -Force
    Write-Host "SAVED $Name $((Get-Item $Path).Length)"
}

Get-ChildItem $OutDir -Filter "rendezvous_l8_cholect50_crossval_k*_layernorm_lowres.pth" |
    Select-Object Name, Length
