param(
    [string]$Verifier = ""
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# Auto-locate kmb_tri_hal_verify.exe across Zenbook repo layouts
if (-not $Verifier) {
    $candidates = @(
        ".\build\kmb_tri_hal_verify.exe",
        ".\qcc_apex\kmb_tri_hal_verify.exe",
        ".\qcc\dfthcsos\kmb_tri_hal_verify.exe",
        ".\bin\kmb_tri_hal_verify.exe",
        ".\build\kmb_tri_hal_verify"
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) {
            $Verifier = $c
            break
        }
    }
}

if (-not $Verifier -or -not (Test-Path $Verifier)) {
    Write-Error "Could not locate kmb_tri_hal_verify(.exe). Pass -Verifier <path>."
    exit 1
}

Write-Host "=== JTechAI v61 Zenbook Drop-In Tri-HAL Certification ===" -ForegroundColor Cyan
Write-Host "Verifier: $Verifier"

$kernels = @(
    @{ Path = "qcc\invsqrt_v39\invsqrt_v42_merged_q85_champ.kmx";          NIn = 22; NOut = 0;   QCap = 128; Label = "invsqrt v42 Merged Champ (12.337x)" },
    @{ Path = "qcc\dfthcsos\angle_k_v60_packed_A2364_w25_7b_lam2.kmx";     NIn = 12; NOut = 175; QCap = 384; Label = "dfthcsos v60 A=2364 W=25 7b (4,422 T/pass)" },
    @{ Path = "qcc\dfthcsos\angle_k_v60_packed_A2364_w25_6b_lam2.kmx";     NIn = 12; NOut = 150; QCap = 384; Label = "dfthcsos v60 A=2364 W=25 6b (4,347 T/pass)" },
    @{ Path = "qcc\dfthcsos\angle_k_v60_packed_A1596_w25_6b_lam2.kmx";     NIn = 11; NOut = 150; QCap = 384; Label = "dfthcsos v60 A=1596 W=25 6b (3,099 T/pass)" },
    @{ Path = "qcc\dfthcsos\angle_k_v60_packed_A800_w25_6b_lam2.kmx";      NIn = 10; NOut = 150; QCap = 384; Label = "dfthcsos v60 A=800  W=25 6b (1,809 T/pass)" }
)

$passed = 0
foreach ($k in $kernels) {
    if (-not (Test-Path $k.Path)) {
        Write-Error "Missing kernel: $($k.Path)"
        exit 1
    }
    Write-Host "`n[$($k.Label)]" -ForegroundColor Yellow
    & $Verifier $k.Path $k.NIn $k.NOut $k.QCap
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Tri-HAL certification FAILED for $($k.Path) (exit=$LASTEXITCODE)"
        exit $LASTEXITCODE
    }
    $passed++
}

Write-Host "`n[PASS] $passed/$($kernels.Count) v61 kernels Tri-HAL CERTIFIED (anc_clean=1, dirty=0)." -ForegroundColor Green
