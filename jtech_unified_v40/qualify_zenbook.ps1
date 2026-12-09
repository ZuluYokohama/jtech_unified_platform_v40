param(
    [string]$IterTag = "v46_zenbook_quantum",
    [string]$Backend = "hybrid",
    [string]$QecBin = "v46",
    [int]$Threads = 8,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$VenvPy = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    throw "Native ARM64 venv missing at $VenvPy"
}

$os = Get-CimInstance Win32_OperatingSystem
$freeGB = [math]::Round($os.FreePhysicalMemory / 1MB, 2)
Write-Host "=== JTECHAI ZENBOOK ARM64 QUALIFICATION [$IterTag] | FreeRAM=${freeGB}GB | Threads=$Threads ==="
if ($freeGB -lt 2.0) {
    Write-Warning "Free unified RAM is below 2.0 GB ($freeGB GB). Consider closing heavy apps or running 'wsl --shutdown'."
}

& "$Root\build_win_arm64.ps1"

$loopArgs = @("$Root\run_iteration_loop.py", "--iter", $IterTag, "--backend", $Backend, "--qec-bin", $QecBin, "--threads", "$Threads")
if ($DryRun) { $loopArgs += "--dry-run" }
& $VenvPy @loopArgs
if ($LASTEXITCODE -ne 0) { throw "run_iteration_loop.py failed ($LASTEXITCODE)" }

Write-Host "`n--- R=12 Memory Curve Sweep (p=0.001, 0.002, 0.003 | 128 batches = 24,576 rounds) ---"
$r12Map = @{
    "v39"      = "$Root\build\gross_w6_r12_memory_v39_bin.exe"
    "v42"      = "$Root\build\gross_w6_hybrid_v42_bin.exe"
    "v46"      = "$Root\build\gross_w6_tri_v46_bin.exe"
    "v46_fp16" = "$Root\build\gross_w6_tri_v46_fp16_bin.exe"
}
$r12Exe = if ($r12Map.ContainsKey($QecBin) -and (Test-Path $r12Map[$QecBin])) {
    $r12Map[$QecBin]
} else {
    "$Root\build\gross_w6_r12_memory_v39_bin.exe"
}
$r12Lines = @()
foreach ($p in @("0.001", "0.002", "0.003")) {
    $out = & $r12Exe $p 128 $Threads
    if ($LASTEXITCODE -ne 0) { throw "$r12Exe failed at p=$p" }
    Write-Host "  $out"
    $r12Lines += $out
}

$triHalLines = @()
$triHalExe = Join-Path $Root "build\kmb_tri_hal_verify.exe"
if ((Test-Path $triHalExe) -and (Test-Path (Join-Path $Root "qcc_apex\kernels"))) {
    Write-Host "`n--- QCC Apex Tri-HAL Certification (qcc_apex/kernels/*.kmx) ---"
    $qccCases = @(
        @("qcc_apex\kernels\gf12_mul_42t_0t_uncomp_37q.kmx", 24, 12, 64),
        @("qcc_apex\kernels\gf12_mul_f4tower_r42_v59.kmx", 24, 12, 64),
        @("qcc_apex\kernels\gf8_mul_r24_v59.kmx", 16, 8, 64),
        @("qcc_apex\kernels\gf12_inv_66t_43q.kmx", 12, 12, 64),
        @("qcc_apex\kernels\angle_k_spectral_anf_v43.kmx", 12, 8, 128),
        @("qcc_apex\kernels\angle_k_spectral_anf_v59.kmx", 12, 8, 128),
        @("qcc_apex\kernels\angle_k_packed_w4_8b_v41.kmx", 12, 32, 128),
        @("qcc_apex\kernels\angle_k_packed_w5_7b_v57.kmx", 12, 35, 128),
        @("qcc_apex\kernels\invsqrt_v19_physical_certified.kmx", 22, 0, 128),
        @("qcc_apex\kernels\invsqrt_v27_ad6_c24_champ.kmx", 22, 0, 128),
        @("qcc_apex\kernels\invsqrt_v31_champ.kmx", 22, 0, 128),
        @("qcc_apex\kernels\invsqrt_v33_champ.kmx", 22, 0, 128),
        @("qcc_apex\kernels\invsqrt_v42_merged_q85_champ.kmx", 22, 0, 128),
        @("qcc\dfthcsos\angle_k_v60_packed_A2364_w25_7b_lam2.kmx", 12, 175, 384),
        @("qcc\dfthcsos\angle_k_v60_packed_A2364_w25_6b_lam2.kmx", 12, 150, 384),
        @("qcc\dfthcsos\angle_k_v60_packed_A1596_w25_6b_lam2.kmx", 11, 150, 384),
        @("qcc\dfthcsos\angle_k_v60_packed_A800_w25_6b_lam2.kmx", 10, 150, 384)
    )
    foreach ($qc in $qccCases) {
        $qp = Join-Path $Root $qc[0]
        if (Test-Path $qp) {
            $tout = & $triHalExe $qp $qc[1] $qc[2] $qc[3]
            if ($LASTEXITCODE -ne 0) { throw "kmb_tri_hal_verify FAILED on $($qc[0])" }
            Write-Host "  $tout"
            $triHalLines += $tout
        }
    }
}

$dfthcOut = ""
$dfthc59Exe = Join-Path $Root "build\dfthc_anf_accel_v59.exe"
$dfthc58Exe = Join-Path $Root "build\dfthc_anf_accel_v58.exe"
if (Test-Path $dfthc59Exe) {
    Write-Host "`n--- DFTHCSOS v59 C11/OpenMP Accelerator Selftest ---"
    $dfthcOut = (& $dfthc59Exe "--selftest") -join "`n"
    if ($LASTEXITCODE -ne 0) { throw "dfthc_anf_accel_v59 --selftest FAILED" }
    Write-Host $dfthcOut
} elseif (Test-Path $dfthc58Exe) {
    Write-Host "`n--- DFTHCSOS v58 C11/OpenMP Accelerator Selftest ---"
    $dfthcOut = (& $dfthc58Exe "--selftest") -join "`n"
    if ($LASTEXITCODE -ne 0) { throw "dfthc_anf_accel_v58 --selftest FAILED" }
    Write-Host $dfthcOut
}

$receipt = [ordered]@{
    version = $IterTag
    host_os = "Windows_ARM64"
    free_ram_gb = $freeGB
    threads = $Threads
    backend = $Backend
    qec_bin = $QecBin
    r12_memory_curve = $r12Lines
    qcc_tri_hal_certified = $triHalLines
    dfthc_anf_accel_selftest = $dfthcOut
}
$outJson = Join-Path $Root "iterations\${IterTag}_vv.json"
$receipt | ConvertTo-Json -Depth 4 | Set-Content -Encoding UTF8 $outJson
Write-Host "[SAVED] $outJson"
