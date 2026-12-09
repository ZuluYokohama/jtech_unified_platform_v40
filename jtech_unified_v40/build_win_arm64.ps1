param(
    [switch]$BuildLegacy
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
New-Item -ItemType Directory -Force -Path "$Root\build" | Out-Null

# Locate VS 2022 Build Tools vcvarsall.bat and import arm64 environment
$VcVars = @(
    "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvarsall.bat"
) | Where-Object { Test-Path $_ } | Select-Object -First 1

if ($VcVars) {
    $envLines = cmd /c "`"$VcVars`" arm64 >nul 2>&1 && set"
    foreach ($ln in $envLines) {
        if ($ln -match '^([^=]+)=(.*)$') {
            [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
        }
    }
}

$ClangExe = "C:\Program Files\LLVM\bin\clang.exe"
$UseClang = Test-Path $ClangExe

if ($UseClang) {
    $env:PATH = "C:\Program Files\LLVM\bin;" + $env:PATH
    if (Test-Path "C:\Program Files\LLVM\bin\libomp.dll") {
        Copy-Item "C:\Program Files\LLVM\bin\libomp.dll" "$Root\build\libomp.dll" -Force
    }
    $ClangVer = (& $ClangExe --version | Select-Object -First 1)
    Write-Host "[BUILD] Compiler: $ClangVer (ARM64 -O3 -mcpu=native -fopenmp)"
    $CommonCFlags = @("-O3", "-mcpu=native", "-fopenmp", "-I", "qec_realtime")
    $LinkOmp = @("-LC:\Program Files\LLVM\lib", "-llibomp")
} elseif (Get-Command cl.exe -ErrorAction SilentlyContinue) {
    Write-Host "[BUILD] Compiler: MSVC cl.exe fallback (/O2 /std:c11 /openmp:llvm)"
    $CommonCFlags = @("/nologo", "/O2", "/std:c11", "/openmp:llvm", "/I", "qec_realtime")
    $LinkOmp = @()
} else {
    throw "Neither LLVM ARM64 clang.exe nor VS 2022 arm64 cl.exe found."
}

function Invoke-BuildTarget {
    param(
        [string]$OutPath,
        [string[]]$Sources,
        [switch]$Shared,
        [string[]]$ExtraFlags = @()
    )
    if ($UseClang) {
        $argsList = @()
        $argsList += $CommonCFlags
        $argsList += $ExtraFlags
        if ($Shared) { $argsList += "-shared" }
        $argsList += $Sources
        $argsList += $LinkOmp
        $argsList += @("-o", $OutPath)
        & $ClangExe @argsList
    } else {
        $argsList = @()
        $argsList += $CommonCFlags
        $argsList += $ExtraFlags
        if ($Shared) { $argsList += "/LD" }
        $argsList += $Sources
        $argsList += @("/Fe:$OutPath")
        & cl.exe @argsList
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Compile failed for $OutPath (exit $LASTEXITCODE)"
    }
    Write-Host "  [OK] $OutPath"
}

# Track A DLLs
Invoke-BuildTarget -OutPath "build\btc_worker_v36.dll" -Sources @("btc_stratum\btc_sha256d_avx512_worker_v36.c") -Shared
Invoke-BuildTarget -OutPath "build\btc_worker_opencl.dll" -Sources @("btc_stratum\btc_opencl_adreno.c") -Shared

# Track B ARX core binaries
Invoke-BuildTarget -OutPath "build\sha256_telemetry_beam_v34_bin.exe" -Sources @("methods_arx\sha256_telemetry_beam_v34.c", "qec_realtime\tri_machine_hal.c")
Invoke-BuildTarget -OutPath "build\arx_abstraction_pipeline_v37_bin.exe" -Sources @("methods_arx\arx_abstraction_pipeline_v37.c", "qec_realtime\tri_machine_hal.c")
Invoke-BuildTarget -OutPath "build\sha256_middle_out_rebound_v38_bin.exe" -Sources @("methods_arx\sha256_middle_out_rebound_v38.c", "qec_realtime\tri_machine_hal.c")
Invoke-BuildTarget -OutPath "build\sha256_local_collision_v39_bin.exe" -Sources @("methods_arx\sha256_local_collision_v39.c")
Invoke-BuildTarget -OutPath "build\sha256_2sided_bubble_v40_bin.exe" -Sources @("methods_arx\sha256_2sided_bubble_v40.c")

if ($BuildLegacy) {
    Invoke-BuildTarget -OutPath "build\sha256_inward_projection_v30_bin.exe" -Sources @("methods_arx\sha256_inward_projection_v30.c", "qec_realtime\tri_machine_hal.c")
    Invoke-BuildTarget -OutPath "build\sha256_r20_24_biclique_relay_v31_bin.exe" -Sources @("methods_arx\sha256_r20_24_biclique_relay_v31.c", "qec_realtime\tri_machine_hal.c")
    Invoke-BuildTarget -OutPath "build\sha256_nonlinear_arx_seam_v32_bin.exe" -Sources @("methods_arx\sha256_nonlinear_arx_seam_v32.c", "qec_realtime\tri_machine_hal.c")
    Invoke-BuildTarget -OutPath "build\sha256_phase_decimation_v33_bin.exe" -Sources @("methods_arx\sha256_phase_decimation_v33.c", "qec_realtime\tri_machine_hal.c")
}

# Track C QEC core binaries
Invoke-BuildTarget -OutPath "build\gross_w6_infinite_stream_v29_bin.exe" -Sources @("qec_realtime\gross_w6_infinite_stream_v29.c", "qec_realtime\tri_machine_hal.c")
Invoke-BuildTarget -OutPath "build\gross_w6_r12_memory_v39_bin.exe" -Sources @("qec_realtime\gross_w6_r12_memory_v39.c", "qec_realtime\tri_machine_hal.c")
Invoke-BuildTarget -OutPath "build\gross_w6_active_cluster_v40_bin.exe" -Sources @("qec_realtime\gross_w6_active_cluster_v40.c", "qec_realtime\tri_machine_hal.c")

# Future Phase 2-4 targets (built automatically when present)
if (Test-Path "qec_realtime\gross_w6_hybrid_v42.c") {
    Invoke-BuildTarget -OutPath "build\gross_w6_hybrid_v42_bin.exe" -Sources @("qec_realtime\gross_w6_hybrid_v42.c", "qec_realtime\tri_machine_hal.c")
    Invoke-BuildTarget -OutPath "build\gross_w6_hybrid_v42_fp16_bin.exe" -Sources @("qec_realtime\gross_w6_hybrid_v42.c", "qec_realtime\tri_machine_hal.c") -ExtraFlags @("-DJTECH_QEC_FP16=1")
}
if (Test-Path "qec_realtime\gross_qec_opencl.c") {
    Invoke-BuildTarget -OutPath "build\gross_qec_opencl_bin.exe" -Sources @("qec_realtime\gross_qec_opencl.c", "qec_realtime\tri_machine_hal.c")
}
if (Test-Path "methods_arx\sha256_2sided_bubble_coupled_v43.c") {
    Invoke-BuildTarget -OutPath "build\sha256_2sided_bubble_coupled_v43_bin.exe" -Sources @("methods_arx\sha256_2sided_bubble_coupled_v43.c", "qec_realtime\tri_machine_hal.c")
}
if (Test-Path "methods_arx\arx_rebound_opencl.c") {
    Invoke-BuildTarget -OutPath "build\arx_rebound_opencl_bin.exe" -Sources @("methods_arx\arx_rebound_opencl.c")
}
if (Test-Path "qec_realtime\wcnf_relay_bp_v44.c") {
    Invoke-BuildTarget -OutPath "build\wcnf_relay_bp_v44_bin.exe" -Sources @("qec_realtime\wcnf_relay_bp_v44.c", "qec_realtime\tri_machine_hal.c")
}
if (Test-Path "methods_wcnf\relay_bp_core_v45.c") {
    Invoke-BuildTarget -OutPath "build\relay_bp_core_v45_bin.exe" -Sources @("methods_wcnf\relay_bp_core_v45.c", "qec_realtime\tri_machine_hal.c") -ExtraFlags @("-DRELAY_BP_CLI_MAIN", "-I", "methods_wcnf")
}
if (Test-Path "methods_wcnf\relay_bp_opencl_v45.c") {
    Invoke-BuildTarget -OutPath "build\relay_bp_opencl_v45_bin.exe" -Sources @("methods_wcnf\relay_bp_opencl_v45.c", "methods_wcnf\relay_bp_core_v45.c", "qec_realtime\tri_machine_hal.c") -ExtraFlags @("-I", "methods_wcnf")
}
if (Test-Path "methods_arx\sha256_sfs_v45.c") {
    Invoke-BuildTarget -OutPath "build\sha256_sfs_v45_bin.exe" -Sources @("methods_arx\sha256_sfs_v45.c", "methods_wcnf\relay_bp_core_v45.c", "qec_realtime\tri_machine_hal.c") -ExtraFlags @("-I", "methods_wcnf")
}
if (Test-Path "qec_realtime\gross_w6_tri_v46.c") {
    Invoke-BuildTarget -OutPath "build\gross_w6_tri_v46_bin.exe" -Sources @("qec_realtime\gross_w6_tri_v46.c", "qec_realtime\tri_machine_hal.c")
    Invoke-BuildTarget -OutPath "build\gross_w6_tri_v46_fp16_bin.exe" -Sources @("qec_realtime\gross_w6_tri_v46.c", "qec_realtime\tri_machine_hal.c") -ExtraFlags @("-DJTECH_QEC_FP16=1")
    Invoke-BuildTarget -OutPath "build\gross_w6_tri_v46.dll" -Sources @("qec_realtime\gross_w6_tri_v46.c", "qec_realtime\tri_machine_hal.c") -Shared -ExtraFlags @("-DGROSS_W6_BUILD_DLL")
    Invoke-BuildTarget -OutPath "build\gross_w6_tri_v46_fp16.dll" -Sources @("qec_realtime\gross_w6_tri_v46.c", "qec_realtime\tri_machine_hal.c") -Shared -ExtraFlags @("-DGROSS_W6_BUILD_DLL", "-DJTECH_QEC_FP16=1")
}
if (Test-Path "methods_wcnf\gf2_flip_graph_v46.c") {
    Invoke-BuildTarget -OutPath "build\gf2_flip_graph_v46_bin.exe" -Sources @("methods_wcnf\gf2_flip_graph_v46.c")
}
if (Test-Path "methods_wcnf\gf2_flip_graph_v59.c") {
    Invoke-BuildTarget -OutPath "build\gf2_flip_graph_v59_bin.exe" -Sources @("methods_wcnf\gf2_flip_graph_v59.c")
}
if (Test-Path "methods_wcnf\gf2_flip_graph_opencl_v59.c") {
    Invoke-BuildTarget -OutPath "build\gf2_flip_graph_opencl_v59_bin.exe" -Sources @("methods_wcnf\gf2_flip_graph_opencl_v59.c")
}
if (Test-Path "ftqc_stack\kmx_verify_v46.c") {
    Invoke-BuildTarget -OutPath "build\kmx_verify_v46_bin.exe" -Sources @("ftqc_stack\kmx_verify_v46.c")
}
if (Test-Path "ftqc_stack\kmb_tri_hal_verify.c") {
    Invoke-BuildTarget -OutPath "build\kmb_tri_hal_verify.exe" -Sources @("ftqc_stack\kmb_tri_hal_verify.c", "qec_realtime\tri_machine_hal.c")
}
if (Test-Path "ftqc_stack\invsqrt_exhaustive_verify.c") {
    Invoke-BuildTarget -OutPath "build\invsqrt_exhaustive_verify_bin.exe" -Sources @("ftqc_stack\invsqrt_exhaustive_verify.c")
}
if (Test-Path "ftqc_stack\dfthcsos_angle_verify.c") {
    Invoke-BuildTarget -OutPath "build\dfthcsos_angle_verify_bin.exe" -Sources @("ftqc_stack\dfthcsos_angle_verify.c")
}
if (Test-Path "ftqc_stack\dqi_mbuc_verify.c") {
    Invoke-BuildTarget -OutPath "build\dqi_mbuc_verify_bin.exe" -Sources @("ftqc_stack\dqi_mbuc_verify.c")
}
if (Test-Path "qcc_apex\dfthc_anf_accel_v58.c") {
    Invoke-BuildTarget -OutPath "build\dfthc_anf_accel_v58.exe" -Sources @("qcc_apex\dfthc_anf_accel_v58.c")
}
if (Test-Path "qcc_apex\dfthc_anf_accel_v59.c") {
    Invoke-BuildTarget -OutPath "build\dfthc_anf_accel_v59.exe" -Sources @("qcc_apex\dfthc_anf_accel_v59.c")
    Invoke-BuildTarget -OutPath "build\dfthc_anf_accel_v59.dll" -Sources @("qcc_apex\dfthc_anf_accel_v59.c") -Shared -ExtraFlags @("-DDFTHC_BUILD_DLL")
}
if (Test-Path "qcc_apex\kickmix_fast_eval_v59.c") {
    Invoke-BuildTarget -OutPath "build\kickmix_fast_eval_v59.dll" -Sources @("qcc_apex\kickmix_fast_eval_v59.c") -Shared
}

Write-Host "[BUILD WIN ARM64 COMPLETE]"
