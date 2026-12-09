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

$receipt = [ordered]@{
    version = $IterTag
    host_os = "Windows_ARM64"
    free_ram_gb = $freeGB
    threads = $Threads
    backend = $Backend
    qec_bin = $QecBin
    r12_memory_curve = $r12Lines
}
$outJson = Join-Path $Root "iterations\${IterTag}_vv.json"
$receipt | ConvertTo-Json -Depth 4 | Set-Content -Encoding UTF8 $outJson
Write-Host "[SAVED] $outJson"
