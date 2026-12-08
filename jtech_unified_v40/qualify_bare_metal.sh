#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
TAG="${1:-v41_$(hostname)_$(uname -m)}"
echo "=== JTECHAI BARE-METAL QUALIFICATION [$TAG] ($(uname -m), $(nproc) CPUs) ==="
bash build_all.sh
if command -v nvcc >/dev/null 2>&1; then
    echo "[CUDA DETECTED] Compiling Blackwell RTX 5070 sm_120 worker..."
    nvcc -O3 -arch=sm_120 -shared -Xcompiler -fPIC btc_stratum/btc_cuda_sm120.cu -o build/libbtc_worker_cuda.so
    echo "[CUDA BUILD OK] build/libbtc_worker_cuda.so"
fi
python3 run_iteration_loop.py --iter "$TAG" --threads "$(nproc)"
./build/sha256_local_collision_v39_bin
./build/gross_w6_r12_memory_v39_bin 0.001 128 "$(nproc)"
./build/gross_w6_r12_memory_v39_bin 0.002 128 "$(nproc)"
./build/gross_w6_r12_memory_v39_bin 0.003 128 "$(nproc)"
