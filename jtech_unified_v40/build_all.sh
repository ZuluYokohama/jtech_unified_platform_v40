#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
ARCH_FLAGS="-O3 -march=native -fopenmp"
if [ "$(uname -m)" = "aarch64" ] || [ "$(uname -m)" = "arm64" ]; then
    ARCH_FLAGS="-O3 -mcpu=native -fopenmp"
fi
gcc $ARCH_FLAGS -shared -fPIC btc_stratum/btc_sha256d_avx512_worker_v36.c -o build/libbtc_worker_v36.so
gcc $ARCH_FLAGS -I qec_realtime methods_arx/sha256_telemetry_beam_v34.c qec_realtime/tri_machine_hal.c -lm -o build/sha256_telemetry_beam_v34_bin
gcc $ARCH_FLAGS -I qec_realtime qec_realtime/gross_w6_infinite_stream_v29.c qec_realtime/tri_machine_hal.c -lm -o build/gross_w6_infinite_stream_v29_bin
gcc $ARCH_FLAGS -I qec_realtime methods_arx/arx_abstraction_pipeline_v37.c qec_realtime/tri_machine_hal.c -lm -o build/arx_abstraction_pipeline_v37_bin
gcc $ARCH_FLAGS -I qec_realtime methods_arx/sha256_middle_out_rebound_v38.c qec_realtime/tri_machine_hal.c -lm -o build/sha256_middle_out_rebound_v38_bin
gcc $ARCH_FLAGS methods_arx/sha256_local_collision_v39.c -lm -o build/sha256_local_collision_v39_bin
gcc $ARCH_FLAGS -I qec_realtime qec_realtime/gross_w6_r12_memory_v39.c qec_realtime/tri_machine_hal.c -lm -o build/gross_w6_r12_memory_v39_bin
gcc $ARCH_FLAGS methods_arx/sha256_2sided_bubble_v40.c -lm -o build/sha256_2sided_bubble_v40_bin
gcc $ARCH_FLAGS -I qec_realtime qec_realtime/gross_w6_active_cluster_v40.c qec_realtime/tri_machine_hal.c -lm -o build/gross_w6_active_cluster_v40_bin
echo "[BUILD OK] Compiled libbtc_worker_v36.so + sha256_telemetry_beam_v34_bin + gross_w6_infinite_stream_v29_bin"
