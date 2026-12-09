#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
ARCH_FLAGS="-O3 -march=native -fopenmp"
if [ "$(uname -m)" = "aarch64" ] || [ "$(uname -m)" = "arm64" ]; then
    ARCH_FLAGS="-O3 -mcpu=native -fopenmp"
    if echo "int main(void){return 0;}" | gcc -x c - -march=armv8.5-a+crypto+sha3+dotprod+i8mm+fp16 -o /dev/null 2>/dev/null; then
        ARCH_FLAGS="-O3 -mcpu=native -march=armv8.5-a+crypto+sha3+dotprod+i8mm+fp16 -fopenmp"
    fi
fi
gcc $ARCH_FLAGS -shared -fPIC btc_stratum/btc_sha256d_avx512_worker_v36.c -o build/libbtc_worker_v36.so
gcc $ARCH_FLAGS -I qec_realtime methods_arx/sha256_telemetry_beam_v34.c qec_realtime/tri_machine_hal.c -lm -o build/sha256_telemetry_beam_v34_bin
gcc $ARCH_FLAGS -I qec_realtime qec_realtime/gross_w6_infinite_stream_v29.c qec_realtime/tri_machine_hal.c -lm -o build/gross_w6_infinite_stream_v29_bin
gcc $ARCH_FLAGS -I qec_realtime methods_arx/arx_abstraction_pipeline_v37.c qec_realtime/tri_machine_hal.c -lm -o build/arx_abstraction_pipeline_v37_bin
gcc $ARCH_FLAGS -I qec_realtime methods_arx/sha256_middle_out_rebound_v38.c qec_realtime/tri_machine_hal.c -lm -o build/sha256_middle_out_rebound_v38_bin
gcc $ARCH_FLAGS -I qec_realtime methods_arx/sha256_local_collision_v39.c -lm -o build/sha256_local_collision_v39_bin
gcc $ARCH_FLAGS -I qec_realtime qec_realtime/gross_w6_r12_memory_v39.c qec_realtime/tri_machine_hal.c -lm -o build/gross_w6_r12_memory_v39_bin
gcc $ARCH_FLAGS -I qec_realtime methods_arx/sha256_2sided_bubble_v40.c -lm -o build/sha256_2sided_bubble_v40_bin
gcc $ARCH_FLAGS -I qec_realtime qec_realtime/gross_w6_active_cluster_v40.c qec_realtime/tri_machine_hal.c -lm -o build/gross_w6_active_cluster_v40_bin

if [ -f qec_realtime/gross_w6_hybrid_v42.c ]; then
    gcc $ARCH_FLAGS -I qec_realtime qec_realtime/gross_w6_hybrid_v42.c qec_realtime/tri_machine_hal.c -lm -o build/gross_w6_hybrid_v42_bin
fi
if [ -f methods_arx/sha256_2sided_bubble_coupled_v43.c ]; then
    gcc $ARCH_FLAGS -I qec_realtime methods_arx/sha256_2sided_bubble_coupled_v43.c qec_realtime/tri_machine_hal.c -lm -o build/sha256_2sided_bubble_coupled_v43_bin
fi
if [ -f qec_realtime/wcnf_relay_bp_v44.c ]; then
    gcc $ARCH_FLAGS -I qec_realtime qec_realtime/wcnf_relay_bp_v44.c qec_realtime/tri_machine_hal.c -lm -o build/wcnf_relay_bp_v44_bin
fi
if [ -f methods_wcnf/relay_bp_core_v45.c ]; then
    gcc $ARCH_FLAGS -DRELAY_BP_CLI_MAIN -I qec_realtime -I methods_wcnf methods_wcnf/relay_bp_core_v45.c qec_realtime/tri_machine_hal.c -lm -o build/relay_bp_core_v45_bin
fi
if [ -f methods_arx/sha256_sfs_v45.c ]; then
    gcc $ARCH_FLAGS -I qec_realtime -I methods_wcnf methods_arx/sha256_sfs_v45.c methods_wcnf/relay_bp_core_v45.c qec_realtime/tri_machine_hal.c -lm -o build/sha256_sfs_v45_bin
fi
if [ -f qec_realtime/gross_w6_tri_v46.c ]; then
    gcc $ARCH_FLAGS -I qec_realtime qec_realtime/gross_w6_tri_v46.c qec_realtime/tri_machine_hal.c -lm -o build/gross_w6_tri_v46_bin
    gcc $ARCH_FLAGS -shared -fPIC -DGROSS_W6_BUILD_DLL -I qec_realtime qec_realtime/gross_w6_tri_v46.c qec_realtime/tri_machine_hal.c -lm -o build/gross_w6_tri_v46.so
    if [ "$(uname -m)" = "aarch64" ] || [ "$(uname -m)" = "arm64" ]; then
        gcc $ARCH_FLAGS -DJTECH_QEC_FP16=1 -I qec_realtime qec_realtime/gross_w6_tri_v46.c qec_realtime/tri_machine_hal.c -lm -o build/gross_w6_tri_v46_fp16_bin || true
    fi
fi
if [ -f methods_wcnf/gf2_flip_graph_v46.c ]; then
    gcc $ARCH_FLAGS -I qec_realtime methods_wcnf/gf2_flip_graph_v46.c -lm -o build/gf2_flip_graph_v46_bin
fi
if [ -f ftqc_stack/kmx_verify_v46.c ]; then
    gcc $ARCH_FLAGS -I qec_realtime ftqc_stack/kmx_verify_v46.c -lm -o build/kmx_verify_v46_bin
fi
if [ -f ftqc_stack/kmb_tri_hal_verify.c ]; then
    gcc $ARCH_FLAGS -I qec_realtime ftqc_stack/kmb_tri_hal_verify.c qec_realtime/tri_machine_hal.c -lm -o build/kmb_tri_hal_verify
fi
if [ -f ftqc_stack/invsqrt_exhaustive_verify.c ]; then
    gcc $ARCH_FLAGS -I qec_realtime ftqc_stack/invsqrt_exhaustive_verify.c -lm -o build/invsqrt_exhaustive_verify_bin
fi
if [ -f ftqc_stack/dfthcsos_angle_verify.c ]; then
    gcc $ARCH_FLAGS -I qec_realtime ftqc_stack/dfthcsos_angle_verify.c -lm -o build/dfthcsos_angle_verify_bin
fi
if [ -f ftqc_stack/dqi_mbuc_verify.c ]; then
    gcc $ARCH_FLAGS -I qec_realtime ftqc_stack/dqi_mbuc_verify.c -lm -o build/dqi_mbuc_verify_bin
fi
if [ -f methods_wcnf/gf2_flip_graph_v59.c ]; then
    gcc $ARCH_FLAGS -I qec_realtime methods_wcnf/gf2_flip_graph_v59.c -lm -o build/gf2_flip_graph_v59_bin
fi
if [ -f qcc_apex/dfthc_anf_accel_v58.c ]; then
    gcc $ARCH_FLAGS -I qec_realtime qcc_apex/dfthc_anf_accel_v58.c -lm -o build/dfthc_anf_accel_v58
fi
if [ -f qcc_apex/dfthc_anf_accel_v59.c ]; then
    gcc $ARCH_FLAGS -I qec_realtime qcc_apex/dfthc_anf_accel_v59.c -lm -o build/dfthc_anf_accel_v59
    gcc $ARCH_FLAGS -shared -fPIC -DDFTHC_BUILD_DLL -I qec_realtime qcc_apex/dfthc_anf_accel_v59.c -lm -o build/dfthc_anf_accel_v59.so
fi
if [ -f qcc_apex/kickmix_fast_eval_v59.c ]; then
    gcc $ARCH_FLAGS -shared -fPIC -I qec_realtime qcc_apex/kickmix_fast_eval_v59.c -lm -o build/kickmix_fast_eval_v59.so
fi

echo "[BUILD OK] Compiled targets in build/ ($ARCH_FLAGS)"
