/*
 * relay_bp_cuda_sm120_v45.cu
 * Blackwell RTX 5070 (sm_120) batched restart accelerator sharing the exact CSR layout
 * of relay_bp_core_v45 / relay_bp_opencl_v45. Compiled on DEVn-1 via:
 *   nvcc -O3 -arch=sm_120 relay_bp_cuda_sm120_v45.cu relay_bp_core_v45.c tri_machine_hal.c -I../qec_realtime -I. -o relay_bp_cuda_sm120_v45_bin
 */
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "relay_bp_core_v45.h"

__device__ __forceinline__ uint64_t cu_sm64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__global__ void walksat_restarts_sm120(
    int n_vars, int n_hard, int n_flips, uint64_t seed,
    const int *__restrict__ cl_off, const int *__restrict__ cl_lits,
    uint32_t *__restrict__ out_unsat, uint8_t *__restrict__ out_models
) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint8_t *m = out_models + (size_t)gid * (size_t)(n_vars + 1);
    uint64_t rng = seed ^ ((uint64_t)(gid + 1) * 0x517cc1b727220a95ULL);
    for (int v = 1; v <= n_vars; ++v) m[v] = (uint8_t)(cu_sm64(&rng) & 1ULL);

    for (int step = 0; step < n_flips; ++step) {
        uint32_t uh = 0;
        int pick_c = -1;
        for (int c = 0; c < n_hard; ++c) {
            int s = cl_off[c], e = cl_off[c + 1], sat = 0;
            for (int k = s; k < e; ++k) {
                int lit = cl_lits[k];
                int v = lit > 0 ? lit : -lit;
                if ((lit > 0 && m[v]) || (lit < 0 && !m[v])) { sat = 1; break; }
            }
            if (!sat) {
                uh++;
                if (pick_c < 0 || (cu_sm64(&rng) % uh) == 0ULL) pick_c = c;
            }
        }
        if (uh == 0) { out_unsat[gid] = 0; return; }
        int s = cl_off[pick_c], e = cl_off[pick_c + 1];
        int lit = cl_lits[s + (int)(cu_sm64(&rng) % (uint64_t)(e - s))];
        int v = lit > 0 ? lit : -lit;
        m[v] ^= 1u;
    }

    uint32_t final_u = 0;
    for (int c = 0; c < n_hard; ++c) {
        int s = cl_off[c], e = cl_off[c + 1], sat = 0;
        for (int k = s; k < e; ++k) {
            int lit = cl_lits[k];
            int v = lit > 0 ? lit : -lit;
            if ((lit > 0 && m[v]) || (lit < 0 && !m[v])) { sat = 1; break; }
        }
        if (!sat) final_u++;
    }
    out_unsat[gid] = final_u;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "Usage: %s <instance.wcnf> [--restarts N]\n", argv[0]); return 1; }
    int n_restarts = (argc > 3 && strcmp(argv[2], "--restarts") == 0) ? atoi(argv[3]) : 2048;
    int n_flips = 4000;

    RelayBpInstance inst;
    if (relay_bp_load_wcnf(argv[1], &inst) != 0) return 2;
    int hc = inst.n_hard > 0 ? inst.n_hard : 1;
    int *h_off = (int *)malloc((size_t)(hc + 1) * sizeof(int));
    int *h_lits = (int *)malloc((size_t)(inst.total_lits > 0 ? inst.total_lits : 1) * sizeof(int));
    int cidx = 0, lidx = 0;
    h_off[0] = 0;
    for (int c = 0; c < inst.n_clauses; ++c) {
        if (!inst.clauses[c].is_hard) continue;
        for (int k = 0; k < inst.clauses[c].len; ++k) h_lits[lidx++] = inst.lits[inst.clauses[c].start + k];
        h_off[++cidx] = lidx;
    }

    int *d_off = NULL, *d_lits = NULL;
    uint32_t *d_u = NULL;
    uint8_t *d_m = NULL;
    if (cudaMalloc(&d_off, (size_t)(cidx + 1) * sizeof(int)) != cudaSuccess) { fprintf(stderr, "FATAL: cudaMalloc failed\n"); return 1; }
    cudaMalloc(&d_lits, (size_t)(lidx > 0 ? lidx : 1) * sizeof(int));
    cudaMalloc(&d_u, (size_t)n_restarts * sizeof(uint32_t));
    cudaMalloc(&d_m, (size_t)n_restarts * (size_t)(inst.n_vars + 1));
    cudaMemcpy(d_off, h_off, (size_t)(cidx + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lits, h_lits, (size_t)(lidx > 0 ? lidx : 1) * sizeof(int), cudaMemcpyHostToDevice);

    walksat_restarts_sm120<<<(n_restarts + 127) / 128, 128>>>(inst.n_vars, cidx, n_flips, 0x455a120ULL, d_off, d_lits, d_u, d_m);
    if (cudaDeviceSynchronize() != cudaSuccess) { fprintf(stderr, "FATAL: CUDA kernel launch failed\n"); return 1; }

    uint32_t *h_u = (uint32_t *)malloc((size_t)n_restarts * sizeof(uint32_t));
    uint8_t *h_m = (uint8_t *)malloc((size_t)n_restarts * (size_t)(inst.n_vars + 1));
    cudaMemcpy(h_u, d_u, (size_t)n_restarts * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_m, d_m, (size_t)n_restarts * (size_t)(inst.n_vars + 1), cudaMemcpyDeviceToHost);

    uint32_t best_u = h_u[0];
    int best_i = 0;
    for (int i = 1; i < n_restarts; ++i) if (h_u[i] < best_u) { best_u = h_u[i]; best_i = i; }
    int uh = 0, ux = 0; uint64_t usw = 0;
    relay_bp_eval(&inst, h_m + (size_t)best_i * (size_t)(inst.n_vars + 1), &uh, &ux, &usw);
    printf("RELAY_BP_CUDA_SM120_V45: restarts=%d best_unsat_hard=%d unsat_xor=%d\n", n_restarts, uh, ux);

    free(h_u); free(h_m); free(h_off); free(h_lits);
    cudaFree(d_off); cudaFree(d_lits); cudaFree(d_u); cudaFree(d_m);
    relay_bp_free(&inst);
    return 0;
}
