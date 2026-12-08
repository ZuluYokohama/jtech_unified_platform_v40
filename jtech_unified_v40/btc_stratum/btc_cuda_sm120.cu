/*
 * btc_cuda_sm120.cu — Complete Blackwell RTX 5070 (sm_120) CUDA Drop-In Worker for JTechAI Stratum V1
 * Implements the EXACT `btc_scan_midstate_range` C ABI from `btc_stratum/framework.py`:
 *   - Block-1 Midstate precomputation on host (skips first 64 rounds on GPU!)
 *   - Block-2 Round-61 Early-Exit Cone Pruning (h_64 == e_61, zero false negatives!)
 *   - Coalesced 256-thread/block grid scanning millions of nonces per kernel launch
 *
 * Build on DEVn-1 (WSL2 / Linux with CUDA 12.8+):
 *   nvcc -O3 -arch=sm_120 -shared -Xcompiler -fPIC btc_stratum/btc_cuda_sm120.cu -o build/libbtc_worker_cuda.so
 */
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

__constant__ uint32_t d_K[64] = {
    0x428A2F98U,0x71374491U,0xB5C0FBCFU,0xE9B5DBA5U,0x3956C25BU,0x59F111F1U,0x923F82A4U,0xAB1C5ED5U,
    0xD807AA98U,0x12835B01U,0x243185BEU,0x550C7DC3U,0x72BE5D74U,0x80DEB1FEU,0x9BDC06A7U,0xC19BF174U,
    0xE49B69C1U,0xEFBE4786U,0x0FC19DC6U,0x240CA1CCU,0x2DE92C6FU,0x4A7484AAU,0x5CB0A9DCU,0x76F988DAU,
    0x983E5152U,0xA831C66DU,0xB00327C8U,0xBF597FC7U,0xC6E00BF3U,0xD5A79147U,0x06CA6351U,0x14292967U,
    0x27B70A85U,0x2E1B2138U,0x4D2C6DFCU,0x53380D13U,0x650A7354U,0x766A0ABBU,0x81C2C92EU,0x92722C85U,
    0xA2BFE8A1U,0xA81A664BU,0xC24B8B70U,0xC76C51A3U,0xD192E819U,0xD6990624U,0xF40E3585U,0x106AA070U,
    0x19A4C116U,0x1E376C08U,0x2748774CU,0x34B0BCB5U,0x391C0CB3U,0x4ED8AA4AU,0x5B9CCA4FU,0x682E6FF3U,
    0x748F82EEU,0x78A5636FU,0x84C87814U,0x8CC70208U,0x90BEFFFAU,0xA4506CEBU,0xBEF9A3F7U,0xC67178F2U
};

__device__ __forceinline__ uint32_t d_rotr(uint32_t x, int n) { return __funnelshift_r(x, x, n); }
__device__ __forceinline__ uint32_t d_bswap32(uint32_t x) { return __byte_perm(x, 0, 0x0123); }

__device__ __forceinline__ void d_sha256_blk(const uint32_t st_in[8], uint32_t W[64], uint32_t st_out[8], int n_rounds) {
    #pragma unroll
    for (int i = 16; i < n_rounds; ++i) {
        uint32_t s0 = d_rotr(W[i-15], 7) ^ d_rotr(W[i-15], 18) ^ (W[i-15] >> 3);
        uint32_t s1 = d_rotr(W[i-2], 17) ^ d_rotr(W[i-2], 19) ^ (W[i-2] >> 10);
        W[i] = W[i-16] + s0 + W[i-7] + s1;
    }
    uint32_t a=st_in[0], b=st_in[1], c=st_in[2], d=st_in[3], e=st_in[4], f=st_in[5], g=st_in[6], h=st_in[7];
    #pragma unroll
    for (int i = 0; i < n_rounds; ++i) {
        uint32_t S1 = d_rotr(e, 6) ^ d_rotr(e, 11) ^ d_rotr(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + d_K[i] + W[i];
        uint32_t S0 = d_rotr(a, 2) ^ d_rotr(a, 13) ^ d_rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+(S0+maj);
    }
    st_out[0]=st_in[0]+a; st_out[1]=st_in[1]+b; st_out[2]=st_in[2]+c; st_out[3]=st_in[3]+d;
    st_out[4]=st_in[4]+e; st_out[5]=st_in[5]+f; st_out[6]=st_in[6]+g; st_out[7]=st_in[7]+h;
}

__global__ void k_btc_sha256d_midstate_r61(
    uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, uint32_t m4, uint32_t m5, uint32_t m6, uint32_t m7,
    uint32_t t0, uint32_t t1, uint32_t t2,
    uint32_t nonce_start, uint32_t count, int min_zero_bits,
    uint32_t *d_out_nonces, int *d_out_cnt, int max_out
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;
    uint32_t nonce = nonce_start + tid;
    uint32_t mid[8] = {m0,m1,m2,m3,m4,m5,m6,m7};
    uint32_t iv[8]  = {0x6A09E667U,0xBB67AE85U,0x3C6EF372U,0xA54FF53AU,0x510E527FU,0x9B05688CU,0x1F83D9ABU,0x5BE0CD19U};
    uint32_t W[64], h1[8], h2[8];
    W[0]=t0; W[1]=t1; W[2]=t2; W[3]=d_bswap32(nonce); W[4]=0x80000000U;
    #pragma unroll
    for (int i=5; i<15; ++i) W[i]=0U;
    W[15]=0x00000280U;
    d_sha256_blk(mid, W, h1, 64);

    #pragma unroll
    for (int i=0; i<8; ++i) W[i]=h1[i];
    W[8]=0x80000000U;
    #pragma unroll
    for (int i=9; i<15; ++i) W[i]=0U;
    W[15]=0x00000100U;
    d_sha256_blk(iv, W, h2, 61); /* Exact R61 early exit: h2[4] == IV[4]+e_61 -> h_64 == e_61! */
    uint32_t top = d_bswap32(iv[7] + (h2[4] - iv[4]));
    int lz = (top == 0U) ? 32 : __clz(top);
    if (lz >= min_zero_bits) {
        int idx = atomicAdd(d_out_cnt, 1);
        if (idx < max_out) d_out_nonces[idx] = nonce;
    }
}

extern "C" int btc_scan_midstate_range(
    const uint8_t header80[80], uint32_t nonce_start, uint32_t count,
    int min_leading_zero_bits, int n_threads,
    uint32_t *out_nonces, int max_out, double *elapsed_ms_out
) {
    (void)n_threads;
    /* Host Block-1 midstate (identical to CPU worker) */
    static const uint32_t H_IV[8] = {0x6A09E667U,0xBB67AE85U,0x3C6EF372U,0xA54FF53AU,0x510E527FU,0x9B05688CU,0x1F83D9ABU,0x5BE0CD19U};
    static const uint32_t H_K[64] = {
        0x428A2F98U,0x71374491U,0xB5C0FBCFU,0xE9B5DBA5U,0x3956C25BU,0x59F111F1U,0x923F82A4U,0xAB1C5ED5U,
        0xD807AA98U,0x12835B01U,0x243185BEU,0x550C7DC3U,0x72BE5D74U,0x80DEB1FEU,0x9BDC06A7U,0xC19BF174U,
        0xE49B69C1U,0xEFBE4786U,0x0FC19DC6U,0x240CA1CCU,0x2DE92C6FU,0x4A7484AAU,0x5CB0A9DCU,0x76F988DAU,
        0x983E5152U,0xA831C66DU,0xB00327C8U,0xBF597FC7U,0xC6E00BF3U,0xD5A79147U,0x06CA6351U,0x14292967U,
        0x27B70A85U,0x2E1B2138U,0x4D2C6DFCU,0x53380D13U,0x650A7354U,0x766A0ABBU,0x81C2C92EU,0x92722C85U,
        0xA2BFE8A1U,0xA81A664BU,0xC24B8B70U,0xC76C51A3U,0xD192E819U,0xD6990624U,0xF40E3585U,0x106AA070U,
        0x19A4C116U,0x1E376C08U,0x2748774CU,0x34B0BCB5U,0x391C0CB3U,0x4ED8AA4AU,0x5B9CCA4FU,0x682E6FF3U,
        0x748F82EEU,0x78A5636FU,0x84C87814U,0x8CC70208U,0x90BEFFFAU,0xA4506CEBU,0xBEF9A3F7U,0xC67178F2U
    };
    auto rotr = [](uint32_t x, int n){ return (x >> n) | (x << (32 - n)); };
    uint32_t W[64];
    for (int i=0;i<16;++i) W[i]=((uint32_t)header80[4*i]<<24)|((uint32_t)header80[4*i+1]<<16)|((uint32_t)header80[4*i+2]<<8)|header80[4*i+3];
    for (int i=16;i<64;++i) W[i]=W[i-16]+(rotr(W[i-15],7)^rotr(W[i-15],18)^(W[i-15]>>3))+W[i-7]+(rotr(W[i-2],17)^rotr(W[i-2],19)^(W[i-2]>>10));
    uint32_t a=H_IV[0],b=H_IV[1],c=H_IV[2],d=H_IV[3],e=H_IV[4],f=H_IV[5],g=H_IV[6],h=H_IV[7];
    for (int i=0;i<64;++i){
        uint32_t t1=h+(rotr(e,6)^rotr(e,11)^rotr(e,25))+((e&f)^((~e)&g))+H_K[i]+W[i];
        uint32_t t2=(rotr(a,2)^rotr(a,13)^rotr(a,22))+((a&b)^(a&c)^(b&c));
        h=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;
    }
    uint32_t mid[8]={H_IV[0]+a,H_IV[1]+b,H_IV[2]+c,H_IV[3]+d,H_IV[4]+e,H_IV[5]+f,H_IV[6]+g,H_IV[7]+h};
    uint32_t tail[3];
    for (int i=0;i<3;++i){ int o=64+4*i; tail[i]=((uint32_t)header80[o]<<24)|((uint32_t)header80[o+1]<<16)|((uint32_t)header80[o+2]<<8)|header80[o+3]; }

    uint32_t *d_out = nullptr; int *d_cnt = nullptr;
    cudaMalloc(&d_out, (size_t)max_out * sizeof(uint32_t));
    cudaMalloc(&d_cnt, sizeof(int));
    cudaMemset(d_cnt, 0, sizeof(int));

    cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    int grid = (int)((count + 255U) / 256U);
    k_btc_sha256d_midstate_r61<<<grid, 256>>>(
        mid[0],mid[1],mid[2],mid[3],mid[4],mid[5],mid[6],mid[7],
        tail[0],tail[1],tail[2], nonce_start, count, min_leading_zero_bits, d_out, d_cnt, max_out
    );
    cudaEventRecord(ev1); cudaEventSynchronize(ev1);
    float ms = 0.0f; cudaEventElapsedTime(&ms, ev0, ev1);
    int h_cnt = 0; cudaMemcpy(&h_cnt, d_cnt, sizeof(int), cudaMemcpyDeviceToHost);
    if (h_cnt > max_out) h_cnt = max_out;
    if (h_cnt > 0) cudaMemcpy(out_nonces, d_out, (size_t)h_cnt * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaFree(d_out); cudaFree(d_cnt); cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    if (elapsed_ms_out) *elapsed_ms_out = (double)ms;
    return h_cnt;
}
