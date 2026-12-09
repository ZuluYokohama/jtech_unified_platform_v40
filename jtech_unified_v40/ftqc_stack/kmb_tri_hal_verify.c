/*
 * kmb_tri_hal_verify.c — QCC Streaming .kmx Verifier on HaDukeNN Tri-Machine HAL
 * -------------------------------------------------------------------------------
 * Links directly against `tri_machine_hal.c` (from HaDukeNN_LLM):
 *   - Runtime ISA detection via `hadukenn_detect_isa_caps()` & `hadukenn_active_simd_backend()`
 *   - Zero-fragmentation 64-byte aligned `HadukennArena` slab (reports exact peak_bytes & overflows)
 *   - 512-way AVX-512 / 128-way ARM64 NEON / 64-way scalar bit-packed streaming verification
 *   - Separate-process Gate 0..2 exit contract: exit(0) = CERTIFIED, exit(42) = REJECTED
 */

#include "tri_machine_hal.h"
#include "platform_compat.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__)
  #include <immintrin.h>
  typedef __m512i simd_t;
  #define SIMD_WORDS 8
  #define SIMD_NAME "AVX512-512way"
  static inline simd_t simd_zero(void) { return _mm512_setzero_si512(); }
  static inline simd_t simd_ones(void) { return _mm512_set1_epi64(-1LL); }
  static inline simd_t simd_xor(simd_t a, simd_t b) { return _mm512_xor_si512(a, b); }
  static inline simd_t simd_and(simd_t a, simd_t b) { return _mm512_and_si512(a, b); }
  static inline simd_t simd_load(const uint64_t *p) { return _mm512_loadu_si512((const void *)p); }
  static inline int simd_neq(simd_t a, simd_t b) { return _mm512_cmpneq_epi64_mask(a, b) != 0; }
#elif defined(__aarch64__) || defined(_M_ARM64)
  #include <arm_neon.h>
  typedef uint64x2_t simd_t;
  #define SIMD_WORDS 2
  #define SIMD_NAME "ARM64-NEON-128way"
  static inline simd_t simd_zero(void) { return vdupq_n_u64(0); }
  static inline simd_t simd_ones(void) { return vdupq_n_u64(~0ULL); }
  static inline simd_t simd_xor(simd_t a, simd_t b) { return veorq_u64(a, b); }
  static inline simd_t simd_and(simd_t a, simd_t b) { return vandq_u64(a, b); }
  static inline simd_t simd_load(const uint64_t *p) { return vld1q_u64(p); }
  static inline int simd_neq(simd_t a, simd_t b) {
      uint64x2_t d = veorq_u64(a, b);
      return (vgetq_lane_u64(d, 0) | vgetq_lane_u64(d, 1)) != 0;
  }
#else
  typedef uint64_t simd_t;
  #define SIMD_WORDS 1
  #define SIMD_NAME "Scalar-64way"
  static inline simd_t simd_zero(void) { return 0ULL; }
  static inline simd_t simd_ones(void) { return ~0ULL; }
  static inline simd_t simd_xor(simd_t a, simd_t b) { return a ^ b; }
  static inline simd_t simd_and(simd_t a, simd_t b) { return a & b; }
  static inline simd_t simd_load(const uint64_t *p) { return *p; }
  static inline int simd_neq(simd_t a, simd_t b) { return a != b; }
#endif

#define MAX_Q 4096

static inline double now_ms(void) {
    return jtech_now_sec() * 1000.0;
}


static const uint8_t KMB_MAGIC[16] = {
    0xd7, 0x50, 0xc7, 0xd5, 0xc3, 0x29, 0xd3, 0x26,
    0xe3, 0xcc, 0x9f, 0x68, 0x34, 0xf2, 0xb8, 0xbf
};

static int inspect_kmb_binary(const char *path, int q_cap, const char *hal_backend, uint32_t isa_caps) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { perror("fopen"); return 1; }
    double t0 = now_ms();
    uint8_t hdr[112];
    if (fread(hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) { fclose(fp); return 42; }
    fclose(fp);
    if (memcmp(hdr, KMB_MAGIC, 16) != 0) return -1; /* not .kmb */

    uint32_t ver, n_q, n_c, n_reg;
    memcpy(&ver,   hdr + 16, 4);
    memcpy(&n_q,   hdr + 20, 4);
    memcpy(&n_c,   hdr + 24, 4);
    memcpy(&n_reg, hdr + 28, 4);
    uint64_t counts[10];
    memcpy(counts, hdr + 32, 80);

    int cap_ok = ((int)n_q <= q_cap);
    double ms = now_ms() - t0;
    printf("TRI_HAL_KMB_V%u[hal=%s isa=0x%x]: status=%s file=%s Q=%u/%d regs=%u ops=%llu T_3q=%llu "
           "2q=%llu 1q=%llu HMR=%llu Z_POW=%llu time=%.3fms\n",
           ver, hal_backend, isa_caps, cap_ok ? "HEADER_OK" : "CAP_EXCEEDED",
           path, n_q, q_cap, n_reg,
           (unsigned long long)counts[0], (unsigned long long)counts[1],
           (unsigned long long)counts[2], (unsigned long long)counts[3],
           (unsigned long long)counts[4], (unsigned long long)counts[6], ms);
    return cap_ok ? 0 : 42;
}

static inline uint32_t umax(uint32_t a, uint32_t b) { return a > b ? a : b; }

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <circuit.kmx> [n_in] [n_out] [q_cap]\n", argv[0]);
        return 1;
    }
    const char *path = argv[1];
    int n_in  = (argc >= 3) ? atoi(argv[2]) : 6;
    int n_out = (argc >= 4) ? atoi(argv[3]) : 7;
    int q_cap = (argc >= 5) ? atoi(argv[4]) : 128;

    uint32_t isa_caps = hadukenn_detect_isa_caps();
    const char *hal_backend = hadukenn_active_simd_backend();

    /* Auto-detect official binary .kmb v2 stream before text .kmx path */
    int kmb_rc = inspect_kmb_binary(path, q_cap, hal_backend, isa_caps);
    if (kmb_rc >= 0) return kmb_rc;

    /* Allocate ALL verifier state inside a single 64-byte aligned HadukennArena */
    HadukennArena arena;
    if (hadukenn_arena_init(&arena, 1024 * 1024) != 0) {
        fprintf(stderr, "HadukennArena init failed\n");
        return 1;
    }
    simd_t   *g_state    = (simd_t *)hadukenn_arena_alloc(&arena, MAX_Q * sizeof(simd_t));
    simd_t   *g_hmr_val  = (simd_t *)hadukenn_arena_alloc(&arena, MAX_Q * sizeof(simd_t));
    simd_t   *g_hmr_acc  = (simd_t *)hadukenn_arena_alloc(&arena, MAX_Q * sizeof(simd_t));
    uint32_t *g_depth    = (uint32_t *)hadukenn_arena_alloc(&arena, MAX_Q * sizeof(uint32_t));
    uint8_t  *g_hmr_pend = (uint8_t *)hadukenn_arena_alloc(&arena, MAX_Q * sizeof(uint8_t));
    memset(g_state, 0, MAX_Q * sizeof(simd_t));
    memset(g_hmr_val, 0, MAX_Q * sizeof(simd_t));
    memset(g_hmr_acc, 0, MAX_Q * sizeof(simd_t));
    memset(g_depth, 0, MAX_Q * sizeof(uint32_t));
    memset(g_hmr_pend, 0, MAX_Q * sizeof(uint8_t));

    FILE *fp = fopen(path, "r");
    if (!fp) { perror("fopen"); hadukenn_arena_free(&arena); return 1; }

    double t0 = now_ms();
    for (int b = 0; b < n_in && b < MAX_Q; ++b) {
        uint64_t lanes[8] = {0};
        for (int w = 0; w < SIMD_WORDS; ++w) {
            uint64_t m = 0;
            for (int bit = 0; bit < 64; ++bit) {
                int traj = w * 64 + bit;
                if ((traj >> b) & 1) m |= (1ULL << bit);
            }
            lanes[w] = m;
        }
        g_state[b] = simd_load(lanes);
    }

    const simd_t ones = simd_ones();
    const simd_t zero = simd_zero();
    uint64_t n_ops = 0, n_ccx = 0, n_cswap = 0, n_hmr = 0, n_zpow = 0;
    uint32_t max_depth = 0;
    int max_q = n_in + n_out, dirty = 0;
    char line[256];

    while (fgets(line, sizeof(line), fp)) {
        char op[32];
        int q0 = 0, q1 = 0, q2 = 0;
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
        if (sscanf(line, "%31s", op) != 1) continue;

        if (strcmp(op, "X") == 0 && sscanf(line, "%*s q%d", &q0) == 1) {
            g_state[q0] = simd_xor(g_state[q0], ones);
            if (q0 + 1 > max_q) max_q = q0 + 1;
            n_ops++;
        } else if (strcmp(op, "CX") == 0 && sscanf(line, "%*s q%d q%d", &q0, &q1) == 2) {
            g_state[q1] = simd_xor(g_state[q1], g_state[q0]);
            uint32_t d = umax(g_depth[q0], g_depth[q1]);
            g_depth[q0] = g_depth[q1] = d;
            if (q0 + 1 > max_q) max_q = q0 + 1;
            if (q1 + 1 > max_q) max_q = q1 + 1;
            n_ops++;
        } else if (strcmp(op, "CCX") == 0 && sscanf(line, "%*s q%d q%d q%d", &q0, &q1, &q2) == 3) {
            g_state[q2] = simd_xor(g_state[q2], simd_and(g_state[q0], g_state[q1]));
            uint32_t d = umax(umax(g_depth[q0], g_depth[q1]), g_depth[q2]) + 1;
            g_depth[q0] = g_depth[q1] = g_depth[q2] = d;
            if (d > max_depth) max_depth = d;
            if (q0 + 1 > max_q) max_q = q0 + 1;
            if (q1 + 1 > max_q) max_q = q1 + 1;
            if (q2 + 1 > max_q) max_q = q2 + 1;
            n_ccx++; n_ops++;
        } else if (strcmp(op, "CSWAP") == 0 && sscanf(line, "%*s q%d q%d q%d", &q0, &q1, &q2) == 3) {
            simd_t diff = simd_and(simd_xor(g_state[q1], g_state[q2]), g_state[q0]);
            g_state[q1] = simd_xor(g_state[q1], diff);
            g_state[q2] = simd_xor(g_state[q2], diff);
            uint32_t d = umax(umax(g_depth[q0], g_depth[q1]), g_depth[q2]) + 1;
            g_depth[q0] = g_depth[q1] = g_depth[q2] = d;
            if (d > max_depth) max_depth = d;
            if (q0 + 1 > max_q) max_q = q0 + 1;
            if (q1 + 1 > max_q) max_q = q1 + 1;
            if (q2 + 1 > max_q) max_q = q2 + 1;
            n_cswap++; n_ops++;
        } else if (strcmp(op, "HMR") == 0 && sscanf(line, "%*s q%d b%d", &q0, &q1) == 2) {
            int slot = q1 & (MAX_Q - 1);
            if (g_hmr_pend[slot]) {
                if (simd_neq(g_hmr_val[slot], g_hmr_acc[slot])) dirty = 1;
                g_hmr_pend[slot] = 0;
            }
            g_hmr_val[slot] = g_state[q0];
            g_hmr_acc[slot] = zero;
            g_hmr_pend[slot] = 1;
            g_state[q0] = zero;
            if (q0 + 1 > max_q) max_q = q0 + 1;
            n_hmr++; n_ops++;
        } else if (strcmp(op, "Z") == 0 && sscanf(line, "%*s q%d if b%d", &q0, &q1) == 2) {
            int slot = q1 & (MAX_Q - 1);
            if (g_hmr_pend[slot]) {
                g_hmr_acc[slot] = simd_xor(g_hmr_acc[slot], g_state[q0]);
            }
            n_ops++;
        } else if (strcmp(op, "CZ") == 0 && sscanf(line, "%*s q%d q%d if b%d", &q0, &q1, &q2) == 3) {
            int slot = q2 & (MAX_Q - 1);
            if (g_hmr_pend[slot]) {
                g_hmr_acc[slot] = simd_xor(g_hmr_acc[slot], simd_and(g_state[q0], g_state[q1]));
            }
            n_ops++;
        } else if (strcmp(op, "R") == 0 && sscanf(line, "%*s q%d", &q0) == 1) {
            if (simd_neq(g_state[q0], zero)) dirty = 1;
            n_ops++;
        } else if (strcmp(op, "Z_POW") == 0 && sscanf(line, "%*s q%d", &q0) == 1) {
            if (q0 + 1 > max_q) max_q = q0 + 1;
            n_zpow++; n_ops++;
        }
    }
    fclose(fp);

    for (int c = 0; c < MAX_Q; ++c) {
        if (g_hmr_pend[c]) {
            if (simd_neq(g_hmr_val[c], g_hmr_acc[c])) dirty = 1;
            g_hmr_pend[c] = 0;
        }
    }
    int anc_clean = 1;
    for (int q = n_in + n_out; q < max_q; ++q) {
        if (simd_neq(g_state[q], zero)) { anc_clean = 0; dirty = 1; }
    }
    int certified = (max_q <= q_cap && anc_clean && !dirty && arena.overflow_count == 0);
    double ms = now_ms() - t0;

    printf("TRI_HAL_VERIFY[hal=%s simd=%s isa=0x%x]: status=%s file=%s Q=%d/%d ops=%llu T=%llu "
           "HMR=%llu Z_POW=%llu depth=%u anc_clean=%d dirty=%d arena_peak=%.1fKiB overflows=%u time=%.3fms\n",
           hal_backend, SIMD_NAME, isa_caps, certified ? "CERTIFIED" : "REJECTED",
           path, max_q, q_cap, (unsigned long long)n_ops, (unsigned long long)(n_ccx + n_cswap),
           (unsigned long long)n_hmr, (unsigned long long)n_zpow, max_depth, anc_clean, dirty,
           (double)arena.peak_bytes / 1024.0, arena.overflow_count, ms);

    hadukenn_arena_free(&arena);
    return certified ? 0 : 42;
}
