/*
 * sha256_2sided_bubble_coupled_v43.c
 * Phase 3 Coupled SHA-256 Two-Sided Bubble & Backward State Match Solver:
 *   Mode A: Coupled fixed-IV differential analysis vs v40 uncoupled W[17..24] assumption
 *           + local-collision sparse dW[0..15] carry-aligned search across W[16..24].
 *   Mode B: Backward-inverted internal round-state matches (`coupled_bwd_state_match`) across
 *           R=25 and R=32 under full genuine coupled message schedules W[0..R-1] and W'[0..R-1]
 *           (S_R == S'_R with distinct chaining values S_0 != S'_0; NOT semi-free-start collisions),
 *           reporting S_0 ^ S'_0 IV deltas and Davies-Meyer feed-forward outputs to
 *           build/v43_sfs_candidates.json.
 */
#define _CRT_SECURE_NO_WARNINGS
#include "platform_compat.h"
#include "tri_machine_hal.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

static const uint32_t SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static const uint32_t SHA256_IV[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
};

static inline uint32_t rotr32(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

static inline uint32_t SIGMA0(uint32_t x) { return rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22); }
static inline uint32_t SIGMA1(uint32_t x) { return rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25); }
static inline uint32_t sig0(uint32_t x)   { return rotr32(x, 7) ^ rotr32(x, 18) ^ (x >> 3); }
static inline uint32_t sig1(uint32_t x)   { return rotr32(x, 17) ^ rotr32(x, 19) ^ (x >> 10); }
static inline uint32_t Ch(uint32_t x, uint32_t y, uint32_t z)  { return (x & y) ^ ((~x) & z); }
static inline uint32_t Maj(uint32_t x, uint32_t y, uint32_t z) { return (x & y) ^ (x & z) ^ (y & z); }

static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
    return z ^ (z >> 31);
}

static inline int state_hw_diff(const uint32_t a[8], const uint32_t b[8]) {
    int hw = 0;
    for (int i = 0; i < 8; ++i) hw += jtech_popcnt32(a[i] ^ b[i]);
    return hw;
}

static void sha256_expand_w(const uint32_t m16[16], uint32_t w[64], int rounds) {
    for (int i = 0; i < 16; ++i) w[i] = m16[i];
    for (int i = 16; i < rounds; ++i) {
        w[i] = sig1(w[i - 2]) + w[i - 7] + sig0(w[i - 15]) + w[i - 16];
    }
}

static inline void sha256_step_fwd(const uint32_t s[8], uint32_t w, int r, uint32_t out[8]) {
    uint32_t t1 = s[7] + SIGMA1(s[4]) + Ch(s[4], s[5], s[6]) + SHA256_K[r] + w;
    uint32_t t2 = SIGMA0(s[0]) + Maj(s[0], s[1], s[2]);
    out[0] = t1 + t2;
    out[1] = s[0];
    out[2] = s[1];
    out[3] = s[2];
    out[4] = s[3] + t1;
    out[5] = s[4];
    out[6] = s[5];
    out[7] = s[6];
}

static inline void sha256_step_bwd(const uint32_t s_next[8], uint32_t w, int r, uint32_t s_prev[8]) {
    uint32_t a = s_next[1], b = s_next[2], c = s_next[3];
    uint32_t e = s_next[5], f = s_next[6], g = s_next[7];
    uint32_t t2 = SIGMA0(a) + Maj(a, b, c);
    uint32_t t1 = s_next[0] - t2;
    uint32_t d = s_next[4] - t1;
    uint32_t h = t1 - SIGMA1(e) - Ch(e, f, g) - SHA256_K[r] - w;
    s_prev[0] = a; s_prev[1] = b; s_prev[2] = c; s_prev[3] = d;
    s_prev[4] = e; s_prev[5] = f; s_prev[6] = g; s_prev[7] = h;
}

static void sha256_run_fwd(const uint32_t iv[8], const uint32_t w[], int r0, int r1, uint32_t out[8]) {
    uint32_t cur[8], nxt[8];
    memcpy(cur, iv, sizeof(cur));
    for (int r = r0; r < r1; ++r) {
        sha256_step_fwd(cur, w[r], r, nxt);
        memcpy(cur, nxt, sizeof(cur));
    }
    memcpy(out, cur, sizeof(cur));
}

static void sha256_run_bwd(const uint32_t end_s[8], const uint32_t w[], int r1, int r0, uint32_t out[8]) {
    uint32_t cur[8], prv[8];
    memcpy(cur, end_s, sizeof(cur));
    for (int r = r1 - 1; r >= r0; --r) {
        sha256_step_bwd(cur, w[r], r, prv);
        memcpy(cur, prv, sizeof(cur));
    }
    memcpy(out, cur, sizeof(cur));
}

typedef struct {
    int rounds;
    int score;
    int hw_iv_delta;
    int hw_dw16;
    int hw_dw_sched;
    int hw_ds16;
    int hw_ds_out;
    uint32_t s0_a[8];
    uint32_t s0_b[8];
    uint32_t iv_delta[8];
    uint32_t m_a[16];
    uint32_t m_b[16];
    uint32_t s_out_a[8];
    uint32_t s_out_b[8];
} ArxPairCandidate;

static void search_coupled_fixed_iv_mode_a(int n_threads, ArxPairCandidate *best_mode_a, int *uncoupled_dw_bits) {
    /*
     * Fixed-IV discrepancy test:
     * Under v40 uncoupled rules, dW[17] = 0x80000000u could be toggled with dW[0..15] == 0.
     * Under coupled FIPS 180-4 schedule, dW[0..15] == 0 forces dW[16..63] == 0 (100% rejection
     * of free W[17..24] pivots). With coupled dW[0..15] != 0 and fixed IV = SHA256_IV, search
     * beam perturbations over dW[0..15] (1-3 sparse bits) to minimize W[16..24] + dS_25 weight.
     */
    *uncoupled_dw_bits = 1; /* Representative 1-bit uncoupled dW[17] perturbation impossible under dW[0..15]=0 */
    best_mode_a->rounds = 25;
    best_mode_a->score = 1 << 28;

    const int n_trials = 1 << 18;
    #pragma omp parallel num_threads(n_threads)
    {
        int tid = 0;
#if defined(_OPENMP)
        tid = omp_get_thread_num();
#endif
        uint64_t rng = 0x43a1f00d91827365ULL ^ ((uint64_t)tid * 0x9e3779b97f4a7c15ULL);
        ArxPairCandidate local;
        local.score = 1 << 28;
        local.rounds = 25;

        #pragma omp for schedule(static)
        for (int it = 0; it < n_trials; ++it) {
            uint32_t ma[16], mb[16], wa[64], wb[64], sa25[8], sb25[8], sa16[8], sb16[8];
            for (int i = 0; i < 16; ++i) {
                ma[i] = (uint32_t)splitmix64(&rng);
                mb[i] = ma[i];
            }
            /* Perturb late message words (11..15) so W[0..10] match and dS_16 starts minimal */
            int w_idx = 11 + (int)(splitmix64(&rng) % 5u);
            int bit1 = (int)(splitmix64(&rng) & 31u);
            mb[w_idx] ^= (1u << bit1);
            if ((it & 3) == 0) {
                int w_idx2 = 12 + (int)(splitmix64(&rng) % 4u);
                int bit2 = (int)(splitmix64(&rng) & 31u);
                mb[w_idx2] ^= (1u << bit2);
            }
            int hw_dw16 = 0;
            for (int i = 0; i < 16; ++i) hw_dw16 += jtech_popcnt32(ma[i] ^ mb[i]);
            if (hw_dw16 == 0) continue;

            sha256_expand_w(ma, wa, 25);
            sha256_expand_w(mb, wb, 25);

            int hw_sched = 0;
            for (int r = 16; r < 25; ++r) hw_sched += jtech_popcnt32(wa[r] ^ wb[r]);

            sha256_run_fwd(SHA256_IV, wa, 0, 16, sa16);
            sha256_run_fwd(SHA256_IV, wb, 0, 16, sb16);
            sha256_run_fwd(sa16, wa, 16, 25, sa25);
            sha256_run_fwd(sb16, wb, 16, 25, sb25);

            int hw_out = state_hw_diff(sa25, sb25);
            int sc = hw_out * 4 + hw_sched;
            if (sc < local.score) {
                local.score = sc;
                local.hw_iv_delta = 0;
                local.hw_dw16 = hw_dw16;
                local.hw_dw_sched = hw_sched;
                local.hw_ds16 = state_hw_diff(sa16, sb16);
                local.hw_ds_out = hw_out;
                memcpy(local.s0_a, SHA256_IV, sizeof(local.s0_a));
                memcpy(local.s0_b, SHA256_IV, sizeof(local.s0_b));
                memset(local.iv_delta, 0, sizeof(local.iv_delta));
                memcpy(local.m_a, ma, sizeof(local.m_a));
                memcpy(local.m_b, mb, sizeof(local.m_b));
                memcpy(local.s_out_a, sa25, sizeof(local.s_out_a));
                memcpy(local.s_out_b, sb25, sizeof(local.s_out_b));
            }
        }

        #pragma omp critical
        {
            if (local.score < best_mode_a->score) *best_mode_a = local;
        }
    }
}

static void search_coupled_bwd_state_match_mode_b(int rounds, int n_threads, ArxPairCandidate *best) {
    /*
     * Mode B: Backward-inverted internal round-state match (`coupled_bwd_state_match`) at
     * R=rounds (25 or 32) — distinct chaining IVs S_0 != S'_0 (NOT a semi-free-start collision):
     *   1. Pick coupled M != M' differing sparsely in M[0..15] such that W[16..R-1], W'[16..R-1]
     *      follow the genuine FIPS 180-4 recurrence.
     *   2. Fix S_R == S'_R = s_end (guaranteeing dS_R == 0 bitwise exact).
     *   3. Invert rounds (R-1 -> 16) to observe middle delta S_16 ^ S'_16, then (15 -> 0) to
     *      compute distinct chaining IVs (S_0, S'_0) and explicit dIV = S_0 ^ S'_0.
     *   4. Rank by (2*hw_iv_delta + hw_dw16 + hw_dw_sched).
     */
    best->rounds = rounds;
    best->score = 1 << 28;
    const int n_trials = 1 << 18;

    #pragma omp parallel num_threads(n_threads)
    {
        int tid = 0;
#if defined(_OPENMP)
        tid = omp_get_thread_num();
#endif
        uint64_t rng = (0x517cc1b727220a95ULL + (uint64_t)rounds * 0x123456789abcdef1ULL)
                     ^ ((uint64_t)tid * 0x9e3779b97f4a7c15ULL);
        ArxPairCandidate local;
        local.rounds = rounds;
        local.score = 1 << 28;

        #pragma omp for schedule(static)
        for (int it = 0; it < n_trials; ++it) {
            uint32_t ma[16], mb[16], wa[64], wb[64];
            uint32_t s_end[8], s16_a[8], s16_b[8], s0_a[8], s0_b[8];
            for (int i = 0; i < 16; ++i) {
                ma[i] = (uint32_t)splitmix64(&rng);
                mb[i] = ma[i];
            }
            /* Construct sparse differential mostly canceling early rounds R-1..R-6 */
            int idx0 = (rounds <= 25) ? (int)(splitmix64(&rng) % 4u) : (int)(splitmix64(&rng) % 8u);
            int bit0 = (int)(splitmix64(&rng) & 31u);
            mb[idx0] ^= (1u << bit0);
            if (it & 1) {
                /* Cancel linear propagation of sig0 if idx0+15 < 25 */
                int idx1 = (idx0 + 1) & 15;
                mb[idx1] ^= sig0(ma[idx0]) ^ sig0(mb[idx0]);
            }

            int hw_dw16_pre = 0;
            for (int i = 0; i < 16; ++i) hw_dw16_pre += jtech_popcnt32(ma[i] ^ mb[i]);
            if (hw_dw16_pre == 0) continue;

            sha256_expand_w(ma, wa, rounds);
            sha256_expand_w(mb, wb, rounds);

            for (int i = 0; i < 8; ++i) s_end[i] = (uint32_t)splitmix64(&rng);

            /* Invert R -> 16 -> 0 strictly using genuine expanded W[0..R-1] */
            sha256_run_bwd(s_end, wa, rounds, 16, s16_a);
            sha256_run_bwd(s_end, wb, rounds, 16, s16_b);
            sha256_run_bwd(s16_a, wa, 16, 0, s0_a);
            sha256_run_bwd(s16_b, wb, 16, 0, s0_b);

            int hw_iv = state_hw_diff(s0_a, s0_b);
            int hw_dw16 = 0;
            for (int i = 0; i < 16; ++i) hw_dw16 += jtech_popcnt32(ma[i] ^ mb[i]);
            int hw_sched = 0;
            for (int r = 16; r < rounds; ++r) hw_sched += jtech_popcnt32(wa[r] ^ wb[r]);
            int sc = hw_iv * 2 + hw_dw16 + hw_sched;

            if (sc < local.score) {
                local.score = sc;
                local.hw_iv_delta = hw_iv;
                local.hw_dw16 = hw_dw16;
                local.hw_dw_sched = hw_sched;
                local.hw_ds16 = state_hw_diff(s16_a, s16_b);
                local.hw_ds_out = 0;
                memcpy(local.s0_a, s0_a, sizeof(s0_a));
                memcpy(local.s0_b, s0_b, sizeof(s0_b));
                for (int i = 0; i < 8; ++i) local.iv_delta[i] = s0_a[i] ^ s0_b[i];
                memcpy(local.m_a, ma, sizeof(ma));
                memcpy(local.m_b, mb, sizeof(mb));
                memcpy(local.s_out_a, s_end, sizeof(s_end));
                memcpy(local.s_out_b, s_end, sizeof(s_end));
            }
        }

        #pragma omp critical
        {
            if (local.score < best->score) *best = local;
        }
    }

    /* Final sanity forward-verify inside C before emitting JSON */
    uint32_t wa[64], wb[64], chk_a[8], chk_b[8];
    sha256_expand_w(best->m_a, wa, rounds);
    sha256_expand_w(best->m_b, wb, rounds);
    sha256_run_fwd(best->s0_a, wa, 0, rounds, chk_a);
    sha256_run_fwd(best->s0_b, wb, 0, rounds, chk_b);
    best->hw_ds_out = state_hw_diff(chk_a, chk_b);
    memcpy(best->s_out_a, chk_a, sizeof(chk_a));
    memcpy(best->s_out_b, chk_b, sizeof(chk_b));
}

static void print_hex_arr(FILE *fp, const uint32_t *arr, int n) {
    fprintf(fp, "[");
    for (int i = 0; i < n; ++i) {
        fprintf(fp, "\"0x%08x\"%s", arr[i], (i + 1 < n) ? "," : "");
    }
    fprintf(fp, "]");
}

static void compute_dm_out(const ArxPairCandidate *c, uint32_t dm_a[8], uint32_t dm_b[8], int *hw_dm_out) {
    for (int i = 0; i < 8; ++i) {
        dm_a[i] = c->s0_a[i] + c->s_out_a[i];
        dm_b[i] = c->s0_b[i] + c->s_out_b[i];
    }
    *hw_dm_out = state_hw_diff(dm_a, dm_b);
}

static void write_candidate_json(FILE *fp, const char *mode_name, const char *classification, const char *source, const ArxPairCandidate *c) {
    uint32_t dm_a[8], dm_b[8];
    int hw_dm_out = 0;
    compute_dm_out(c, dm_a, dm_b, &hw_dm_out);
    int is_true_sfs = (c->hw_iv_delta == 0 && hw_dm_out == 0);
    fprintf(fp, "    {\n");
    fprintf(fp, "      \"mode\": \"%s\",\n", mode_name);
    fprintf(fp, "      \"classification\": \"%s\",\n", classification);
    fprintf(fp, "      \"source\": \"%s\",\n", source);
    fprintf(fp, "      \"rounds\": %d,\n", c->rounds);
    fprintf(fp, "      \"hw_iv_delta\": %d,\n", c->hw_iv_delta);
    fprintf(fp, "      \"hw_dw16\": %d,\n", c->hw_dw16);
    fprintf(fp, "      \"hw_dw_sched\": %d,\n", c->hw_dw_sched);
    fprintf(fp, "      \"hw_ds16\": %d,\n", c->hw_ds16);
    fprintf(fp, "      \"hw_ds_out\": %d,\n", c->hw_ds_out);
    fprintf(fp, "      \"hw_dm_out\": %d,\n", hw_dm_out);
    fprintf(fp, "      \"is_true_sfs\": %s,\n", is_true_sfs ? "true" : "false");
    fprintf(fp, "      \"s0_a\": "); print_hex_arr(fp, c->s0_a, 8); fprintf(fp, ",\n");
    fprintf(fp, "      \"s0_b\": "); print_hex_arr(fp, c->s0_b, 8); fprintf(fp, ",\n");
    fprintf(fp, "      \"iv_delta\": "); print_hex_arr(fp, c->iv_delta, 8); fprintf(fp, ",\n");
    fprintf(fp, "      \"m_a\": "); print_hex_arr(fp, c->m_a, 16); fprintf(fp, ",\n");
    fprintf(fp, "      \"m_b\": "); print_hex_arr(fp, c->m_b, 16); fprintf(fp, ",\n");
    fprintf(fp, "      \"s_out_a\": "); print_hex_arr(fp, c->s_out_a, 8); fprintf(fp, ",\n");
    fprintf(fp, "      \"s_out_b\": "); print_hex_arr(fp, c->s_out_b, 8); fprintf(fp, ",\n");
    fprintf(fp, "      \"dm_out_a\": "); print_hex_arr(fp, dm_a, 8); fprintf(fp, ",\n");
    fprintf(fp, "      \"dm_out_b\": "); print_hex_arr(fp, dm_b, 8); fprintf(fp, "\n");
    fprintf(fp, "    }");
}

int main(int argc, char **argv) {
    int n_threads = (argc > 1) ? atoi(argv[1]) : 8;
    if (n_threads < 1) n_threads = 1;

    uint32_t isa = hadukenn_detect_isa_caps();
    double t0 = jtech_now_sec();

    ArxPairCandidate mode_a, mode_b_r25, mode_b_r32;
    int uncoupled_dw = 0;
    search_coupled_fixed_iv_mode_a(n_threads, &mode_a, &uncoupled_dw);
    search_coupled_bwd_state_match_mode_b(25, n_threads, &mode_b_r25);
    search_coupled_bwd_state_match_mode_b(32, n_threads, &mode_b_r32);

    double elapsed = jtech_now_sec() - t0;

    uint32_t dm25_a[8], dm25_b[8], dm32_a[8], dm32_b[8];
    int hw_dm_r25 = 0, hw_dm_r32 = 0;
    compute_dm_out(&mode_b_r25, dm25_a, dm25_b, &hw_dm_r25);
    compute_dm_out(&mode_b_r32, dm32_a, dm32_b, &hw_dm_r32);
    int is_sfs_r25 = (mode_b_r25.hw_iv_delta == 0 && hw_dm_r25 == 0);
    int is_sfs_r32 = (mode_b_r32.hw_iv_delta == 0 && hw_dm_r32 == 0);

    printf("=== V43 COUPLED SHA-256 2-SIDED BUBBLE & BWD STATE MATCH [thr=%d hal=%s isa=0x%x] ===\n",
           n_threads, hadukenn_active_simd_backend(), isa);
    printf("V43_MODE_A_COUPLED_FIXED_IV: uncoupled_dw17_in_fixed_m=INVALID(%db_discrepancy) | best_coupled(dIV=0,hw_dW16=%d,hw_dW16..24=%d,hw_dS16=%d,hw_dS25=%d)\n",
           uncoupled_dw, mode_a.hw_dw16, mode_a.hw_dw_sched, mode_a.hw_ds16, mode_a.hw_ds_out);
    printf("V43_MODE_B_COUPLED_BWD_STATE_MATCH_R25: dS25_bits=%d | hw(dIV)=%d | hw(dDM)=%d | is_true_sfs=%d | hw(dW0..15)=%d | hw(dW16..24)=%d | dIV=%08x %08x %08x %08x %08x %08x %08x %08x\n",
           mode_b_r25.hw_ds_out, mode_b_r25.hw_iv_delta, hw_dm_r25, is_sfs_r25, mode_b_r25.hw_dw16, mode_b_r25.hw_dw_sched,
           mode_b_r25.iv_delta[0], mode_b_r25.iv_delta[1], mode_b_r25.iv_delta[2], mode_b_r25.iv_delta[3],
           mode_b_r25.iv_delta[4], mode_b_r25.iv_delta[5], mode_b_r25.iv_delta[6], mode_b_r25.iv_delta[7]);
    printf("V43_MODE_B_COUPLED_BWD_STATE_MATCH_R32: dS32_bits=%d | hw(dIV)=%d | hw(dDM)=%d | is_true_sfs=%d | hw(dW0..15)=%d | hw(dW16..31)=%d | dIV=%08x %08x %08x %08x %08x %08x %08x %08x\n",
           mode_b_r32.hw_ds_out, mode_b_r32.hw_iv_delta, hw_dm_r32, is_sfs_r32, mode_b_r32.hw_dw16, mode_b_r32.hw_dw_sched,
           mode_b_r32.iv_delta[0], mode_b_r32.iv_delta[1], mode_b_r32.iv_delta[2], mode_b_r32.iv_delta[3],
           mode_b_r32.iv_delta[4], mode_b_r32.iv_delta[5], mode_b_r32.iv_delta[6], mode_b_r32.iv_delta[7]);
    printf("V43_TIME_SEC=%.3f\n", elapsed);

    const char *json_path = "build/v43_sfs_candidates.json";
    FILE *fp = fopen(json_path, "w");
    if (!fp) {
        fprintf(stderr, "Failed to write %s\n", json_path);
        return 1;
    }
    fprintf(fp, "{\n  \"version\": \"v43\",\n  \"candidates\": [\n");
    write_candidate_json(fp, "mode_a_coupled_fixed_iv", "coupled_fixed_iv_diff", "oryon_cpu", &mode_a);
    fprintf(fp, ",\n");
    write_candidate_json(fp, "mode_b_coupled_bwd_state_match_r25", "coupled_bwd_state_match", "oryon_cpu", &mode_b_r25);
    fprintf(fp, ",\n");
    write_candidate_json(fp, "mode_b_coupled_bwd_state_match_r32", "coupled_bwd_state_match", "oryon_cpu", &mode_b_r32);
    fprintf(fp, "\n  ]\n}\n");
    fclose(fp);

    if (mode_b_r25.hw_ds_out != 0 || mode_b_r32.hw_ds_out != 0) {
        fprintf(stderr, "FATAL: Mode B backward state match forward verification failed (dS_out != 0)\n");
        return 2;
    }
    return 0;
}
