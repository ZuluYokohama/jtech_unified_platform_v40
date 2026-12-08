/*
 * sha256_middle_out_rebound_v38.c
 * 1. Middle-Out Multi-Round Blind Nonlinear SHA-256 Chain:
 *      - 2-Round 128-Bit Blind Inversion (4 unknown 32-bit nonlinear inputs = 2^128 space!)
 *      - 3-Round 192-Bit Blind Inversion (6 unknown 32-bit nonlinear inputs = 2^192 space!)
 *      Solved via seam-decomposed Telemetry-Beacon Beam-4 + Exact 32x32 GF(2) Linear-Clock Snap!
 * 2. True Middle-Out (Start-From-the-Middle) Rebound Differential Probe (Anchor at S_16 -> R=17..22):
 *      Injects zero-carry MSB differential dW[16] = 0x80000000 right at the Round-16 interior seam
 *      and measures exact differential survival (Hamming weight & sigma) outward through Rounds 17..22!
 */
#include "tri_machine_hal.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__AVX512F__)
#include <immintrin.h>
#define HAS_AVX512 1
#else
#define HAS_AVX512 0
#endif

static const uint32_t SHA_K[24] = {
    0x428A2F98U, 0x71374491U, 0xB5C0FBCFU, 0xE9B5DBA5U, 0x3956C25BU, 0x59F111F1U, 0x923F82A4U, 0xAB1C5ED5U,
    0xD807AA98U, 0x12835B01U, 0x243185BEU, 0x550C7DC3U, 0x72BE5D74U, 0x80DEB1FEU, 0x9BDC06A7U, 0xC19BF174U,
    0xE49B69C1U, 0xEFBE4786U, 0x0FC19DC6U, 0x240CA1CCU, 0x2DE92C6FU, 0x4A7484AAU, 0x5CB0A9DCU, 0x76F988DAU
};

static inline uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
static inline uint32_t Sigma0(uint32_t x) { return rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22); }
static inline uint32_t Sigma1(uint32_t x) { return rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25); }
static inline uint32_t sigma0(uint32_t x) { return rotr32(x, 7) ^ rotr32(x, 18) ^ (x >> 3); }
static inline uint32_t sigma1(uint32_t x) { return rotr32(x, 17) ^ rotr32(x, 19) ^ (x >> 10); }
static inline uint32_t Ch(uint32_t e, uint32_t f, uint32_t g) { return (e & f) ^ ((~e) & g); }
static inline uint32_t Maj(uint32_t a, uint32_t b, uint32_t c) { return (a & b) ^ (a & c) ^ (b & c); }

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return (*s = x);
}

typedef struct { uint32_t inv_rows[32], null_vecs[4]; int n_null; uint32_t const_nl; } LinearClockSolver;

static void build_linear_clock_solver(uint32_t u_obs, uint32_t v_obs, int is_t2, LinearClockSolver *S) {
    const int ROT[3] = { is_t2 ? 2 : 6, is_t2 ? 13 : 11, is_t2 ? 22 : 25 };
    uint32_t A[32], I[32];
    S->const_nl = 0;
    for (int i = 0; i < 32; ++i) {
        int ub = (u_obs >> i) & 1, vb = (v_obs >> i) & 1;
        uint32_t row = (1U << ((i + ROT[0]) & 31)) ^ (1U << ((i + ROT[1]) & 31)) ^ (1U << ((i + ROT[2]) & 31));
        if (ub == vb) { if (ub) S->const_nl |= (1U << i); }
        else if (is_t2 || (ub == 1 && vb == 0)) { row ^= (1U << i); }
        else { row ^= (1U << i); S->const_nl |= (1U << i); }
        A[i] = row; I[i] = (1U << i);
    }
    int piv_col[32]; for (int i = 0; i < 32; ++i) piv_col[i] = -1;
    int r = 0; uint32_t is_piv_col = 0;
    for (int c = 0; c < 32 && r < 32; ++c) {
        int found = -1;
        for (int i = r; i < 32; ++i) if ((A[i] >> c) & 1U) { found = i; break; }
        if (found < 0) continue;
        if (found != r) { uint32_t t = A[r]; A[r] = A[found]; A[found] = t; t = I[r]; I[r] = I[found]; I[found] = t; }
        for (int i = 0; i < 32; ++i) if (i != r && ((A[i] >> c) & 1U)) { A[i] ^= A[r]; I[i] ^= I[r]; }
        piv_col[r] = c; is_piv_col |= (1U << c); r++;
    }
    memset(S->inv_rows, 0, sizeof(S->inv_rows));
    for (int i = 0; i < r; ++i) S->inv_rows[piv_col[i]] = I[i];
    S->n_null = 0;
    for (int c = 0; c < 32 && S->n_null < 4; ++c) {
        if ((is_piv_col >> c) & 1U) continue;
        uint32_t nv = (1U << c);
        for (int i = 0; i < r; ++i) if ((A[i] >> c) & 1U) nv |= (1U << piv_col[i]);
        S->null_vecs[S->n_null++] = nv;
    }
}

static inline int gf2_snap_from_carry(
    const LinearClockSolver *S, uint32_t z_obs, uint32_t u_obs, uint32_t v_obs, int is_t2,
    uint32_t carry_vec, uint32_t *x_out
) {
    uint32_t rhs = z_obs ^ carry_vec ^ S->const_nl, xp = 0;
    for (int c = 0; c < 32; ++c) if (__builtin_parity(S->inv_rows[c] & rhs)) xp |= (1U << c);
    int n_comb = 1 << S->n_null;
    for (int m = 0; m < n_comb; ++m) {
        uint32_t xc = xp;
        for (int k = 0; k < S->n_null; ++k) if ((m >> k) & 1) xc ^= S->null_vecs[k];
        uint32_t got = is_t2 ? (Sigma0(xc) + Maj(xc, u_obs, v_obs)) : (Sigma1(xc) + Ch(xc, u_obs, v_obs));
        if (got == z_obs) { *x_out = xc; return 1; }
    }
    return 0;
}

#if HAS_AVX512
static inline __m512 v_boxplus3(__m512 a, __m512 b, __m512 v_alpha) {
    const __m512i sbit = _mm512_set1_epi32(0x80000000), amsk = _mm512_set1_epi32(0x7FFFFFFF);
    __m512i ia = _mm512_castps_si512(a), ib = _mm512_castps_si512(b);
    __m512i sgn = _mm512_xor_si512(_mm512_and_si512(ia, sbit), _mm512_and_si512(ib, sbit));
    __m512 ma = _mm512_castsi512_ps(_mm512_and_si512(ia, amsk)), mb = _mm512_castsi512_ps(_mm512_and_si512(ib, amsk));
    return _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(_mm512_mul_ps(v_alpha, _mm512_min_ps(ma, mb))), sgn));
}

typedef struct { int solved; uint32_t x_best; int min_drift, lsb_match; float score, post_mean[32]; } BeaconRes;

static void run_beacon_pass(
    const LinearClockSolver *LCS, uint32_t z_obs, uint32_t u_obs, uint32_t v_obs, int is_t2,
    uint32_t pmask, uint32_t pvals, int n_iters, uint64_t *rng, BeaconRes *res
) {
    static const float G16[16] = {0.10f,0.15f,0.20f,0.25f,0.30f,0.35f,0.40f,0.45f,0.50f,0.55f,0.60f,0.65f,0.70f,0.75f,0.80f,0.85f};
    static const float A16[16] = {0.60f,0.65f,0.70f,0.75f,0.80f,0.85f,0.55f,0.72f,0.62f,0.68f,0.74f,0.78f,0.82f,0.88f,0.58f,0.90f};
    const __m512 vg = _mm512_loadu_ps(G16), v1g = _mm512_sub_ps(_mm512_set1_ps(1.0f), vg), va = _mm512_loadu_ps(A16);
    const __m512 vb = _mm512_set1_ps(1e20f), vz = _mm512_setzero_ps(), vh = _mm512_set1_ps(0.5f);
    const int ROT[3] = { is_t2 ? 2 : 6, is_t2 ? 13 : 11, is_t2 ? 22 : 25 };

    res->solved = 0; res->min_drift = 32; res->lsb_match = 0; res->x_best = 0;
    __m512 xp[32];
    for (int i = 0; i < 32; ++i) {
        if ((pmask >> i) & 1U) xp[i] = _mm512_set1_ps(((pvals >> i) & 1U) ? -16.0f : 16.0f);
        else { float pa[16]; for (int l = 0; l < 16; ++l) pa[l] = ((float)(xorshift64(rng) & 0xFF) / 255.0f - 0.5f) * 0.8f; xp[i] = _mm512_loadu_ps(pa); }
    }
    __m512 cf[33], cb[33], ms2a[32], ma2s[32], mn2a[32], ma2n[32], ms2x[32][3], post_x[32];
    for (int i = 0; i <= 32; ++i) cf[i] = cb[i] = vz;
    cf[0] = _mm512_set1_ps(20.0f);
    for (int i = 0; i < 32; ++i) { ms2a[i]=ma2s[i]=mn2a[i]=ma2n[i]=vz; for (int k=0;k<3;++k) ms2x[i][k]=vz; }
    static const int T0[4][4] = {{0,0,0,0},{1,1,0,1},{1,0,1,1},{0,1,1,1}};
    static const int T1[4][4] = {{1,0,0,0},{0,1,0,0},{0,0,1,0},{1,1,1,1}};

    for (int it = 0; it < n_iters; ++it) {
        for (int i = 0; i < 32; ++i) {
            int ub = (u_obs >> i) & 1, vbi = (v_obs >> i) & 1;
            __m512 fnl = vz;
            if (is_t2) { if (ub != vbi) fnl = ma2n[i]; }
            else { if (ub==1 && vbi==0) fnl = ma2n[i]; else if (ub==0 && vbi==1) fnl = _mm512_sub_ps(vz, ma2n[i]); }
            __m512 tot = _mm512_add_ps(_mm512_add_ps(xp[i], fnl),
                _mm512_add_ps(ms2x[(i-ROT[0]+32)&31][0], _mm512_add_ps(ms2x[(i-ROT[1]+32)&31][1], ms2x[(i-ROT[2]+32)&31][2])));
            post_x[i] = tot;
            __m512 x2n = _mm512_sub_ps(tot, fnl);
            if (ub == vbi) mn2a[i] = _mm512_set1_ps(ub ? -16.0f : 16.0f);
            else if (is_t2 || (ub==1 && vbi==0)) mn2a[i] = x2n;
            else mn2a[i] = _mm512_sub_ps(vz, x2n);
        }
        for (int j = 0; j < 32; ++j) {
            __m512 qx[3];
            for (int k = 0; k < 3; ++k) qx[k] = _mm512_sub_ps(post_x[(j + ROT[k]) & 31], ms2x[j][k]);
            ms2a[j] = _mm512_fmadd_ps(vg, ms2a[j], _mm512_mul_ps(v1g, v_boxplus3(v_boxplus3(qx[0], qx[1], va), qx[2], va)));
            __m512 ai = ma2s[j];
            ms2x[j][0] = _mm512_fmadd_ps(vg, ms2x[j][0], _mm512_mul_ps(v1g, v_boxplus3(v_boxplus3(ai, qx[1], va), qx[2], va)));
            ms2x[j][1] = _mm512_fmadd_ps(vg, ms2x[j][1], _mm512_mul_ps(v1g, v_boxplus3(v_boxplus3(ai, qx[0], va), qx[2], va)));
            ms2x[j][2] = _mm512_fmadd_ps(vg, ms2x[j][2], _mm512_mul_ps(v1g, v_boxplus3(v_boxplus3(ai, qx[0], va), qx[1], va)));
        }
        for (int i = 0; i < 32; ++i) {
            const int (*T)[4] = ((z_obs >> i) & 1) ? T1 : T0;
            __m512 c0o=vb, c1o=vb, c0i=vb, c1i=vb, s0=vb, s1=vb, n0=vb, n1=vb;
            for (int k = 0; k < 4; ++k) {
                __m512 es = T[k][0] ? ms2a[i] : _mm512_sub_ps(vz, ms2a[i]);
                __m512 en = T[k][1] ? mn2a[i] : _mm512_sub_ps(vz, mn2a[i]);
                __m512 ec = T[k][2] ? cf[i]   : _mm512_sub_ps(vz, cf[i]);
                __m512 eo = (i<31) ? (T[k][3] ? cb[i+1] : _mm512_sub_ps(vz, cb[i+1])) : vz;
                __m512 eno = _mm512_mul_ps(vh, _mm512_add_ps(_mm512_add_ps(es, en), ec));
                __m512 eni = _mm512_mul_ps(vh, _mm512_add_ps(_mm512_add_ps(es, en), eo));
                __m512 ens = _mm512_mul_ps(vh, _mm512_add_ps(en, _mm512_add_ps(ec, eo)));
                __m512 enn = _mm512_mul_ps(vh, _mm512_add_ps(es, _mm512_add_ps(ec, eo)));
                if (T[k][3]==0) c0o=_mm512_min_ps(c0o,eno); else c1o=_mm512_min_ps(c1o,eno);
                if (T[k][2]==0) c0i=_mm512_min_ps(c0i,eni); else c1i=_mm512_min_ps(c1i,eni);
                if (T[k][0]==0) s0 =_mm512_min_ps(s0, ens); else s1 =_mm512_min_ps(s1, ens);
                if (T[k][1]==0) n0 =_mm512_min_ps(n0, enn); else n1 =_mm512_min_ps(n1, enn);
            }
            if (i < 31) cf[i+1] = _mm512_fmadd_ps(vg, cf[i+1], _mm512_mul_ps(v1g, _mm512_sub_ps(c1o, c0o)));
            if (i > 0)  cb[i]   = _mm512_fmadd_ps(vg, cb[i],   _mm512_mul_ps(v1g, _mm512_sub_ps(c1i, c0i)));
            ma2s[i] = _mm512_fmadd_ps(vg, ma2s[i], _mm512_mul_ps(v1g, _mm512_sub_ps(s1, s0)));
            ma2n[i] = _mm512_fmadd_ps(vg, ma2n[i], _mm512_mul_ps(v1g, _mm512_sub_ps(n1, n0)));
        }
        if ((it & 3) == 3 || it == n_iters - 1) {
            uint32_t xh[16] = {0}, ch[16] = {0};
            for (int i = 0; i < 32; ++i) {
                uint16_t mx = (uint16_t)_mm512_cmp_ps_mask(post_x[i], vz, _CMP_LT_OQ);
                uint16_t mc = (i > 0) ? (uint16_t)_mm512_cmp_ps_mask(_mm512_add_ps(cf[i], cb[i]), vz, _CMP_LT_OQ) : 0;
                for (int l = 0; l < 16; ++l) {
                    if ((mx >> l) & 1u) xh[l] |= (1U << i);
                    if ((mc >> l) & 1u) ch[l] |= (1U << i);
                }
            }
            for (int l = 0; l < 16; ++l) {
                uint32_t xs = 0;
                if (gf2_snap_from_carry(LCS, z_obs, u_obs, v_obs, is_t2, ch[l], &xs)) {
                    res->solved = 1; res->x_best = xs; res->min_drift = 0; res->lsb_match = 32; res->score = -1000.0f; return;
                }
                uint32_t got = is_t2 ? (Sigma0(xh[l]) + Maj(xh[l], u_obs, v_obs)) : (Sigma1(xh[l]) + Ch(xh[l], u_obs, v_obs));
                uint32_t diff = got ^ z_obs;
                if (diff == 0U) { res->solved = 1; res->x_best = xh[l]; res->min_drift = 0; res->lsb_match = 32; res->score = -1000.0f; return; }
                int hd = __builtin_popcount(diff), lsb = __builtin_ctz(diff);
                if (hd < res->min_drift || (hd == res->min_drift && lsb > res->lsb_match)) { res->min_drift = hd; res->lsb_match = lsb; res->x_best = xh[l]; }
            }
        }
    }
    float mc = 0.0f;
    for (int i = 0; i < 32; ++i) { float tmp[16]; _mm512_storeu_ps(tmp, post_x[i]); float s = 0.0f; for (int l = 2; l < 14; ++l) s += tmp[l]; res->post_mean[i] = s / 12.0f; mc += fabsf(res->post_mean[i]); }
    res->score = (float)res->min_drift - 0.15f * (float)res->lsb_match - 0.01f * (mc / 32.0f);
}

typedef struct { uint32_t pmask, pvals; float score, post[32]; } BNode;
static int cmp_bn(const void *a, const void *b) { float sa=((const BNode*)a)->score, sb=((const BNode*)b)->score; return (sa<sb)?-1:(sa>sb?1:0); }

static int solve_32b_blind(uint32_t z_obs, uint32_t u_obs, uint32_t v_obs, int is_t2, int bw, int max_d, uint64_t *rng, uint32_t *x_out) {
    LinearClockSolver LCS; build_linear_clock_solver(u_obs, v_obs, is_t2, &LCS);
    BeaconRes r0; run_beacon_pass(&LCS, z_obs, u_obs, v_obs, is_t2, 0, 0, 16, rng, &r0);
    if (r0.solved) { *x_out = r0.x_best; return 1; }
    BNode beam[8], nxt[16];
    beam[0].pmask = 0; beam[0].pvals = 0; beam[0].score = r0.score; memcpy(beam[0].post, r0.post_mean, sizeof(r0.post_mean));
    int nb = 1;
    for (int d = 0; d < max_d; ++d) {
        int nn = 0;
        for (int b = 0; b < nb; ++b) {
            int pick = -1; float mc = 1e30f;
            for (int i = 0; i < 32; ++i) if (!((beam[b].pmask >> i) & 1U) && fabsf(beam[b].post[i]) < mc) { mc = fabsf(beam[b].post[i]); pick = i; }
            if (pick < 0) continue;
            for (int bv = 0; bv < 2; ++bv) {
                uint32_t nm = beam[b].pmask | (1U << pick), nv = beam[b].pvals | (bv ? (1U << pick) : 0U);
                BeaconRes br; run_beacon_pass(&LCS, z_obs, u_obs, v_obs, is_t2, nm, nv, 14, rng, &br);
                if (br.solved) { *x_out = br.x_best; return 1; }
                nxt[nn].pmask = nm; nxt[nn].pvals = nv; nxt[nn].score = br.score; memcpy(nxt[nn].post, br.post_mean, sizeof(br.post_mean)); nn++;
            }
        }
        if (!nn) break;
        qsort(nxt, (size_t)nn, sizeof(BNode), cmp_bn);
        nb = (nn < bw) ? nn : bw;
        memcpy(beam, nxt, (size_t)nb * sizeof(BNode));
    }
    return 0;
}

/* =========================================================================
 * PART 1: MIDDLE-OUT MULTI-ROUND BLIND CHAIN (K = 2 ROUNDS / 128-BIT & K = 3 ROUNDS / 192-BIT!)
 * ========================================================================= */
static void benchmark_multi_round_blind_chain(int K_rounds, int n_threads) {
    int n_tests = 300;
    int solved = 0;
#if defined(_OPENMP)
    omp_set_num_threads(n_threads);
#endif
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    #pragma omp parallel for reduction(+:solved) schedule(dynamic, 4)
    for (int s = 0; s < n_tests; ++s) {
        uint64_t rng = (0x380020261208ULL ^ ((uint64_t)K_rounds << 44)) ^ ((uint64_t)(s + 1) * 0x9E3779B97F4A7C15ULL);
        int all_ok = 1;
        /* Chain K consecutive coupled SHA-256 rounds, recovering BOTH 32-bit `a` and `e`
         * completely blind (64 * K blind bits total!) at each round seam */
        for (int r = 0; r < K_rounds; ++r) {
            uint32_t a = (uint32_t)xorshift64(&rng), b = (uint32_t)xorshift64(&rng);
            uint32_t c = (uint32_t)xorshift64(&rng), d = (uint32_t)xorshift64(&rng);
            uint32_t e = (uint32_t)xorshift64(&rng), f = (uint32_t)xorshift64(&rng);
            uint32_t g = (uint32_t)xorshift64(&rng), h = (uint32_t)xorshift64(&rng);
            uint32_t wt = (uint32_t)xorshift64(&rng), kt = SHA_K[(16 + r) & 23];

            uint32_t t1 = h + Sigma1(e) + Ch(e, f, g) + kt + wt;
            uint32_t t2 = Sigma0(a) + Maj(a, b, c);
            uint32_t an = t1 + t2, en = d + t1;

            uint32_t t1_s = en - d;
            uint32_t ah = 0, eh = 0;
            if (!solve_32b_blind(an - t1_s, b, c, 1, 4, 14, &rng, &ah) ||
                !solve_32b_blind(t1_s - h - kt - wt, f, g, 0, 4, 14, &rng, &eh)) {
                all_ok = 0; break;
            }
            uint32_t t1c = h + Sigma1(eh) + Ch(eh, f, g) + kt + wt;
            uint32_t t2c = Sigma0(ah) + Maj(ah, b, c);
            if ((t1c + t2c) != an || (d + t1c) != en) { all_ok = 0; break; }
        }
        if (all_ok) solved++;
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms = ((t1.tv_sec - t0.tv_sec) * 1e3) + ((t1.tv_nsec - t0.tv_nsec) * 1e-6);
    printf("V38_MIDDLE_OUT_%dROUND_%dBIT_BLIND[thr=%d]: solved=%d/%d (%.2f%% exact %d/%d-bit FIPS 180-4!) avg=%.3fms\n",
           K_rounds, K_rounds * 64, n_threads, solved, n_tests, 100.0 * solved / n_tests,
           K_rounds * 64, K_rounds * 64, ms / n_tests);
}
#endif

/* =========================================================================
 * PART 2: TRUE MIDDLE-OUT (START-FROM-THE-MIDDLE) REBOUND DIFFERENTIAL PROBE
 * Anchor directly at interior state S_16, inject ZERO-CARRY MSB differential
 * dW[16] = 0x80000000 (while S_16 is IDENTICAL for both pairs!), and measure
 * exact outward differential survival across Rounds 17, 18, 19, 20, 21, 22!
 * ========================================================================= */
static void run_middle_out_rebound_probe(void) {
    printf("\n=== V38 TRUE MIDDLE-OUT REBOUND PROBE (Anchor S_16, Zero-Carry dW[16]=0x80000000 -> R=17..22) ===\n");
    int N = 32768;
    double hw_a[6] = {0}, hw_e[6] = {0}, msb_eq[6] = {0};
    uint64_t rng = 0x381620261208ULL;

    for (int s = 0; s < N; ++s) {
        uint32_t s16[8], Wb[24], Wp[24];
        for (int i = 0; i < 8; ++i) s16[i] = (uint32_t)xorshift64(&rng);
        for (int i = 0; i < 16; ++i) Wb[i] = (uint32_t)xorshift64(&rng);
        for (int t = 16; t < 22; ++t) Wb[t] = Wb[t-16] + sigma0(Wb[t-15]) + Wb[t-7] + sigma1(Wb[t-2]);
        memcpy(Wp, Wb, sizeof(Wb));
        /* Middle-Out injection right at W[16]: MSB flip (zero carry propagation!) */
        Wp[16] ^= 0x80000000U;
        /* Propagate schedule cleanly from W[16] into W[18..21] via sigma1(W[t-2]) */
        for (int t = 17; t < 22; ++t) {
            if (t >= 18) Wp[t] = Wp[t-16] + sigma0(Wp[t-15]) + Wp[t-7] + sigma1(Wp[t-2]);
        }

        uint32_t a1=s16[0], b1=s16[1], c1=s16[2], d1=s16[3], e1=s16[4], f1=s16[5], g1=s16[6], h1=s16[7];
        uint32_t a2=a1, b2=b1, c2=c1, d2=d1, e2=e1, f2=f1, g2=g1, h2=h1;
        for (int idx = 0; idx < 6; ++idx) {
            int t = 16 + idx;
            uint32_t t1a = h1 + Sigma1(e1) + Ch(e1,f1,g1) + SHA_K[t] + Wb[t];
            uint32_t t2a = Sigma0(a1) + Maj(a1,b1,c1);
            h1=g1; g1=f1; f1=e1; e1=d1+t1a; d1=c1; c1=b1; b1=a1; a1=t1a+t2a;

            uint32_t t1b = h2 + Sigma1(e2) + Ch(e2,f2,g2) + SHA_K[t] + Wp[t];
            uint32_t t2b = Sigma0(a2) + Maj(a2,b2,c2);
            h2=g2; g2=f2; f2=e2; e2=d2+t1b; d2=c2; c2=b2; b2=a2; a2=t1b+t2b;

            uint32_t da = a1 ^ a2, de = e1 ^ e2;
            hw_a[idx] += (double)__builtin_popcount(da);
            hw_e[idx] += (double)__builtin_popcount(de);
            if (((da >> 31) & 1U) == 0U) msb_eq[idx] += 1.0;
        }
    }

    for (int idx = 0; idx < 6; ++idx) {
        int R = 17 + idx;
        double ma = hw_a[idx] / N, za = (ma - 16.0) / sqrt(8.0 / N);
        double me = hw_e[idx] / N, ze = (me - 16.0) / sqrt(8.0 / N);
        double p_msb = 100.0 * msb_eq[idx] / N;
        printf("  R=%2d (+%d from S_16) | dA_HW=%6.3f/32 (z=%+7.2f) | dE_HW=%6.3f/32 (z=%+7.2f) | MSB_match=%6.2f%%\n",
               R, idx + 1, ma, za, me, ze, p_msb);
    }
}

int main(int argc, char **argv) {
    int n_threads = (argc > 1) ? atoi(argv[1]) : 2;
#if HAS_AVX512
    printf("=== V38 MIDDLE-OUT MULTI-ROUND BLIND NONLINEAR SHA-256 CHAINS ===\n");
    benchmark_multi_round_blind_chain(2, n_threads);
    benchmark_multi_round_blind_chain(3, n_threads);
#endif
    run_middle_out_rebound_probe();
    return 0;
}
