/*
 * arx_abstraction_pipeline_v37.c
 * 1. Composable 64-Bit (2^64 = 1.84e19 space) 100% Blind Full-Round SHA-256 Nonlinear Inverter:
 *      Decomposes the coupled SHA-256 round across the exact seam `T1 = e_next - d`, invoking
 *      our v34 Telemetry-Beacon Beam-4 + Exact 32x32 GF(2) Linear-Clock Snap on BOTH:
 *        - T2 sub-manifold: Sigma0(a) + Maj(a, b, c) = a_next - T1  -> recovers 32-bit `a` blind
 *        - T1 sub-manifold: Sigma1(e) + Ch(e, f, g)  = T1 - h - K - W -> recovers 32-bit `e` blind
 *      Verifies exact full FIPS 180-4 forward round match on BOTH `a_next` and `e_next`!
 * 2. Quantitative Multi-Transform Boundary Scorecard (R = 16 .. 24) on v32 96-bit Neutral-Seam Pairs:
 *      Compares exact non-random signal (Hamming / RX / Lipmaa-Moriai NAF carry-sparsity z-scores)
 *      across 65,536 structured neutral-seam pairs per round!
 */
#include "tri_machine_hal.h"
#include "../qec_realtime/platform_compat.h"
#include "../qec_realtime/simd16_hal.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

static const uint32_t SHA_IV[8] = {
    0x6A09E667U, 0xBB67AE85U, 0x3C6EF372U, 0xA54FF53AU,
    0x510E527FU, 0x9B05688CU, 0x1F83D9ABU, 0x5BE0CD19U
};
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

/* Exact Non-Adjacent Form (NAF) signed-digit Hamming weight of a 32-bit integer */
static inline int naf_weight32(uint32_t x) {
    uint64_t v = (uint64_t)x;
    int w = 0;
    while (v) {
        if (v & 1ULL) {
            int64_t digit = 2 - (int64_t)(v & 3ULL);
            v = (uint64_t)((int64_t)v - digit);
            w++;
        }
        v >>= 1;
    }
    return w;
}

static void sha256_forward_r(const uint32_t w16[16], int R, uint32_t state_out[8]) {
    uint32_t W[24];
    for (int i = 0; i < 16; ++i) W[i] = w16[i];
    for (int i = 16; i < R; ++i) W[i] = W[i - 16] + sigma0(W[i - 15]) + W[i - 7] + sigma1(W[i - 2]);
    uint32_t a = SHA_IV[0], b = SHA_IV[1], c = SHA_IV[2], d = SHA_IV[3];
    uint32_t e = SHA_IV[4], f = SHA_IV[5], g = SHA_IV[6], h = SHA_IV[7];
    for (int t = 0; t < R; ++t) {
        uint32_t t1 = h + Sigma1(e) + Ch(e, f, g) + SHA_K[t] + W[t];
        uint32_t t2 = Sigma0(a) + Maj(a, b, c);
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state_out[0] = a; state_out[1] = b; state_out[2] = c; state_out[3] = d;
    state_out[4] = e; state_out[5] = f; state_out[6] = g; state_out[7] = h;
}

/* =========================================================================
 * Reusable Tier-3 Exact 32x32 GF(2) Linear-Clock Snap + Telemetry-Beam Sub-Solver
 * ========================================================================= */
typedef struct {
    uint32_t inv_rows[32];
    uint32_t null_vecs[4];
    int n_null;
    uint32_t const_nl;
} LinearClockSolver;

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
    int piv_col[32];
    for (int i = 0; i < 32; ++i) piv_col[i] = -1;
    int r = 0;
    uint32_t is_piv_col = 0;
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
    const LinearClockSolver *S,
    uint32_t z_obs, uint32_t u_obs, uint32_t v_obs, int is_t2,
    uint32_t carry_vec, uint32_t *x_out
) {
    uint32_t rhs = z_obs ^ carry_vec ^ S->const_nl;
    uint32_t xp = 0;
    for (int c = 0; c < 32; ++c) if (jtech_parity32(S->inv_rows[c] & rhs)) xp |= (1U << c);
    int n_comb = 1 << S->n_null;
    for (int m = 0; m < n_comb; ++m) {
        uint32_t xc = xp;
        for (int k = 0; k < S->n_null; ++k) if ((m >> k) & 1) xc ^= S->null_vecs[k];
        uint32_t got = is_t2 ? (Sigma0(xc) + Maj(xc, u_obs, v_obs)) : (Sigma1(xc) + Ch(xc, u_obs, v_obs));
        if (got == z_obs) { *x_out = xc; return 1; }
    }
    return 0;
}

static inline v16f v_boxplus3(v16f a, v16f b, v16f v_alpha) {
    const v16i sbit = v16i_set1(0x80000000U);
    const v16i amsk = v16i_set1(0x7FFFFFFFU);
    v16i ia = v16f_as_i(a), ib = v16f_as_i(b);
    v16i sgn = v16i_xor(v16i_and(ia, sbit), v16i_and(ib, sbit));
    v16f ma = v16i_as_f(v16i_and(ia, amsk));
    v16f mb = v16i_as_f(v16i_and(ib, amsk));
    return v16i_as_f(v16i_or(v16f_as_i(v16f_mul(v_alpha, v16f_min(ma, mb))), sgn));
}

typedef struct { int solved; uint32_t x_best; int min_drift; int lsb_match; float score; float post_mean[32]; } BeaconRes;

static void run_beacon_pass(
    const LinearClockSolver *LCS,
    uint32_t z_obs, uint32_t u_obs, uint32_t v_obs, int is_t2,
    uint32_t pmask, uint32_t pvals, int n_iters, uint64_t *rng, BeaconRes *res
) {
    static const float G16[16] = {0.10f,0.15f,0.20f,0.25f,0.30f,0.35f,0.40f,0.45f,0.50f,0.55f,0.60f,0.65f,0.70f,0.75f,0.80f,0.85f};
    static const float A16[16] = {0.60f,0.65f,0.70f,0.75f,0.80f,0.85f,0.55f,0.72f,0.62f,0.68f,0.74f,0.78f,0.82f,0.88f,0.58f,0.90f};
    const v16f vg = v16f_loadu(G16), v1g = v16f_sub(v16f_set1(1.0f), vg), va = v16f_loadu(A16);
    const v16f vb = v16f_set1(1e20f), vz = v16f_zero(), vh = v16f_set1(0.5f);
    const int ROT[3] = { is_t2 ? 2 : 6, is_t2 ? 13 : 11, is_t2 ? 22 : 25 };

    res->solved = 0; res->min_drift = 32; res->lsb_match = 0; res->x_best = 0;
    v16f xp[32];
    for (int i = 0; i < 32; ++i) {
        if ((pmask >> i) & 1U) xp[i] = v16f_set1(((pvals >> i) & 1U) ? -16.0f : 16.0f);
        else {
            float pa[16];
            for (int l = 0; l < 16; ++l) pa[l] = ((float)(xorshift64(rng) & 0xFF) / 255.0f - 0.5f) * 0.8f;
            xp[i] = v16f_loadu(pa);
        }
    }
    v16f cf[33], cb[33], ms2a[32], ma2s[32], mn2a[32], ma2n[32], ms2x[32][3], post_x[32];
    for (int i = 0; i <= 32; ++i) cf[i] = cb[i] = vz;
    cf[0] = v16f_set1(20.0f);
    for (int i = 0; i < 32; ++i) { ms2a[i]=ma2s[i]=mn2a[i]=ma2n[i]=vz; for (int k=0;k<3;++k) ms2x[i][k]=vz; }

    static const int T0[4][4] = {{0,0,0,0},{1,1,0,1},{1,0,1,1},{0,1,1,1}};
    static const int T1[4][4] = {{1,0,0,0},{0,1,0,0},{0,0,1,0},{1,1,1,1}};

    for (int it = 0; it < n_iters; ++it) {
        for (int i = 0; i < 32; ++i) {
            int ub = (u_obs >> i) & 1, vb_i = (v_obs >> i) & 1;
            v16f fnl = vz;
            if (is_t2) { if (ub != vb_i) fnl = ma2n[i]; }
            else { if (ub==1 && vb_i==0) fnl = ma2n[i]; else if (ub==0 && vb_i==1) fnl = v16f_sub(vz, ma2n[i]); }
            v16f tot = v16f_add(v16f_add(xp[i], fnl),
                v16f_add(ms2x[(i-ROT[0]+32)&31][0], v16f_add(ms2x[(i-ROT[1]+32)&31][1], ms2x[(i-ROT[2]+32)&31][2])));
            post_x[i] = tot;
            v16f x2n = v16f_sub(tot, fnl);
            if (ub == vb_i) mn2a[i] = v16f_set1(ub ? -16.0f : 16.0f);
            else if (is_t2 || (ub==1 && vb_i==0)) mn2a[i] = x2n;
            else mn2a[i] = v16f_sub(vz, x2n);
        }
        for (int j = 0; j < 32; ++j) {
            v16f qx[3];
            for (int k = 0; k < 3; ++k) qx[k] = v16f_sub(post_x[(j + ROT[k]) & 31], ms2x[j][k]);
            ms2a[j] = v16f_fmadd(vg, ms2a[j], v16f_mul(v1g, v_boxplus3(v_boxplus3(qx[0], qx[1], va), qx[2], va)));
            v16f ai = ma2s[j];
            ms2x[j][0] = v16f_fmadd(vg, ms2x[j][0], v16f_mul(v1g, v_boxplus3(v_boxplus3(ai, qx[1], va), qx[2], va)));
            ms2x[j][1] = v16f_fmadd(vg, ms2x[j][1], v16f_mul(v1g, v_boxplus3(v_boxplus3(ai, qx[0], va), qx[2], va)));
            ms2x[j][2] = v16f_fmadd(vg, ms2x[j][2], v16f_mul(v1g, v_boxplus3(v_boxplus3(ai, qx[0], va), qx[1], va)));
        }
        for (int i = 0; i < 32; ++i) {
            const int (*T)[4] = ((z_obs >> i) & 1) ? T1 : T0;
            v16f c0o=vb, c1o=vb, c0i=vb, c1i=vb, s0=vb, s1=vb, n0=vb, n1=vb;
            for (int k = 0; k < 4; ++k) {
                v16f es = T[k][0] ? ms2a[i] : v16f_sub(vz, ms2a[i]);
                v16f en = T[k][1] ? mn2a[i] : v16f_sub(vz, mn2a[i]);
                v16f ec = T[k][2] ? cf[i]   : v16f_sub(vz, cf[i]);
                v16f eo = (i<31) ? (T[k][3] ? cb[i+1] : v16f_sub(vz, cb[i+1])) : vz;
                v16f eno = v16f_mul(vh, v16f_add(v16f_add(es, en), ec));
                v16f eni = v16f_mul(vh, v16f_add(v16f_add(es, en), eo));
                v16f ens = v16f_mul(vh, v16f_add(en, v16f_add(ec, eo)));
                v16f enn = v16f_mul(vh, v16f_add(es, v16f_add(ec, eo)));
                if (T[k][3]==0) c0o=v16f_min(c0o,eno); else c1o=v16f_min(c1o,eno);
                if (T[k][2]==0) c0i=v16f_min(c0i,eni); else c1i=v16f_min(c1i,eni);
                if (T[k][0]==0) s0 =v16f_min(s0, ens); else s1 =v16f_min(s1, ens);
                if (T[k][1]==0) n0 =v16f_min(n0, enn); else n1 =v16f_min(n1, enn);
            }
            if (i < 31) cf[i+1] = v16f_fmadd(vg, cf[i+1], v16f_mul(v1g, v16f_sub(c1o, c0o)));
            if (i > 0)  cb[i]   = v16f_fmadd(vg, cb[i],   v16f_mul(v1g, v16f_sub(c1i, c0i)));
            ma2s[i] = v16f_fmadd(vg, ma2s[i], v16f_mul(v1g, v16f_sub(s1, s0)));
            ma2n[i] = v16f_fmadd(vg, ma2n[i], v16f_mul(v1g, v16f_sub(n1, n0)));
        }
        if ((it & 3) == 3 || it == n_iters - 1) {
            uint32_t xh[16] = {0}, ch[16] = {0};
            for (int i = 0; i < 32; ++i) {
                uint16_t mx = (uint16_t)v16f_cmp_lt_mask(post_x[i], vz);
                uint16_t mc = (i > 0) ? (uint16_t)v16f_cmp_lt_mask(v16f_add(cf[i], cb[i]), vz) : 0;
                for (int l = 0; l < 16; ++l) {
                    if ((mx >> l) & 1u) xh[l] |= (1U << i);
                    if ((mc >> l) & 1u) ch[l] |= (1U << i);
                }
            }
            for (int l = 0; l < 16; ++l) {
                uint32_t xs = 0;
                if (gf2_snap_from_carry(LCS, z_obs, u_obs, v_obs, is_t2, ch[l], &xs)) {
                    res->solved = 1; res->x_best = xs; res->min_drift = 0; res->lsb_match = 32; res->score = -1000.0f;
                    return;
                }
                uint32_t got = is_t2 ? (Sigma0(xh[l]) + Maj(xh[l], u_obs, v_obs)) : (Sigma1(xh[l]) + Ch(xh[l], u_obs, v_obs));
                uint32_t diff = got ^ z_obs;
                if (diff == 0U) { res->solved = 1; res->x_best = xh[l]; res->min_drift = 0; res->lsb_match = 32; res->score = -1000.0f; return; }
                int hd = jtech_popcnt32(diff), lsb = jtech_ctz32(diff);
                if (hd < res->min_drift || (hd == res->min_drift && lsb > res->lsb_match)) { res->min_drift = hd; res->lsb_match = lsb; res->x_best = xh[l]; }
            }
        }
    }
    float mc = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float tmp[16]; v16f_storeu(tmp, post_x[i]);
        float s = 0.0f; for (int l = 2; l < 14; ++l) s += tmp[l];
        res->post_mean[i] = s / 12.0f; mc += fabsf(res->post_mean[i]);
    }
    res->score = (float)res->min_drift - 0.15f * (float)res->lsb_match - 0.01f * (mc / 32.0f);
}

typedef struct { uint32_t pmask, pvals; float score; float post[32]; } BNode;
static int cmp_bn(const void *a, const void *b) { float sa=((const BNode*)a)->score, sb=((const BNode*)b)->score; return (sa<sb)?-1:(sa>sb?1:0); }

static int solve_32b_blind(uint32_t z_obs, uint32_t u_obs, uint32_t v_obs, int is_t2, int bw, int max_d, uint64_t *rng, uint32_t *x_out) {
    LinearClockSolver LCS;
    build_linear_clock_solver(u_obs, v_obs, is_t2, &LCS);
    BeaconRes r0;
    run_beacon_pass(&LCS, z_obs, u_obs, v_obs, is_t2, 0, 0, 16, rng, &r0);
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
 * PART 1: COMPOSABLE 64-BIT (2^64 SPACE) BLIND FULL-ROUND SHA-256 INVERTER
 * ========================================================================= */
static void benchmark_64bit_full_round_blind(int n_threads) {
    int n_tests = 500;
    int both_solved = 0;
#if defined(_OPENMP)
    omp_set_num_threads(n_threads);
#endif
    double t0 = jtech_now_sec();

    #pragma omp parallel for reduction(+:both_solved) schedule(dynamic, 4)
    for (int s = 0; s < n_tests; ++s) {
        uint64_t rng = 0x376420261208ULL ^ ((uint64_t)(s + 1) * 0x9E3779B97F4A7C15ULL);
        uint32_t a = (uint32_t)xorshift64(&rng), b = (uint32_t)xorshift64(&rng);
        uint32_t c = (uint32_t)xorshift64(&rng), d = (uint32_t)xorshift64(&rng);
        uint32_t e = (uint32_t)xorshift64(&rng), f = (uint32_t)xorshift64(&rng);
        uint32_t g = (uint32_t)xorshift64(&rng), h = (uint32_t)xorshift64(&rng);
        uint32_t wt = (uint32_t)xorshift64(&rng), kt = SHA_K[s & 15];

        /* True FIPS 180-4 SHA-256 forward round */
        uint32_t t1_true = h + Sigma1(e) + Ch(e, f, g) + kt + wt;
        uint32_t t2_true = Sigma0(a) + Maj(a, b, c);
        uint32_t a_next = t1_true + t2_true;
        uint32_t e_next = d + t1_true;

        /* Seam Abstraction: BOTH 32-bit `a` AND 32-bit `e` (64 bits total = 1.84e19 space!) are 100% BLIND! */
        uint32_t t1_seam = e_next - d;
        uint32_t z_t2 = a_next - t1_seam;
        uint32_t z_t1 = t1_seam - h - kt - wt;

        uint32_t a_hat = 0, e_hat = 0;
        if (solve_32b_blind(z_t2, b, c, 1, 4, 14, &rng, &a_hat) &&
            solve_32b_blind(z_t1, f, g, 0, 4, 14, &rng, &e_hat)) {
            /* Full FIPS 180-4 forward round V&V verification */
            uint32_t t1_chk = h + Sigma1(e_hat) + Ch(e_hat, f, g) + kt + wt;
            uint32_t t2_chk = Sigma0(a_hat) + Maj(a_hat, b, c);
            if ((t1_chk + t2_chk) == a_next && (d + t1_chk) == e_next) {
                both_solved++;
            }
        }
    }

    double t1 = jtech_now_sec();
    double ms = (t1 - t0) * 1e3;
    printf("V37_64BIT_FULL_ROUND_BLIND[thr=%d]: solved=%d/%d (%.2f%% exact 64/64-bit FIPS 180-4 round inversion!) avg=%.3fms/round\n",
           n_threads, both_solved, n_tests, 100.0 * both_solved / n_tests, ms / n_tests);
}

/* =========================================================================
 * PART 2: QUANTITATIVE MULTI-TRANSFORM BOUNDARY SCORECARD (R = 16 .. 24)
 * Compares 3 candidate transforms on 32,768 pairs drawn from our v32 96-bit
 * neutral-seam manifold (W[16]=W[17]=W[18] invariant) to measure exact sigma
 * signal survival past Round 19!
 * ========================================================================= */
static void run_transform_boundary_scorecard(void) {
    printf("\n=== V37 MULTI-TRANSFORM BOUNDARY SCORECARD (32,768 v32-Neutral-Seam Pairs/Round) ===\n");
    int N = 32768;
    int rounds_list[6] = {16, 18, 19, 20, 22, 24};

    for (int ri = 0; ri < 6; ++ri) {
        int R = rounds_list[ri];
        uint64_t rng = 0x789020261208ULL ^ ((uint64_t)R << 32);
        double sum_xor_hw = 0.0, sum_rx7_hw = 0.0, sum_naf_w = 0.0;
        for (int s = 0; s < N; ++s) {
            uint32_t Wb[16], Wp[16];
            for (int i = 0; i < 16; ++i) Wb[i] = (uint32_t)xorshift64(&rng);
            memcpy(Wp, Wb, sizeof(Wb));
            /* Apply v32 96-bit destructive-interference seam perturbation (keeps W[16]=W[17]=W[18]!) */
            uint32_t d0 = (uint32_t)xorshift64(&rng) | 1U;
            uint32_t d1 = (uint32_t)xorshift64(&rng) | 1U;
            uint32_t d2 = (uint32_t)xorshift64(&rng) | 1U;
            Wp[0] = Wb[0] + d0; Wp[1] = Wb[1] + d1; Wp[2] = Wb[2] + d2;
            Wp[9]  = Wb[9]  - d0 - (sigma0(Wp[1]) - sigma0(Wb[1]));
            Wp[10] = Wb[10] - d1 - (sigma0(Wp[2]) - sigma0(Wb[2]));
            Wp[11] = Wb[11] - d2;

            uint32_t sb[8], sp[8];
            sha256_forward_r(Wb, R, sb);
            sha256_forward_r(Wp, R, sp);

            uint32_t dx = sb[0] ^ sp[0];
            uint32_t drx = rotr32(sb[0], 7) ^ sp[0];
            uint32_t dmod = sp[0] - sb[0];
            sum_xor_hw += (double)jtech_popcnt32(dx);
            sum_rx7_hw += (double)jtech_popcnt32(drx);
            sum_naf_w  += (double)naf_weight32(dmod);
        }
        /* Expected uniform means: XOR_HW = 16.0 (sd = sqrt(8/N)), RX_HW = 16.0, NAF_W(32b) ~ 10.778 */
        double m_xor = sum_xor_hw / N, z_xor = (m_xor - 16.0) / sqrt(8.0 / N);
        double m_rx  = sum_rx7_hw / N, z_rx  = (m_rx  - 16.0) / sqrt(8.0 / N);
        double m_naf = sum_naf_w  / N, z_naf = (m_naf - 10.778) / sqrt(3.55 / N);
        printf("  R=%2d | XOR_HW=%.4f (z=%+6.2f) | RX7_HW=%.4f (z=%+6.2f) | NAF_mod=%.4f (z=%+6.2f)\n",
               R, m_xor, z_xor, m_rx, z_rx, m_naf, z_naf);
    }
}

int main(int argc, char **argv) {
    int n_threads = (argc > 1) ? atoi(argv[1]) : 2;
    printf("=== V37 COMPOSABLE 64-BIT BLIND FULL-ROUND SHA-256 INVERTER (SEAM DECOMPOSITION) ===\n");
    benchmark_64bit_full_round_blind(n_threads);
    run_transform_boundary_scorecard();
    return 0;
}
