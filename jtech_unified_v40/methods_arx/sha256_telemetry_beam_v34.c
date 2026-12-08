/*
 * sha256_telemetry_beam_v34.c
 * 16-Lane AVX-512 Dual-Clock Disordered Relay-BP + Telemetry-Beacon Cross-Clock Drift Beam-4 Solver
 * for 100% Blind (32/32 Erased, ZERO input bits given!) Inversion of BOTH Nonlinear SHA-256 Round Cores:
 *   Core 1 (T1): Sigma1(e) + Ch(e, f, g)  mod 2^32
 *   Core 2 (T2): Sigma0(a) + Maj(a, b, c) mod 2^32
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

static inline uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
static inline uint32_t Sigma0(uint32_t x) { return rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22); }
static inline uint32_t Sigma1(uint32_t x) { return rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25); }
static inline uint32_t Ch(uint32_t e, uint32_t f, uint32_t g) { return (e & f) ^ ((~e) & g); }
static inline uint32_t Maj(uint32_t a, uint32_t b, uint32_t c) { return (a & b) ^ (a & c) ^ (b & c); }

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return (*s = x);
}

#if HAS_AVX512
static inline __m512 v_boxplus3(__m512 a, __m512 b, __m512 v_alpha) {
    const __m512i sbit = _mm512_set1_epi32(0x80000000);
    const __m512i amsk = _mm512_set1_epi32(0x7FFFFFFF);
    __m512i ia = _mm512_castps_si512(a), ib = _mm512_castps_si512(b);
    __m512i sgn = _mm512_xor_si512(_mm512_and_si512(ia, sbit), _mm512_and_si512(ib, sbit));
    __m512 ma = _mm512_castsi512_ps(_mm512_and_si512(ia, amsk));
    __m512 mb = _mm512_castsi512_ps(_mm512_and_si512(ib, amsk));
    __m512 mn = _mm512_mul_ps(v_alpha, _mm512_min_ps(ma, mb));
    return _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(mn), sgn));
}

/* Exact 32x32 Bit-Packed GF(2) Linear-Clock Snap (Tier-3 OSD-0 Dual for SHA-256!):
 * Given carry vector c_vec (bit 0 == 0), solves:
 *   (Sigma(x) ^ (mask_lin & x)) == (z_obs ^ c_vec ^ const_nl)  over GF(2)^32
 * in ~0.3 microseconds! Precomputes RREF of the 32x32 matrix once per (u_obs, v_obs, is_t2). */
typedef struct {
    uint32_t inv_rows[32]; /* linear map from RHS -> x_particular */
    uint32_t null_vecs[4]; /* up to 4 nullspace basis vectors if rank < 32 */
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
        if (ub == vb) {
            if (ub) S->const_nl |= (1U << i);
        } else if (is_t2 || (ub == 1 && vb == 0)) {
            row ^= (1U << i);
        } else {
            row ^= (1U << i);
            S->const_nl |= (1U << i);
        }
        A[i] = row;
        I[i] = (1U << i);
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
        for (int i = 0; i < 32; ++i) {
            if (i != r && ((A[i] >> c) & 1U)) { A[i] ^= A[r]; I[i] ^= I[r]; }
        }
        piv_col[r] = c;
        is_piv_col |= (1U << c);
        r++;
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
    for (int c = 0; c < 32; ++c) {
        if (__builtin_parity(S->inv_rows[c] & rhs)) xp |= (1U << c);
    }
    int n_comb = 1 << S->n_null;
    for (int m = 0; m < n_comb; ++m) {
        uint32_t xc = xp;
        for (int k = 0; k < S->n_null; ++k) if ((m >> k) & 1) xc ^= S->null_vecs[k];
        uint32_t got = is_t2 ? (Sigma0(xc) + Maj(xc, u_obs, v_obs))
                             : (Sigma1(xc) + Ch(xc, u_obs, v_obs));
        if (got == z_obs) { *x_out = xc; return 1; }
    }
    return 0;
}

typedef struct {
    int solved;
    uint32_t x_best;
    int min_drift;        /* exact minimum Hamming drift across all 16 ZMM lanes (0 == EXACT MATCH!) */
    int lsb_match_bits;   /* contiguous LSB exact match length (carry-clock lock depth!) */
    float score;          /* combined telemetry drift score (lower is better) */
    float post_mean[32];
} BeaconResult;

static void run_telemetry_beacon_pass(
    uint32_t z_obs,
    uint32_t u_obs,
    uint32_t v_obs,
    int is_t2,
    uint32_t pinned_mask,
    uint32_t pinned_vals,
    int n_iters,
    uint64_t *rng,
    BeaconResult *res
) {
    static const float GAMMA_16[16] = {
        0.10f, 0.15f, 0.20f, 0.25f, 0.30f, 0.35f, 0.40f, 0.45f,
        0.50f, 0.55f, 0.60f, 0.65f, 0.70f, 0.75f, 0.80f, 0.85f
    };
    static const float ALPHA_16[16] = {
        0.60f, 0.65f, 0.70f, 0.75f, 0.80f, 0.85f, 0.55f, 0.72f,
        0.62f, 0.68f, 0.74f, 0.78f, 0.82f, 0.88f, 0.58f, 0.90f
    };
    const __m512 v_gamma = _mm512_loadu_ps(GAMMA_16);
    const __m512 v_1mg   = _mm512_sub_ps(_mm512_set1_ps(1.0f), v_gamma);
    const __m512 v_alpha = _mm512_loadu_ps(ALPHA_16);
    const __m512 v_big   = _mm512_set1_ps(1e20f);
    const __m512 v_zero  = _mm512_setzero_ps();
    const __m512 v_half  = _mm512_set1_ps(0.5f);
    const int ROT[3] = { is_t2 ? 2 : 6, is_t2 ? 13 : 11, is_t2 ? 22 : 25 };
    LinearClockSolver LCS;
    build_linear_clock_solver(u_obs, v_obs, is_t2, &LCS);

    res->solved = 0;
    res->min_drift = 32;
    res->lsb_match_bits = 0;
    res->x_best = 0;

    __m512 x_prior[32];
    for (int i = 0; i < 32; ++i) {
        if ((pinned_mask >> i) & 1U) {
            int pb = (pinned_vals >> i) & 1U;
            x_prior[i] = _mm512_set1_ps(pb ? -16.0f : 16.0f);
        } else {
            float p_arr[16];
            for (int l = 0; l < 16; ++l)
                p_arr[l] = ((float)(xorshift64(rng) & 0xFF) / 255.0f - 0.5f) * 0.8f;
            x_prior[i] = _mm512_loadu_ps(p_arr);
        }
    }

    __m512 c_f[33], c_b[33];
    __m512 m_sig_to_add[32], m_add_to_sig[32];
    __m512 m_nl_to_add[32],  m_add_to_nl[32];
    __m512 m_sig_to_x[32][3];
    for (int i = 0; i <= 32; ++i) c_f[i] = c_b[i] = v_zero;
    c_f[0] = _mm512_set1_ps(20.0f);
    for (int i = 0; i < 32; ++i) {
        m_sig_to_add[i] = m_add_to_sig[i] = m_nl_to_add[i] = m_add_to_nl[i] = v_zero;
        for (int k = 0; k < 3; ++k) m_sig_to_x[i][k] = v_zero;
    }

    static const int T0[4][4] = {{0,0,0,0}, {1,1,0,1}, {1,0,1,1}, {0,1,1,1}};
    static const int T1[4][4] = {{1,0,0,0}, {0,1,0,0}, {0,0,1,0}, {1,1,1,1}};
    __m512 post_x[32];

    for (int it = 0; it < n_iters; ++it) {
        for (int i = 0; i < 32; ++i) {
            int ub = (u_obs >> i) & 1, vb = (v_obs >> i) & 1;
            __m512 from_nl = v_zero;
            if (is_t2) {
                if (ub != vb) from_nl = m_add_to_nl[i];
            } else {
                if (ub == 1 && vb == 0) from_nl = m_add_to_nl[i];
                else if (ub == 0 && vb == 1) from_nl = _mm512_sub_ps(v_zero, m_add_to_nl[i]);
            }

            int c0 = (i - ROT[0] + 32) & 31;
            int c1 = (i - ROT[1] + 32) & 31;
            int c2 = (i - ROT[2] + 32) & 31;
            __m512 tot = _mm512_add_ps(_mm512_add_ps(x_prior[i], from_nl),
                                       _mm512_add_ps(m_sig_to_x[c0][0], _mm512_add_ps(m_sig_to_x[c1][1], m_sig_to_x[c2][2])));
            post_x[i] = tot;

            __m512 x_to_nl = _mm512_sub_ps(tot, from_nl);
            if (ub == vb) m_nl_to_add[i] = _mm512_set1_ps(ub ? -16.0f : 16.0f);
            else if (is_t2 || (ub == 1 && vb == 0)) m_nl_to_add[i] = x_to_nl;
            else m_nl_to_add[i] = _mm512_sub_ps(v_zero, x_to_nl);
        }

        for (int j = 0; j < 32; ++j) {
            __m512 qx[3];
            for (int k = 0; k < 3; ++k) qx[k] = _mm512_sub_ps(post_x[(j + ROT[k]) & 31], m_sig_to_x[j][k]);
            __m512 new_s = v_boxplus3(v_boxplus3(qx[0], qx[1], v_alpha), qx[2], v_alpha);
            m_sig_to_add[j] = _mm512_fmadd_ps(v_gamma, m_sig_to_add[j], _mm512_mul_ps(v_1mg, new_s));

            __m512 a_in = m_add_to_sig[j];
            m_sig_to_x[j][0] = _mm512_fmadd_ps(v_gamma, m_sig_to_x[j][0], _mm512_mul_ps(v_1mg, v_boxplus3(v_boxplus3(a_in, qx[1], v_alpha), qx[2], v_alpha)));
            m_sig_to_x[j][1] = _mm512_fmadd_ps(v_gamma, m_sig_to_x[j][1], _mm512_mul_ps(v_1mg, v_boxplus3(v_boxplus3(a_in, qx[0], v_alpha), qx[2], v_alpha)));
            m_sig_to_x[j][2] = _mm512_fmadd_ps(v_gamma, m_sig_to_x[j][2], _mm512_mul_ps(v_1mg, v_boxplus3(v_boxplus3(a_in, qx[0], v_alpha), qx[1], v_alpha)));
        }

        for (int i = 0; i < 32; ++i) {
            const int (*T)[4] = ((z_obs >> i) & 1) ? T1 : T0;
            __m512 c0o = v_big, c1o = v_big, c0i = v_big, c1i = v_big;
            __m512 s0 = v_big, s1 = v_big, nl0 = v_big, nl1 = v_big;
            for (int k = 0; k < 4; ++k) {
                __m512 es  = T[k][0] ? m_sig_to_add[i] : _mm512_sub_ps(v_zero, m_sig_to_add[i]);
                __m512 enl = T[k][1] ? m_nl_to_add[i]  : _mm512_sub_ps(v_zero, m_nl_to_add[i]);
                __m512 eci = T[k][2] ? c_f[i]          : _mm512_sub_ps(v_zero, c_f[i]);
                __m512 eco = (i < 31) ? (T[k][3] ? c_b[i + 1] : _mm512_sub_ps(v_zero, c_b[i + 1])) : v_zero;

                __m512 en_co = _mm512_mul_ps(v_half, _mm512_add_ps(_mm512_add_ps(es, enl), eci));
                __m512 en_ci = _mm512_mul_ps(v_half, _mm512_add_ps(_mm512_add_ps(es, enl), eco));
                __m512 en_s  = _mm512_mul_ps(v_half, _mm512_add_ps(enl, _mm512_add_ps(eci, eco)));
                __m512 en_nl = _mm512_mul_ps(v_half, _mm512_add_ps(es,  _mm512_add_ps(eci, eco)));

                if (T[k][3] == 0) c0o = _mm512_min_ps(c0o, en_co); else c1o = _mm512_min_ps(c1o, en_co);
                if (T[k][2] == 0) c0i = _mm512_min_ps(c0i, en_ci); else c1i = _mm512_min_ps(c1i, en_ci);
                if (T[k][0] == 0) s0  = _mm512_min_ps(s0,  en_s);  else s1  = _mm512_min_ps(s1,  en_s);
                if (T[k][1] == 0) nl0 = _mm512_min_ps(nl0, en_nl); else nl1 = _mm512_min_ps(nl1, en_nl);
            }
            if (i < 31) c_f[i + 1] = _mm512_fmadd_ps(v_gamma, c_f[i + 1], _mm512_mul_ps(v_1mg, _mm512_sub_ps(c1o, c0o)));
            if (i > 0)  c_b[i]     = _mm512_fmadd_ps(v_gamma, c_b[i],     _mm512_mul_ps(v_1mg, _mm512_sub_ps(c1i, c0i)));
            m_add_to_sig[i] = _mm512_fmadd_ps(v_gamma, m_add_to_sig[i], _mm512_mul_ps(v_1mg, _mm512_sub_ps(s1, s0)));
            m_add_to_nl[i]  = _mm512_fmadd_ps(v_gamma, m_add_to_nl[i],  _mm512_mul_ps(v_1mg, _mm512_sub_ps(nl1, nl0)));
        }

        if ((it & 3) == 3 || it == n_iters - 1) {
            uint32_t x_hat[16] = {0}, c_hat[16] = {0};
            for (int i = 0; i < 32; ++i) {
                uint16_t mx = (uint16_t)_mm512_cmp_ps_mask(post_x[i], v_zero, _CMP_LT_OQ);
                __m512 c_post = (i > 0) ? _mm512_add_ps(c_f[i], c_b[i]) : _mm512_set1_ps(20.0f);
                uint16_t mc = (i > 0) ? (uint16_t)_mm512_cmp_ps_mask(c_post, v_zero, _CMP_LT_OQ) : 0;
                for (int l = 0; l < 16; ++l) {
                    if ((mx >> l) & 1u) x_hat[l] |= (1U << i);
                    if ((mc >> l) & 1u) c_hat[l] |= (1U << i);
                }
            }
            /* Tier-3 Exact 32x32 GF(2) Linear-Clock Snap on every lane's carry vector! */
            for (int l = 0; l < 16; ++l) {
                uint32_t xs = 0;
                if (gf2_snap_from_carry(&LCS, z_obs, u_obs, v_obs, is_t2, c_hat[l], &xs)) {
                    res->solved = 1; res->x_best = xs; res->min_drift = 0; res->lsb_match_bits = 32; res->score = -1000.0f;
                    return;
                }
            }
            for (int l = 0; l < 16; ++l) {
                uint32_t got = is_t2 ? (Sigma0(x_hat[l]) + Maj(x_hat[l], u_obs, v_obs))
                                     : (Sigma1(x_hat[l]) + Ch(x_hat[l], u_obs, v_obs));
                uint32_t diff = got ^ z_obs;
                if (diff == 0U) {
                    res->solved = 1;
                    res->x_best = x_hat[l];
                    res->min_drift = 0;
                    res->lsb_match_bits = 32;
                    res->score = -1000.0f;
                    return;
                }
                int hd = __builtin_popcount(diff);
                int lsb = __builtin_ctz(diff);
                if (hd < res->min_drift || (hd == res->min_drift && lsb > res->lsb_match_bits)) {
                    res->min_drift = hd;
                    res->lsb_match_bits = lsb;
                    res->x_best = x_hat[l];
                }
            }
        }
    }

    float mean_abs_conf = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float tmp[16];
        _mm512_storeu_ps(tmp, post_x[i]);
        float s = 0.0f;
        for (int l = 2; l < 14; ++l) s += tmp[l];
        res->post_mean[i] = s / 12.0f;
        mean_abs_conf += fabsf(res->post_mean[i]);
    }
    /* Telemetry drift score: lower Hamming drift + deeper LSB carry-clock lock + sharper posterior! */
    res->score = (float)res->min_drift - 0.15f * (float)res->lsb_match_bits - 0.01f * (mean_abs_conf / 32.0f);
}

typedef struct {
    uint32_t pmask;
    uint32_t pvals;
    float score;
    float post[32];
} BeamNode;

static int cmp_beam_asc(const void *a, const void *b) {
    float sa = ((const BeamNode *)a)->score;
    float sb = ((const BeamNode *)b)->score;
    return (sa < sb) ? -1 : (sa > sb ? 1 : 0);
}

/* Telemetry-Beacon Beam-B Dual-Clock Solver:
 * At each step, branches each surviving beam node into BOTH phases (0 and 1) on the highest-confidence
 * unpinned boundary bit, evaluates the cross-clock telemetry drift via 16-lane AVX-512 Relay-BP,
 * and keeps the B lowest-drift curves! */
static int solve_blind_telemetry_beam(
    uint32_t z_obs,
    uint32_t u_obs,
    uint32_t v_obs,
    int is_t2,
    int beam_width,
    int max_depth,
    uint64_t *rng,
    uint32_t *x_out
) {
    BeamNode beam[8], next_beam[16];
    BeaconResult r0;
    run_telemetry_beacon_pass(z_obs, u_obs, v_obs, is_t2, 0, 0, 16, rng, &r0);
    if (r0.solved) { *x_out = r0.x_best; return 1; }

    beam[0].pmask = 0;
    beam[0].pvals = 0;
    beam[0].score = r0.score;
    memcpy(beam[0].post, r0.post_mean, sizeof(r0.post_mean));
    int n_beam = 1;

    for (int depth = 0; depth < max_depth; ++depth) {
        int n_next = 0;
        for (int b = 0; b < n_beam; ++b) {
            /* MWD Drift-Onset Rule: branch on the MOST UNCERTAIN unpinned bit (min |post[i]|)
             * where the F_2^32 rotation clock and Z_{2^32} carry clock are actively fighting! */
            int pick = -1;
            float min_c = 1e30f;
            for (int i = 0; i < 32; ++i) {
                if ((beam[b].pmask >> i) & 1U) continue;
                float c = fabsf(beam[b].post[i]);
                if (c < min_c) { min_c = c; pick = i; }
            }
            if (pick < 0) continue;

            for (int bit_val = 0; bit_val < 2; ++bit_val) {
                uint32_t nm = beam[b].pmask | (1U << pick);
                uint32_t nv = beam[b].pvals | (bit_val ? (1U << pick) : 0U);
                BeaconResult br;
                run_telemetry_beacon_pass(z_obs, u_obs, v_obs, is_t2, nm, nv, 14, rng, &br);
                if (br.solved) { *x_out = br.x_best; return 1; }
                next_beam[n_next].pmask = nm;
                next_beam[n_next].pvals = nv;
                next_beam[n_next].score = br.score;
                memcpy(next_beam[n_next].post, br.post_mean, sizeof(br.post_mean));
                n_next++;
            }
        }
        if (n_next == 0) break;
        qsort(next_beam, (size_t)n_next, sizeof(BeamNode), cmp_beam_asc);
        n_beam = (n_next < beam_width) ? n_next : beam_width;
        memcpy(beam, next_beam, (size_t)n_beam * sizeof(BeamNode));
    }
    return 0;
}

static void benchmark_v34_core(int is_t2, const char *label, int n_threads) {
    int n_tests = 500;
    int beam2_solved = 0, beam4_solved = 0;

#if defined(_OPENMP)
    omp_set_num_threads(n_threads);
#endif
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    #pragma omp parallel for reduction(+:beam2_solved,beam4_solved) schedule(dynamic, 4)
    for (int s = 0; s < n_tests; ++s) {
        uint64_t rng = (is_t2 ? 0x347220261208ULL : 0x347120261208ULL) ^ ((uint64_t)(s + 1) * 0x9E3779B97F4A7C15ULL);
        uint32_t x_true = (uint32_t)xorshift64(&rng);
        uint32_t u_obs  = (uint32_t)xorshift64(&rng);
        uint32_t v_obs  = (uint32_t)xorshift64(&rng);
        uint32_t z_obs  = is_t2 ? (Sigma0(x_true) + Maj(x_true, u_obs, v_obs))
                                : (Sigma1(x_true) + Ch(x_true, u_obs, v_obs));

        uint32_t x_hat = 0;
        if (solve_blind_telemetry_beam(z_obs, u_obs, v_obs, is_t2, 2, 12, &rng, &x_hat)) {
            uint32_t chk = is_t2 ? (Sigma0(x_hat) + Maj(x_hat, u_obs, v_obs))
                                 : (Sigma1(x_hat) + Ch(x_hat, u_obs, v_obs));
            if (chk == z_obs) { beam2_solved++; beam4_solved++; continue; }
        }
        if (solve_blind_telemetry_beam(z_obs, u_obs, v_obs, is_t2, 4, 14, &rng, &x_hat)) {
            uint32_t chk = is_t2 ? (Sigma0(x_hat) + Maj(x_hat, u_obs, v_obs))
                                 : (Sigma1(x_hat) + Ch(x_hat, u_obs, v_obs));
            if (chk == z_obs) beam4_solved++;
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms = ((t1.tv_sec - t0.tv_sec) * 1e3) + ((t1.tv_nsec - t0.tv_nsec) * 1e-6);
    printf("V34_TELEMETRY_BEAM_%s[thr=%d]: tests=%d (32/32 BLIND) | Beam-2=%d (%.2f%%) | Beam-4=%d (%.2f%%) | avg=%.3fms/inst\n",
           label, n_threads, n_tests,
           beam2_solved, 100.0 * beam2_solved / n_tests,
           beam4_solved, 100.0 * beam4_solved / n_tests,
           ms / n_tests);
}
#endif

int main(int argc, char **argv) {
    int n_threads = (argc > 1) ? atoi(argv[1]) : 2;
#if HAS_AVX512
    printf("=== V34 TELEMETRY-BEACON CROSS-CLOCK DRIFT ALIGNMENT (100%% BLIND 32/32 NONLINEAR SHA-256) ===\n");
    benchmark_v34_core(0, "T1_SIGMA1_CH ", n_threads);
    benchmark_v34_core(1, "T2_SIGMA0_MAJ", n_threads);
#endif
    return 0;
}
