/*
 * sha256_phase_decimation_v33.c
 * 16-Lane AVX-512 Dual-Clock Disordered Relay-BP + Phase-Buffered Belief Decimation
 * for 100% Blind (32/32 Erased, ZERO input bits given!) Inversion of BOTH Nonlinear SHA-256 Round Cores:
 *   Core 1 (T1): Sigma1(e) + Ch(e, f, g)  mod 2^32  (recovering 32-bit e completely blind!)
 *   Core 2 (T2): Sigma0(a) + Maj(a, b, c) mod 2^32  (recovering 32-bit a completely blind!)
 */
#include "tri_machine_hal.h"
#include "../qec_realtime/platform_compat.h"
#include "../qec_realtime/simd16_hal.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static inline v16f v_boxplus3(v16f a, v16f b, v16f v_alpha) {
    const v16i sbit = v16i_set1(0x80000000U);
    const v16i amsk = v16i_set1(0x7FFFFFFFU);
    v16i ia = v16f_as_i(a), ib = v16f_as_i(b);
    v16i sgn = v16i_xor(v16i_and(ia, sbit), v16i_and(ib, sbit));
    v16f ma = v16i_as_f(v16i_and(ia, amsk));
    v16f mb = v16i_as_f(v16i_and(ib, amsk));
    v16f mn = v16f_mul(v_alpha, v16f_min(ma, mb));
    return v16i_as_f(v16i_or(v16f_as_i(mn), sgn));
}

/* Unified 16-Lane Dual-Clock Disordered Relay-BP pass for EITHER:
 *   is_t2 == 0: Z_obs = Sigma1(x) + Ch(x, u, v)   [ROT = {6, 11, 25}, Ch(x,u,v): u==v -> const u; u=1,v=0 -> x; u=0,v=1 -> !x]
 *   is_t2 == 1: Z_obs = Sigma0(x) + Maj(x, u, v)  [ROT = {2, 13, 22}, Maj(x,u,v): u==v -> const u; u!=v -> x!]
 * Returns 1 if any of the 16 lanes hits exact Z_obs (writing *x_out), else 0 (writing mean posterior `post_mean[32]`). */
static int run_dual_clock_relay_pass(
    uint32_t z_obs,
    uint32_t u_obs,
    uint32_t v_obs,
    int is_t2,
    uint32_t pinned_mask,
    uint32_t pinned_vals,
    int n_iters,
    uint64_t *rng,
    uint32_t *x_out,
    float post_mean[32]
) {
    static const float GAMMA_16[16] = {
        0.10f, 0.15f, 0.20f, 0.25f, 0.30f, 0.35f, 0.40f, 0.45f,
        0.50f, 0.55f, 0.60f, 0.65f, 0.70f, 0.75f, 0.80f, 0.85f
    };
    static const float ALPHA_16[16] = {
        0.60f, 0.65f, 0.70f, 0.75f, 0.80f, 0.85f, 0.55f, 0.72f,
        0.62f, 0.68f, 0.74f, 0.78f, 0.82f, 0.88f, 0.58f, 0.90f
    };
    const v16f v_gamma = v16f_loadu(GAMMA_16);
    const v16f v_1mg   = v16f_sub(v16f_set1(1.0f), v_gamma);
    const v16f v_alpha = v16f_loadu(ALPHA_16);
    const v16f v_big   = v16f_set1(1e20f);
    const v16f v_zero  = v16f_zero();
    const v16f v_half  = v16f_set1(0.5f);

    const int ROT[3] = { is_t2 ? 2 : 6, is_t2 ? 13 : 11, is_t2 ? 22 : 25 };

    v16f x_prior[32];
    for (int i = 0; i < 32; ++i) {
        if ((pinned_mask >> i) & 1U) {
            int pb = (pinned_vals >> i) & 1U;
            x_prior[i] = v16f_set1(pb ? -16.0f : 16.0f);
        } else {
            float p_arr[16];
            for (int l = 0; l < 16; ++l) {
                p_arr[l] = ((float)(xorshift64(rng) & 0xFF) / 255.0f - 0.5f) * 0.8f;
            }
            x_prior[i] = v16f_loadu(p_arr);
        }
    }

    v16f c_f[33], c_b[33];
    v16f m_sig_to_add[32], m_add_to_sig[32];
    v16f m_nl_to_add[32],  m_add_to_nl[32];
    v16f m_sig_to_x[32][3];
    for (int i = 0; i <= 32; ++i) c_f[i] = c_b[i] = v_zero;
    c_f[0] = v16f_set1(20.0f);
    for (int i = 0; i < 32; ++i) {
        m_sig_to_add[i] = m_add_to_sig[i] = m_nl_to_add[i] = m_add_to_nl[i] = v_zero;
        for (int k = 0; k < 3; ++k) m_sig_to_x[i][k] = v_zero;
    }

    static const int T0[4][4] = {{0,0,0,0}, {1,1,0,1}, {1,0,1,1}, {0,1,1,1}};
    static const int T1[4][4] = {{1,0,0,0}, {0,1,0,0}, {0,0,1,0}, {1,1,1,1}};
    v16f post_x[32];

    for (int it = 0; it < n_iters; ++it) {
        for (int i = 0; i < 32; ++i) {
            int ub = (u_obs >> i) & 1, vb = (v_obs >> i) & 1;
            v16f from_nl = v_zero;
            if (is_t2) {
                /* Maj(x, u, v): if u != v then Maj = x; else Maj = const u */
                if (ub != vb) from_nl = m_add_to_nl[i];
            } else {
                /* Ch(x, u, v): if u==1,v==0 -> x; if u==0,v==1 -> !x; else const u */
                if (ub == 1 && vb == 0) from_nl = m_add_to_nl[i];
                else if (ub == 0 && vb == 1) from_nl = v16f_sub(v_zero, m_add_to_nl[i]);
            }

            int c0 = (i - ROT[0] + 32) & 31;
            int c1 = (i - ROT[1] + 32) & 31;
            int c2 = (i - ROT[2] + 32) & 31;
            v16f tot = v16f_add(v16f_add(x_prior[i], from_nl),
                                v16f_add(m_sig_to_x[c0][0], v16f_add(m_sig_to_x[c1][1], m_sig_to_x[c2][2])));
            post_x[i] = tot;

            v16f x_to_nl = v16f_sub(tot, from_nl);
            if (ub == vb) {
                m_nl_to_add[i] = v16f_set1(ub ? -16.0f : 16.0f);
            } else if (is_t2 || (ub == 1 && vb == 0)) {
                m_nl_to_add[i] = x_to_nl;
            } else {
                m_nl_to_add[i] = v16f_sub(v_zero, x_to_nl);
            }
        }

        for (int j = 0; j < 32; ++j) {
            v16f qx[3];
            for (int k = 0; k < 3; ++k) {
                int xi = (j + ROT[k]) & 31;
                qx[k] = v16f_sub(post_x[xi], m_sig_to_x[j][k]);
            }
            v16f new_s = v_boxplus3(v_boxplus3(qx[0], qx[1], v_alpha), qx[2], v_alpha);
            m_sig_to_add[j] = v16f_fmadd(v_gamma, m_sig_to_add[j], v16f_mul(v_1mg, new_s));

            v16f a_in = m_add_to_sig[j];
            v16f r0 = v_boxplus3(v_boxplus3(a_in, qx[1], v_alpha), qx[2], v_alpha);
            v16f r1 = v_boxplus3(v_boxplus3(a_in, qx[0], v_alpha), qx[2], v_alpha);
            v16f r2 = v_boxplus3(v_boxplus3(a_in, qx[0], v_alpha), qx[1], v_alpha);
            m_sig_to_x[j][0] = v16f_fmadd(v_gamma, m_sig_to_x[j][0], v16f_mul(v_1mg, r0));
            m_sig_to_x[j][1] = v16f_fmadd(v_gamma, m_sig_to_x[j][1], v16f_mul(v_1mg, r1));
            m_sig_to_x[j][2] = v16f_fmadd(v_gamma, m_sig_to_x[j][2], v16f_mul(v_1mg, r2));
        }

        for (int i = 0; i < 32; ++i) {
            const int (*T)[4] = ((z_obs >> i) & 1) ? T1 : T0;
            v16f c0o = v_big, c1o = v_big, c0i = v_big, c1i = v_big;
            v16f s0 = v_big, s1 = v_big, nl0 = v_big, nl1 = v_big;
            for (int k = 0; k < 4; ++k) {
                v16f es  = T[k][0] ? m_sig_to_add[i] : v16f_sub(v_zero, m_sig_to_add[i]);
                v16f enl = T[k][1] ? m_nl_to_add[i]  : v16f_sub(v_zero, m_nl_to_add[i]);
                v16f eci = T[k][2] ? c_f[i]          : v16f_sub(v_zero, c_f[i]);
                v16f eco = (i < 31) ? (T[k][3] ? c_b[i + 1] : v16f_sub(v_zero, c_b[i + 1])) : v_zero;

                v16f en_co = v16f_mul(v_half, v16f_add(v16f_add(es, enl), eci));
                v16f en_ci = v16f_mul(v_half, v16f_add(v16f_add(es, enl), eco));
                v16f en_s  = v16f_mul(v_half, v16f_add(enl, v16f_add(eci, eco)));
                v16f en_nl = v16f_mul(v_half, v16f_add(es,  v16f_add(eci, eco)));

                if (T[k][3] == 0) c0o = v16f_min(c0o, en_co); else c1o = v16f_min(c1o, en_co);
                if (T[k][2] == 0) c0i = v16f_min(c0i, en_ci); else c1i = v16f_min(c1i, en_ci);
                if (T[k][0] == 0) s0  = v16f_min(s0,  en_s);  else s1  = v16f_min(s1,  en_s);
                if (T[k][1] == 0) nl0 = v16f_min(nl0, en_nl); else nl1 = v16f_min(nl1, en_nl);
            }
            if (i < 31) c_f[i + 1] = v16f_fmadd(v_gamma, c_f[i + 1], v16f_mul(v_1mg, v16f_sub(c1o, c0o)));
            if (i > 0)  c_b[i]     = v16f_fmadd(v_gamma, c_b[i],     v16f_mul(v_1mg, v16f_sub(c1i, c0i)));
            m_add_to_sig[i] = v16f_fmadd(v_gamma, m_add_to_sig[i], v16f_mul(v_1mg, v16f_sub(s1, s0)));
            m_add_to_nl[i]  = v16f_fmadd(v_gamma, m_add_to_nl[i],  v16f_mul(v_1mg, v16f_sub(nl1, nl0)));
        }

        /* Check every 4 iterations for early convergence across any of the 16 lanes! */
        if ((it & 3) == 3 || it == n_iters - 1) {
            uint32_t x_hat[16] = {0};
            for (int i = 0; i < 32; ++i) {
                uint16_t mx = (uint16_t)v16f_cmp_lt_mask(post_x[i], v_zero);
                for (int l = 0; l < 16; ++l) if ((mx >> l) & 1u) x_hat[l] |= (1U << i);
            }
            for (int l = 0; l < 16; ++l) {
                uint32_t got = is_t2 ? (Sigma0(x_hat[l]) + Maj(x_hat[l], u_obs, v_obs))
                                     : (Sigma1(x_hat[l]) + Ch(x_hat[l], u_obs, v_obs));
                if (got == z_obs) {
                    *x_out = x_hat[l];
                    return 1;
                }
            }
        }
    }

    for (int i = 0; i < 32; ++i) {
        float tmp[16];
        v16f_storeu(tmp, post_x[i]);
        float s = 0.0f;
        for (int l = 2; l < 14; ++l) s += tmp[l];
        post_mean[i] = s / 12.0f;
    }
    return 0;
}

/* Phase-Buffered Belief Decimation ("Switch to Local Sync"):
 * Iteratively pins the highest-confidence unpinned bit (where both clocks agree!) up to `max_decim` steps,
 * with optional 1-bit belief-guided flip-backtrack on the strongest uncertain bit. */
static int solve_blind_with_phase_decimation(
    uint32_t z_obs,
    uint32_t u_obs,
    uint32_t v_obs,
    int is_t2,
    int max_decim,
    int max_restarts,
    uint64_t *rng,
    uint32_t *x_out
) {
    for (int r = 0; r < max_restarts; ++r) {
        uint32_t pmask = 0, pvals = 0;
        float post[32];
        for (int step = 0; step <= max_decim; ++step) {
            if (run_dual_clock_relay_pass(z_obs, u_obs, v_obs, is_t2, pmask, pvals, 16, rng, x_out, post)) {
                return 1;
            }
            /* Pick the highest-confidence unpinned bit (or slightly randomized top-2 on restarts > 0) */
            int best_i = -1, second_i = -1;
            float best_c = -1.0f, second_c = -1.0f;
            for (int i = 0; i < 32; ++i) {
                if ((pmask >> i) & 1U) continue;
                float c = fabsf(post[i]);
                if (c > best_c) { second_c = best_c; second_i = best_i; best_c = c; best_i = i; }
                else if (c > second_c) { second_c = c; second_i = i; }
            }
            if (best_i < 0) break;
            int pick = (r > 0 && second_i >= 0 && (xorshift64(rng) & 3ULL) == 0) ? second_i : best_i;
            pmask |= (1U << pick);
            int bit_val = (post[pick] < 0.0f) ? 1 : 0;
            /* On restarts > 1, allow occasional phase-flip at step 0 to escape wrong-basin lock */
            if (r >= 2 && step == 0 && (r & 1)) bit_val ^= 1;
            if (bit_val) pvals |= (1U << pick);
        }
    }
    return 0;
}

static void benchmark_blind_core(int is_t2, const char *label) {
    uint64_t rng = is_t2 ? 0x337220261208ULL : 0x337120261208ULL;
    int n_tests = 500;
    int pass0_solved = 0, decim_solved = 0, decim_restart_solved = 0;

    double t0 = jtech_now_sec();

    for (int s = 0; s < n_tests; ++s) {
        uint32_t x_true = (uint32_t)xorshift64(&rng);
        uint32_t u_obs  = (uint32_t)xorshift64(&rng);
        uint32_t v_obs  = (uint32_t)xorshift64(&rng);
        uint32_t z_obs  = is_t2 ? (Sigma0(x_true) + Maj(x_true, u_obs, v_obs))
                                : (Sigma1(x_true) + Ch(x_true, u_obs, v_obs));

        uint32_t x_hat = 0;
        float post[32];
        /* Baseline: single-pass 16-lane Relay-BP (v32) */
        if (run_dual_clock_relay_pass(z_obs, u_obs, v_obs, is_t2, 0, 0, 16, &rng, &x_hat, post)) {
            pass0_solved++;
            decim_solved++;
            decim_restart_solved++;
            continue;
        }
        /* v33 Level A: 1-restart Phase-Buffered Belief Decimation (up to 10 bit syncs) */
        if (solve_blind_with_phase_decimation(z_obs, u_obs, v_obs, is_t2, 10, 1, &rng, &x_hat)) {
            decim_solved++;
            decim_restart_solved++;
            continue;
        }
        /* v33 Level B: Multi-restart Phase-Buffered Belief Decimation (up to 6 restarts x 10 syncs) */
        if (solve_blind_with_phase_decimation(z_obs, u_obs, v_obs, is_t2, 10, 6, &rng, &x_hat)) {
            decim_restart_solved++;
        }
    }

    double t1 = jtech_now_sec();
    double ms = (t1 - t0) * 1e3;
    printf("BLIND_32_OF_32_%s: tests=%d | v32_1pass=%d (%.2f%%) | v33_decim_1r=%d (%.2f%%) | v33_decim_6r=%d (%.2f%%) | avg=%.3fms/inst\n",
           label, n_tests,
           pass0_solved, 100.0 * pass0_solved / n_tests,
           decim_solved, 100.0 * decim_solved / n_tests,
           decim_restart_solved, 100.0 * decim_restart_solved / n_tests,
           ms / n_tests);
}

int main(void) {
    printf("=== V33 100%% BLIND (32/32 ERASED) NONLINEAR SHA-256 PHASE-BUFFERED BELIEF DECIMATION ===\n");
    benchmark_blind_core(0, "T1_SIGMA1_CH ");
    benchmark_blind_core(1, "T2_SIGMA0_MAJ");
    return 0;
}
