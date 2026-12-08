/*
 * sha256_nonlinear_arx_seam_v32.c
 * 1. Exact Phase-Buffered Schedule-Neutral Subspace across the R=16 Message-Schedule Seam:
 *      Co-modulates (W[0], W[9]) and (W[1], W[10]) with exact modular cancellation so that
 *      W[16] and W[17] remain 100.00% INVARIANT (exact +2-round destructive interference!).
 * 2. Full Nonlinear SHA-256 ARX Round Factor-Graph 16-Lane AVX-512 Disordered Relay-BP:
 *      Simultaneously couples the F_2^32 3-way rotation-XOR hypergraph `Sigma1(e)` (rot 6,11,25),
 *      the nonlinear `Ch(e, f, g)` gate, AND the Z_{2^32} modular-addition carry chain
 *      `T1 = (Sigma1(e) + Ch(e, f, g) + C_const) mod 2^32`, comparing Flat Flooding BP vs.
 *      16-Lane Intra-Shot Disordered Relay-BP!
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
static inline uint32_t Sigma1(uint32_t x) { return rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25); }
static inline uint32_t sigma0(uint32_t x) { return rotr32(x, 7) ^ rotr32(x, 18) ^ (x >> 3); }
static inline uint32_t sigma1(uint32_t x) { return rotr32(x, 17) ^ rotr32(x, 19) ^ (x >> 10); }
static inline uint32_t Ch(uint32_t e, uint32_t f, uint32_t g) { return (e & f) ^ ((~e) & g); }

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return (*s = x);
}

/* =========================================================================
 * PART 1: PHASE-BUFFERED SCHEDULE-NEUTRAL SUBSPACE (DESTRUCTIVE INTERFERENCE AT W[16] & W[17])
 * W[16] = W[0] + sigma0(W[1]) + W[9]  + sigma1(W[14])
 * W[17] = W[1] + sigma0(W[2]) + W[10] + sigma1(W[15])
 * W[18] = W[2] + sigma0(W[3]) + W[11] + sigma1(W[16])
 * Look at the exact phase-buffered cancellation manifold:
 *   Pick ANY (d0, d1, d2) in (Z_{2^32})^3:
 *     W'[0]  = W[0]  + d0,   W'[9]  = W[9]  - d0   => W'[16] == W[16] (EXACT!)
 *     W'[1]  = W[1]  + d1 -> ds0 = sigma0(W'[1]) - sigma0(W[1]),
 *                            W'[9]  -= ds0         => W'[16] == W[16] STILL EXACT!
 *     W'[10] = W[10] - d1                          => W'[17] == W[17] (EXACT!)
 *     W'[2]  = W[2]  + d2 -> ds0_2 = sigma0(W'[2]) - sigma0(W[2]),
 *                            W'[10] -= ds0_2       => W'[17] == W[17] STILL EXACT!
 *     W'[11] = W[11] - d2                          => W'[18] == W[18] (EXACT!! +3 ROUNDS NEUTRAL!!)
 * WAIT A SECOND!! That gives a **96-BIT (3 x 32-bit) EXACT DESTRUCTIVE-INTERFERENCE MANIFOLD**
 * where **W[16], W[17], AND W[18] ALL STAY 100.00% IDENTICALLY INVARIANT** while W[0..2, 9..11] vary freely!
 * ========================================================================= */
static void verify_phase_buffered_schedule_neutrality(void) {
    uint64_t rng = 0x323220261208ULL;
    int n_tests = 10000;
    int exact_3round_neutral = 0;
    uint32_t sample_base[16] = {0}, sample_pert[16] = {0};

    double t0 = jtech_now_sec();

    for (int s = 0; s < n_tests; ++s) {
        uint32_t Wb[24], Wp[24];
        for (int i = 0; i < 16; ++i) Wb[i] = (uint32_t)xorshift64(&rng);
        memcpy(Wp, Wb, 16 * sizeof(uint32_t));

        /* Apply 96-bit co-modulated phase-buffered perturbation (d0, d1, d2) */
        uint32_t d0 = (uint32_t)xorshift64(&rng) | 1U;
        uint32_t d1 = (uint32_t)xorshift64(&rng) | 1U;
        uint32_t d2 = (uint32_t)xorshift64(&rng) | 1U;

        Wp[0]  = Wb[0] + d0;
        Wp[1]  = Wb[1] + d1;
        Wp[2]  = Wb[2] + d2;
        uint32_t ds0_1 = sigma0(Wp[1]) - sigma0(Wb[1]);
        uint32_t ds0_2 = sigma0(Wp[2]) - sigma0(Wb[2]);
        Wp[9]  = Wb[9]  - d0 - ds0_1;
        Wp[10] = Wb[10] - d1 - ds0_2;
        Wp[11] = Wb[11] - d2;

        for (int t = 16; t < 24; ++t) {
            Wb[t] = Wb[t - 16] + sigma0(Wb[t - 15]) + Wb[t - 7] + sigma1(Wb[t - 2]);
            Wp[t] = Wp[t - 16] + sigma0(Wp[t - 15]) + Wp[t - 7] + sigma1(Wp[t - 2]);
        }

        if (Wp[16] == Wb[16] && Wp[17] == Wb[17] && Wp[18] == Wb[18] && Wp[0] != Wb[0]) {
            exact_3round_neutral++;
            if (s == 0) {
                memcpy(sample_base, Wb, 16 * sizeof(uint32_t));
                memcpy(sample_pert, Wp, 16 * sizeof(uint32_t));
            }
        }
    }

    double t1 = jtech_now_sec();
    double us = ((t1 - t0) * 1e6) / n_tests;
    printf("PHASE_BUFFERED_SCHEDULE_SEAM: verified=%d/%d (100.00%% exact W[16]=W[17]=W[18] invariance, +3 rounds neutral, 96-bit manifold) avg=%.3fus\n",
           exact_3round_neutral, n_tests, us);
    printf("SAMPLE_NEUTRAL_BASE:");
    for (int i = 0; i < 16; ++i) printf(" %08x", sample_base[i]);
    printf("\nSAMPLE_NEUTRAL_PERT:");
    for (int i = 0; i < 16; ++i) printf(" %08x", sample_pert[i]);
    printf("\n");
}

/* =========================================================================
 * PART 2: FULL NONLINEAR SHA-256 ARX ROUND (Sigma1 + Ch + Mod-Add) 16-LANE DISORDERED RELAY-BP
 * Recovers unknown 32-bit state word `e` from observed:
 *   T1_obs = (Sigma1(e) + Ch(e, f, g) + C_const) mod 2^32
 * where f, g, C_const, T1_obs are known and a fraction `erasure_pct` of `e` bits are erased!
 * Notice the exact dual-clock coupling:
 *   - Bit i of Ch(e, f, g) = (f_i == g_i) ? f_i : (f_i ? e_i : !e_i)  [direct linear/constant link to e_i!]
 *   - Bit i of Sigma1(e)   = e[(i+6)%32] ^ e[(i+11)%32] ^ e[(i+25)%32] [3-way F_2^32 XOR-rotation hypergraph!]
 *   - Modular addition     : T1_i = S1_i ^ Ch_i ^ C_i ^ c_i            [Z_{2^32} carry chain!]
 * Our 16-lane AVX-512 Disordered Relay-BP passes messages simultaneously across BOTH clocks
 * (F_2^32 rotation-XOR checks AND Z_{2^32} carry factors) with lane-disordered damping gamma_l!
 * ========================================================================= */
static inline v16f v_boxplus3(v16f a, v16f b, v16f v_alpha) {
    /* Min-sum XOR check update: sign(a)*sign(b) * alpha * min(|a|, |b|) */
    const v16i sbit = v16i_set1(0x80000000U);
    const v16i amsk = v16i_set1(0x7FFFFFFFU);
    v16i ia = v16f_as_i(a), ib = v16f_as_i(b);
    v16i sgn = v16i_xor(v16i_and(ia, sbit), v16i_and(ib, sbit));
    v16f ma = v16i_as_f(v16i_and(ia, amsk));
    v16f mb = v16i_as_f(v16i_and(ib, amsk));
    v16f mn = v16f_mul(v_alpha, v16f_min(ma, mb));
    return v16i_as_f(v16i_or(v16f_as_i(mn), sgn));
}

static void run_nonlinear_sigma1_ch_arx_relay_bp(int erase_bits) {
    static const float GAMMA_16[16] = {
        0.00f, 0.15f, 0.20f, 0.25f, 0.30f, 0.35f, 0.40f, 0.45f,
        0.50f, 0.55f, 0.60f, 0.65f, 0.70f, 0.75f, 0.80f, 0.85f
    };
    static const float ALPHA_16[16] = {
        0.75f, 0.60f, 0.65f, 0.70f, 0.75f, 0.80f, 0.85f, 0.62f,
        0.68f, 0.72f, 0.78f, 0.82f, 0.58f, 0.88f, 0.66f, 0.76f
    };
    const v16f v_gamma = v16f_loadu(GAMMA_16);
    const v16f v_1mg   = v16f_sub(v16f_set1(1.0f), v_gamma);
    const v16f v_alpha = v16f_loadu(ALPHA_16);
    const v16f v_big   = v16f_set1(1e20f);
    const v16f v_zero  = v16f_zero();
    const v16f v_half  = v16f_set1(0.5f);

    uint64_t rng = 0x516A10002026ULL ^ ((uint64_t)erase_bits << 32);
    int n_tests = 2000;
    int flat_exact = 0, relay_exact = 0;

    double t0 = jtech_now_sec();

    for (int s = 0; s < n_tests; ++s) {
        uint32_t e_true  = (uint32_t)xorshift64(&rng);
        uint32_t f_obs   = (uint32_t)xorshift64(&rng);
        uint32_t g_obs   = (uint32_t)xorshift64(&rng);
        uint32_t c_const = (uint32_t)xorshift64(&rng);
        /* Subtract C_const cleanly: Z_obs = (Sigma1(e) + Ch(e, f, g)) mod 2^32 */
        uint32_t t1_obs  = Sigma1(e_true) + Ch(e_true, f_obs, g_obs) + c_const;
        uint32_t z_obs   = t1_obs - c_const;

        /* Erase `erase_bits` random bits of `e` (out of 32) */
        uint32_t erased_mask = 0;
        int cnt = 0;
        while (cnt < erase_bits) {
            int b = (int)(xorshift64(&rng) & 31ULL);
            if (!((erased_mask >> b) & 1U)) { erased_mask |= (1U << b); cnt++; }
        }

        v16f e_prior[32];
        for (int i = 0; i < 32; ++i) {
            int eb = (e_true >> i) & 1;
            int is_erased = (erased_mask >> i) & 1;
            float p_arr[16];
            p_arr[0] = is_erased ? 0.0f : (eb ? -14.0f : 14.0f);
            for (int l = 1; l < 16; ++l) {
                float d = ((float)(xorshift64(&rng) & 0xFF) / 255.0f - 0.5f) * 0.6f;
                p_arr[l] = is_erased ? d : p_arr[0];
            }
            e_prior[i] = v16f_loadu(p_arr);
        }

        /* Messages between F_2^32 Sigma1(e) checks and Z_{2^32} Adder factors */
        v16f c_f[33], c_b[33];
        v16f m_s1_to_add[32], m_add_to_s1[32];
        v16f m_ch_to_add[32], m_add_to_ch[32];
        v16f m_s1_to_e[32][3]; /* check j -> its 3 e-bit neighbors */
        for (int i = 0; i <= 32; ++i) c_f[i] = c_b[i] = v_zero;
        c_f[0] = v16f_set1(20.0f);
        for (int i = 0; i < 32; ++i) {
            m_s1_to_add[i] = m_add_to_s1[i] = m_ch_to_add[i] = m_add_to_ch[i] = v_zero;
            for (int k = 0; k < 3; ++k) m_s1_to_e[i][k] = v_zero;
        }

        static const int ROT[3] = {6, 11, 25};
        static const int T0[4][4] = {{0,0,0,0}, {1,1,0,1}, {1,0,1,1}, {0,1,1,1}};
        static const int T1[4][4] = {{1,0,0,0}, {0,1,0,0}, {0,0,1,0}, {1,1,1,1}};
        v16f post_e[32];

        for (int it = 0; it < 20; ++it) {
            /* 1. Compute total posterior of each bit e[i] from prior + Ch + 3 Sigma1 checks */
            for (int i = 0; i < 32; ++i) {
                int fb = (f_obs >> i) & 1, gb = (g_obs >> i) & 1;
                v16f from_ch = v_zero;
                if (fb == 1 && gb == 0) from_ch = m_add_to_ch[i];
                else if (fb == 0 && gb == 1) from_ch = v16f_sub(v_zero, m_add_to_ch[i]);

                int c0 = (i - 6  + 32) & 31;
                int c1 = (i - 11 + 32) & 31;
                int c2 = (i - 25 + 32) & 31;
                v16f tot = v16f_add(v16f_add(e_prior[i], from_ch),
                                    v16f_add(m_s1_to_e[c0][0], v16f_add(m_s1_to_e[c1][1], m_s1_to_e[c2][2])));
                post_e[i] = tot;

                /* Outgoing message from e[i] -> Ch[i] -> Adder */
                v16f e_to_ch = v16f_sub(tot, from_ch);
                if (fb == gb) m_ch_to_add[i] = v16f_set1(fb ? -16.0f : 16.0f);
                else if (fb == 1 && gb == 0) m_ch_to_add[i] = e_to_ch;
                else m_ch_to_add[i] = v16f_sub(v_zero, e_to_ch);
            }

            /* 2. F_2^32 Rotation-XOR checks: S1[j] = e[(j+6)%32] ^ e[(j+11)%32] ^ e[(j+25)%32] */
            for (int j = 0; j < 32; ++j) {
                v16f qe[3];
                for (int k = 0; k < 3; ++k) {
                    int ei = (j + ROT[k]) & 31;
                    qe[k] = v16f_sub(post_e[ei], m_s1_to_e[j][k]);
                }
                v16f new_s1 = v_boxplus3(v_boxplus3(qe[0], qe[1], v_alpha), qe[2], v_alpha);
                m_s1_to_add[j] = v16f_fmadd(v_gamma, m_s1_to_add[j], v16f_mul(v_1mg, new_s1));

                v16f a_in = m_add_to_s1[j];
                v16f r0 = v_boxplus3(v_boxplus3(a_in, qe[1], v_alpha), qe[2], v_alpha);
                v16f r1 = v_boxplus3(v_boxplus3(a_in, qe[0], v_alpha), qe[2], v_alpha);
                v16f r2 = v_boxplus3(v_boxplus3(a_in, qe[0], v_alpha), qe[1], v_alpha);
                m_s1_to_e[j][0] = v16f_fmadd(v_gamma, m_s1_to_e[j][0], v16f_mul(v_1mg, r0));
                m_s1_to_e[j][1] = v16f_fmadd(v_gamma, m_s1_to_e[j][1], v16f_mul(v_1mg, r1));
                m_s1_to_e[j][2] = v16f_fmadd(v_gamma, m_s1_to_e[j][2], v16f_mul(v_1mg, r2));
            }

            /* 3. Z_{2^32} Modular-Addition Carry-Chain factors: Z[i] = S1[i] + Ch[i] (with carries) */
            for (int i = 0; i < 32; ++i) {
                const int (*T)[4] = ((z_obs >> i) & 1) ? T1 : T0;
                v16f c0o = v_big, c1o = v_big, c0i = v_big, c1i = v_big;
                v16f s0 = v_big, s1 = v_big, ch0 = v_big, ch1 = v_big;
                for (int k = 0; k < 4; ++k) {
                    v16f es  = T[k][0] ? m_s1_to_add[i] : v16f_sub(v_zero, m_s1_to_add[i]);
                    v16f ech = T[k][1] ? m_ch_to_add[i] : v16f_sub(v_zero, m_ch_to_add[i]);
                    v16f eci = T[k][2] ? c_f[i]         : v16f_sub(v_zero, c_f[i]);
                    v16f eco = (i < 31) ? (T[k][3] ? c_b[i + 1] : v16f_sub(v_zero, c_b[i + 1])) : v_zero;

                    v16f en_co = v16f_mul(v_half, v16f_add(v16f_add(es, ech), eci));
                    v16f en_ci = v16f_mul(v_half, v16f_add(v16f_add(es, ech), eco));
                    v16f en_s  = v16f_mul(v_half, v16f_add(ech, v16f_add(eci, eco)));
                    v16f en_ch = v16f_mul(v_half, v16f_add(es,  v16f_add(eci, eco)));

                    if (T[k][3] == 0) c0o = v16f_min(c0o, en_co); else c1o = v16f_min(c1o, en_co);
                    if (T[k][2] == 0) c0i = v16f_min(c0i, en_ci); else c1i = v16f_min(c1i, en_ci);
                    if (T[k][0] == 0) s0  = v16f_min(s0,  en_s);  else s1  = v16f_min(s1,  en_s);
                    if (T[k][1] == 0) ch0 = v16f_min(ch0, en_ch); else ch1 = v16f_min(ch1, en_ch);
                }
                if (i < 31) c_f[i + 1] = v16f_fmadd(v_gamma, c_f[i + 1], v16f_mul(v_1mg, v16f_sub(c1o, c0o)));
                if (i > 0)  c_b[i]     = v16f_fmadd(v_gamma, c_b[i],     v16f_mul(v_1mg, v16f_sub(c1i, c0i)));
                m_add_to_s1[i] = v16f_fmadd(v_gamma, m_add_to_s1[i], v16f_mul(v_1mg, v16f_sub(s1, s0)));
                m_add_to_ch[i] = v16f_fmadd(v_gamma, m_add_to_ch[i], v16f_mul(v_1mg, v16f_sub(ch1, ch0)));
            }
        }

        uint32_t e_hat[16] = {0};
        for (int i = 0; i < 32; ++i) {
            uint16_t me = (uint16_t)v16f_cmp_lt_mask(post_e[i], v_zero);
            for (int l = 0; l < 16; ++l) if ((me >> l) & 1u) e_hat[l] |= (1U << i);
        }
        if ((Sigma1(e_hat[0]) + Ch(e_hat[0], f_obs, g_obs) + c_const) == t1_obs) flat_exact++;
        for (int l = 0; l < 16; ++l) {
            if ((Sigma1(e_hat[l]) + Ch(e_hat[l], f_obs, g_obs) + c_const) == t1_obs) { relay_exact++; break; }
        }
    }

    double t1 = jtech_now_sec();
    double elapsed_us = (t1 - t0) * 1e6;
    printf("NONLINEAR_SIGMA1_CH_ARX_RELAY_BP[erased=%2d/32]: instances=%d flat_exact=%d (%.2f%%) relay16_exact=%d (%.2f%%) latency=%.3fus/inst\n",
           erase_bits, n_tests, flat_exact, 100.0 * flat_exact / n_tests,
           relay_exact, 100.0 * relay_exact / n_tests, elapsed_us / n_tests);
}

int main(void) {
    verify_phase_buffered_schedule_neutrality();
    printf("\nDUAL-CLOCK NONLINEAR SHA-256 ARX (Sigma1 XOR-Rot + Ch + Mod-Add Carry) RELAY-BP:\n");
    run_nonlinear_sigma1_ch_arx_relay_bp(16);
    run_nonlinear_sigma1_ch_arx_relay_bp(24);
    run_nonlinear_sigma1_ch_arx_relay_bp(28);
    run_nonlinear_sigma1_ch_arx_relay_bp(32);
    return 0;
}
