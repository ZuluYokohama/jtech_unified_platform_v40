/*
 * gross_w6_tri_v46.c — Optimized Gross Code [[144, 12, 12]] W=6 Sliding-Window QEC Engine
 *   - Tier-1: Contiguous CSR 16-stream lockstep Min-Sum BP (FP32 default via simd16_hal.h,
 *             or native ARM64 float16x8_t clamped to [-60, +60] via -DJTECH_QEC_FP16=1)
 *   - Optional --prior-beta B soft-prior warm-start (s @ H^T check-adjacency modulation
 *     equivalent to Hexagon V73 NPU / CPU syndrome-projection prior, scored cleanly by llr0)
 *   - Tier-2: Arena-backed active-cluster 2-hop subgraph Disordered Relay-BP when sparse
 *             (n_trig <= 10 && n_ac <= 180) and DIRECT contiguous CSR fallback otherwise
 *             (eliminating v42's p=0.003 stack-frame & indirection regression!)
 *   - Tier-3: O(nnz) piv_owner[W6_M] GF(2) 3D OSD-0 + optional --osd-cs <lambda> (OSD-2
 *             combination sweep over lowest-LLR non-basis variables)
 */
#include "tri_machine_hal.h"
#include "platform_compat.h"
#include "simd16_hal.h"
#include "gross144_w6_rough_dem.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(JTECH_QEC_FP16) && (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define USE_QEC_FP16 1
typedef struct JTECH_ALIGN64 { float16x8_t h[2]; } v16f16;
#else
#define USE_QEC_FP16 0
#endif

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return (*s = x);
}

typedef struct {
    float llr;
    uint16_t idx;
} LlrIdx;

#if defined(_WIN32)
#define GROSS_W6_EXPORT __declspec(dllexport)
#else
#define GROSS_W6_EXPORT __attribute__((visibility("default")))
#endif

typedef struct {
    int32_t precision_fp16;
    int32_t r_stream;
    int32_t streams;
    int32_t rounds;
    int32_t syn_viol;
    int32_t t1_16way;
    int32_t t2_relay;
    int32_t t3_osd;
    int32_t log_err;
    double p_phys;
    double pL_cyc;
    double latency_us_per_round;
} GrossV46Metrics;

static int cmp_llr_asc(const void *a, const void *b) {
    float da = ((const LlrIdx *)a)->llr;
    float db = ((const LlrIdx *)b)->llr;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

static inline int ctz_432(const uint64_t w[7]) {
    for (int i = 0; i < 7; ++i) {
        if (w[i]) return (i << 6) + jtech_ctz64(w[i]);
    }
    return -1;
}

static inline int is_zero_432(const uint64_t w[7]) {
    return (w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6]) == 0ULL;
}

static int verify_syndrome_w6(const uint8_t e_hat[W6_N], const uint64_t det_bits[7], int n_active_v) {
    uint64_t acc[7] = {0, 0, 0, 0, 0, 0, 0};
    for (int v = 0; v < n_active_v; ++v) {
        if (e_hat[v]) {
            for (int k = 0; k < 7; ++k) acc[k] ^= W6_H_COL[v][k];
        }
    }
    uint64_t diff = 0ULL;
    for (int k = 0; k < 7; ++k) diff |= (acc[k] ^ det_bits[k]);
    return diff == 0ULL;
}

/* =========================================================================
 * Tier 3: O(nnz) piv_owner[W6_M] GF(2) 3D OSD-0 + Optional OSD-CS Sweep
 * ========================================================================= */
static void osd_fallback_w6_v46(
    const uint64_t det_bits[7],
    const float post_llr[W6_N],
    const float llr0_arr[W6_N],
    int n_active_v,
    int osd_cs_lambda,
    uint8_t e_hat_out[W6_N]
) {
    LlrIdx active[W6_N], inactive[W6_N];
    int n_act = 0, n_inact = 0;

    for (int v = 0; v < n_active_v; ++v) {
        uint64_t hit = 0ULL;
        for (int k = 0; k < 7; ++k) hit |= (W6_H_COL[v][k] & det_bits[k]);
        if (hit || (post_llr[v] < llr0_arr[v] - 0.5f)) {
            active[n_act].llr = post_llr[v];
            active[n_act].idx = (uint16_t)v;
            n_act++;
        } else {
            inactive[n_inact].llr = post_llr[v];
            inactive[n_inact].idx = (uint16_t)v;
            n_inact++;
        }
    }
    qsort(active, (size_t)n_act, sizeof(LlrIdx), cmp_llr_asc);

    uint64_t piv_col[W6_M][7];
    uint16_t basis_var[W6_M];
    uint64_t col_comb[W6_M][7];
    int16_t piv_owner[W6_M];
    uint8_t is_basis_var[W6_N];
    for (int i = 0; i < W6_M; ++i) piv_owner[i] = -1;
    memset(is_basis_var, 0, (size_t)n_active_v);
    int n_basis = 0;

    uint64_t rem[7];
    memcpy(rem, det_bits, sizeof(rem));
    uint64_t sol_basis[7] = {0, 0, 0, 0, 0, 0, 0};

    #define TRY_COL_V46(V_IDX) do { \
        uint64_t col[7]; \
        memcpy(col, W6_H_COL[(V_IDX)], sizeof(col)); \
        uint64_t comb[7] = {0, 0, 0, 0, 0, 0, 0}; \
        int pb = -1; \
        while ((pb = ctz_432(col)) >= 0 && piv_owner[pb] >= 0) { \
            int b = piv_owner[pb]; \
            for (int k = 0; k < 7; ++k) { col[k] ^= piv_col[b][k]; comb[k] ^= col_comb[b][k]; } \
        } \
        if (pb >= 0) { \
            memcpy(piv_col[n_basis], col, sizeof(col)); \
            basis_var[n_basis] = (uint16_t)(V_IDX); \
            is_basis_var[(V_IDX)] = 1; \
            comb[n_basis >> 6] |= (1ULL << (n_basis & 63)); \
            memcpy(col_comb[n_basis], comb, sizeof(comb)); \
            piv_owner[pb] = (int16_t)n_basis; \
            n_basis++; \
            int rpb; \
            while ((rpb = ctz_432(rem)) >= 0 && piv_owner[rpb] >= 0) { \
                int rb = piv_owner[rpb]; \
                for (int k = 0; k < 7; ++k) { rem[k] ^= piv_col[rb][k]; sol_basis[k] ^= col_comb[rb][k]; } \
            } \
        } \
    } while (0)

    for (int o = 0; o < n_act && n_basis < W6_M; ++o) {
        TRY_COL_V46(active[o].idx);
        if (is_zero_432(rem) && osd_cs_lambda <= 0) goto solved_osd0;
    }
    if (!is_zero_432(rem)) {
        qsort(inactive, (size_t)n_inact, sizeof(LlrIdx), cmp_llr_asc);
        for (int o = 0; o < n_inact && n_basis < W6_M; ++o) {
            TRY_COL_V46(inactive[o].idx);
            if (is_zero_432(rem)) break;
        }
    }
    #undef TRY_COL_V46

solved_osd0:
    if (osd_cs_lambda <= 0 || !is_zero_432(rem)) {
        memset(e_hat_out, 0, W6_N);
        for (int b = 0; b < n_basis; ++b) {
            if ((sol_basis[b >> 6] >> (b & 63)) & 1ULL) e_hat_out[basis_var[b]] = 1;
        }
        return;
    }

    /* OSD-CS: collect up to lambda lowest-LLR non-basis candidates expressible in the current basis */
    if (osd_cs_lambda > 32) osd_cs_lambda = 32;
    uint16_t cand_var[32];
    uint64_t cand_comb[32][7];
    int n_cand = 0;

    for (int o = 0; o < n_act && n_cand < osd_cs_lambda; ++o) {
        uint16_t v = active[o].idx;
        if (is_basis_var[v]) continue;
        uint64_t col[7];
        memcpy(col, W6_H_COL[v], sizeof(col));
        uint64_t comb[7] = {0, 0, 0, 0, 0, 0, 0};
        int pb;
        while ((pb = ctz_432(col)) >= 0 && piv_owner[pb] >= 0) {
            int b = piv_owner[pb];
            for (int k = 0; k < 7; ++k) { col[k] ^= piv_col[b][k]; comb[k] ^= col_comb[b][k]; }
        }
        if (is_zero_432(col)) {
            cand_var[n_cand] = v;
            memcpy(cand_comb[n_cand], comb, sizeof(comb));
            n_cand++;
        }
    }

    double best_energy = 0.0;
    for (int b = 0; b < n_basis; ++b) {
        if ((sol_basis[b >> 6] >> (b & 63)) & 1ULL) best_energy += (double)llr0_arr[basis_var[b]];
    }
    int best_i = -1, best_j = -1;

    /* Order-1 sweep across up to lambda candidates */
    for (int i = 0; i < n_cand; ++i) {
        double e = (double)llr0_arr[cand_var[i]];
        for (int b = 0; b < n_basis; ++b) {
            uint64_t bit = ((sol_basis[b >> 6] ^ cand_comb[i][b >> 6]) >> (b & 63)) & 1ULL;
            if (bit) e += (double)llr0_arr[basis_var[b]];
        }
        if (e < best_energy - 1e-6) {
            best_energy = e;
            best_i = i;
            best_j = -1;
        }
    }

    /* Order-2 combination sweep over lowest-LLR pairs (cap 16 -> max 120 pairs) */
    int pair_lim = n_cand < 16 ? n_cand : 16;
    for (int i = 0; i < pair_lim; ++i) {
        for (int j = i + 1; j < pair_lim; ++j) {
            double e = (double)llr0_arr[cand_var[i]] + (double)llr0_arr[cand_var[j]];
            for (int b = 0; b < n_basis; ++b) {
                uint64_t bit = ((sol_basis[b >> 6] ^ cand_comb[i][b >> 6] ^ cand_comb[j][b >> 6]) >> (b & 63)) & 1ULL;
                if (bit) e += (double)llr0_arr[basis_var[b]];
            }
            if (e < best_energy - 1e-6) {
                best_energy = e;
                best_i = i;
                best_j = j;
            }
        }
    }

    memset(e_hat_out, 0, W6_N);
    uint64_t final_basis[7];
    memcpy(final_basis, sol_basis, sizeof(final_basis));
    if (best_i >= 0) {
        e_hat_out[cand_var[best_i]] = 1;
        for (int k = 0; k < 7; ++k) final_basis[k] ^= cand_comb[best_i][k];
    }
    if (best_j >= 0) {
        e_hat_out[cand_var[best_j]] = 1;
        for (int k = 0; k < 7; ++k) final_basis[k] ^= cand_comb[best_j][k];
    }
    for (int b = 0; b < n_basis; ++b) {
        if ((final_basis[b >> 6] >> (b & 63)) & 1ULL) e_hat_out[basis_var[b]] = 1;
    }
}

/* =========================================================================
 * Tier 1: Contiguous CSR 16-Stream Lockstep Min-Sum BP (FP16 / FP32)
 * ========================================================================= */
#if USE_QEC_FP16
static inline v16f16 fp16_from_f32(float x) {
    float16x8_t v = vdupq_n_f16((__fp16)x);
    v16f16 r = {{v, v}};
    return r;
}
static inline v16f16 fp16_clamp(v16f16 x, float16x8_t lo, float16x8_t hi) {
    v16f16 r = {{vminq_f16(vmaxq_f16(x.h[0], lo), hi), vminq_f16(vmaxq_f16(x.h[1], lo), hi)}};
    return r;
}
static int decode_w6_tier1_16way_fp16(
    const uint16_t det_mask[W6_M],
    const float llr0_arr[W6_N],
    const v16f16 *prior_ws_h,
    int use_prior_ws,
    int n_active_v,
    uint16_t run_lanes_mask,
    float alpha,
    int max_iter,
    v16f16 *q_msg,
    v16f16 *r_msg,
    uint16_t ehat_mask[W6_N]
) {
    const float16x8_t h_zero = vdupq_n_f16((__fp16)0.0f);
    const float16x8_t h_big  = vdupq_n_f16((__fp16)60000.0f);
    const float16x8_t h_alpha = vdupq_n_f16((__fp16)alpha);
    const float16x8_t h_cmax = vdupq_n_f16((__fp16)60.0f);
    const float16x8_t h_cmin = vdupq_n_f16((__fp16)-60.0f);
    const uint16x8_t h_signbit = vdupq_n_u16(0x8000U);
    const uint16x8_t h_absmask = vdupq_n_u16(0x7FFFU);
    static const uint16_t W8[8] = {1U, 2U, 4U, 8U, 16U, 32U, 64U, 128U};
    const uint16x8_t vw8 = vld1q_u16(W8);

    uint16_t active_lanes = 0;
    for (int c = 0; c < W6_M; ++c) active_lanes |= (uint16_t)(det_mask[c] & run_lanes_mask);
    memset(ehat_mask, 0, W6_N * sizeof(uint16_t));
    if (!active_lanes) return 0xFFFF;

    v16f16 v_zero = {{h_zero, h_zero}};
    for (int v = 0; v < W6_N; ++v) {
        v16f16 vl;
        if (v < n_active_v) {
            if (use_prior_ws) vl = prior_ws_h[v];
            else {
                float l0 = llr0_arr[v];
                if (l0 > 60.0f) l0 = 60.0f;
                vl = fp16_from_f32(l0);
            }
        } else {
            vl = fp16_from_f32(500.0f);
        }
        for (uint32_t k = W6_V_PTR[v]; k < W6_V_PTR[v + 1]; ++k) {
            uint32_t ei = W6_V_EDGES[k];
            q_msg[ei] = vl;
            r_msg[ei] = v_zero;
        }
    }

    uint16_t conv_mask = (uint16_t)(~active_lanes);
    for (int it = 0; it < max_iter && active_lanes; ++it) {
        for (int c = 0; c < W6_M; ++c) {
            uint32_t p0 = W6_C_PTR[c], p1 = W6_C_PTR[c + 1];
            uint16_t dm = det_mask[c];
            uint16_t ml[8], mh[8];
            for (int l = 0; l < 8; ++l) {
                ml[l] = ((dm >> l) & 1U) ? 0x8000U : 0U;
                mh[l] = ((dm >> (l + 8)) & 1U) ? 0x8000U : 0U;
            }
            uint16x8_t ts0 = vld1q_u16(ml), ts1 = vld1q_u16(mh);
            float16x8_t m1_0 = h_big, m1_1 = h_big, m2_0 = h_big, m2_1 = h_big;
            for (uint32_t p = p0; p < p1; ++p) {
                uint32_t ei = W6_C_EDGES[p];
                uint16x8_t vi0 = vreinterpretq_u16_f16(q_msg[ei].h[0]);
                uint16x8_t vi1 = vreinterpretq_u16_f16(q_msg[ei].h[1]);
                ts0 = veorq_u16(ts0, vandq_u16(vi0, h_signbit));
                ts1 = veorq_u16(ts1, vandq_u16(vi1, h_signbit));
                float16x8_t av0 = vreinterpretq_f16_u16(vandq_u16(vi0, h_absmask));
                float16x8_t av1 = vreinterpretq_f16_u16(vandq_u16(vi1, h_absmask));
                uint16x8_t lt0 = vcltq_f16(av0, m1_0), lt1 = vcltq_f16(av1, m1_1);
                m2_0 = vbslq_f16(lt0, m1_0, vminq_f16(m2_0, av0));
                m2_1 = vbslq_f16(lt1, m1_1, vminq_f16(m2_1, av1));
                m1_0 = vbslq_f16(lt0, av0, m1_0);
                m1_1 = vbslq_f16(lt1, av1, m1_1);
            }
            float16x8_t m1a0 = vmulq_f16(h_alpha, m1_0), m1a1 = vmulq_f16(h_alpha, m1_1);
            float16x8_t m2a0 = vmulq_f16(h_alpha, m2_0), m2a1 = vmulq_f16(h_alpha, m2_1);
            for (uint32_t p = p0; p < p1; ++p) {
                uint32_t ei = W6_C_EDGES[p];
                uint16x8_t vi0 = vreinterpretq_u16_f16(q_msg[ei].h[0]);
                uint16x8_t vi1 = vreinterpretq_u16_f16(q_msg[ei].h[1]);
                uint16x8_t sgn0 = vandq_u16(vi0, h_signbit), sgn1 = vandq_u16(vi1, h_signbit);
                float16x8_t av0 = vreinterpretq_f16_u16(vandq_u16(vi0, h_absmask));
                float16x8_t av1 = vreinterpretq_f16_u16(vandq_u16(vi1, h_absmask));
                float16x8_t mag0 = vbslq_f16(vceqq_f16(av0, m1_0), m2a0, m1a0);
                float16x8_t mag1 = vbslq_f16(vceqq_f16(av1, m1_1), m2a1, m1a1);
                v16f16 res = {{
                    vreinterpretq_f16_u16(vorrq_u16(vreinterpretq_u16_f16(mag0), veorq_u16(ts0, sgn0))),
                    vreinterpretq_f16_u16(vorrq_u16(vreinterpretq_u16_f16(mag1), veorq_u16(ts1, sgn1)))
                }};
                r_msg[ei] = fp16_clamp(res, h_cmin, h_cmax);
            }
        }

        uint16_t cur_ehat[W6_N];
        for (int v = 0; v < W6_N; ++v) {
            float16x8_t s0, s1;
            if (v < n_active_v) {
                if (use_prior_ws) { s0 = prior_ws_h[v].h[0]; s1 = prior_ws_h[v].h[1]; }
                else { s0 = vdupq_n_f16((__fp16)llr0_arr[v]); s1 = s0; }
            } else {
                s0 = vdupq_n_f16((__fp16)500.0f); s1 = s0;
            }
            uint32_t p0 = W6_V_PTR[v], p1 = W6_V_PTR[v + 1];
            for (uint32_t p = p0; p < p1; ++p) {
                uint32_t ei = W6_V_EDGES[p];
                s0 = vaddq_f16(s0, r_msg[ei].h[0]);
                s1 = vaddq_f16(s1, r_msg[ei].h[1]);
            }
            if (v < n_active_v) {
                uint16_t lo_b = vaddvq_u16(vandq_u16(vcltq_f16(s0, h_zero), vw8));
                uint16_t hi_b = vaddvq_u16(vandq_u16(vcltq_f16(s1, h_zero), vw8));
                cur_ehat[v] = (uint16_t)(lo_b | (hi_b << 8));
            } else {
                cur_ehat[v] = 0;
            }
            for (uint32_t p = p0; p < p1; ++p) {
                uint32_t ei = W6_V_EDGES[p];
                v16f16 qv = {{vsubq_f16(s0, r_msg[ei].h[0]), vsubq_f16(s1, r_msg[ei].h[1])}};
                q_msg[ei] = fp16_clamp(qv, h_cmin, h_cmax);
            }
        }

        uint16_t bad = 0;
        for (int c = 0; c < W6_M; ++c) {
            uint16_t acc = 0;
            for (uint32_t p = W6_C_PTR[c]; p < W6_C_PTR[c + 1]; ++p) acc ^= cur_ehat[W6_EDGE_V[W6_C_EDGES[p]]];
            bad |= (uint16_t)(acc ^ det_mask[c]);
        }
        uint16_t nc = (uint16_t)(active_lanes & (~bad));
        if (nc) {
            for (int v = 0; v < n_active_v; ++v) ehat_mask[v] = (uint16_t)((ehat_mask[v] & ~nc) | (cur_ehat[v] & nc));
            conv_mask |= nc;
            active_lanes &= (uint16_t)(~nc);
        }
    }
    return conv_mask;
}
#endif

#if !USE_QEC_FP16
static int decode_w6_tier1_16way(
    const uint16_t det_mask[W6_M],
    const float llr0_arr[W6_N],
    const v16f *prior_ws_f,
    int use_prior_ws,
    int n_active_v,
    uint16_t run_lanes_mask,
    float alpha,
    int max_iter,
    v16f *q_msg,
    v16f *r_msg,
    uint16_t ehat_mask[W6_N]
) {
    const v16f v_zero = v16f_zero();
    const v16f v_alpha = v16f_set1(alpha);
    const v16f v_big = v16f_set1(1e30f);
    const v16i v_signbit = v16i_set1(0x80000000U);
    const v16i v_absmask = v16i_set1(0x7FFFFFFFU);

    uint16_t active_lanes = 0;
    for (int c = 0; c < W6_M; ++c) active_lanes |= (uint16_t)(det_mask[c] & run_lanes_mask);
    memset(ehat_mask, 0, W6_N * sizeof(uint16_t));
    if (!active_lanes) return 0xFFFF;

    for (int v = 0; v < W6_N; ++v) {
        v16f vl = (v < n_active_v) ? (use_prior_ws ? prior_ws_f[v] : v16f_set1(llr0_arr[v])) : v16f_set1(1e6f);
        for (uint32_t k = W6_V_PTR[v]; k < W6_V_PTR[v + 1]; ++k) {
            uint32_t ei = W6_V_EDGES[k];
            q_msg[ei] = vl;
            r_msg[ei] = v_zero;
        }
    }

    uint16_t conv_mask = (uint16_t)(~active_lanes);
    for (int it = 0; it < max_iter && active_lanes; ++it) {
        for (int c = 0; c < W6_M; ++c) {
            uint32_t p0 = W6_C_PTR[c], p1 = W6_C_PTR[c + 1];
            v16i tot_sign = v16i_maskz_set1((v16mask)det_mask[c], 0x80000000U);
            v16f min1 = v_big, min2 = v_big;
            for (uint32_t p = p0; p < p1; ++p) {
                uint32_t ei = W6_C_EDGES[p];
                v16i vi = v16f_as_i(q_msg[ei]);
                tot_sign = v16i_xor(tot_sign, v16i_and(vi, v_signbit));
                v16f av = v16i_as_f(v16i_and(vi, v_absmask));
                v16cond lt1 = v16f_cmp_lt_cond(av, min1);
                min2 = v16f_select(lt1, min1, v16f_min(min2, av));
                min1 = v16f_select(lt1, av, min1);
            }
            v16f m1a = v16f_mul(v_alpha, min1);
            v16f m2a = v16f_mul(v_alpha, min2);
            for (uint32_t p = p0; p < p1; ++p) {
                uint32_t ei = W6_C_EDGES[p];
                v16i vi = v16f_as_i(q_msg[ei]);
                v16i sgn = v16i_and(vi, v_signbit);
                v16f av = v16i_as_f(v16i_and(vi, v_absmask));
                v16f mag = v16f_select(v16f_cmp_eq_cond(av, min1), m2a, m1a);
                r_msg[ei] = v16i_as_f(v16i_or(v16f_as_i(mag), v16i_xor(tot_sign, sgn)));
            }
        }

        uint16_t cur_ehat[W6_N];
        for (int v = 0; v < W6_N; ++v) {
            v16f s = (v < n_active_v) ? (use_prior_ws ? prior_ws_f[v] : v16f_set1(llr0_arr[v])) : v16f_set1(1e6f);
            uint32_t p0 = W6_V_PTR[v], p1 = W6_V_PTR[v + 1];
            for (uint32_t p = p0; p < p1; ++p) s = v16f_add(s, r_msg[W6_V_EDGES[p]]);
            cur_ehat[v] = (v < n_active_v) ? (uint16_t)v16f_cmp_lt_mask(s, v_zero) : 0;
            for (uint32_t p = p0; p < p1; ++p) {
                uint32_t ei = W6_V_EDGES[p];
                q_msg[ei] = v16f_sub(s, r_msg[ei]);
            }
        }

        uint16_t bad = 0;
        for (int c = 0; c < W6_M; ++c) {
            uint16_t acc = 0;
            for (uint32_t p = W6_C_PTR[c]; p < W6_C_PTR[c + 1]; ++p) acc ^= cur_ehat[W6_EDGE_V[W6_C_EDGES[p]]];
            bad |= (uint16_t)(acc ^ det_mask[c]);
        }
        uint16_t nc = (uint16_t)(active_lanes & (~bad));
        if (nc) {
            for (int v = 0; v < n_active_v; ++v) ehat_mask[v] = (uint16_t)((ehat_mask[v] & ~nc) | (cur_ehat[v] & nc));
            conv_mask |= nc;
            active_lanes &= (uint16_t)(~nc);
        }
    }
    return conv_mask;
}
#endif

/* =========================================================================
 * Tier 2: Arena-Backed Active-Subgraph vs Contiguous CSR Disordered Relay-BP
 * ========================================================================= */
static int decode_w6_tier2_relay_16lanes_v46(
    const uint64_t det_bits[7],
    const float llr0_arr[W6_N],
    int n_active_v,
    int max_iter,
    v16f *q_msg,
    v16f *r_msg,
    v16f *llr_init,
    v16f *post_v,
    uint8_t e_hat_out[W6_N],
    float post_llr_out[W6_N]
) {
    static const float GAMMA_16[16] = {
        0.10f, 0.15f, 0.20f, 0.25f, 0.30f, 0.35f, 0.40f, 0.45f,
        0.50f, 0.55f, 0.60f, 0.65f, 0.70f, 0.75f, 0.80f, 0.85f
    };
    static const float ALPHA_16[16] = {
        0.60f, 0.65f, 0.70f, 0.75f, 0.80f, 0.85f, 0.55f, 0.72f,
        0.62f, 0.68f, 0.74f, 0.78f, 0.82f, 0.88f, 0.58f, 0.90f
    };
    const v16f v_gamma   = v16f_loadu(GAMMA_16);
    const v16f v_1mg     = v16f_sub(v16f_set1(1.0f), v_gamma);
    const v16f v_alpha   = v16f_loadu(ALPHA_16);
    const v16f v_zero    = v16f_zero();
    const v16f v_big     = v16f_set1(1e30f);
    const v16i v_signbit = v16i_set1(0x80000000U);
    const v16i v_absmask = v16i_set1(0x7FFFFFFFU);

    int n_trig_bits = 0;
    for (int w = 0; w < 7; ++w) {
        n_trig_bits += jtech_popcnt32((uint32_t)(det_bits[w] & 0xFFFFFFFFULL))
                     + jtech_popcnt32((uint32_t)(det_bits[w] >> 32));
    }

    uint8_t v_seen[W6_N], c_seen[W6_M];
    uint16_t act_v[W6_N], act_c[W6_M];
    int n_av = 0, n_ac = 0;
    int use_subgraph = 0;

    if (n_trig_bits > 0 && n_trig_bits <= 10) {
        memset(v_seen, 0, sizeof(v_seen));
        memset(c_seen, 0, sizeof(c_seen));
        for (int w = 0; w < 7; ++w) {
            uint64_t bits = det_bits[w];
            while (bits) {
                int c = (w << 6) + jtech_ctz64(bits);
                if (!c_seen[c]) { c_seen[c] = 1; act_c[n_ac++] = (uint16_t)c; }
                for (uint32_t p = W6_C_PTR[c]; p < W6_C_PTR[c + 1]; ++p) {
                    int v = W6_EDGE_V[W6_C_EDGES[p]];
                    if (v < n_active_v && !v_seen[v]) {
                        v_seen[v] = 1;
                        act_v[n_av++] = (uint16_t)v;
                        for (int w2 = 0; w2 < 7; ++w2) {
                            uint64_t cbits = W6_H_COL[v][w2];
                            while (cbits) {
                                int c2 = (w2 << 6) + jtech_ctz64(cbits);
                                if (!c_seen[c2]) { c_seen[c2] = 1; act_c[n_ac++] = (uint16_t)c2; }
                                cbits &= cbits - 1ULL;
                            }
                        }
                    }
                }
                bits &= bits - 1ULL;
            }
        }
        for (int i = 0; i < n_ac; ++i) {
            int c = act_c[i];
            for (uint32_t p = W6_C_PTR[c]; p < W6_C_PTR[c + 1]; ++p) {
                int v = W6_EDGE_V[W6_C_EDGES[p]];
                if (v < n_active_v && !v_seen[v]) {
                    v_seen[v] = 1;
                    act_v[n_av++] = (uint16_t)v;
                }
            }
        }
        use_subgraph = (n_ac > 0 && n_ac <= 180);
    }

    uint16_t syn16[W6_M];
    for (int c = 0; c < W6_M; ++c) {
        syn16[c] = ((det_bits[c >> 6] >> (c & 63)) & 1ULL) ? 0xFFFF : 0x0000;
    }

    uint16_t conv_lanes = 0;
    float best_energy = 1e30f;
    int best_lane = -1;
    uint16_t cur_ehat[W6_N];

    if (use_subgraph) {
        for (int i = 0; i < n_av; ++i) {
            int v = act_v[i];
            if (v < n_active_v) {
                float pert[16];
                uint32_t h = (uint32_t)(v * 2654435761u);
                for (int l = 0; l < 16; ++l) {
                    uint32_t x = h ^ (uint32_t)((l + 1) * 0x9E3779B1u);
                    x ^= x >> 16;
                    float d = ((float)(x & 0xFF) / 255.0f - 0.5f) * 0.30f;
                    pert[l] = llr0_arr[v] + d;
                }
                llr_init[v] = v16f_loadu(pert);
            } else {
                llr_init[v] = v16f_set1(1e6f);
            }
            for (uint32_t k = W6_V_PTR[v]; k < W6_V_PTR[v + 1]; ++k) {
                uint32_t ei = W6_V_EDGES[k];
                q_msg[ei] = llr_init[v];
                r_msg[ei] = v_zero;
            }
        }
        memset(cur_ehat, 0, sizeof(cur_ehat));

        for (int it = 0; it < max_iter; ++it) {
            for (int i = 0; i < n_ac; ++i) {
                int c = act_c[i];
                uint32_t p0 = W6_C_PTR[c], p1 = W6_C_PTR[c + 1];
                v16i tot_sign = v16i_maskz_set1((v16mask)syn16[c], 0x80000000U);
                v16f min1 = v_big, min2 = v_big;
                for (uint32_t p = p0; p < p1; ++p) {
                    uint32_t ei = W6_C_EDGES[p];
                    v16i vi = v16f_as_i(q_msg[ei]);
                    tot_sign = v16i_xor(tot_sign, v16i_and(vi, v_signbit));
                    v16f av = v16i_as_f(v16i_and(vi, v_absmask));
                    v16cond lt1 = v16f_cmp_lt_cond(av, min1);
                    min2 = v16f_select(lt1, min1, v16f_min(min2, av));
                    min1 = v16f_select(lt1, av, min1);
                }
                v16f m1a = v16f_mul(v_alpha, min1);
                v16f m2a = v16f_mul(v_alpha, min2);
                for (uint32_t p = p0; p < p1; ++p) {
                    uint32_t ei = W6_C_EDGES[p];
                    v16i vi = v16f_as_i(q_msg[ei]);
                    v16i sgn = v16i_and(vi, v_signbit);
                    v16f av = v16i_as_f(v16i_and(vi, v_absmask));
                    v16f mag = v16f_select(v16f_cmp_eq_cond(av, min1), m2a, m1a);
                    v16f r_new = v16i_as_f(v16i_or(v16f_as_i(mag), v16i_xor(tot_sign, sgn)));
                    r_msg[ei] = v16f_fmadd(v_gamma, r_msg[ei], v16f_mul(v_1mg, r_new));
                }
            }
            for (int i = 0; i < n_av; ++i) {
                int v = act_v[i];
                v16f s = llr_init[v];
                uint32_t p0 = W6_V_PTR[v], p1 = W6_V_PTR[v + 1];
                for (uint32_t p = p0; p < p1; ++p) s = v16f_add(s, r_msg[W6_V_EDGES[p]]);
                post_v[v] = s;
                cur_ehat[v] = (v < n_active_v) ? (uint16_t)v16f_cmp_lt_mask(s, v_zero) : 0;
                for (uint32_t p = p0; p < p1; ++p) {
                    uint32_t ei = W6_V_EDGES[p];
                    q_msg[ei] = v16f_sub(s, r_msg[ei]);
                }
            }
            uint16_t bad = 0;
            for (int i = 0; i < n_ac; ++i) {
                int c = act_c[i];
                uint16_t acc = 0;
                for (uint32_t p = W6_C_PTR[c]; p < W6_C_PTR[c + 1]; ++p) acc ^= cur_ehat[W6_EDGE_V[W6_C_EDGES[p]]];
                bad |= (uint16_t)(acc ^ syn16[c]);
            }
            uint16_t ok_now = (uint16_t)(~bad);
            if (ok_now) {
                for (int lane = 0; lane < 16; ++lane) {
                    if (!((ok_now >> lane) & 1u)) continue;
                    float energy = 0.0f;
                    for (int i = 0; i < n_av; ++i) {
                        int v = act_v[i];
                        if (v < n_active_v && ((cur_ehat[v] >> lane) & 1u)) energy += llr0_arr[v];
                    }
                    if (energy < best_energy) {
                        best_energy = energy; best_lane = lane;
                        memset(e_hat_out, 0, W6_N);
                        for (int i = 0; i < n_av; ++i) {
                            int v = act_v[i];
                            if (v < n_active_v) e_hat_out[v] = (uint8_t)((cur_ehat[v] >> lane) & 1u);
                        }
                    }
                }
                conv_lanes |= ok_now;
                if (jtech_popcnt32((uint32_t)conv_lanes) >= 4 && it >= 6) break;
            }
        }
        if (best_lane >= 0 && verify_syndrome_w6(e_hat_out, det_bits, n_active_v)) return 1;
        for (int v = 0; v < n_active_v; ++v) post_llr_out[v] = llr0_arr[v];
        for (int i = 0; i < n_av; ++i) {
            int v = act_v[i];
            if (v >= n_active_v) continue;
            float tmp[16];
            v16f_storeu(tmp, post_v[v]);
            post_llr_out[v] = 0.25f * (tmp[4] + tmp[6] + tmp[8] + tmp[10]);
        }
        return 0;
    }

    /* Direct contiguous full-graph CSR loop (zero act_c/act_v indirection!) */
    for (int v = 0; v < W6_N; ++v) {
        if (v < n_active_v) {
            float pert[16];
            uint32_t h = (uint32_t)(v * 2654435761u);
            for (int l = 0; l < 16; ++l) {
                uint32_t x = h ^ (uint32_t)((l + 1) * 0x9E3779B1u);
                x ^= x >> 16;
                float d = ((float)(x & 0xFF) / 255.0f - 0.5f) * 0.30f;
                pert[l] = llr0_arr[v] + d;
            }
            llr_init[v] = v16f_loadu(pert);
        } else {
            llr_init[v] = v16f_set1(1e6f);
        }
        for (uint32_t k = W6_V_PTR[v]; k < W6_V_PTR[v + 1]; ++k) {
            uint32_t ei = W6_V_EDGES[k];
            q_msg[ei] = llr_init[v];
            r_msg[ei] = v_zero;
        }
    }

    for (int it = 0; it < max_iter; ++it) {
        for (int c = 0; c < W6_M; ++c) {
            uint32_t p0 = W6_C_PTR[c], p1 = W6_C_PTR[c + 1];
            v16i tot_sign = v16i_maskz_set1((v16mask)syn16[c], 0x80000000U);
            v16f min1 = v_big, min2 = v_big;
            for (uint32_t p = p0; p < p1; ++p) {
                uint32_t ei = W6_C_EDGES[p];
                v16i vi = v16f_as_i(q_msg[ei]);
                tot_sign = v16i_xor(tot_sign, v16i_and(vi, v_signbit));
                v16f av = v16i_as_f(v16i_and(vi, v_absmask));
                v16cond lt1 = v16f_cmp_lt_cond(av, min1);
                min2 = v16f_select(lt1, min1, v16f_min(min2, av));
                min1 = v16f_select(lt1, av, min1);
            }
            v16f m1a = v16f_mul(v_alpha, min1);
            v16f m2a = v16f_mul(v_alpha, min2);
            for (uint32_t p = p0; p < p1; ++p) {
                uint32_t ei = W6_C_EDGES[p];
                v16i vi = v16f_as_i(q_msg[ei]);
                v16i sgn = v16i_and(vi, v_signbit);
                v16f av = v16i_as_f(v16i_and(vi, v_absmask));
                v16f mag = v16f_select(v16f_cmp_eq_cond(av, min1), m2a, m1a);
                v16f r_new = v16i_as_f(v16i_or(v16f_as_i(mag), v16i_xor(tot_sign, sgn)));
                r_msg[ei] = v16f_fmadd(v_gamma, r_msg[ei], v16f_mul(v_1mg, r_new));
            }
        }
        for (int v = 0; v < W6_N; ++v) {
            v16f s = llr_init[v];
            uint32_t p0 = W6_V_PTR[v], p1 = W6_V_PTR[v + 1];
            for (uint32_t p = p0; p < p1; ++p) s = v16f_add(s, r_msg[W6_V_EDGES[p]]);
            post_v[v] = s;
            cur_ehat[v] = (v < n_active_v) ? (uint16_t)v16f_cmp_lt_mask(s, v_zero) : 0;
            for (uint32_t p = p0; p < p1; ++p) {
                uint32_t ei = W6_V_EDGES[p];
                q_msg[ei] = v16f_sub(s, r_msg[ei]);
            }
        }
        uint16_t bad = 0;
        for (int c = 0; c < W6_M; ++c) {
            uint16_t acc = 0;
            for (uint32_t p = W6_C_PTR[c]; p < W6_C_PTR[c + 1]; ++p) acc ^= cur_ehat[W6_EDGE_V[W6_C_EDGES[p]]];
            bad |= (uint16_t)(acc ^ syn16[c]);
        }
        uint16_t ok_now = (uint16_t)(~bad);
        if (ok_now) {
            for (int lane = 0; lane < 16; ++lane) {
                if (!((ok_now >> lane) & 1u)) continue;
                float energy = 0.0f;
                for (int v = 0; v < n_active_v; ++v) {
                    if ((cur_ehat[v] >> lane) & 1u) energy += llr0_arr[v];
                }
                if (energy < best_energy) {
                    best_energy = energy; best_lane = lane;
                    for (int v = 0; v < n_active_v; ++v) e_hat_out[v] = (uint8_t)((cur_ehat[v] >> lane) & 1u);
                    if (n_active_v < W6_N) memset(e_hat_out + n_active_v, 0, (size_t)(W6_N - n_active_v));
                }
            }
            conv_lanes |= ok_now;
            if (jtech_popcnt32((uint32_t)conv_lanes) >= 4 && it >= 6) break;
        }
    }

    if (best_lane >= 0 && verify_syndrome_w6(e_hat_out, det_bits, n_active_v)) return 1;

    for (int v = 0; v < n_active_v; ++v) {
        float tmp[16];
        v16f_storeu(tmp, post_v[v]);
        post_llr_out[v] = 0.25f * (tmp[4] + tmp[6] + tmp[8] + tmp[10]);
    }
    return 0;
}

static int run_gross_v46_core(
    double p_phys,
    int stream_batches,
    int n_threads,
    int r_stream,
    int osd_cs_lambda,
    uint64_t seed_base,
    int allow_log_err,
    float prior_beta,
    int prior_syn_max,
    int prior_min_hit,
    const float *ext_prior_buf,
    const uint8_t *ext_prior_u8,
    uint8_t *dump_syn_buf,
    GrossV46Metrics *metrics_out,
    int quiet
) {
    if (r_stream < W6_R) r_stream = W6_R;

    uint32_t isa = hadukenn_detect_isa_caps();
    const char *backend = hadukenn_active_simd_backend();
#if defined(_OPENMP)
    omp_set_num_threads(n_threads > 0 ? n_threads : 8);
#endif

    static float llr0_arr[W6_N];
    static uint64_t thresh_arr[W6_N_PHYS];
    for (int v = 0; v < W6_N; ++v) {
        double pv = (double)W6_COEFF_SUM[v] * p_phys;
        if (pv > 0.45) pv = 0.45;
        if (pv < 1e-12) pv = 1e-12;
        llr0_arr[v] = (float)log((1.0 - pv) / pv);
        if (v < W6_N_PHYS) thresh_arr[v] = (uint64_t)(pv * (double)UINT64_MAX);
    }

    int r0_mechs[W6_N_PHYS], n_r0 = 0;
    for (int v = 0; v < W6_N_PHYS; ++v) {
        if (W6_MIN_R[v] == 0) r0_mechs[n_r0++] = v;
    }

    int total_streams = stream_batches * 16;
    int syn_viol = 0, stream_log_errs = 0;
    int t1_wins = 0, t2_relay = 0, t3_osd = 0;
    const int stride_rows = r_stream + 8;
    const int use_prior_ws = (prior_beta > 0.0f) ? 1 : 0;
    const int n_win_per_stream = r_stream - W6_R + 1;

    double ts0 = jtech_now_sec();

    #pragma omp parallel reduction(+:syn_viol,stream_log_errs,t1_wins,t2_relay,t3_osd)
    {
        HadukennArena arena;
        if (hadukenn_arena_init(&arena, 16U * 1024U * 1024U) != 0) {
            fprintf(stderr, "FATAL: arena alloc failed\n");
            exit(2);
        }
#if USE_QEC_FP16
        v16f16 *q1 = (v16f16 *)hadukenn_arena_alloc(&arena, W6_E * sizeof(v16f16));
        v16f16 *r1 = (v16f16 *)hadukenn_arena_alloc(&arena, W6_E * sizeof(v16f16));
        v16f16 *prior_ws_h = (v16f16 *)hadukenn_arena_alloc(&arena, W6_N * sizeof(v16f16));
#else
        v16f *q1 = (v16f *)hadukenn_arena_alloc(&arena, W6_E * sizeof(v16f));
        v16f *r1 = (v16f *)hadukenn_arena_alloc(&arena, W6_E * sizeof(v16f));
        v16f *prior_ws_f = (v16f *)hadukenn_arena_alloc(&arena, W6_N * sizeof(v16f));
        void *prior_ws_h = NULL; (void)prior_ws_h;
#endif
        v16f *q2 = (v16f *)hadukenn_arena_alloc(&arena, W6_E * sizeof(v16f));
        v16f *r2 = (v16f *)hadukenn_arena_alloc(&arena, W6_E * sizeof(v16f));
        v16f *t2_llr_init = (v16f *)hadukenn_arena_alloc(&arena, W6_N * sizeof(v16f));
        v16f *t2_post_v   = (v16f *)hadukenn_arena_alloc(&arena, W6_N * sizeof(v16f));
        uint16_t (*det_stream)[72] = (uint16_t (*)[72])hadukenn_arena_alloc(&arena, (size_t)stride_rows * 72U * sizeof(uint16_t));
        if (!q1 || !r1 || !q2 || !r2 || !t2_llr_init || !t2_post_v || !det_stream) {
            fprintf(stderr, "FATAL: arena suballoc failed\n");
            exit(2);
        }

        #pragma omp for schedule(dynamic, 2)
        for (int b = 0; b < stream_batches; ++b) {
            uint64_t rng = seed_base ^ ((uint64_t)(b + 1) * 0x9E3779B97F4A7C15ULL);
            memset(det_stream, 0, (size_t)stride_rows * 72U * sizeof(uint16_t));
            uint16_t true_lf[16] = {0}, dec_lf[16] = {0};

            for (int r = 0; r < r_stream; ++r) {
                for (int i = 0; i < n_r0; ++i) {
                    int v = r0_mechs[i];
                    if (r + (int)W6_MAX_R[v] >= r_stream) continue;
                    uint64_t th = thresh_arr[v];
                    uint16_t m = 0;
                    for (int lane = 0; lane < 16; ++lane) {
                        if (xorshift64(&rng) < th) m |= (uint16_t)(1u << lane);
                    }
                    if (m) {
                        uint16_t lm = W6_LOG_MASK[v];
                        if (lm) {
                            uint16_t tmp = m;
                            while (tmp) {
                                int lane = jtech_ctz32((uint32_t)tmp);
                                true_lf[lane] ^= lm;
                                tmp &= (uint16_t)(tmp - 1);
                            }
                        }
                        for (int w = 0; w < 7; ++w) {
                            uint64_t bits = W6_H_COL[v][w];
                            while (bits) {
                                int d = (w << 6) + jtech_ctz64(bits);
                                int dr = d / 72, dc = d % 72;
                                det_stream[r + dr][dc] ^= m;
                                bits &= bits - 1;
                            }
                        }
                    }
                }
            }

            for (int r = 0; r <= r_stream - W6_R; ++r) {
                int is_final = (r == r_stream - W6_R);
                int n_active_v = is_final ? W6_N_PHYS : W6_N;
                size_t win_slot_base = ((size_t)b * (size_t)n_win_per_stream + (size_t)r) * 16U;

                uint16_t need_mask = 0;
                if (is_final) {
                    for (int dr = 0; dr < W6_R; ++dr)
                        for (int c = 0; c < 72; ++c) need_mask |= det_stream[r + dr][c];
                } else {
                    for (int c = 0; c < 72; ++c) need_mask |= det_stream[r][c];
                }
                if (dump_syn_buf && need_mask) {
                    for (int l = 0; l < 16; ++l) {
                        if (!((need_mask >> l) & 1u)) continue;
                        uint8_t *dst = dump_syn_buf + (win_slot_base + (size_t)l) * (size_t)W6_M;
                        for (int dr = 0; dr < W6_R; ++dr) {
                            for (int c = 0; c < 72; ++c) {
                                dst[dr * 72 + c] = (uint8_t)((det_stream[r + dr][c] >> l) & 1u);
                            }
                        }
                    }
                }
                if (!need_mask) {
                    t1_wins += 16;
                    continue;
                }

                uint16_t win_dm[W6_M];
                for (int dr = 0; dr < W6_R; ++dr) {
                    for (int c = 0; c < 72; ++c) {
                        win_dm[dr * 72 + c] = (uint16_t)(det_stream[r + dr][c] & need_mask);
                    }
                }

                int win_use_prior = 0;
                uint16_t gate_mask = 0;
                if (use_prior_ws) {
                    uint16_t syn_wt[16] = {0};
                    for (int d = 0; d < W6_M; ++d) {
                        uint16_t dm = win_dm[d];
                        while (dm) {
                            int l = jtech_ctz32((uint32_t)dm);
                            syn_wt[l]++;
                            dm &= (uint16_t)(dm - 1);
                        }
                    }
                    int smax = (prior_syn_max > 0) ? prior_syn_max : W6_M;
                    for (int l = 0; l < 16; ++l) {
                        if ((need_mask & (uint16_t)(1u << l)) && (int)syn_wt[l] > 0 && (int)syn_wt[l] <= smax) {
                            gate_mask |= (uint16_t)(1u << l);
                        }
                    }
                    win_use_prior = (gate_mask != 0) ? 1 : 0;
                }

                if (win_use_prior) {
                    int min_h = (prior_min_hit > 1) ? prior_min_hit : 1;
                    if (ext_prior_u8) {
                        for (int v = 0; v < n_active_v; ++v) {
#if USE_QEC_FP16
                            float l0 = llr0_arr[v] > 60.0f ? 60.0f : llr0_arr[v];
                            prior_ws_h[v] = fp16_from_f32(l0);
#else
                            prior_ws_f[v] = v16f_set1(llr0_arr[v]);
#endif
                        }
                        uint16_t gm = gate_mask;
                        while (gm) {
                            int l = jtech_ctz32((uint32_t)gm);
                            gm &= (uint16_t)(gm - 1);
                            const uint8_t *row = ext_prior_u8 + (win_slot_base + (size_t)l) * (size_t)W6_N;
                            int v = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
                            uint8_t min_h_u8 = (min_h > 255) ? 255 : (uint8_t)min_h;
                            for (; v + 16 <= n_active_v; v += 16) {
                                uint8x16_t vec = vld1q_u8(row + v);
                                if (vmaxvq_u8(vec) < min_h_u8) continue;
                                for (int k = 0; k < 16; ++k) {
                                    uint8_t hit = row[v + k];
                                    if (hit >= min_h_u8) {
                                        int vi = v + k;
                                        float lv = llr0_arr[vi] - prior_beta * (float)hit;
                                        if (lv < 0.05f) lv = 0.05f;
#if USE_QEC_FP16
                                        if (lv > 60.0f) lv = 60.0f;
                                        __fp16 hv = (__fp16)lv;
                                        memcpy((uint8_t *)&prior_ws_h[vi] + (size_t)l * sizeof(__fp16), &hv, sizeof(__fp16));
#else
                                        memcpy((uint8_t *)&prior_ws_f[vi] + (size_t)l * sizeof(float), &lv, sizeof(float));
#endif
                                    }
                                }
                            }
#endif
                            for (; v < n_active_v; ++v) {
                                uint8_t hit = row[v];
                                if ((int)hit >= min_h) {
                                    float lv = llr0_arr[v] - prior_beta * (float)hit;
                                    if (lv < 0.05f) lv = 0.05f;
#if USE_QEC_FP16
                                    if (lv > 60.0f) lv = 60.0f;
                                    __fp16 hv = (__fp16)lv;
                                    memcpy((uint8_t *)&prior_ws_h[v] + (size_t)l * sizeof(__fp16), &hv, sizeof(__fp16));
#else
                                    memcpy((uint8_t *)&prior_ws_f[v] + (size_t)l * sizeof(float), &lv, sizeof(float));
#endif
                                }
                            }
                        }
                    } else if (ext_prior_buf) {
                        for (int v = 0; v < n_active_v; ++v) {
#if USE_QEC_FP16
                            float l0 = llr0_arr[v] > 60.0f ? 60.0f : llr0_arr[v];
                            prior_ws_h[v] = fp16_from_f32(l0);
#else
                            prior_ws_f[v] = v16f_set1(llr0_arr[v]);
#endif
                        }
                        uint16_t gm = gate_mask;
                        while (gm) {
                            int l = jtech_ctz32((uint32_t)gm);
                            gm &= (uint16_t)(gm - 1);
                            const float *row = ext_prior_buf + (win_slot_base + (size_t)l) * (size_t)W6_N;
                            for (int v = 0; v < n_active_v; ++v) {
                                float pv_npu = row[v];
                                if (pv_npu >= (float)min_h - 1e-4f) {
                                    float lv = llr0_arr[v] - prior_beta * pv_npu;
                                    if (lv < 0.05f) lv = 0.05f;
#if USE_QEC_FP16
                                    if (lv > 60.0f) lv = 60.0f;
                                    __fp16 hv = (__fp16)lv;
                                    memcpy((uint8_t *)&prior_ws_h[v] + (size_t)l * sizeof(__fp16), &hv, sizeof(__fp16));
#else
                                    memcpy((uint8_t *)&prior_ws_f[v] + (size_t)l * sizeof(float), &lv, sizeof(float));
#endif
                                }
                            }
                        }
                    } else {
                        for (int v = 0; v < n_active_v; ++v) {
                            float base_l = llr0_arr[v];
                            uint8_t hit_cnt[16] = {0};
                            uint16_t hit_m = 0;
                            for (int w = 0; w < 7; ++w) {
                                uint64_t bits = W6_H_COL[v][w];
                                while (bits) {
                                    int c = (w << 6) + jtech_ctz64(bits);
                                    uint16_t m = (uint16_t)(win_dm[c] & gate_mask);
                                    hit_m |= m;
                                    while (m) {
                                        int l = jtech_ctz32((uint32_t)m);
                                        hit_cnt[l]++;
                                        m &= (uint16_t)(m - 1);
                                    }
                                    bits &= bits - 1;
                                }
                            }
                            float tmp[16];
                            uint16_t mod_m = 0;
                            if (hit_m) {
                                for (int l = 0; l < 16; ++l) {
                                    if ((int)hit_cnt[l] >= min_h) {
                                        float lv = base_l - prior_beta * (float)hit_cnt[l];
                                        tmp[l] = (lv < 0.05f) ? 0.05f : lv;
                                        mod_m |= (uint16_t)(1u << l);
                                    } else {
                                        tmp[l] = base_l;
                                    }
                                }
                            }
#if USE_QEC_FP16
                            if (mod_m) {
                                for (int l = 0; l < 16; ++l) if (tmp[l] > 60.0f) tmp[l] = 60.0f;
                                __fp16 htmp[16];
                                for (int l = 0; l < 16; ++l) htmp[l] = (__fp16)tmp[l];
                                prior_ws_h[v].h[0] = vld1q_f16(htmp);
                                prior_ws_h[v].h[1] = vld1q_f16(htmp + 8);
                            } else {
                                float l0 = base_l > 60.0f ? 60.0f : base_l;
                                prior_ws_h[v] = fp16_from_f32(l0);
                            }
#else
                            prior_ws_f[v] = mod_m ? v16f_loadu(tmp) : v16f_set1(base_l);
#endif
                        }
                    }
                }

                uint16_t ehat_mask[W6_N];
#if USE_QEC_FP16
                int cmask = decode_w6_tier1_16way_fp16(win_dm, llr0_arr, prior_ws_h, win_use_prior, n_active_v, need_mask, 0.75f, 8, q1, r1, ehat_mask);
#else
                int cmask = decode_w6_tier1_16way(win_dm, llr0_arr, prior_ws_f, win_use_prior, n_active_v, need_mask, 0.75f, 8, q1, r1, ehat_mask);
#endif
                t1_wins += jtech_popcnt32((uint32_t)(cmask & 0xFFFF));

                uint16_t ok_lanes = (uint16_t)(cmask & need_mask);
                if (ok_lanes) {
                    for (int v = 0; v < W6_N_PHYS; ++v) {
                        if (!is_final && W6_MIN_R[v] != 0) continue;
                        uint16_t m = (uint16_t)(ehat_mask[v] & ok_lanes);
                        if (!m) continue;
                        uint16_t lm = W6_LOG_MASK[v];
                        if (lm) {
                            uint16_t tmp = m;
                            while (tmp) {
                                int lane = jtech_ctz32((uint32_t)tmp);
                                dec_lf[lane] ^= lm;
                                tmp &= (uint16_t)(tmp - 1);
                            }
                        }
                        for (int w = 0; w < 7; ++w) {
                            uint64_t bits = W6_H_COL[v][w];
                            while (bits) {
                                int d = (w << 6) + jtech_ctz64(bits);
                                int dr = d / 72, dc = d % 72;
                                det_stream[r + dr][dc] ^= m;
                                bits &= bits - 1;
                            }
                        }
                    }
                }

                uint16_t fail_mask = (uint16_t)((~cmask) & need_mask);
                if (fail_mask) {
                    for (int lane = 0; lane < 16; ++lane) {
                        if (!((fail_mask >> lane) & 1u)) continue;
                        uint64_t det_l[7] = {0, 0, 0, 0, 0, 0, 0};
                        for (int d = 0; d < W6_M; ++d) {
                            if ((win_dm[d] >> lane) & 1u) det_l[d >> 6] |= (1ULL << (d & 63));
                        }
                        uint8_t eh_l[W6_N];
                        float r_pllr[W6_N];
                        if (decode_w6_tier2_relay_16lanes_v46(det_l, llr0_arr, n_active_v, 20, q2, r2, t2_llr_init, t2_post_v, eh_l, r_pllr)) {
                            t2_relay++;
                        } else {
                            t3_osd++;
                            osd_fallback_w6_v46(det_l, r_pllr, llr0_arr, n_active_v, osd_cs_lambda, eh_l);
                        }
                        if (!verify_syndrome_w6(eh_l, det_l, n_active_v)) syn_viol++;

                        uint16_t lbit = (uint16_t)(1u << lane);
                        for (int v = 0; v < W6_N_PHYS; ++v) {
                            if (!eh_l[v]) continue;
                            if (!is_final && W6_MIN_R[v] != 0) continue;
                            dec_lf[lane] ^= W6_LOG_MASK[v];
                            for (int w = 0; w < 7; ++w) {
                                uint64_t bits = W6_H_COL[v][w];
                                while (bits) {
                                    int d = (w << 6) + jtech_ctz64(bits);
                                    int dr = d / 72, dc = d % 72;
                                    det_stream[r + dr][dc] ^= lbit;
                                    bits &= bits - 1;
                                }
                            }
                        }
                    }
                }
            }

            uint16_t rem_any = 0;
            for (int rr = 0; rr < r_stream; ++rr)
                for (int cc = 0; cc < 72; ++cc) rem_any |= det_stream[rr][cc];
            if (rem_any) syn_viol += jtech_popcnt32((uint32_t)rem_any);

            for (int lane = 0; lane < 16; ++lane) {
                if (true_lf[lane] != dec_lf[lane]) stream_log_errs++;
            }
        }
        hadukenn_arena_free(&arena);
    }

    double elapsed_us = (jtech_now_sec() - ts0) * 1e6;
    int total_rounds = total_streams * r_stream;
    double us_per_round = elapsed_us / (double)total_rounds;
    double p_l_cyc = ((double)stream_log_errs / (double)total_streams) / (double)r_stream;
    if (metrics_out) {
        metrics_out->precision_fp16 = USE_QEC_FP16;
        metrics_out->r_stream = r_stream;
        metrics_out->streams = total_streams;
        metrics_out->rounds = total_rounds;
        metrics_out->syn_viol = syn_viol;
        metrics_out->t1_16way = t1_wins;
        metrics_out->t2_relay = t2_relay;
        metrics_out->t3_osd = t3_osd;
        metrics_out->log_err = stream_log_errs;
        metrics_out->p_phys = p_phys;
        metrics_out->pL_cyc = p_l_cyc;
        metrics_out->latency_us_per_round = us_per_round;
    }
    if (!quiet) {
        const char *tag = USE_QEC_FP16 ? "V46_TRI_FP16_R" : "V46_TRI_FP32_R";
        printf("%s%d[thr=%d hal=%s isa=0x%x osd_cs=%d beta=%.2f]: p=%.4f streams=%d rounds=%d syn_viol=%d t1_16way=%d t2_relay=%d t3_osd=%d log_err=%d (pL_cyc=%.3e) latency=%.3fus/round\n",
               tag, r_stream, n_threads, backend, isa, osd_cs_lambda, prior_beta, p_phys, total_streams, total_rounds, syn_viol,
               t1_wins, t2_relay, t3_osd, stream_log_errs, p_l_cyc, us_per_round);
    }
    if (syn_viol != 0) return 1;
    if (stream_log_errs != 0 && !allow_log_err) return 1;
    return 0;
}

GROSS_W6_EXPORT int gross_w6_tri_v46_run_mem(
    double p_phys,
    int stream_batches,
    int threads,
    int r_stream,
    int osd_cs,
    uint64_t seed,
    int allow_log_err,
    float prior_beta,
    const uint8_t *prior_u8_in,
    uint8_t *syn_u8_out,
    GrossV46Metrics *metrics_out
) {
    if (syn_u8_out) {
        int rs = (r_stream < W6_R) ? W6_R : r_stream;
        int n_win = rs - W6_R + 1;
        size_t total_slots = (size_t)stream_batches * (size_t)n_win * 16U;
        memset(syn_u8_out, 0, total_slots * (size_t)W6_M);
    }
    return run_gross_v46_core(
        p_phys, stream_batches, threads, r_stream, osd_cs, seed, allow_log_err,
        prior_beta, W6_M, 1, NULL, prior_u8_in, syn_u8_out, metrics_out, 1
    );
}

GROSS_W6_EXPORT int gross_w6_tri_v46_run_mem_v60(
    double p_phys,
    int stream_batches,
    int threads,
    int r_stream,
    int osd_cs,
    uint64_t seed,
    int allow_log_err,
    float prior_beta,
    int prior_syn_max,
    int prior_min_hit,
    const uint8_t *prior_u8_in,
    uint8_t *syn_u8_out,
    GrossV46Metrics *metrics_out
) {
    if (syn_u8_out) {
        int rs = (r_stream < W6_R) ? W6_R : r_stream;
        int n_win = rs - W6_R + 1;
        size_t total_slots = (size_t)stream_batches * (size_t)n_win * 16U;
        memset(syn_u8_out, 0, total_slots * (size_t)W6_M);
    }
    return run_gross_v46_core(
        p_phys, stream_batches, threads, r_stream, osd_cs, seed, allow_log_err,
        prior_beta, prior_syn_max, prior_min_hit, NULL, prior_u8_in, syn_u8_out, metrics_out, 1
    );
}

#ifndef GROSS_W6_BUILD_DLL
int main(int argc, char **argv) {
    double p_phys = (argc > 1) ? atof(argv[1]) : 0.001;
    int stream_batches = (argc > 2) ? atoi(argv[2]) : 128;
    int n_threads = (argc > 3) ? atoi(argv[3]) : 8;
    int r_stream = 12;
    int arg_idx = 4;
    if (argc > 4 && argv[4][0] != '-') {
        r_stream = atoi(argv[4]);
        arg_idx = 5;
    }
    if (r_stream < W6_R) r_stream = W6_R;

    int osd_cs_lambda = 0;
    float prior_beta = 0.0f;
    int prior_syn_max = W6_M;
    int prior_min_hit = 1;
    uint64_t seed_base = 0x290020261208ULL;
    int allow_log_err = 0;
    const char *dump_syn_bin = NULL;
    const char *load_prior_bin = NULL;
    const char *load_prior_u8 = NULL;
    for (int i = arg_idx; i < argc; ++i) {
        if (strcmp(argv[i], "--osd-cs") == 0 && i + 1 < argc) osd_cs_lambda = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prior-beta") == 0 && i + 1 < argc) prior_beta = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--prior-syn-max") == 0 && i + 1 < argc) prior_syn_max = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prior-min-hit") == 0 && i + 1 < argc) prior_min_hit = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed_base = strtoull(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--allow-log-err") == 0) allow_log_err = 1;
        else if (strcmp(argv[i], "--dump-syn-bin") == 0 && i + 1 < argc) dump_syn_bin = argv[++i];
        else if (strcmp(argv[i], "--load-prior-bin") == 0 && i + 1 < argc) load_prior_bin = argv[++i];
        else if (strcmp(argv[i], "--load-prior-u8") == 0 && i + 1 < argc) load_prior_u8 = argv[++i];
    }

    const int n_win_per_stream = r_stream - W6_R + 1;
    const size_t total_win_slots = (size_t)stream_batches * (size_t)n_win_per_stream * 16U;

    uint8_t *dump_syn_buf = NULL;
    if (dump_syn_bin) {
        dump_syn_buf = (uint8_t *)calloc(total_win_slots * (size_t)W6_M, sizeof(uint8_t));
        if (!dump_syn_buf) { fprintf(stderr, "FATAL: dump_syn_buf OOM\n"); return 2; }
    }
    float *ext_prior_buf = NULL;
    if (load_prior_bin) {
        size_t need_floats = total_win_slots * (size_t)W6_N;
        ext_prior_buf = (float *)malloc(need_floats * sizeof(float));
        FILE *pfp = fopen(load_prior_bin, "rb");
        if (!ext_prior_buf || !pfp || fread(ext_prior_buf, sizeof(float), need_floats, pfp) != need_floats) {
            if (pfp) fclose(pfp);
            free(ext_prior_buf);
            free(dump_syn_buf);
            fprintf(stderr, "FATAL: cannot read %zu float32 priors from %s\n", need_floats, load_prior_bin);
            return 2;
        }
        fclose(pfp);
    }
    uint8_t *ext_prior_u8 = NULL;
    if (load_prior_u8) {
        size_t need_bytes = total_win_slots * (size_t)W6_N;
        ext_prior_u8 = (uint8_t *)malloc(need_bytes);
        FILE *pfp = fopen(load_prior_u8, "rb");
        if (!ext_prior_u8 || !pfp || fread(ext_prior_u8, 1, need_bytes, pfp) != need_bytes) {
            if (pfp) fclose(pfp);
            free(ext_prior_u8);
            free(ext_prior_buf);
            free(dump_syn_buf);
            fprintf(stderr, "FATAL: cannot read %zu uint8 priors from %s\n", need_bytes, load_prior_u8);
            return 2;
        }
        fclose(pfp);
    }

    int rc = run_gross_v46_core(
        p_phys, stream_batches, n_threads, r_stream, osd_cs_lambda, seed_base,
        allow_log_err, prior_beta, prior_syn_max, prior_min_hit,
        ext_prior_buf, ext_prior_u8, dump_syn_buf, NULL, 0
    );

    if (dump_syn_buf && dump_syn_bin) {
        FILE *dfp = fopen(dump_syn_bin, "wb");
        if (!dfp || fwrite(dump_syn_buf, 1, total_win_slots * (size_t)W6_M, dfp) != total_win_slots * (size_t)W6_M) {
            if (dfp) fclose(dfp);
            free(dump_syn_buf);
            free(ext_prior_buf);
            free(ext_prior_u8);
            fprintf(stderr, "FATAL: failed writing syn bin %s\n", dump_syn_bin);
            return 2;
        }
        fclose(dfp);
    }
    free(dump_syn_buf);
    free(ext_prior_buf);
    free(ext_prior_u8);
    return rc;
}
#endif
