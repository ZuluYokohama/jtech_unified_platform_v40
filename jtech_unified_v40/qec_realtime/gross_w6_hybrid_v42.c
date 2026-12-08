/*
 * gross_w6_hybrid_v42.c
 * Phase 2 Hybrid Gross Code [[144, 12, 12]] W=6 Sliding-Window QEC Engine:
 *   - Tier-1: v39 Contiguous CSR 16-Stream Lockstep Min-Sum BP (or opt-in -DJTECH_QEC_FP16)
 *   - Tier-2: Single-Shot 2-Hop Active-Cluster Subgraph Disordered Relay-BP (16x sparser!)
 *             with automatic contiguous fallback when n_ac > 320
 *   - Tier-3: O(nnz) piv_owner[W6_M] Direct-Lookup Sparse GF(2) 3D OSD-0 Backstop
 *   - Supports both R=12 and R=100 via argv[4] (default 12), zero heap leaks, syn_viol==0 lock.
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
 * Tier 3: O(nnz) piv_owner[W6_M] Direct-Lookup Sparse GF(2) 3D OSD-0 Backstop
 * Replaces O(n_basis) inner pivot scan with direct pivot ownership lookup.
 * ========================================================================= */
static void osd0_fallback_w6_sparse_fast(
    const uint64_t det_bits[7],
    const float post_llr[W6_N],
    const float llr0_arr[W6_N],
    int n_active_v,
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
    for (int i = 0; i < W6_M; ++i) piv_owner[i] = -1;
    int n_basis = 0;

    uint64_t rem[7];
    memcpy(rem, det_bits, sizeof(rem));
    uint64_t sol_basis[7] = {0, 0, 0, 0, 0, 0, 0};

    #define TRY_COL_FAST(V_IDX) do { \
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
        TRY_COL_FAST(active[o].idx);
        if (is_zero_432(rem)) goto solved;
    }
    if (!is_zero_432(rem)) {
        qsort(inactive, (size_t)n_inact, sizeof(LlrIdx), cmp_llr_asc);
        for (int o = 0; o < n_inact && n_basis < W6_M; ++o) {
            TRY_COL_FAST(inactive[o].idx);
            if (is_zero_432(rem)) break;
        }
    }
    #undef TRY_COL_FAST

solved:
    memset(e_hat_out, 0, W6_N);
    for (int b = 0; b < n_basis; ++b) {
        if ((sol_basis[b >> 6] >> (b & 63)) & 1ULL) {
            e_hat_out[basis_var[b]] = 1;
        }
    }
}

/* =========================================================================
 * Tier 1: v39 Contiguous CSR 16-Stream Lockstep Min-Sum BP
 * (FP32 default via simd16_hal.h; optional clamped FP16 via -DJTECH_QEC_FP16)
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
        float l0 = (v < n_active_v) ? llr0_arr[v] : 500.0f;
        if (l0 > 60.0f && v < n_active_v) l0 = 60.0f;
        v16f16 vl = fp16_from_f32(l0);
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
            float l0 = (v < n_active_v) ? llr0_arr[v] : 500.0f;
            float16x8_t s0 = vdupq_n_f16((__fp16)l0), s1 = s0;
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

static int decode_w6_tier1_16way(
    const uint16_t det_mask[W6_M],
    const float llr0_arr[W6_N],
    int n_active_v,
    uint16_t run_lanes_mask,
    float alpha,
    int max_iter,
    v16f *q_msg,
    v16f *r_msg,
    v16f *post_v,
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
        v16f vl = v16f_set1((v < n_active_v) ? llr0_arr[v] : 1e6f);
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
            float l0 = (v < n_active_v) ? llr0_arr[v] : 1e6f;
            v16f s = v16f_set1(l0);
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

/* =========================================================================
 * Tier 2: Single-Shot Active-Cluster Subgraph 16-Lane Disordered Relay-BP
 * Prunes to 2-hop active frontier on single shot (16x sparser than 16-stream
 * union!), automatically falling back to contiguous full graph if n_ac > 320.
 * ========================================================================= */
static int decode_w6_tier2_relay_16lanes_active(
    const uint64_t det_bits[7],
    const float llr0_arr[W6_N],
    int n_active_v,
    int max_iter,
    v16f *q_msg,
    v16f *r_msg,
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

    /* O(1) fast trigger density check: only extract 2-hop subgraph when syndrome is sparse */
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
    if (!use_subgraph) {
        n_ac = W6_M;
        for (int c = 0; c < W6_M; ++c) act_c[c] = (uint16_t)c;
        n_av = W6_N;
        for (int v = 0; v < W6_N; ++v) act_v[v] = (uint16_t)v;
    }

    uint16_t syn16[W6_M];
    for (int c = 0; c < W6_M; ++c) {
        syn16[c] = ((det_bits[c >> 6] >> (c & 63)) & 1ULL) ? 0xFFFF : 0x0000;
    }

    v16f llr_init[W6_N];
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
    }

    if (use_subgraph) {
        /* Initialize ALL edges of act_v (and edges touching act_c) so v_msg/r_msg are clean */
        for (int i = 0; i < n_av; ++i) {
            int v = act_v[i];
            for (uint32_t k = W6_V_PTR[v]; k < W6_V_PTR[v + 1]; ++k) {
                uint32_t ei = W6_V_EDGES[k];
                q_msg[ei] = llr_init[v];
                r_msg[ei] = v_zero;
            }
        }
    } else {
        for (int v = 0; v < W6_N; ++v) {
            for (uint32_t k = W6_V_PTR[v]; k < W6_V_PTR[v + 1]; ++k) {
                uint32_t ei = W6_V_EDGES[k];
                q_msg[ei] = llr_init[v];
                r_msg[ei] = v_zero;
            }
        }
    }

    uint16_t conv_lanes = 0;
    float best_energy = 1e30f;
    int best_lane = -1;
    v16f post_v[W6_N];
    uint16_t cur_ehat[W6_N];
    if (use_subgraph) memset(cur_ehat, 0, sizeof(cur_ehat));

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
                    best_energy = energy;
                    best_lane = lane;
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

    /* Populate inactive priors FIRST, then overwrite active-cluster posteriors cleanly */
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

int main(int argc, char **argv) {
    double p_phys = (argc > 1) ? atof(argv[1]) : 0.001;
    int stream_batches = (argc > 2) ? atoi(argv[2]) : 128;
    int n_threads = (argc > 3) ? atoi(argv[3]) : 8;
    int r_stream = (argc > 4) ? atoi(argv[4]) : 12;
    if (r_stream < W6_R) r_stream = W6_R;

    uint32_t isa = hadukenn_detect_isa_caps();
    const char *backend = hadukenn_active_simd_backend();
#if defined(_OPENMP)
    omp_set_num_threads(n_threads);
#endif

    static float llr0_arr[W6_N];
    static uint64_t thresh_arr[W6_N_PHYS];
    float phys_min = 1e30f, phys_max = -1e30f, rough_min = 1e30f, rough_max = -1e30f;
    float max_fp16_qerr = 0.0f;
    for (int v = 0; v < W6_N; ++v) {
        double pv = (double)W6_COEFF_SUM[v] * p_phys;
        if (pv > 0.45) pv = 0.45;
        if (pv < 1e-12) pv = 1e-12;
        llr0_arr[v] = (float)log((1.0 - pv) / pv);
        if (v < W6_N_PHYS) {
            thresh_arr[v] = (uint64_t)(pv * (double)UINT64_MAX);
            if (llr0_arr[v] < phys_min) phys_min = llr0_arr[v];
            if (llr0_arr[v] > phys_max) phys_max = llr0_arr[v];
        } else {
            if (llr0_arr[v] < rough_min) rough_min = llr0_arr[v];
            if (llr0_arr[v] > rough_max) rough_max = llr0_arr[v];
        }
#if USE_QEC_FP16
        float qf = (float)(__fp16)llr0_arr[v];
        float err = fabsf(llr0_arr[v] - qf);
        if (err > max_fp16_qerr) max_fp16_qerr = err;
#endif
    }
#if USE_QEC_FP16
    printf("V42_FP16_LLR_DIAG: phys=[%.3f, %.3f] rough_72=[%.3f, %.3f] max_fp16_qerr=%.5f\n",
           phys_min, phys_max, rough_min, rough_max, max_fp16_qerr);
#endif

    int r0_mechs[W6_N_PHYS], n_r0 = 0;
    for (int v = 0; v < W6_N_PHYS; ++v) {
        if (W6_MIN_R[v] == 0) r0_mechs[n_r0++] = v;
    }

    int total_streams = stream_batches * 16;
    int syn_viol = 0, stream_log_errs = 0;
    int t1_wins = 0, t2_relay = 0, t3_osd = 0;
    const int stride_rows = r_stream + 8;

    double ts0 = jtech_now_sec();

    #pragma omp parallel reduction(+:syn_viol,stream_log_errs,t1_wins,t2_relay,t3_osd)
    {
        HadukennArena arena;
        hadukenn_arena_init(&arena, 8388608);
#if USE_QEC_FP16
        v16f16 *q1 = (v16f16 *)hadukenn_arena_alloc(&arena, W6_E * sizeof(v16f16));
        v16f16 *r1 = (v16f16 *)hadukenn_arena_alloc(&arena, W6_E * sizeof(v16f16));
#else
        v16f *q1 = (v16f *)hadukenn_arena_alloc(&arena, W6_E * sizeof(v16f));
        v16f *r1 = (v16f *)hadukenn_arena_alloc(&arena, W6_E * sizeof(v16f));
        v16f *p1 = (v16f *)hadukenn_arena_alloc(&arena, W6_N * sizeof(v16f));
#endif
        v16f *q2 = (v16f *)hadukenn_arena_alloc(&arena, W6_E * sizeof(v16f));
        v16f *r2 = (v16f *)hadukenn_arena_alloc(&arena, W6_E * sizeof(v16f));
        uint16_t (*det_stream)[72] = (uint16_t (*)[72])hadukenn_arena_alloc(&arena, (size_t)stride_rows * 72U * sizeof(uint16_t));

        #pragma omp for schedule(dynamic, 2)
        for (int b = 0; b < stream_batches; ++b) {
            uint64_t rng = 0x290020261208ULL ^ ((uint64_t)(b + 1) * 0x9E3779B97F4A7C15ULL);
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

                uint16_t need_mask = 0;
                if (is_final) {
                    for (int dr = 0; dr < W6_R; ++dr)
                        for (int c = 0; c < 72; ++c) need_mask |= det_stream[r + dr][c];
                } else {
                    for (int c = 0; c < 72; ++c) need_mask |= det_stream[r][c];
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

                uint16_t ehat_mask[W6_N];
#if USE_QEC_FP16
                int cmask = decode_w6_tier1_16way_fp16(win_dm, llr0_arr, n_active_v, need_mask, 0.75f, 8, q1, r1, ehat_mask);
#else
                int cmask = decode_w6_tier1_16way(win_dm, llr0_arr, n_active_v, need_mask, 0.75f, 8, q1, r1, p1, ehat_mask);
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
                        if (decode_w6_tier2_relay_16lanes_active(det_l, llr0_arr, n_active_v, 20, q2, r2, eh_l, r_pllr)) {
                            t2_relay++;
                        } else {
                            t3_osd++;
                            osd0_fallback_w6_sparse_fast(det_l, r_pllr, llr0_arr, n_active_v, eh_l);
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
    const char *tag = USE_QEC_FP16 ? "V42_HYBRID_FP16_R" : "V42_HYBRID_QEC_R";
    printf("%s%d[thr=%d hal=%s isa=0x%x]: p=%.4f streams=%d rounds=%d syn_viol=%d t1_16way=%d t2_relay=%d t3_osd=%d log_err=%d (pL_cyc=%.3e) latency=%.3fus/round\n",
           tag, r_stream, n_threads, backend, isa, p_phys, total_streams, total_rounds, syn_viol,
           t1_wins, t2_relay, t3_osd, stream_log_errs, p_l_cyc, us_per_round);
    return (syn_viol == 0 && stream_log_errs == 0) ? 0 : 1;
}
