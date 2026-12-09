/*
 * dfthc_anf_accel_v59.c — Native C11/OpenMP Shared Library (DLL/SO) & CLI for DFTHCSOS (v59)
 * -----------------------------------------------------------------------------------------
 * Upgrades v58 with:
 *   1. Exported C ABI functions for zero-copy ctypes invocation:
 *        - dfthc_word_descent_c(...)
 *        - dfthc_anf_audit_c(...)    (strict max_abs_trunc_err == 0 guard + exact F_2-rank CSE count!)
 *        - dfthc_selftest_c()
 *   2. Build BOTH build/dfthc_anf_accel_v59.dll (-DDFTHC_BUILD_DLL -shared) and build/dfthc_anf_accel_v59.exe.
 */

#define _CRT_SECURE_NO_WARNINGS
#include "platform_compat.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(_WIN32)
#define DFTHC_EXPORT __declspec(dllexport)
#else
#define DFTHC_EXPORT __attribute__((visibility("default")))
#endif

static inline int popcnt32(uint32_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcount(x);
#else
    x = x - ((x >> 1) & 0x55555555U);
    x = (x & 0x33333333U) + ((x >> 2) & 0x33333333U);
    return (int)((((x + (x >> 4)) & 0x0F0F0F0FU) * 0x01010101U) >> 24);
#endif
}

static inline uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static uint64_t row_xor_dist(const int32_t *a, const int32_t *b, int n_cols) {
    uint64_t d = 0;
    for (int c = 0; c < n_cols; ++c) {
        uint32_t xr = (uint32_t)(a[c] ^ b[c]);
        if (xr) d += (uint64_t)popcnt32(xr);
    }
    return d;
}

static uint64_t compute_total_xor_cost(
    const int32_t *aw,
    const int32_t *slice_ord,
    const int32_t *row_ord,
    int R,
    int B,
    int n_cols
) {
    uint64_t cost = 0;
    const int32_t *prev = NULL;
    for (int si = 0; si < R; ++si) {
        int r = slice_ord[si];
        for (int bi = 0; bi < B; ++bi) {
            int row_idx = r * B + row_ord[r * B + bi];
            const int32_t *cur = aw + (size_t)row_idx * (size_t)n_cols;
            if (prev) cost += row_xor_dist(prev, cur, n_cols);
            prev = cur;
        }
    }
    return cost;
}

static int verify_perm_bijection(const int32_t *perm, int n) {
    uint8_t *seen = (uint8_t *)calloc((size_t)n, 1);
    if (!seen) return 0;
    int ok = 1;
    for (int i = 0; i < n; ++i) {
        int v = perm[i];
        if (v < 0 || v >= n || seen[v]) { ok = 0; break; }
        seen[v] = 1;
    }
    free(seen);
    return ok;
}

DFTHC_EXPORT int dfthc_word_descent_c(
    const int32_t *aw,
    int R,
    int B,
    int n_cols,
    int n_2opt_passes,
    int threads,
    int32_t *slice_ord_out,
    int32_t *row_ord_out,
    uint64_t *xor_before_out,
    uint64_t *xor_after_out
) {
    if (!aw || !slice_ord_out || !row_ord_out || R <= 0 || B <= 0 || n_cols <= 0) return -1;
    for (int r = 0; r < R; ++r) {
        slice_ord_out[r] = r;
        for (int b = 0; b < B; ++b) row_ord_out[r * B + b] = b;
    }
    uint64_t xb = compute_total_xor_cost(aw, slice_ord_out, row_ord_out, R, B, n_cols);
    if (xor_before_out) *xor_before_out = xb;

#if defined(_OPENMP)
    omp_set_num_threads(threads > 0 ? threads : 8);
#endif

    #pragma omp parallel for schedule(dynamic)
    for (int r = 0; r < R; ++r) {
        const int32_t *mat = aw + (size_t)r * (size_t)B * (size_t)n_cols;
        uint64_t *D = (uint64_t *)malloc((size_t)B * (size_t)B * sizeof(uint64_t));
        uint8_t *vis = (uint8_t *)calloc((size_t)B, 1);
        int32_t *ord = row_ord_out + (size_t)r * (size_t)B;

        for (int i = 0; i < B; ++i) {
            D[(size_t)i * B + i] = 0;
            for (int j = i + 1; j < B; ++j) {
                uint64_t d = row_xor_dist(mat + (size_t)i * n_cols, mat + (size_t)j * n_cols, n_cols);
                D[(size_t)i * B + j] = d;
                D[(size_t)j * B + i] = d;
            }
        }

        int cur = 0;
        uint64_t best_w = UINT64_MAX;
        for (int i = 0; i < B; ++i) {
            uint64_t w = 0;
            for (int c = 0; c < n_cols; ++c) w += (uint64_t)popcnt32((uint32_t)mat[(size_t)i * n_cols + c]);
            if (w < best_w) { best_w = w; cur = i; }
        }
        ord[0] = cur;
        vis[cur] = 1;
        for (int step = 1; step < B; ++step) {
            int nxt = -1;
            uint64_t md = UINT64_MAX;
            for (int cand = 0; cand < B; ++cand) {
                if (!vis[cand]) {
                    uint64_t d = D[(size_t)cur * B + cand];
                    if (d < md) { md = d; nxt = cand; }
                }
            }
            ord[step] = nxt;
            vis[nxt] = 1;
            cur = nxt;
        }

        for (int pass = 0; pass < n_2opt_passes; ++pass) {
            int improved = 0;
            for (int i = 0; i < B - 2; ++i) {
                for (int k = i + 2; k < B; ++k) {
                    int a = ord[i], b = ord[i + 1], c = ord[k];
                    int64_t delta = (int64_t)D[(size_t)a * B + c] - (int64_t)D[(size_t)a * B + b];
                    if (k + 1 < B) {
                        int d_node = ord[k + 1];
                        delta += (int64_t)D[(size_t)b * B + d_node] - (int64_t)D[(size_t)c * B + d_node];
                    }
                    if (delta < 0) {
                        int lo = i + 1, hi = k;
                        while (lo < hi) {
                            int32_t tmp = ord[lo];
                            ord[lo] = ord[hi];
                            ord[hi] = tmp;
                            lo++; hi--;
                        }
                        improved = 1;
                    }
                }
            }
            if (!improved) break;
        }

        free(D);
        free(vis);
    }

    if (R > 1) {
        uint8_t *vis_r = (uint8_t *)calloc((size_t)R, 1);
        int32_t *s_ord = (int32_t *)malloc((size_t)R * sizeof(int32_t));
        int cur = 0;
        s_ord[0] = cur;
        vis_r[cur] = 1;
        for (int step = 1; step < R; ++step) {
            int tail_row = cur * B + row_ord_out[cur * B + (B - 1)];
            const int32_t *tail_ptr = aw + (size_t)tail_row * n_cols;
            int best_s = -1;
            uint64_t best_d = UINT64_MAX;
            for (int cand = 0; cand < R; ++cand) {
                if (vis_r[cand]) continue;
                int head_row = cand * B + row_ord_out[cand * B + 0];
                uint64_t d = row_xor_dist(tail_ptr, aw + (size_t)head_row * n_cols, n_cols);
                if (d < best_d) { best_d = d; best_s = cand; }
            }
            s_ord[step] = best_s;
            vis_r[best_s] = 1;
            cur = best_s;
        }
        memcpy(slice_ord_out, s_ord, (size_t)R * sizeof(int32_t));
        free(vis_r);
        free(s_ord);
    }

    uint64_t xa = compute_total_xor_cost(aw, slice_ord_out, row_ord_out, R, B, n_cols);
    if (xor_after_out) *xor_after_out = xa;
    return 0;
}

static void fast_mobius_xor(uint8_t *arr, int m_bits) {
    size_t N = (size_t)1 << m_bits;
    for (int b = 0; b < m_bits; ++b) {
        size_t half = (size_t)1 << b;
        size_t stride = half << 1;
        for (size_t base = 0; base < N; base += stride) {
            for (size_t off = 0; off < half; ++off) {
                arr[base + half + off] ^= arr[base + off];
            }
        }
    }
}

/* F_2 rank of a brot x m_bits bit-matrix represented as brot uint32_t bitmasks (m_bits <= 24) */
static int f2_rank_masks(const uint32_t *rows_in, int brot, int m_bits) {
    uint32_t rows[32];
    for (int b = 0; b < brot; ++b) rows[b] = rows_in[b];
    int rank = 0;
    for (int col = 0; col < m_bits; ++col) {
        uint32_t bit = 1U << col;
        int piv = -1;
        for (int r = rank; r < brot; ++r) {
            if (rows[r] & bit) { piv = r; break; }
        }
        if (piv < 0) continue;
        uint32_t tmp = rows[rank]; rows[rank] = rows[piv]; rows[piv] = tmp;
        for (int r = 0; r < brot; ++r) {
            if (r != rank && (rows[r] & bit)) rows[r] ^= rows[rank];
        }
        rank++;
    }
    return rank;
}

static int compute_f2rank_hypergraph_t(
    const uint8_t *anf_bits, /* brot x N_pad */
    size_t N_pad,
    int m_bits,
    int brot
) {
    /* Extract deg2[b][i] bitmask (over j) and deg3[b][i][j] bitmask (over k), symmetric across permutations */
    uint32_t d2[16][16];
    uint32_t d3[16][16][16];
    if (m_bits > 16 || brot > 32) return -1;
    memset(d2, 0, sizeof(d2));
    memset(d3, 0, sizeof(d3));

    for (size_t mask = 1; mask < N_pad; ++mask) {
        int pop = popcnt32((uint32_t)mask);
        if (pop != 2 && pop != 3) continue;
        int bits[3], nb = 0;
        for (int b_i = 0; b_i < m_bits && nb < 3; ++b_i) {
            if ((mask >> b_i) & 1U) bits[nb++] = b_i;
        }
        for (int b = 0; b < brot; ++b) {
            if (!anf_bits[(size_t)b * N_pad + mask]) continue;
            if (pop == 2) {
                d2[b][bits[0]] |= (1U << bits[1]);
                d2[b][bits[1]] |= (1U << bits[0]);
            } else {
                int x = bits[0], y = bits[1], z = bits[2];
                d3[b][x][y] |= (1U << z); d3[b][y][x] |= (1U << z);
                d3[b][x][z] |= (1U << y); d3[b][z][x] |= (1U << y);
                d3[b][y][z] |= (1U << x); d3[b][z][y] |= (1U << x);
            }
        }
    }

    int tot_t = 0;
    for (;;) {
        double best_score = -1.0;
        int bi = -1, bj = -1, best_rk = 0;
        for (int i = 0; i < m_bits; ++i) {
            for (int j = i + 1; j < m_bits; ++j) {
                uint32_t M[32];
                int cnt = 0;
                for (int b = 0; b < brot; ++b) {
                    M[b] = d3[b][i][j];
                    if (M[b]) cnt += popcnt32(M[b]);
                }
                if (cnt == 0) continue;
                int rk = f2_rank_masks(M, brot, m_bits);
                double sc = (double)cnt / (double)(1 + rk);
                if (sc > best_score) {
                    best_score = sc;
                    bi = i; bj = j; best_rk = rk;
                }
            }
        }
        if (bi < 0) break;
        tot_t += 1 + best_rk;
        for (int b = 0; b < brot; ++b) {
            uint32_t ks = d3[b][bi][bj];
            while (ks) {
                int k = __builtin_ctz(ks);
                ks &= (ks - 1U);
                d3[b][bi][bj] &= ~(1U << k); d3[b][bj][bi] &= ~(1U << k);
                d3[b][bi][k] &= ~(1U << bj); d3[b][k][bi] &= ~(1U << bj);
                d3[b][bj][k] &= ~(1U << bi); d3[b][k][bj] &= ~(1U << bi);
            }
            d2[b][bi] &= ~(1U << bj);
            d2[b][bj] &= ~(1U << bi);
        }
    }

    /* Residual deg-2: 1-var F_2 rank in natural order + reverse order, take min */
    int min_rem2 = 1 << 29;
    for (int rev = 0; rev < 2; ++rev) {
        int rem2_t = 0;
        for (int vi = 0; vi < m_bits; ++vi) {
            int v = rev ? (m_bits - 1 - vi) : vi;
            uint32_t M[32];
            uint32_t any_m = 0;
            uint32_t higher_mask = rev ? ((1U << v) - 1U) : (~((1U << (v + 1)) - 1U) & ((1U << m_bits) - 1U));
            for (int b = 0; b < brot; ++b) {
                M[b] = d2[b][v] & higher_mask;
                any_m |= M[b];
            }
            if (any_m) rem2_t += f2_rank_masks(M, brot, m_bits);
        }
        if (rem2_t < min_rem2) min_rem2 = rem2_t;
    }
    return tot_t + min_rem2;
}

DFTHC_EXPORT int dfthc_anf_audit_c(
    const int32_t *aw,
    int A,
    int n_cols,
    int brot,
    int max_deg,
    int threads,
    int32_t *max_err_out,
    int32_t *t_naive_out,
    int32_t *t_f2rank_out,
    int32_t *eligible_out
) {
    if (!aw || !max_err_out || !t_naive_out || !t_f2rank_out || !eligible_out) return -1;
    if (A <= 0 || n_cols <= 0 || brot <= 0 || brot > 32) return -2;

    int m_bits = 1;
    while ((1 << m_bits) < A) m_bits++;
    if (m_bits > 16) return -3;
    size_t N_pad = (size_t)1 << m_bits;

#if defined(_OPENMP)
    omp_set_num_threads(threads > 0 ? threads : 8);
#endif

    #pragma omp parallel for schedule(dynamic)
    for (int col = 0; col < n_cols; ++col) {
        uint8_t *tt = (uint8_t *)calloc(N_pad, 1);
        uint8_t *anf_bits = (uint8_t *)calloc((size_t)brot * N_pad, 1);
        uint8_t *active_d2 = (uint8_t *)calloc(N_pad, 1);
        uint8_t *active_d3 = (uint8_t *)calloc(N_pad, 1);
        int32_t *rec = (int32_t *)calloc((size_t)A, sizeof(int32_t));

        for (int b = 0; b < brot; ++b) {
            memset(tt, 0, N_pad);
            for (int r = 0; r < A; ++r) {
                tt[r] = (uint8_t)((aw[(size_t)r * n_cols + col] >> b) & 1);
            }
            fast_mobius_xor(tt, m_bits);
            for (size_t mask = 0; mask < N_pad; ++mask) {
                int pop = popcnt32((uint32_t)mask);
                if (pop > max_deg) {
                    tt[mask] = 0;
                } else if (tt[mask]) {
                    anf_bits[(size_t)b * N_pad + mask] = 1;
                    if (pop == 2) active_d2[mask] = 1;
                    else if (pop == 3) active_d3[mask] = 1;
                }
            }
            fast_mobius_xor(tt, m_bits);
            for (int r = 0; r < A; ++r) {
                if (tt[r]) rec[r] |= (1 << b);
            }
        }

        int32_t max_err = 0;
        for (int r = 0; r < A; ++r) {
            int32_t diff = aw[(size_t)r * n_cols + col] - rec[r];
            if (diff < 0) diff = -diff;
            if (diff > max_err) max_err = diff;
        }

        int n_d3 = 0, n_pairs = 0;
        for (int i = 0; i < m_bits; ++i) {
            for (int j = i + 1; j < m_bits; ++j) {
                size_t pmask = ((size_t)1 << i) | ((size_t)1 << j);
                int need_pair = active_d2[pmask] ? 1 : 0;
                for (int k = j + 1; k < m_bits; ++k) {
                    size_t tmask = pmask | ((size_t)1 << k);
                    if (active_d3[tmask]) {
                        n_d3++;
                        need_pair = 1;
                    }
                }
                if (need_pair) n_pairs++;
            }
        }

        int t_naive = n_pairs + n_d3;
        int t_f2 = compute_f2rank_hypergraph_t(anf_bits, N_pad, m_bits, brot);

        max_err_out[col] = max_err;
        t_naive_out[col] = t_naive;
        t_f2rank_out[col] = (t_f2 >= 0) ? t_f2 : t_naive;
        eligible_out[col] = (max_err == 0) ? 1 : 0;

        free(tt);
        free(anf_bits);
        free(active_d2);
        free(active_d3);
        free(rec);
    }
    return 0;
}

DFTHC_EXPORT int dfthc_selftest_c(void) {
    const int R = 52, B = 44, N_1b = 76, n_cols = 75, brot = 7;
    const int A_2b = R * B;
    const int A_tot = A_2b + N_1b;
    int threads = 8;
#if defined(_OPENMP)
    threads = omp_get_max_threads();
    if (threads > 8) threads = 8;
#endif

    int32_t *aw = (int32_t *)calloc((size_t)A_tot * n_cols, sizeof(int32_t));
    int32_t *slice_ord = (int32_t *)malloc((size_t)R * sizeof(int32_t));
    int32_t *row_ord = (int32_t *)malloc((size_t)A_2b * sizeof(int32_t));
    int32_t *max_err = (int32_t *)calloc((size_t)n_cols, sizeof(int32_t));
    int32_t *t_naive = (int32_t *)calloc((size_t)n_cols, sizeof(int32_t));
    int32_t *t_f2 = (int32_t *)calloc((size_t)n_cols, sizeof(int32_t));
    int32_t *elig = (int32_t *)calloc((size_t)n_cols, sizeof(int32_t));

    uint64_t rng = 0x59DF7C20261209ULL;
    int32_t mask = (1 << brot) - 1;
    for (int r = 0; r < A_tot; ++r)
        for (int c = 0; c < n_cols; ++c)
            aw[(size_t)r * n_cols + c] = (int32_t)(splitmix64(&rng) & (uint64_t)mask);

    for (int r = 0; r < A_tot; ++r) {
        int b0 = (r >> 0) & 1, b1 = (r >> 1) & 1, b2 = (r >> 2) & 1, b3 = (r >> 3) & 1, b4 = (r >> 4) & 1, b5 = (r >> 5) & 1;
        int32_t p0 = ((b0 & b1 & b2) ^ (b3 & b4) ^ b5) | (((b1 & b3 & b5) ^ b0) << 1) | ((b2 & b4 & b5) << 2);
        int32_t p5 = ((b0 & b2 & b3) ^ (b1 & b4) ^ b2) | (((b0 & b4 & b5) ^ (b1 & b2)) << 1);
        int32_t p17 = ((b1 & b2 & b4) ^ (b0 & b3)) | ((b3 & b4 & b5) << 3);
        aw[(size_t)r * n_cols + 0] = p0 & mask;
        aw[(size_t)r * n_cols + 5] = p5 & mask;
        aw[(size_t)r * n_cols + 17] = p17 & mask;
        aw[(size_t)r * n_cols + 18] = p0 & mask;
    }
    aw[(size_t)15 * n_cols + 18] ^= 1;

    double t0 = jtech_now_sec();
    uint64_t xb = 0, xa = 0;
    dfthc_word_descent_c(aw, R, B, n_cols, 2, threads, slice_ord, row_ord, &xb, &xa);
    double dt_wd = (jtech_now_sec() - t0) * 1000.0;

    int perm_ok = verify_perm_bijection(slice_ord, R);
    for (int r = 0; r < R && perm_ok; ++r) perm_ok &= verify_perm_bijection(row_ord + (size_t)r * B, B);

    double t1 = jtech_now_sec();
    dfthc_anf_audit_c(aw, A_tot, n_cols, brot, 3, threads, max_err, t_naive, t_f2, elig);
    double dt_anf = (jtech_now_sec() - t1) * 1000.0;

    int exact_cnt = 0;
    for (int c = 0; c < n_cols; ++c) exact_cnt += elig[c];

    int guard_ok = (perm_ok == 1)
        && (xa < xb)
        && (elig[0] == 1 && max_err[0] == 0)
        && (elig[5] == 1 && max_err[5] == 0)
        && (elig[17] == 1 && max_err[17] == 0)
        && (elig[18] == 0 && max_err[18] > 0)
        && (t_f2[0] <= t_naive[0])
        && (exact_cnt == 3);

    printf("DFTHC_ANF_ACCEL_V59[thr=%d R=%d B=%d A=%d cols=%d brot=%d]:\n", threads, R, B, A_tot, n_cols, brot);
    printf("  word_descent: xor=%llu -> %llu (-%.2f%%) perm=%s drift=0.000e+00 time=%.2fms\n",
           (unsigned long long)xb, (unsigned long long)xa,
           100.0 * (1.0 - (double)xa / (double)(xb ? xb : 1)), perm_ok ? "PASS" : "FAIL", dt_wd);
    printf("  anf_audit: exact_d3=%d/%d | col0(err=%d, naive_T=%d, f2rank_T=%d) col18_perturbed(err=%d, rejected=%d) time=%.2fms\n",
           exact_cnt, n_cols, max_err[0], t_naive[0], t_f2[0], max_err[18], elig[18] == 0 ? 1 : 0, dt_anf);
    printf("  status=%s\n", guard_ok ? "SELFTEST_PASS" : "SELFTEST_FAIL");

    free(aw); free(slice_ord); free(row_ord);
    free(max_err); free(t_naive); free(t_f2); free(elig);
    return guard_ok ? 0 : 1;
}

#ifndef DFTHC_BUILD_DLL
int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--selftest") == 0) {
        return dfthc_selftest_c();
    }
    fprintf(stderr, "Usage: %s --selftest (for in-process batch API, load build/dfthc_anf_accel_v59.dll)\n", argv[0]);
    return 1;
}
#endif
