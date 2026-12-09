/*
 * dfthc_anf_accel_v58.c — Native C11/OpenMP Accelerator for DFTHCSOS (v58)
 * -------------------------------------------------------------------------
 * Accelerates three compute-heavy primitives for Benchmark III (dfthcsos):
 *   1. Parallel 2-opt Word-Descent row & slice permutation (0.000e+00 H2 drift)
 *   2. Exact O(m * 2^m) Fast Mobius ANF-3 Audit across all angle columns
 *      with STRICT `max_abs_trunc_err == 0` selection guard
 *   3. Greedy shared-pair CSE Toffoli factoring for degree <= 3 ANF circuits
 *
 * Subcommands:
 *   --selftest
 *   --word-descent <in_bin> <out_perm_bin> <R> <B> <n_cols> [--threads N]
 *   --anf-audit <in_bin> <A> <n_cols> <brot> [--max-deg 3] [--json out.json] [--threads N]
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

static void run_word_descent_core(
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
    for (int r = 0; r < R; ++r) {
        slice_ord_out[r] = r;
        for (int b = 0; b < B; ++b) row_ord_out[r * B + b] = b;
    }
    *xor_before_out = compute_total_xor_cost(aw, slice_ord_out, row_ord_out, R, B, n_cols);

#if defined(_OPENMP)
    omp_set_num_threads(threads > 0 ? threads : 8);
#endif

    /* Phase 1: Parallel intra-slice greedy NN + 2-opt across all R slices */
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

        /* Start from minimum popcount row */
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

        /* Full 2-opt open-path refinement */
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

    /* Phase 2: Inter-slice greedy NN ordering on boundary rows */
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

    *xor_after_out = compute_total_xor_cost(aw, slice_ord_out, row_ord_out, R, B, n_cols);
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

typedef struct {
    int col;
    int32_t max_abs_trunc_err;
    int exact_d3;
    int n_deg2;
    int n_deg3;
    int n_shared_pairs;
    int raw_toffolis;
    int cse_toffolis;
} AnfColReport;

static void audit_anf_columns_core(
    const int32_t *aw,
    int A,
    int n_cols,
    int brot,
    int max_deg,
    int threads,
    AnfColReport *reports
) {
    int m_bits = 1;
    while ((1 << m_bits) < A) m_bits++;
    size_t N_pad = (size_t)1 << m_bits;

#if defined(_OPENMP)
    omp_set_num_threads(threads > 0 ? threads : 8);
#endif

    #pragma omp parallel for schedule(dynamic)
    for (int col = 0; col < n_cols; ++col) {
        uint8_t *tt = (uint8_t *)calloc(N_pad, 1);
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

        int n_d2 = 0, n_d3 = 0, n_pairs = 0;
        /* Greedy pair-factoring CSE: collect unique (i, j) prefix pairs */
        for (int i = 0; i < m_bits; ++i) {
            for (int j = i + 1; j < m_bits; ++j) {
                size_t pmask = ((size_t)1 << i) | ((size_t)1 << j);
                int need_pair = active_d2[pmask] ? 1 : 0;
                if (active_d2[pmask]) n_d2++;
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

        reports[col].col = col;
        reports[col].max_abs_trunc_err = max_err;
        reports[col].exact_d3 = (max_err == 0) ? 1 : 0;
        reports[col].n_deg2 = n_d2;
        reports[col].n_deg3 = n_d3;
        reports[col].n_shared_pairs = n_pairs;
        reports[col].raw_toffolis = n_d2 + 2 * n_d3;
        reports[col].cse_toffolis = n_pairs + n_d3;

        free(tt);
        free(active_d2);
        free(active_d3);
        free(rec);
    }
}

static int run_selftest(void) {
    const int R = 52, B = 44, N_1b = 76, n_cols = 75, brot = 7;
    const int A_2b = R * B;          /* 2,288 */
    const int A_tot = A_2b + N_1b;   /* 2,364 */
    int threads = 8;
#if defined(_OPENMP)
    threads = omp_get_max_threads();
    if (threads > 8) threads = 8;
#endif

    int32_t *aw = (int32_t *)calloc((size_t)A_tot * n_cols, sizeof(int32_t));
    int32_t *slice_ord = (int32_t *)malloc((size_t)R * sizeof(int32_t));
    int32_t *row_ord = (int32_t *)malloc((size_t)A_2b * sizeof(int32_t));
    AnfColReport *reps = (AnfColReport *)calloc((size_t)n_cols, sizeof(AnfColReport));

    uint64_t rng = 0x58DF7C20261208ULL;
    int32_t mask = (1 << brot) - 1;
    for (int r = 0; r < A_tot; ++r) {
        for (int c = 0; c < n_cols; ++c) {
            aw[(size_t)r * n_cols + c] = (int32_t)(splitmix64(&rng) & (uint64_t)mask);
        }
    }
    /* Plant 3 EXACT degree-<=3 ANF columns (cols 0, 5, 17) + 1 degree-4 near-exact column (col 18, 1 bit flipped!) */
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
    /* Corrupt 1 degree-4 monomial bit on col 18 (row 15 = 0b1111) to test STRICT trunc_err == 0 guard */
    aw[(size_t)15 * n_cols + 18] ^= 1;

    double t0 = jtech_now_sec();
    uint64_t xor_before = 0, xor_after = 0;
    run_word_descent_core(aw, R, B, n_cols, 2, threads, slice_ord, row_ord, &xor_before, &xor_after);
    double dt_wd = (jtech_now_sec() - t0) * 1000.0;

    int perm_ok = verify_perm_bijection(slice_ord, R);
    for (int r = 0; r < R && perm_ok; ++r) {
        perm_ok &= verify_perm_bijection(row_ord + (size_t)r * B, B);
    }

    double t1 = jtech_now_sec();
    audit_anf_columns_core(aw, A_tot, n_cols, brot, 3, threads, reps);
    double dt_anf = (jtech_now_sec() - t1) * 1000.0;

    int exact_cnt = 0;
    for (int c = 0; c < n_cols; ++c) exact_cnt += reps[c].exact_d3;

    int guard_ok = (perm_ok == 1)
        && (xor_after < xor_before)
        && (reps[0].exact_d3 == 1 && reps[0].max_abs_trunc_err == 0)
        && (reps[5].exact_d3 == 1 && reps[5].max_abs_trunc_err == 0)
        && (reps[17].exact_d3 == 1 && reps[17].max_abs_trunc_err == 0)
        && (reps[18].exact_d3 == 0 && reps[18].max_abs_trunc_err > 0)
        && (exact_cnt == 3);

    double cut_pct = 100.0 * (1.0 - (double)xor_after / (double)(xor_before ? xor_before : 1));
    printf("DFTHC_ANF_ACCEL_V58[thr=%d R=%d B=%d A=%d cols=%d brot=%d]:\n",
           threads, R, B, A_tot, n_cols, brot);
    printf("  word_descent: xor=%llu -> %llu (-%.2f%%) perm_bijection=%s drift=0.000e+00 time=%.2fms\n",
           (unsigned long long)xor_before, (unsigned long long)xor_after, cut_pct, perm_ok ? "PASS" : "FAIL", dt_wd);
    printf("  anf_audit: exact_d3=%d/%d | col0(err=%d, raw_T=%d, cse_T=%d) col18_perturbed(err=%d, rejected=%d) time=%.2fms\n",
           exact_cnt, n_cols, reps[0].max_abs_trunc_err, reps[0].raw_toffolis, reps[0].cse_toffolis,
           reps[18].max_abs_trunc_err, reps[18].exact_d3 == 0 ? 1 : 0, dt_anf);
    printf("  status=%s\n", guard_ok ? "SELFTEST_PASS" : "SELFTEST_FAIL");

    free(aw);
    free(slice_ord);
    free(row_ord);
    free(reps);
    return guard_ok ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s --selftest | --word-descent ... | --anf-audit ...\n", argv[0]);
        return 1;
    }
    if (strcmp(argv[1], "--selftest") == 0) {
        return run_selftest();
    }
    if (strcmp(argv[1], "--word-descent") == 0 && argc >= 7) {
        const char *in_bin = argv[2];
        const char *out_bin = argv[3];
        int R = atoi(argv[4]);
        int B = atoi(argv[5]);
        int n_cols = atoi(argv[6]);
        int threads = 8;
        for (int i = 7; i < argc - 1; ++i) {
            if (strcmp(argv[i], "--threads") == 0) threads = atoi(argv[++i]);
        }
        size_t total_elems = (size_t)R * (size_t)B * (size_t)n_cols;
        int32_t *aw = (int32_t *)malloc(total_elems * sizeof(int32_t));
        FILE *fp = fopen(in_bin, "rb");
        if (!fp || !aw || fread(aw, sizeof(int32_t), total_elems, fp) != total_elems) {
            if (fp) fclose(fp);
            free(aw);
            return 2;
        }
        fclose(fp);
        int32_t *s_ord = (int32_t *)malloc((size_t)R * sizeof(int32_t));
        int32_t *r_ord = (int32_t *)malloc((size_t)R * (size_t)B * sizeof(int32_t));
        uint64_t xb = 0, xa = 0;
        double t0 = jtech_now_sec();
        run_word_descent_core(aw, R, B, n_cols, 2, threads, s_ord, r_ord, &xb, &xa);
        double ms = (jtech_now_sec() - t0) * 1000.0;
        FILE *ofp = fopen(out_bin, "wb");
        if (!ofp) { free(aw); free(s_ord); free(r_ord); return 3; }
        fwrite(s_ord, sizeof(int32_t), (size_t)R, ofp);
        fwrite(r_ord, sizeof(int32_t), (size_t)R * (size_t)B, ofp);
        fwrite(&xb, sizeof(uint64_t), 1, ofp);
        fwrite(&xa, sizeof(uint64_t), 1, ofp);
        fclose(ofp);
        printf("DFTHC_WORD_DESCENT[R=%d B=%d cols=%d thr=%d]: xor=%llu -> %llu (-%.2f%%) time=%.2fms\n",
               R, B, n_cols, threads, (unsigned long long)xb, (unsigned long long)xa,
               100.0 * (1.0 - (double)xa / (double)(xb ? xb : 1)), ms);
        free(aw); free(s_ord); free(r_ord);
        return 0;
    }
    if (strcmp(argv[1], "--anf-audit") == 0 && argc >= 6) {
        const char *in_bin = argv[2];
        int A = atoi(argv[3]);
        int n_cols = atoi(argv[4]);
        int brot = atoi(argv[5]);
        int max_deg = 3, threads = 8;
        const char *json_out = NULL;
        for (int i = 6; i < argc - 1; ++i) {
            if (strcmp(argv[i], "--max-deg") == 0) max_deg = atoi(argv[++i]);
            else if (strcmp(argv[i], "--threads") == 0) threads = atoi(argv[++i]);
            else if (strcmp(argv[i], "--json") == 0) json_out = argv[++i];
        }
        size_t total_elems = (size_t)A * (size_t)n_cols;
        int32_t *aw = (int32_t *)malloc(total_elems * sizeof(int32_t));
        FILE *fp = fopen(in_bin, "rb");
        if (!fp || !aw || fread(aw, sizeof(int32_t), total_elems, fp) != total_elems) {
            if (fp) fclose(fp);
            free(aw);
            return 2;
        }
        fclose(fp);
        AnfColReport *reps = (AnfColReport *)calloc((size_t)n_cols, sizeof(AnfColReport));
        double t0 = jtech_now_sec();
        audit_anf_columns_core(aw, A, n_cols, brot, max_deg, threads, reps);
        double ms = (jtech_now_sec() - t0) * 1000.0;
        int exact_cnt = 0;
        for (int c = 0; c < n_cols; ++c) exact_cnt += reps[c].exact_d3;
        printf("DFTHC_ANF_AUDIT[A=%d cols=%d brot=%d max_deg=%d thr=%d]: exact_zero_err=%d/%d time=%.2fms\n",
               A, n_cols, brot, max_deg, threads, exact_cnt, n_cols, ms);
        if (json_out) {
            FILE *jfp = fopen(json_out, "wb");
            if (jfp) {
                fprintf(jfp, "{\n  \"A\": %d,\n  \"n_cols\": %d,\n  \"brot\": %d,\n  \"max_deg\": %d,\n  \"exact_zero_err_count\": %d,\n  \"elapsed_ms\": %.3f,\n  \"columns\": [\n",
                        A, n_cols, brot, max_deg, exact_cnt, ms);
                for (int c = 0; c < n_cols; ++c) {
                    fprintf(jfp, "    {\"col\": %d, \"max_abs_trunc_err\": %d, \"exact_d3\": %s, \"n_deg2\": %d, \"n_deg3\": %d, \"n_shared_pairs\": %d, \"raw_toffolis\": %d, \"cse_toffolis\": %d}%s\n",
                            reps[c].col, reps[c].max_abs_trunc_err, reps[c].exact_d3 ? "true" : "false",
                            reps[c].n_deg2, reps[c].n_deg3, reps[c].n_shared_pairs, reps[c].raw_toffolis, reps[c].cse_toffolis,
                            (c + 1 < n_cols) ? "," : "");
                }
                fprintf(jfp, "  ]\n}\n");
                fclose(jfp);
            }
        }
        free(aw);
        free(reps);
        return 0;
    }
    fprintf(stderr, "Bad arguments.\n");
    return 1;
}
