/*
 * gf2_flip_graph_v46.c — Multi-Core OpenMP Kauers-Moosbauer F_2 Flip-Graph Rank Reducer
 * Starts from exact textbook k^2 rank-1 bilinear decomposition (zero hardcoded answers!)
 * and searches F_2 flip + reduction + exact rank-preserving split moves across 8 cores to
 * minimize bilinear rank R (= exact Toffoli CCX count for quantum F_{2^k} multipliers).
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

#define MAX_K 12
#define MAX_R 256

typedef struct {
    int k;
    uint32_t poly;
    int r;
    uint16_t u[MAX_R];
    uint16_t v[MAX_R];
    uint16_t w[MAX_R];
} F2Scheme;

static uint8_t G_TARGET[MAX_K][MAX_K][MAX_K];

static inline uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static uint32_t gf2k_mul(uint32_t a, uint32_t b, int k, uint32_t poly) {
    uint32_t res = 0, mask = (1U << k) - 1U, hi = 1U << (k - 1);
    for (int i = 0; i < k; ++i) {
        if (b & 1U) res ^= a;
        uint32_t msb = a & hi;
        a = (a << 1) & mask;
        if (msb) a ^= (poly & mask);
        b >>= 1;
    }
    return res & mask;
}

static void init_target_tensor(int k, uint32_t poly) {
    memset(G_TARGET, 0, sizeof(G_TARGET));
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) {
            uint32_t p = gf2k_mul(1U << i, 1U << j, k, poly);
            for (int m = 0; m < k; ++m) G_TARGET[i][j][m] = (uint8_t)((p >> m) & 1U);
        }
    }
}

static void init_textbook_scheme(F2Scheme *s, int k, uint32_t poly) {
    memset(s, 0, sizeof(*s));
    s->k = k;
    s->poly = poly;
    int r = 0;
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) {
            uint32_t p = gf2k_mul(1U << i, 1U << j, k, poly);
            if (p == 0U) continue;
            s->u[r] = (uint16_t)(1U << i);
            s->v[r] = (uint16_t)(1U << j);
            s->w[r] = (uint16_t)p;
            r++;
        }
    }
    s->r = r;
}

static int verify_scheme(const F2Scheme *s) {
    int k = s->k;
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) {
            uint16_t acc = 0;
            for (int r = 0; r < s->r; ++r) {
                if (((s->u[r] >> i) & 1U) && ((s->v[r] >> j) & 1U)) acc ^= s->w[r];
            }
            for (int m = 0; m < k; ++m) {
                if (((acc >> m) & 1U) != G_TARGET[i][j][m]) return 0;
            }
        }
    }
    return 1;
}

static void reduce_scheme(F2Scheme *s) {
    int changed = 1;
    while (changed) {
        changed = 0;
        /* Drop zero terms */
        for (int i = 0; i < s->r; ) {
            if (s->u[i] == 0 || s->v[i] == 0 || s->w[i] == 0) {
                s->r--;
                s->u[i] = s->u[s->r];
                s->v[i] = s->v[s->r];
                s->w[i] = s->w[s->r];
                changed = 1;
            } else {
                i++;
            }
        }
        /* Merge pairs sharing 2 identical factors */
        for (int i = 0; i < s->r; ++i) {
            for (int j = i + 1; j < s->r; ++j) {
                if (s->u[i] == s->u[j] && s->v[i] == s->v[j]) {
                    s->w[i] ^= s->w[j];
                    s->r--;
                    s->u[j] = s->u[s->r]; s->v[j] = s->v[s->r]; s->w[j] = s->w[s->r];
                    changed = 1;
                    break;
                }
                if (s->u[i] == s->u[j] && s->w[i] == s->w[j]) {
                    s->v[i] ^= s->v[j];
                    s->r--;
                    s->u[j] = s->u[s->r]; s->v[j] = s->v[s->r]; s->w[j] = s->w[s->r];
                    changed = 1;
                    break;
                }
                if (s->v[i] == s->v[j] && s->w[i] == s->w[j]) {
                    s->u[i] ^= s->u[j];
                    s->r--;
                    s->u[j] = s->u[s->r]; s->v[j] = s->v[s->r]; s->w[j] = s->w[s->r];
                    changed = 1;
                    break;
                }
            }
            if (changed) break;
        }
    }
}

typedef struct {
    uint16_t i;
    uint16_t j;
    uint8_t  axis;
} FlipPair;

static int try_random_flip(F2Scheme *s, uint64_t *rng) {
    FlipPair pairs[2048];
    int np = 0;
    int r = s->r;
    for (int i = 0; i < r && np < 2048; ++i) {
        for (int j = i + 1; j < r && np < 2048; ++j) {
            if (s->u[i] == s->u[j]) pairs[np++] = (FlipPair){(uint16_t)i, (uint16_t)j, 0};
            if (s->v[i] == s->v[j]) pairs[np++] = (FlipPair){(uint16_t)i, (uint16_t)j, 1};
            if (s->w[i] == s->w[j]) pairs[np++] = (FlipPair){(uint16_t)i, (uint16_t)j, 2};
        }
    }
    if (np == 0) return 0;
    FlipPair p = pairs[splitmix64(rng) % (uint64_t)np];
    int i = p.i, j = p.j;
    if (splitmix64(rng) & 1ULL) { int tmp = i; i = j; j = tmp; }
    if (p.axis == 0) {
        s->v[i] ^= s->v[j];
        s->w[j] ^= s->w[i];
    } else if (p.axis == 1) {
        s->u[i] ^= s->u[j];
        s->w[j] ^= s->w[i];
    } else {
        s->u[i] ^= s->u[j];
        s->v[j] ^= s->v[i];
    }
    reduce_scheme(s);
    return 1;
}

static int try_exact_split(F2Scheme *s, uint64_t *rng) {
    if (s->r >= MAX_R - 1 || s->r == 0) return 0;
    uint16_t kmask = (uint16_t)((1U << s->k) - 1U);
    int i = (int)(splitmix64(rng) % (uint64_t)s->r);
    int axis = (int)(splitmix64(rng) % 3ULL);
    uint16_t rv = (uint16_t)((splitmix64(rng) & kmask));
    if (rv == 0) return 0;
    int nr = s->r++;
    s->u[nr] = s->u[i];
    s->v[nr] = s->v[i];
    s->w[nr] = s->w[i];
    if (axis == 0) {
        if (rv == s->u[i]) { s->r--; return 0; }
        s->u[i] ^= rv;
        s->u[nr] = rv;
    } else if (axis == 1) {
        if (rv == s->v[i]) { s->r--; return 0; }
        s->v[i] ^= rv;
        s->v[nr] = rv;
    } else {
        if (rv == s->w[i]) { s->r--; return 0; }
        s->w[i] ^= rv;
        s->w[nr] = rv;
    }
    return 1;
}

static void write_scheme_json(const char *path, const F2Scheme *s, double sec, uint64_t steps) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return;
    fprintf(fp, "{\n  \"k\": %d,\n  \"poly\": \"0x%x\",\n  \"rank\": %d,\n  \"elapsed_s\": %.3f,\n  \"total_steps\": %llu,\n",
            s->k, s->poly, s->r, sec, (unsigned long long)steps);
    fprintf(fp, "  \"u_rows\": [");
    for (int i = 0; i < s->r; ++i) fprintf(fp, "%u%s", s->u[i], (i + 1 < s->r) ? ", " : "");
    fprintf(fp, "],\n  \"v_rows\": [");
    for (int i = 0; i < s->r; ++i) fprintf(fp, "%u%s", s->v[i], (i + 1 < s->r) ? ", " : "");
    fprintf(fp, "],\n  \"w_cols\": [");
    for (int i = 0; i < s->r; ++i) fprintf(fp, "%u%s", s->w[i], (i + 1 < s->r) ? ", " : "");
    fprintf(fp, "]\n}\n");
    fclose(fp);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <k> <poly_hex> <seconds> [threads=8] [--out-json path] [--target-r R]\n", argv[0]);
        return 1;
    }
    int k = atoi(argv[1]);
    uint32_t poly = (uint32_t)strtoul(argv[2], NULL, 0);
    double max_sec = atof(argv[3]);
    int threads = (argc > 4 && argv[4][0] != '-') ? atoi(argv[4]) : 8;
    const char *out_json = NULL;
    int target_r = 0;
    for (int i = 4; i < argc; ++i) {
        if (strcmp(argv[i], "--out-json") == 0 && i + 1 < argc) out_json = argv[++i];
        else if (strcmp(argv[i], "--target-r") == 0 && i + 1 < argc) target_r = atoi(argv[++i]);
    }
    if (k < 2 || k > MAX_K) { fprintf(stderr, "Unsupported k=%d\n", k); return 1; }

    init_target_tensor(k, poly);
    F2Scheme init_s;
    init_textbook_scheme(&init_s, k, poly);
    reduce_scheme(&init_s);
    if (!verify_scheme(&init_s)) { fprintf(stderr, "FATAL: initial textbook scheme invalid!\n"); return 2; }

    F2Scheme global_best = init_s;
    volatile int stop_flag = 0;
    uint64_t total_steps = 0;
    double t0 = jtech_now_sec();

#if defined(_OPENMP)
    omp_set_num_threads(threads);
#endif

    #pragma omp parallel reduction(+:total_steps)
    {
        int tid = 0;
#if defined(_OPENMP)
        tid = omp_get_thread_num();
#endif
        uint64_t rng = 0x46F200261208ULL ^ ((uint64_t)(tid + 1) * 0x9E3779B97F4A7C15ULL);
        F2Scheme cur = global_best;
        int stag = 0;
        int epoch_flips = 0;
        const int max_plus = 2;

        while (!stop_flag) {
            for (int iter = 0; iter < 128; ++iter) {
                total_steps++;
                epoch_flips++;
                int before_r = cur.r;
                if (!try_random_flip(&cur, &rng)) {
                    try_exact_split(&cur, &rng);
                } else if (cur.r < before_r) {
                    stag = 0;
                    int captured = 0;
                    #pragma omp critical
                    {
                        if (cur.r < global_best.r) {
                            if (verify_scheme(&cur)) {
                                global_best = cur;
                                captured = 1;
                            }
                        }
                    }
                    if (captured && target_r > 0 && cur.r <= target_r) {
                        stop_flag = 1;
                        break;
                    }
                } else {
                    stag++;
                }

                if (stag >= 250) {
                    if (cur.r < global_best.r + max_plus) {
                        try_exact_split(&cur, &rng);
                        stag = 0;
                    } else {
                        #pragma omp critical
                        { cur = global_best; }
                        stag = 0;
                    }
                }

                if (epoch_flips >= 4000) {
                    epoch_flips = 0;
                    F2Scheme snap;
                    #pragma omp critical
                    { snap = global_best; }
                    if (cur.r > snap.r + max_plus || (splitmix64(&rng) % 4ULL) == 0ULL) {
                        cur = snap;
                        stag = 0;
                    }
                }
            }
            if ((jtech_now_sec() - t0) >= max_sec) stop_flag = 1;
        }
    }

    double elapsed = jtech_now_sec() - t0;
    int valid = verify_scheme(&global_best);
    printf("GF2_FLIP_V46[k=%d poly=0x%x thr=%d]: init_r=%d -> best_r=%d verify=%s steps=%llu time=%.3fs\n",
           k, poly, threads, init_s.r, global_best.r, valid ? "PASS" : "FAIL",
           (unsigned long long)total_steps, elapsed);
    if (!valid) return 2;
    if (out_json) write_scheme_json(out_json, &global_best, elapsed, total_steps);
    return 0;
}
