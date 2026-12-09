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
    uint8_t  dir;
} FlipPair;

static inline void apply_flip(F2Scheme *s, int i, int j, int axis) {
    if (axis == 0) {
        s->v[i] ^= s->v[j];
        s->w[j] ^= s->w[i];
    } else if (axis == 1) {
        s->u[i] ^= s->u[j];
        s->w[j] ^= s->w[i];
    } else {
        s->u[i] ^= s->u[j];
        s->v[j] ^= s->v[i];
    }
}

static inline int check_flip_reduces(const F2Scheme *s, int i, int j, int axis) {
    uint16_t ui = s->u[i], vi = s->v[i], wi = s->w[i];
    uint16_t uj = s->u[j], vj = s->v[j], wj = s->w[j];
    if (axis == 0) { vi ^= vj; wj ^= wi; }
    else if (axis == 1) { ui ^= uj; wj ^= wi; }
    else { ui ^= uj; vj ^= vi; }
    if (ui == 0 || vi == 0 || wi == 0 || uj == 0 || vj == 0 || wj == 0) return 1;
    if ((ui == uj && vi == vj) || (ui == uj && wi == wj) || (vi == vj && wi == wj)) return 1;
    for (int k = 0; k < s->r; ++k) {
        if (k == i || k == j) continue;
        uint16_t uk = s->u[k], vk = s->v[k], wk = s->w[k];
        if ((ui == uk && vi == vk) || (ui == uk && wi == wk) || (vi == vk && wi == wk)) return 1;
        if ((uj == uk && vj == vk) || (uj == uk && wj == wk) || (vj == vk && wj == wk)) return 1;
    }
    return 0;
}

static int try_greedy_or_random_flip(F2Scheme *s, uint64_t *rng, int global_best_r) {
    FlipPair pairs[4096];
    int np = 0;
    int r = s->r;
    for (int i = 0; i < r && np < 4094; ++i) {
        for (int j = i + 1; j < r && np < 4094; ++j) {
            if (s->u[i] == s->u[j]) {
                pairs[np++] = (FlipPair){(uint16_t)i, (uint16_t)j, 0, 0};
                pairs[np++] = (FlipPair){(uint16_t)j, (uint16_t)i, 0, 1};
            }
            if (s->v[i] == s->v[j] && np < 4094) {
                pairs[np++] = (FlipPair){(uint16_t)i, (uint16_t)j, 1, 0};
                pairs[np++] = (FlipPair){(uint16_t)j, (uint16_t)i, 1, 1};
            }
            if (s->w[i] == s->w[j] && np < 4094) {
                pairs[np++] = (FlipPair){(uint16_t)i, (uint16_t)j, 2, 0};
                pairs[np++] = (FlipPair){(uint16_t)j, (uint16_t)i, 2, 1};
            }
        }
    }
    if (np == 0) return 0;

    /* Scan for immediate 1-step rank reductions; always take if <= global_best_r, else 50% explore */
    int red_idx[128];
    int n_red = 0;
    for (int p = 0; p < np && n_red < 128; ++p) {
        if (check_flip_reduces(s, pairs[p].i, pairs[p].j, pairs[p].axis)) {
            red_idx[n_red++] = p;
        }
    }
    int take_red = (n_red > 0) && (s->r <= global_best_r || (splitmix64(rng) & 1ULL) != 0ULL);
    FlipPair chosen = take_red
        ? pairs[red_idx[splitmix64(rng) % (uint64_t)n_red]]
        : pairs[splitmix64(rng) % (uint64_t)np];
    apply_flip(s, chosen.i, chosen.j, chosen.axis);
    reduce_scheme(s);
    return 1;
}

static int try_exact_split(F2Scheme *s, uint64_t *rng) {
    if (s->r >= MAX_R - 1 || s->r < 2) return 0;
    for (int tries = 0; tries < 8; ++tries) {
        int i = (int)(splitmix64(rng) % (uint64_t)s->r);
        int j = (i + 1 + (int)(splitmix64(rng) % (uint64_t)(s->r - 1))) % s->r;
        int perm = (int)(splitmix64(rng) % 6ULL);
        uint16_t *p0 = (perm < 2) ? s->u : ((perm < 4) ? s->v : s->w);
        uint16_t *p1 = (perm == 0 || perm == 5) ? s->v : ((perm == 2 || perm == 4) ? s->u : s->w);
        uint16_t *p2 = (perm == 0 || perm == 2) ? s->w : ((perm == 1 || perm == 4) ? s->v : s->u);
        if (p1 == p2) {
            p1 = (p0 == s->u) ? s->w : s->u;
            p2 = (p0 == s->v) ? s->w : ((p1 == s->v) ? s->w : s->v);
        }
        uint16_t a = p0[i], b = p1[i], c = p2[i];
        uint16_t d = p0[j], e = p1[j], f = p2[j];
        if (a == d || b == e || c == f) continue;
        int nr = s->r++;
        p0[i]  = (uint16_t)(a ^ d); p1[i]  = b;                p2[i]  = c;
        p0[nr] = d;                 p1[nr] = (uint16_t)(b ^ e); p2[nr] = c;
        p0[j]  = d;                 p1[j]  = e;                 p2[j]  = (uint16_t)(c ^ f);
        return 1;
    }
    return 0;
}

static int parse_json_int_array(const char *buf, const char *key, uint16_t *out, int max_len) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(buf, pat);
    if (!p) return -1;
    p = strchr(p, '[');
    if (!p) return -1;
    p++;
    int n = 0;
    while (*p && *p != ']') {
        while (*p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',')) p++;
        if (*p == ']' || !*p) break;
        if (n >= max_len) return -2;
        char *endp = NULL;
        unsigned long v = strtoul(p, &endp, 0);
        if (endp == p) return -3;
        out[n++] = (uint16_t)v;
        p = endp;
    }
    return n;
}

static char *read_entire_file(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0 || sz > 16 * 1024 * 1024) { fclose(fp); return NULL; }
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(fp); return NULL; }
    size_t nr = fread(buf, 1, (size_t)sz, fp);
    buf[nr] = '\0';
    fclose(fp);
    return buf;
}

static void write_scheme_json(const char *path, const F2Scheme *s, double sec, uint64_t steps, int verified) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return;
    fprintf(fp, "{\n  \"k\": %d,\n  \"poly\": \"0x%x\",\n  \"rank\": %d,\n  \"verified\": %s,\n  \"elapsed_s\": %.3f,\n  \"total_steps\": %llu,\n",
            s->k, s->poly, s->r, verified ? "true" : "false", sec, (unsigned long long)steps);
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
        fprintf(stderr, "Usage: %s <k> <poly_hex> <seconds> [threads=8] [--out-json path] [--target-r R] [--seed-json path] [--tensor-json path] [--max-plus M] [--seed-rng U64]\n", argv[0]);
        return 1;
    }
    int k = atoi(argv[1]);
    uint32_t poly = (uint32_t)strtoul(argv[2], NULL, 0);
    double max_sec = atof(argv[3]);
    int threads = (argc > 4 && argv[4][0] != '-') ? atoi(argv[4]) : 8;
    const char *out_json = NULL;
    const char *seed_json = NULL;
    const char *tensor_json = NULL;
    int target_r = 0;
    int max_plus = 2;
    uint64_t seed_rng = 0x46F200261208ULL;
    for (int i = 4; i < argc; ++i) {
        if (strcmp(argv[i], "--out-json") == 0 && i + 1 < argc) out_json = argv[++i];
        else if (strcmp(argv[i], "--target-r") == 0 && i + 1 < argc) target_r = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed-json") == 0 && i + 1 < argc) seed_json = argv[++i];
        else if (strcmp(argv[i], "--tensor-json") == 0 && i + 1 < argc) tensor_json = argv[++i];
        else if (strcmp(argv[i], "--max-plus") == 0 && i + 1 < argc) max_plus = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed-rng") == 0 && i + 1 < argc) seed_rng = strtoull(argv[++i], NULL, 0);
    }
    if (k < 2 || k > MAX_K) { fprintf(stderr, "Unsupported k=%d\n", k); return 1; }
    if (max_plus < 0) max_plus = 0;

    init_target_tensor(k, poly);
    if (tensor_json) {
        char *tbuf = read_entire_file(tensor_json);
        if (!tbuf) { fprintf(stderr, "FATAL: cannot read tensor-json %s\n", tensor_json); return 2; }
        uint16_t flat[MAX_K * MAX_K * MAX_K];
        int nt = parse_json_int_array(tbuf, "tensor", flat, k * k * k);
        free(tbuf);
        if (nt != k * k * k) { fprintf(stderr, "FATAL: bad tensor array len=%d (expected %d)\n", nt, k * k * k); return 2; }
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < k; ++j)
                for (int m = 0; m < k; ++m)
                    G_TARGET[i][j][m] = (uint8_t)(flat[(i * k + j) * k + m] & 1U);
    }

    F2Scheme init_s;
    if (seed_json) {
        char *sbuf = read_entire_file(seed_json);
        if (!sbuf) { fprintf(stderr, "FATAL: cannot read seed-json %s\n", seed_json); return 2; }
        memset(&init_s, 0, sizeof(init_s));
        init_s.k = k;
        init_s.poly = poly;
        int nu = parse_json_int_array(sbuf, "u_rows", init_s.u, MAX_R);
        int nv = parse_json_int_array(sbuf, "v_rows", init_s.v, MAX_R);
        int nw = parse_json_int_array(sbuf, "w_cols", init_s.w, MAX_R);
        free(sbuf);
        if (nu <= 0 || nu != nv || nu != nw) {
            fprintf(stderr, "FATAL: bad seed arrays u=%d v=%d w=%d\n", nu, nv, nw);
            return 2;
        }
        init_s.r = nu;
    } else {
        init_textbook_scheme(&init_s, k, poly);
    }
    reduce_scheme(&init_s);
    if (!verify_scheme(&init_s)) { fprintf(stderr, "FATAL: initial scheme invalid for target tensor!\n"); return 2; }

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
        uint64_t rng = seed_rng ^ ((uint64_t)(tid + 1) * 0x9E3779B97F4A7C15ULL);
        F2Scheme cur = global_best;
        int stag = 0;
        int epoch_flips = 0;
        int local_max_plus = (max_plus >= 1) ? (1 + (tid % max_plus)) : 0;

        while (!stop_flag) {
            for (int iter = 0; iter < 128; ++iter) {
                total_steps++;
                epoch_flips++;
                int before_r = cur.r;
                int g_best_r = global_best.r;
                if (!try_greedy_or_random_flip(&cur, &rng, g_best_r)) {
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
                    if (cur.r < global_best.r + local_max_plus) {
                        try_exact_split(&cur, &rng);
                        stag = 0;
                    } else {
                        #pragma omp critical
                        { cur = global_best; }
                        stag = 0;
                    }
                }

                if (epoch_flips >= 12000) {
                    epoch_flips = 0;
                    F2Scheme snap;
                    #pragma omp critical
                    { snap = global_best; }
                    if (cur.r > snap.r + local_max_plus || (splitmix64(&rng) % 4ULL) == 0ULL) {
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
    printf("GF2_FLIP_V46[k=%d poly=0x%x thr=%d seeded=%d max_plus=%d]: init_r=%d -> best_r=%d verify=%s steps=%llu time=%.3fs\n",
           k, poly, threads, seed_json ? 1 : 0, max_plus, init_s.r, global_best.r, valid ? "PASS" : "FAIL",
           (unsigned long long)total_steps, elapsed);
    if (!valid) return 2;
    if (out_json) write_scheme_json(out_json, &global_best, elapsed, total_steps, valid);
    return 0;
}
