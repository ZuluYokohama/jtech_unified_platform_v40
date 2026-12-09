/*
 * gf2_flip_graph_v59.c — Multi-Core OpenMP Kauers-Moosbauer F_2 Flip-Graph Rank Reducer (v59)
 * Upgrades v46 with:
 *   1. XOR-Triangle Split-Bridge (creates 2 simultaneous non-trivial bridges at zero-flip basins)
 *   2. Kauers-Moosbauer Forbidden-Undo Path-Walk (120-800 non-collapsing flips before greedy descent)
 *   3. 256-entry Canonical Basin Pool + dual-seed loading (--seed-json-2)
 *   4. Bit-exact target tensor verification before accepting any rank reduction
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
#define POOL_CAP 256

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

static uint64_t canonical_hash(const F2Scheme *s) {
    uint64_t keys[MAX_R];
    int r = s->r;
    for (int i = 0; i < r; ++i) {
        keys[i] = ((uint64_t)s->u[i] << 32) | ((uint64_t)s->v[i] << 16) | (uint64_t)s->w[i];
    }
    for (int i = 1; i < r; ++i) {
        uint64_t x = keys[i];
        int j = i - 1;
        while (j >= 0 && keys[j] > x) {
            keys[j + 1] = keys[j];
            j--;
        }
        keys[j + 1] = x;
    }
    uint64_t h = 14695981039346656037ULL ^ (uint64_t)r;
    for (int i = 0; i < r; ++i) {
        h ^= keys[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void reduce_scheme(F2Scheme *s) {
    int changed = 1;
    while (changed) {
        changed = 0;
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
    uint8_t  reduces;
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

static int try_flip_step(F2Scheme *s, uint64_t *rng, int forbid_collapse, int best_r) {
    FlipPair pairs[4096];
    int red_idx[512];
    int nonred_idx[4096];
    int np = 0, n_red = 0, n_nonred = 0;
    int r = s->r;
    for (int i = 0; i < r && np < 4094; ++i) {
        for (int j = i + 1; j < r && np < 4094; ++j) {
            if (s->u[i] == s->u[j]) {
                pairs[np++] = (FlipPair){(uint16_t)i, (uint16_t)j, 0, 0};
                pairs[np++] = (FlipPair){(uint16_t)j, (uint16_t)i, 0, 0};
            }
            if (s->v[i] == s->v[j] && np < 4094) {
                pairs[np++] = (FlipPair){(uint16_t)i, (uint16_t)j, 1, 0};
                pairs[np++] = (FlipPair){(uint16_t)j, (uint16_t)i, 1, 0};
            }
            if (s->w[i] == s->w[j] && np < 4094) {
                pairs[np++] = (FlipPair){(uint16_t)i, (uint16_t)j, 2, 0};
                pairs[np++] = (FlipPair){(uint16_t)j, (uint16_t)i, 2, 0};
            }
        }
    }
    if (np == 0) return 0;

    for (int p = 0; p < np; ++p) {
        int red = check_flip_reduces(s, pairs[p].i, pairs[p].j, pairs[p].axis);
        pairs[p].reduces = (uint8_t)red;
        if (red) {
            if (n_red < 512) red_idx[n_red++] = p;
        } else {
            nonred_idx[n_nonred++] = p;
        }
    }

    int chosen_idx;
    if (n_red > 0 && (s->r <= best_r || !forbid_collapse)) {
        chosen_idx = red_idx[splitmix64(rng) % (uint64_t)n_red];
    } else if (n_nonred > 0) {
        chosen_idx = nonred_idx[splitmix64(rng) % (uint64_t)n_nonred];
    } else {
        chosen_idx = (int)(splitmix64(rng) % (uint64_t)np);
    }

    FlipPair chosen = pairs[chosen_idx];
    apply_flip(s, chosen.i, chosen.j, chosen.axis);
    reduce_scheme(s);
    return 1;
}

/* XOR-Triangle Split-Bridge: splits term i along arr[j] where arr[i]^arr[j] == arr[m] */
static int try_triangle_split(F2Scheme *s, uint64_t *rng) {
    if (s->r >= MAX_R - 1 || s->r < 2) return 0;
    int ax0 = (int)(splitmix64(rng) % 3ULL);
    int r = s->r;
    uint16_t tri_i[256], tri_j[256];
    uint8_t tri_ax[256];
    int n_tri = 0;

    uint8_t cnt[1 << MAX_K];
    int dom = 1 << s->k;
    for (int a_off = 0; a_off < 3 && n_tri < 256; ++a_off) {
        int ax = (ax0 + a_off) % 3;
        const uint16_t *arr = (ax == 0) ? s->u : ((ax == 1) ? s->v : s->w);
        memset(cnt, 0, (size_t)dom);
        for (int m = 0; m < r; ++m) {
            if (cnt[arr[m]] < 255) cnt[arr[m]]++;
        }
        for (int i = 0; i < r && n_tri < 256; ++i) {
            for (int j = 0; j < r && n_tri < 256; ++j) {
                if (i == j || arr[i] == arr[j]) continue;
                uint16_t xr = arr[i] ^ arr[j];
                if (xr && cnt[xr] > 0) {
                    tri_i[n_tri] = (uint16_t)i;
                    tri_j[n_tri] = (uint16_t)j;
                    tri_ax[n_tri] = (uint8_t)ax;
                    n_tri++;
                }
            }
        }
    }

    int i_pick, j_pick, ax_pick;
    if (n_tri > 0) {
        int c = (int)(splitmix64(rng) % (uint64_t)n_tri);
        i_pick = tri_i[c];
        j_pick = tri_j[c];
        ax_pick = tri_ax[c];
    } else {
        ax_pick = ax0;
        const uint16_t *arr = (ax_pick == 0) ? s->u : ((ax_pick == 1) ? s->v : s->w);
        i_pick = (int)(splitmix64(rng) % (uint64_t)r);
        j_pick = (i_pick + 1 + (int)(splitmix64(rng) % (uint64_t)(r - 1))) % r;
        if (arr[i_pick] == arr[j_pick]) return 0;
    }

    int nr = s->r++;
    s->u[nr] = s->u[i_pick];
    s->v[nr] = s->v[i_pick];
    s->w[nr] = s->w[i_pick];
    if (ax_pick == 0) {
        uint16_t val = s->u[j_pick];
        s->u[nr] = s->u[i_pick] ^ val;
        s->u[i_pick] = val;
    } else if (ax_pick == 1) {
        uint16_t val = s->v[j_pick];
        s->v[nr] = s->v[i_pick] ^ val;
        s->v[i_pick] = val;
    } else {
        uint16_t val = s->w[j_pick];
        s->w[nr] = s->w[i_pick] ^ val;
        s->w[i_pick] = val;
    }
    return 1;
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

static int load_seed_scheme(const char *path, int k, uint32_t poly, F2Scheme *out) {
    char *sbuf = read_entire_file(path);
    if (!sbuf) return -1;
    memset(out, 0, sizeof(*out));
    out->k = k;
    out->poly = poly;
    int nu = parse_json_int_array(sbuf, "u_rows", out->u, MAX_R);
    int nv = parse_json_int_array(sbuf, "v_rows", out->v, MAX_R);
    int nw = parse_json_int_array(sbuf, "w_cols", out->w, MAX_R);
    free(sbuf);
    if (nu <= 0 || nu != nv || nu != nw) return -2;
    out->r = nu;
    reduce_scheme(out);
    if (!verify_scheme(out)) return -3;
    return 0;
}

static void write_scheme_json(const char *path, const F2Scheme *s, double sec, uint64_t steps, int basins, int verified) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return;
    fprintf(fp, "{\n  \"k\": %d,\n  \"poly\": \"0x%x\",\n  \"rank\": %d,\n  \"verified\": %s,\n  \"elapsed_s\": %.3f,\n  \"total_steps\": %llu,\n  \"distinct_basins\": %d,\n",
            s->k, s->poly, s->r, verified ? "true" : "false", sec, (unsigned long long)steps, basins);
    fprintf(fp, "  \"u_rows\": [");
    for (int i = 0; i < s->r; ++i) fprintf(fp, "%u%s", s->u[i], (i + 1 < s->r) ? ", " : "");
    fprintf(fp, "],\n  \"v_rows\": [");
    for (int i = 0; i < s->r; ++i) fprintf(fp, "%u%s", s->v[i], (i + 1 < s->r) ? ", " : "");
    fprintf(fp, "],\n  \"w_cols\": [");
    for (int i = 0; i < s->r; ++i) fprintf(fp, "%u%s", s->w[i], (i + 1 < s->r) ? ", " : "");
    fprintf(fp, "]\n}\n");
    fclose(fp);
}

typedef struct {
    F2Scheme entries[POOL_CAP];
    uint64_t hashes[POOL_CAP];
    int count;
    uint64_t seen_total;
} BasinPool;

static void pool_reset(BasinPool *pool, const F2Scheme *s) {
    pool->entries[0] = *s;
    pool->hashes[0] = canonical_hash(s);
    pool->count = 1;
    pool->seen_total = 1;
}

static int pool_try_add(BasinPool *pool, const F2Scheme *s, uint64_t *rng) {
    uint64_t h = canonical_hash(s);
    for (int i = 0; i < pool->count; ++i) {
        if (pool->hashes[i] == h) return 0;
    }
    pool->seen_total++;
    if (pool->count < POOL_CAP) {
        pool->entries[pool->count] = *s;
        pool->hashes[pool->count] = h;
        pool->count++;
        return 1;
    }
    /* Reservoir replacement after POOL_CAP */
    uint64_t slot = splitmix64(rng) % pool->seen_total;
    if (slot < POOL_CAP) {
        pool->entries[slot] = *s;
        pool->hashes[slot] = h;
    }
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <k> <poly_hex> <seconds> [threads=8] [--out-json path] [--target-r R] [--seed-json path] [--seed-json-2 path] [--max-plus M] [--seed-rng U64]\n", argv[0]);
        return 1;
    }
    int k = atoi(argv[1]);
    uint32_t poly = (uint32_t)strtoul(argv[2], NULL, 0);
    double max_sec = atof(argv[3]);
    int threads = (argc > 4 && argv[4][0] != '-') ? atoi(argv[4]) : 8;
    const char *out_json = NULL;
    const char *seed_json = NULL;
    const char *seed_json_2 = NULL;
    int target_r = 0;
    int max_plus = 2;
    uint64_t seed_rng = 0x59F200261209ULL;
    for (int i = 4; i < argc; ++i) {
        if (strcmp(argv[i], "--out-json") == 0 && i + 1 < argc) out_json = argv[++i];
        else if (strcmp(argv[i], "--target-r") == 0 && i + 1 < argc) target_r = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed-json") == 0 && i + 1 < argc) seed_json = argv[++i];
        else if (strcmp(argv[i], "--seed-json-2") == 0 && i + 1 < argc) seed_json_2 = argv[++i];
        else if (strcmp(argv[i], "--max-plus") == 0 && i + 1 < argc) max_plus = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed-rng") == 0 && i + 1 < argc) seed_rng = strtoull(argv[++i], NULL, 0);
    }
    if (k < 2 || k > MAX_K) { fprintf(stderr, "Unsupported k=%d\n", k); return 1; }
    if (max_plus < 1) max_plus = 1;
    if (max_plus > 2) max_plus = 2;

    init_target_tensor(k, poly);

    F2Scheme init_s;
    if (seed_json) {
        if (load_seed_scheme(seed_json, k, poly, &init_s) != 0) {
            fprintf(stderr, "FATAL: bad seed-json %s\n", seed_json);
            return 2;
        }
    } else {
        init_textbook_scheme(&init_s, k, poly);
        reduce_scheme(&init_s);
    }

    F2Scheme global_best = init_s;
    BasinPool *pool = (BasinPool *)calloc(1, sizeof(BasinPool));
    pool_reset(pool, &init_s);

    if (seed_json_2) {
        F2Scheme s2;
        if (load_seed_scheme(seed_json_2, k, poly, &s2) == 0) {
            if (s2.r < global_best.r) {
                global_best = s2;
                pool_reset(pool, &s2);
            } else if (s2.r == global_best.r) {
                uint64_t tmp_rng = seed_rng;
                pool_try_add(pool, &s2, &tmp_rng);
            }
        } else {
            fprintf(stderr, "WARNING: could not load seed-json-2 %s\n", seed_json_2);
        }
    }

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
        F2Scheme cur;
        #pragma omp critical
        {
            int idx = tid % pool->count;
            cur = pool->entries[idx];
        }

        while (!stop_flag) {
            int start_r;
            #pragma omp critical
            {
                int idx = (int)(splitmix64(&rng) % (uint64_t)pool->count);
                cur = pool->entries[idx];
                start_r = global_best.r;
            }

            /* 1) Escape zero-flip basin with 1 or 2 XOR-triangle split-bridges */
            int n_splits = (max_plus == 2 && (splitmix64(&rng) & 1ULL)) ? 2 : 1;
            for (int sp = 0; sp < n_splits; ++sp) {
                try_triangle_split(&cur, &rng);
            }

            /* 2) Kauers-Moosbauer Forbidden-Undo Path-Walk */
            int walk_len = 160 + (int)(splitmix64(&rng) % 640ULL);
            int forbid_steps = 30 + (int)(splitmix64(&rng) % 90ULL);
            for (int st = 0; st < walk_len && !stop_flag; ++st) {
                total_steps++;
                int forbid = (st < forbid_steps) ? 1 : 0;
                int before_r = cur.r;
                if (!try_flip_step(&cur, &rng, forbid, start_r)) break;

                if (cur.r <= start_r) {
                    int captured_better = 0;
                    #pragma omp critical
                    {
                        if (cur.r < global_best.r) {
                            if (verify_scheme(&cur)) {
                                global_best = cur;
                                pool_reset(pool, &cur);
                                start_r = cur.r;
                                captured_better = 1;
                                printf("  [T+%.2fs tid=%d] NEW GLOBAL BEST R = %d!\n", jtech_now_sec() - t0, tid, cur.r);
                                fflush(stdout);
                            }
                        } else if (cur.r == global_best.r) {
                            pool_try_add(pool, &cur, &rng);
                        }
                    }
                    if (captured_better && target_r > 0 && cur.r <= target_r) {
                        stop_flag = 1;
                        break;
                    }
                    if (cur.r <= start_r && st >= forbid_steps) break;
                } else if (cur.r < before_r && !forbid) {
                    /* continue descending */
                }
            }

            if ((jtech_now_sec() - t0) >= max_sec) stop_flag = 1;
        }
    }

    double elapsed = jtech_now_sec() - t0;
    int valid = verify_scheme(&global_best);
    int basins = (int)pool->seen_total;
    printf("GF2_FLIP_V59[k=%d poly=0x%x thr=%d]: init_r=%d -> best_r=%d basins=%d pool=%d verify=%s steps=%llu time=%.3fs\n",
           k, poly, threads, init_s.r, global_best.r, basins, pool->count, valid ? "PASS" : "FAIL",
           (unsigned long long)total_steps, elapsed);
    if (!valid) { free(pool); return 2; }
    if (out_json) write_scheme_json(out_json, &global_best, elapsed, total_steps, basins, valid);
    free(pool);
    return 0;
}
