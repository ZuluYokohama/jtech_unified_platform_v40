/*
 * dqi_mbuc_verify.c — C11/OpenMP Benchmark II (DQI RS MBUC) Verifier & Scorer
 * -----------------------------------------------------------------------------
 * Matches `verifiers/dqi/verify_submission_dqi.py`:
 *   - Enforces registers `S0..S{n-1}` (quantum, width b) & `E0..E{m-1}` (classical, width b)
 *   - Forbids Z_POW; enforces ALLOWED_INSTRUCTIONS & largest_id < (2^30 // 1536)
 *   - Samples test shots from exact DQI tridiagonal principal eigenvector w_k^2
 *   - Simulates 64 shots/batch in OpenMP with deterministic HMR phase invariant `pp[cb] == 0`
 *     AND active conditional Toffoli accounting `T_mean` (matching kickmix PUSH_CONDITION)
 *   - Computes exact Clopper-Pearson upper bound eps_plus (log2_delta = -128), repetition
 *     factor R(eps_plus) = ln(2) / -ln(0.5 + 2*sqrt(eps_plus)), and score = R * Q^2 * T_mean.
 */

#include "platform_compat.h"
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
  #include <omp.h>
#endif

#define MAX_DEGREE 16
#define MAX_M 4096
#define MAX_N 128
#define MAX_QUBITS 4096
#define MAX_QUBIT_OR_BIT_ID ((1LL << 30) / 1536LL)
#define MAX_COND_STACK 64

static inline int popcnt64(uint64_t x) {
    return jtech_popcnt32((uint32_t)x) + jtech_popcnt32((uint32_t)(x >> 32));
}

typedef enum {
    OP_X = 0, OP_CX, OP_CCX,
    OP_Z, OP_CZ, OP_CCZ,
    OP_NEG, OP_SWAP, OP_CSWAP,
    OP_R, OP_HMR,
    OP_BIT_INVERT, OP_BIT_STORE0, OP_BIT_STORE1,
    OP_PUSH_COND, OP_POP_COND
} DqiOpcode;

typedef struct {
    uint8_t kind;
    uint8_t has_inline_if;
    int32_t a, b, c;
    int32_t inline_cb;
} DqiOp;

typedef struct {
    DqiOp *ops;
    size_t n_ops, cap_ops;
    int num_qubits, num_cbits;
    int max_q_id, max_b_id;
    int zpow_count, unknown_count;
    char first_unknown[64];
    int static_toffolis;

    int S_q[MAX_N][MAX_DEGREE];
    int S_len[MAX_N];
    int E_b[MAX_M][MAX_DEGREE];
    int E_len[MAX_M];
    int n_S_regs, n_E_regs, other_regs;
} DqiCircuit;

static void strip_eol(char *s) {
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == '\n' || s[n - 1] == '\r' || s[n - 1] == ' ' || s[n - 1] == '\t')) s[--n] = '\0';
}

static int parse_pref_int(const char *tok, char c0, char c1, int *out) {
    if (!tok || (tok[0] != c0 && tok[0] != c1)) return 0;
    char *ep = NULL;
    long v = strtol(tok + 1, &ep, 10);
    if (ep == tok + 1 || *ep != '\0' || v < 0) return 0;
    *out = (int)v;
    return 1;
}

static void push_op(DqiCircuit *c, DqiOp op) {
    if (c->n_ops == c->cap_ops) {
        c->cap_ops = c->cap_ops ? (c->cap_ops * 2) : 65536;
        c->ops = (DqiOp *)realloc(c->ops, c->cap_ops * sizeof(DqiOp));
        if (!c->ops) { fprintf(stderr, "OOM allocating DqiOps (%zu)\n", c->cap_ops); exit(2); }
    }
    c->ops[c->n_ops++] = op;
}

static void track_q(DqiCircuit *c, int q) {
    if (q > c->max_q_id) c->max_q_id = q;
    if (q + 1 > c->num_qubits) c->num_qubits = q + 1;
}

static void track_b(DqiCircuit *c, int b) {
    if (b > c->max_b_id) c->max_b_id = b;
    if (b + 1 > c->num_cbits) c->num_cbits = b + 1;
}

typedef struct {
    int type; /* 1=S, 2=E, 0=other */
    int idx;
} RegTarget;

static int load_dqi_kmx(const char *path, DqiCircuit *c, int m, int n, int degree) {
    memset(c, 0, sizeof(*c));
    c->max_q_id = -1;
    c->max_b_id = -1;

    FILE *fp = fopen(path, "rb");
    if (!fp) { perror(path); return 1; }

    int reg_cap = m + n + 64;
    RegTarget *rmap = (RegTarget *)calloc((size_t)reg_cap, sizeof(RegTarget));

    char line[1024];
    char *toks[16];
    while (fgets(line, sizeof(line), fp)) {
        strip_eol(line);
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '\0' || *p == '#') continue;

        int ntok = 0;
        while (*p && ntok < 16) {
            while (*p == ' ' || *p == '\t') p++;
            if (!*p || *p == '#') break;
            if (*p == '"') {
                p++; toks[ntok++] = p;
                while (*p && *p != '"') p++;
                if (*p == '"') *p++ = '\0';
            } else {
                toks[ntok++] = p;
                while (*p && *p != ' ' && *p != '\t') p++;
                if (*p) *p++ = '\0';
            }
        }
        if (ntok == 0) continue;
        const char *opname = toks[0];

        if (strcmp(opname, "REGISTER") == 0 && ntok >= 3) {
            int ridx = -1;
            if (!parse_pref_int(toks[1], 'r', 'R', &ridx) || ridx >= reg_cap) {
                c->unknown_count++; continue;
            }
            const char *name = toks[2];
            if (name[0] == 'S' && isdigit((unsigned char)name[1])) {
                int s_i = atoi(name + 1);
                if (s_i >= 0 && s_i < n) {
                    rmap[ridx].type = 1; rmap[ridx].idx = s_i; c->n_S_regs++;
                } else c->other_regs++;
            } else if (name[0] == 'E' && isdigit((unsigned char)name[1])) {
                int e_j = atoi(name + 1);
                if (e_j >= 0 && e_j < m) {
                    rmap[ridx].type = 2; rmap[ridx].idx = e_j; c->n_E_regs++;
                } else c->other_regs++;
            } else {
                c->other_regs++;
            }
            continue;
        }
        if (strcmp(opname, "APPEND_TO_REGISTER") == 0 && ntok >= 3) {
            int ridx = -1, id = -1;
            if (!parse_pref_int(toks[2], 'r', 'R', &ridx) || ridx >= reg_cap) { c->unknown_count++; continue; }
            if (parse_pref_int(toks[1], 'q', 'Q', &id)) {
                track_q(c, id);
                if (rmap[ridx].type == 1 && c->S_len[rmap[ridx].idx] < MAX_DEGREE) {
                    c->S_q[rmap[ridx].idx][c->S_len[rmap[ridx].idx]++] = id;
                } else c->other_regs++;
            } else if (parse_pref_int(toks[1], 'b', 'B', &id)) {
                track_b(c, id);
                if (rmap[ridx].type == 2 && c->E_len[rmap[ridx].idx] < MAX_DEGREE) {
                    c->E_b[rmap[ridx].idx][c->E_len[rmap[ridx].idx]++] = id;
                } else c->other_regs++;
            } else {
                c->unknown_count++;
            }
            continue;
        }
        if (strcmp(opname, "INFO_TAG") == 0 || strcmp(opname, "DEBUG_PRINT") == 0) continue;
        if (strcmp(opname, "Z_POW") == 0) { c->zpow_count++; continue; }

        int inline_cb = -1;
        uint8_t has_if = 0;
        if (ntok >= 3 && strcmp(toks[ntok - 2], "if") == 0) {
            if (!parse_pref_int(toks[ntok - 1], 'b', 'B', &inline_cb)) { fclose(fp); free(rmap); return 2; }
            track_b(c, inline_cb);
            has_if = 1;
            ntok -= 2;
        }

        DqiOp op;
        memset(&op, 0, sizeof(op));
        op.has_inline_if = has_if;
        op.inline_cb = inline_cb;

        if (strcmp(opname, "X") == 0 && ntok == 2 && parse_pref_int(toks[1], 'q', 'Q', &op.a)) {
            op.kind = OP_X; track_q(c, op.a);
        } else if (strcmp(opname, "CX") == 0 && ntok == 3 && parse_pref_int(toks[1], 'q', 'Q', &op.a) && parse_pref_int(toks[2], 'q', 'Q', &op.b)) {
            op.kind = OP_CX; track_q(c, op.a); track_q(c, op.b);
        } else if (strcmp(opname, "CCX") == 0 && ntok == 4 && parse_pref_int(toks[1], 'q', 'Q', &op.a) && parse_pref_int(toks[2], 'q', 'Q', &op.b) && parse_pref_int(toks[3], 'q', 'Q', &op.c)) {
            op.kind = OP_CCX; track_q(c, op.a); track_q(c, op.b); track_q(c, op.c); c->static_toffolis++;
        } else if (strcmp(opname, "Z") == 0 && ntok == 2 && parse_pref_int(toks[1], 'q', 'Q', &op.a)) {
            op.kind = OP_Z; track_q(c, op.a);
        } else if (strcmp(opname, "CZ") == 0 && ntok == 3 && parse_pref_int(toks[1], 'q', 'Q', &op.a) && parse_pref_int(toks[2], 'q', 'Q', &op.b)) {
            op.kind = OP_CZ; track_q(c, op.a); track_q(c, op.b);
        } else if (strcmp(opname, "CCZ") == 0 && ntok == 4 && parse_pref_int(toks[1], 'q', 'Q', &op.a) && parse_pref_int(toks[2], 'q', 'Q', &op.b) && parse_pref_int(toks[3], 'q', 'Q', &op.c)) {
            op.kind = OP_CCZ; track_q(c, op.a); track_q(c, op.b); track_q(c, op.c); c->static_toffolis++;
        } else if (strcmp(opname, "NEG") == 0 && ntok == 1) {
            op.kind = OP_NEG;
        } else if (strcmp(opname, "SWAP") == 0 && ntok == 3 && parse_pref_int(toks[1], 'q', 'Q', &op.a) && parse_pref_int(toks[2], 'q', 'Q', &op.b)) {
            op.kind = OP_SWAP; track_q(c, op.a); track_q(c, op.b);
        } else if (strcmp(opname, "CSWAP") == 0 && ntok == 4 && parse_pref_int(toks[1], 'q', 'Q', &op.a) && parse_pref_int(toks[2], 'q', 'Q', &op.b) && parse_pref_int(toks[3], 'q', 'Q', &op.c)) {
            op.kind = OP_CSWAP; track_q(c, op.a); track_q(c, op.b); track_q(c, op.c); c->static_toffolis++;
        } else if (strcmp(opname, "R") == 0 && ntok == 2 && parse_pref_int(toks[1], 'q', 'Q', &op.a)) {
            op.kind = OP_R; track_q(c, op.a);
        } else if (strcmp(opname, "HMR") == 0 && ntok == 3 && parse_pref_int(toks[1], 'q', 'Q', &op.a) && parse_pref_int(toks[2], 'b', 'B', &op.b)) {
            op.kind = OP_HMR; track_q(c, op.a); track_b(c, op.b);
        } else if (strcmp(opname, "BIT_INVERT") == 0 && ntok == 2 && parse_pref_int(toks[1], 'b', 'B', &op.a)) {
            op.kind = OP_BIT_INVERT; track_b(c, op.a);
        } else if (strcmp(opname, "BIT_STORE0") == 0 && ntok == 2 && parse_pref_int(toks[1], 'b', 'B', &op.a)) {
            op.kind = OP_BIT_STORE0; track_b(c, op.a);
        } else if (strcmp(opname, "BIT_STORE1") == 0 && ntok == 2 && parse_pref_int(toks[1], 'b', 'B', &op.a)) {
            op.kind = OP_BIT_STORE1; track_b(c, op.a);
        } else if (strcmp(opname, "PUSH_CONDITION") == 0 && ntok == 2 && parse_pref_int(toks[1], 'b', 'B', &op.a)) {
            op.kind = OP_PUSH_COND; track_b(c, op.a);
        } else if (strcmp(opname, "POP_CONDITION") == 0 && ntok == 1) {
            op.kind = OP_POP_COND;
        } else {
            if (c->unknown_count == 0) snprintf(c->first_unknown, sizeof(c->first_unknown), "%s", opname);
            c->unknown_count++;
            continue;
        }

        if (c->num_qubits > MAX_QUBITS) {
            fprintf(stderr, "Exceeds MAX_QUBITS=%d\n", MAX_QUBITS);
            fclose(fp); free(rmap); return 2;
        }
        push_op(c, op);
    }

    fclose(fp);
    free(rmap);
    (void)degree;
    return 0;
}

/* SplitMix64 RNG */
static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double rng_uniform01(uint64_t *st) {
    return (double)(splitmix64(st) >> 11) * (1.0 / 9007199254740992.0);
}

static void compute_dqi_weight_cdf(int m, int max_err, int degree, int r_val, double *cdf_out, double *mean_w_out) {
    int dim = max_err + 1;
    int q = 1 << degree;
    double d_diag = (double)(q - 2 * r_val) / sqrt((double)r_val * (double)(q - r_val));
    double *A = (double *)calloc((size_t)dim * (size_t)dim, sizeof(double));
    for (int k = 0; k < dim; k++) {
        A[k * dim + k] = (double)k * d_diag;
        if (k > 0) {
            double off = sqrt((double)k * (double)(m - k + 1));
            A[(k - 1) * dim + k] = off;
            A[k * dim + (k - 1)] = off;
        }
    }
    /* Symmetric Jacobi eigensolver on small (<= 64x64) DQI matrix */
    double *V = (double *)calloc((size_t)dim * (size_t)dim, sizeof(double));
    for (int i = 0; i < dim; i++) V[i * dim + i] = 1.0;

    for (int sweep = 0; sweep < 80; sweep++) {
        double max_off = 0.0;
        for (int p = 0; p < dim - 1; p++) {
            for (int qq = p + 1; qq < dim; qq++) {
                double apq = A[p * dim + qq];
                if (fabs(apq) > max_off) max_off = fabs(apq);
                if (fabs(apq) < 1e-13) continue;
                double app = A[p * dim + p];
                double aqq = A[qq * dim + qq];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? 1.0 / (tau + sqrt(1.0 + tau * tau)) : -1.0 / (-tau + sqrt(1.0 + tau * tau));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                A[p * dim + p] = app - t * apq;
                A[qq * dim + qq] = aqq + t * apq;
                A[p * dim + qq] = A[qq * dim + p] = 0.0;
                for (int r = 0; r < dim; r++) {
                    if (r == p || r == qq) continue;
                    double arp = A[r * dim + p], arq = A[r * dim + qq];
                    A[r * dim + p] = A[p * dim + r] = c * arp - s * arq;
                    A[r * dim + qq] = A[qq * dim + r] = s * arp + c * arq;
                }
                for (int r = 0; r < dim; r++) {
                    double vrp = V[r * dim + p], vrq = V[r * dim + qq];
                    V[r * dim + p] = c * vrp - s * vrq;
                    V[r * dim + qq] = s * vrp + c * vrq;
                }
            }
        }
        if (max_off < 1e-12) break;
    }

    int best_idx = 0;
    for (int k = 1; k < dim; k++) {
        if (A[k * dim + k] > A[best_idx * dim + best_idx]) best_idx = k;
    }
    double sum2 = 0.0;
    for (int k = 0; k < dim; k++) sum2 += V[k * dim + best_idx] * V[k * dim + best_idx];

    double acc = 0.0, mean_w = 0.0;
    for (int k = 0; k < dim; k++) {
        double pk = (V[k * dim + best_idx] * V[k * dim + best_idx]) / sum2;
        acc += pk;
        mean_w += (double)k * pk;
        cdf_out[k] = acc;
    }
    cdf_out[dim - 1] = 1.0;
    *mean_w_out = mean_w;
    free(A); free(V);
}

static double clopper_pearson_upper(long long k, long long n, double log2_delta) {
    if (k >= n) return 1.0;
    double log_delta = log2_delta * log(2.0);
    if (k == 0) return -expm1(log_delta / (double)n);

    double *log_comb = (double *)malloc((size_t)(k + 1) * sizeof(double));
    log_comb[0] = 0.0;
    for (long long j = 1; j <= k; j++) {
        log_comb[j] = log_comb[j - 1] + log((double)(n - j + 1)) - log((double)j);
    }
    double lo = 0.0, hi = 1.0;
    double p0 = (double)k / (double)n;
    double *terms = (double *)malloc((size_t)(k + 1) * sizeof(double));

    for (int pass = 0; pass < 2; pass++) {
        double p = (pass == 0) ? p0 : 0.0;
        if (pass == 0) {
            double mx = -1e30;
            for (long long j = 0; j <= k; j++) {
                terms[j] = log_comb[j] + (double)j * log(p) + (double)(n - j) * log1p(-p);
                if (terms[j] > mx) mx = terms[j];
            }
            double s = 0.0;
            for (long long j = 0; j <= k; j++) s += exp(terms[j] - mx);
            if (mx + log(s) >= log_delta) lo = p0;
        }
    }
    for (int it = 0; it < 64; it++) {
        double mid = 0.5 * (lo + hi);
        if (mid == lo || mid == hi) break;
        double mx = -1e30;
        for (long long j = 0; j <= k; j++) {
            terms[j] = log_comb[j] + (double)j * log(mid) + (double)(n - j) * log1p(-mid);
            if (terms[j] > mx) mx = terms[j];
        }
        double s = 0.0;
        for (long long j = 0; j <= k; j++) s += exp(terms[j] - mx);
        if (mx + log(s) > log_delta) lo = mid; else hi = mid;
    }
    free(log_comb); free(terms);
    return hi;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <dqi.kmx> [--m 4095] [--n 70] [--degree 12] [--modulus 0x1053] [--r 2016] [--prim 2] [--shots 2048] [--threads T] [--json out.json]\n", argv[0]);
        return 1;
    }

    const char *kmx_path = argv[1];
    const char *json_path = NULL;
    int m = 4095, n = 70, degree = 12, r_val = 2016, prim = 2;
    uint32_t modulus = 0x1053;
    long long shots = 2048;
    int req_threads = 0;
    uint64_t base_seed = 0x4a544543485f4451ULL;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--m") == 0 && i + 1 < argc) m = atoi(argv[++i]);
        else if (strcmp(argv[i], "--n") == 0 && i + 1 < argc) n = atoi(argv[++i]);
        else if (strcmp(argv[i], "--degree") == 0 && i + 1 < argc) degree = atoi(argv[++i]);
        else if (strcmp(argv[i], "--modulus") == 0 && i + 1 < argc) modulus = (uint32_t)strtoul(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--r") == 0 && i + 1 < argc) r_val = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prim") == 0 && i + 1 < argc) prim = atoi(argv[++i]);
        else if (strcmp(argv[i], "--shots") == 0 && i + 1 < argc) shots = atoll(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) req_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) base_seed = strtoull(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 1; }
    }
    if (r_val <= 0) r_val = ((1 << degree) - (int)sqrt((double)(1 << degree))) / 2;

#ifdef _OPENMP
    if (req_threads > 0) omp_set_num_threads(req_threads);
#else
    (void)req_threads;
#endif

    double t0 = jtech_now_sec();
    DqiCircuit c;
    if (load_dqi_kmx(kmx_path, &c, m, n, degree) != 0) return 2;

    long long largest_id = (c.max_q_id > c.max_b_id) ? c.max_q_id : c.max_b_id;
    int reg_ok = (c.unknown_count == 0) && (c.zpow_count == 0) && (largest_id < MAX_QUBIT_OR_BIT_ID) &&
                 (c.n_S_regs == n) && (c.n_E_regs == m) && (c.other_regs == 0);
    for (int i = 0; i < n && reg_ok; i++) if (c.S_len[i] != degree) reg_ok = 0;
    for (int j = 0; j < m && reg_ok; j++) if (c.E_len[j] != degree) reg_ok = 0;
    if (!reg_ok) {
        fprintf(stderr, "DQI_CONTRACT_FAIL: unk=%d(%s) zpow=%d id=%lld S=%d/%d E=%d/%d other=%d\n",
                c.unknown_count, c.first_unknown, c.zpow_count, largest_id, c.n_S_regs, n, c.n_E_regs, m, c.other_regs);
        free(c.ops);
        return 42;
    }

    uint8_t is_syn_q[MAX_QUBITS];
    memset(is_syn_q, 0, sizeof(is_syn_q));
    for (int i = 0; i < n; i++) {
        for (int b = 0; b < degree; b++) is_syn_q[c.S_q[i][b]] = 1;
    }
    int anc_q[MAX_QUBITS], n_anc = 0;
    for (int q = 0; q < c.num_qubits; q++) if (!is_syn_q[q]) anc_q[n_anc++] = q;

    /* Precompute GF(2^degree) exp/log tables */
    int qsize = 1 << degree;
    int order = qsize - 1;
    uint16_t *antilog = (uint16_t *)malloc((size_t)order * sizeof(uint16_t));
    uint16_t *log_tbl = (uint16_t *)calloc((size_t)qsize, sizeof(uint16_t));
    uint32_t cur = 1;
    for (int e = 0; e < order; e++) {
        antilog[e] = (uint16_t)cur;
        log_tbl[cur] = (uint16_t)e;
        /* GF(2^degree) multiply cur *= prim */
        uint32_t next = 0, a = cur, pb = (uint32_t)prim;
        while (pb) {
            if (pb & 1u) next ^= a;
            pb >>= 1; a <<= 1;
            if (a & (1u << degree)) a ^= modulus;
        }
        cur = next;
    }

    int max_err = n / 2;
    double cdf[MAX_N];
    double mean_weight = 0.0;
    compute_dqi_weight_cdf(m, max_err, degree, r_val, cdf, &mean_weight);

    long long n_chunks = (shots + 63LL) / 64LL;
    int cb_alloc = (c.num_cbits > 0) ? c.num_cbits : 1;

    long long val_errs = 0, phase_errs = 0, hmr_errs = 0;
    double total_toff_exec = 0.0;
    int used_threads = 1;

    #pragma omp parallel reduction(+:val_errs,phase_errs,hmr_errs,total_toff_exec)
    {
        #ifdef _OPENMP
        int tid = omp_get_thread_num();
        #pragma omp single
        used_threads = omp_get_num_threads();
        #else
        int tid = 0;
        #endif

        uint64_t rng = base_seed ^ (uint64_t)(tid + 1) * 0x9e3779b97f4a7c15ULL;
        uint64_t state[MAX_QUBITS];
        uint64_t *pp = (uint64_t *)calloc((size_t)cb_alloc, sizeof(uint64_t));
        uint64_t *cdet = (uint64_t *)calloc((size_t)cb_alloc, sizeof(uint64_t));
        uint8_t *ba = (uint8_t *)calloc((size_t)cb_alloc, sizeof(uint8_t));
        uint8_t *bdet = (uint8_t *)calloc((size_t)cb_alloc, sizeof(uint8_t));
        uint64_t syn_in[MAX_N][MAX_DEGREE];
        int *pos_arr = (int *)malloc((size_t)m * sizeof(int));
        int *err_pos = (int *)malloc((size_t)(max_err + 1) * sizeof(int));
        int *err_val = (int *)malloc((size_t)(max_err + 1) * sizeof(int));

        #pragma omp for schedule(dynamic, 1)
        for (long long chunk = 0; chunk < n_chunks; chunk++) {
            int n_lanes = 64;
            if ((chunk + 1) * 64LL > shots) n_lanes = (int)(shots - chunk * 64LL);
            uint64_t active_mask = (n_lanes == 64) ? ~0ULL : ((1ULL << n_lanes) - 1ULL);

            memset(state, 0, (size_t)c.num_qubits * sizeof(uint64_t));
            memset(pp, 0, (size_t)cb_alloc * sizeof(uint64_t));
            memset(cdet, 0, (size_t)cb_alloc * sizeof(uint64_t));
            memset(ba, 0, (size_t)cb_alloc * sizeof(uint8_t));
            memset(bdet, 0, (size_t)cb_alloc * sizeof(uint8_t));
            memset(syn_in, 0, sizeof(syn_in));

            uint64_t expected_phase = 0ULL;
            for (int l = 0; l < n_lanes; l++) {
                uint64_t bit = 1ULL << l;
                double u = rng_uniform01(&rng);
                int kw = 0;
                while (kw < max_err && u > cdf[kw]) kw++;

                /* Sample kw distinct positions via partial Fisher-Yates */
                for (int t = 0; t < m; t++) pos_arr[t] = t;
                for (int t = 0; t < kw; t++) {
                    int sw = t + (int)(splitmix64(&rng) % (uint64_t)(m - t));
                    int tmp = pos_arr[t]; pos_arr[t] = pos_arr[sw]; pos_arr[sw] = tmp;
                    err_pos[t] = pos_arr[t];
                    err_val[t] = 1 + (int)(splitmix64(&rng) % (uint64_t)(qsize - 1));
                }

                uint32_t syn_v[MAX_N];
                memset(syn_v, 0, (size_t)n * sizeof(uint32_t));
                for (int t = 0; t < kw; t++) {
                    int ev = err_val[t], ep = err_pos[t], lg = log_tbl[ev];
                    for (int i = 0; i < n; i++) {
                        int ex = (lg + (i + 1) * ep) % order;
                        syn_v[i] ^= antilog[ex];
                    }
                }
                for (int i = 0; i < n; i++) {
                    for (int b = 0; b < degree; b++) {
                        if ((syn_v[i] >> b) & 1u) {
                            syn_in[i][b] |= bit;
                            state[c.S_q[i][b]] |= bit;
                        }
                    }
                }

                /* Uniform independent M_j in GF(2^degree) loaded into E0..E{m-1} */
                int parity = 0;
                for (int j = 0; j < m; j++) {
                    uint32_t mj = (uint32_t)(splitmix64(&rng) & (uint64_t)(qsize - 1));
                    for (int b = 0; b < degree; b++) {
                        int cb = c.E_b[j][b];
                        bdet[cb] = 1;
                        if ((mj >> b) & 1u) cdet[cb] |= bit;
                    }
                    /* Fast dot check on active errors */
                    for (int t = 0; t < kw; t++) {
                        if (err_pos[t] == j) {
                            parity ^= jtech_popcnt32((uint32_t)err_val[t] & mj);
                        }
                    }
                }
                if (parity & 1) expected_phase |= bit;
            }

            uint64_t phase_odd = 0ULL;
            uint64_t hmr_bad = 0ULL;
            int cond_cb[MAX_COND_STACK];
            int cond_sp = 0;

            for (size_t k = 0; k < c.n_ops; k++) {
                const DqiOp *op = &c.ops[k];
                if (op->kind == OP_PUSH_COND) {
                    if (cond_sp < MAX_COND_STACK) cond_cb[cond_sp++] = op->a;
                    continue;
                }
                if (op->kind == OP_POP_COND) {
                    if (cond_sp > 0) cond_sp--;
                    continue;
                }

                uint64_t cm = active_mask;
                int hmr_cb = -1;
                if (cond_sp > 0) {
                    for (int s = 0; s < cond_sp; s++) {
                        int scb = cond_cb[s];
                        if (ba[scb]) hmr_cb = scb;
                        else if (bdet[scb]) cm &= cdet[scb];
                        else cm = 0ULL;
                    }
                }
                if (op->has_inline_if) {
                    int icb = op->inline_cb;
                    if (ba[icb]) hmr_cb = icb;
                    else if (bdet[icb]) cm &= cdet[icb];
                    else cm = 0ULL;
                }

                if (hmr_cb >= 0 && op->kind != OP_HMR && op->kind != OP_BIT_INVERT && op->kind != OP_BIT_STORE0 && op->kind != OP_BIT_STORE1) {
                    if (!cm) continue;
                    if (op->kind == OP_Z) pp[hmr_cb] ^= (state[op->a] & cm);
                    else if (op->kind == OP_CZ) pp[hmr_cb] ^= (state[op->a] & state[op->b] & cm);
                    else if (op->kind == OP_CCZ) { pp[hmr_cb] ^= (state[op->a] & state[op->b] & state[op->c] & cm); total_toff_exec += (double)popcnt64(cm); }
                    else if (op->kind == OP_NEG) pp[hmr_cb] ^= cm;
                    else hmr_bad |= cm;
                    continue;
                }

                if (!cm) continue;

                switch (op->kind) {
                    case OP_X: state[op->a] ^= cm; break;
                    case OP_CX: state[op->b] ^= (state[op->a] & cm); break;
                    case OP_CCX: state[op->c] ^= (state[op->a] & state[op->b] & cm); total_toff_exec += (double)popcnt64(cm); break;
                    case OP_Z: phase_odd ^= (state[op->a] & cm); break;
                    case OP_CZ: phase_odd ^= (state[op->a] & state[op->b] & cm); break;
                    case OP_CCZ: phase_odd ^= (state[op->a] & state[op->b] & state[op->c] & cm); total_toff_exec += (double)popcnt64(cm); break;
                    case OP_NEG: phase_odd ^= cm; break;
                    case OP_SWAP: {
                        uint64_t d = (state[op->a] ^ state[op->b]) & cm;
                        state[op->a] ^= d; state[op->b] ^= d; break;
                    }
                    case OP_CSWAP: {
                        uint64_t d = (state[op->b] ^ state[op->c]) & state[op->a] & cm;
                        state[op->b] ^= d; state[op->c] ^= d;
                        total_toff_exec += (double)popcnt64(cm); break;
                    }
                    case OP_R: state[op->a] &= ~cm; break;
                    case OP_HMR: {
                        int cb = op->b;
                        if (ba[cb]) hmr_bad |= pp[cb];
                        pp[cb] = (state[op->a] & cm);
                        ba[cb] = 1; bdet[cb] = 0;
                        state[op->a] &= ~cm;
                        break;
                    }
                    case OP_BIT_STORE0:
                        ba[op->a] = 0; bdet[op->a] = 1; cdet[op->a] &= ~cm; break;
                    case OP_BIT_STORE1:
                        ba[op->a] = 0; bdet[op->a] = 1; cdet[op->a] |= cm; break;
                    case OP_BIT_INVERT:
                        if (!ba[op->a]) { bdet[op->a] = 1; cdet[op->a] ^= cm; } break;
                    default: break;
                }
            }

            for (int cb = 0; cb < c.num_cbits; cb++) {
                if (ba[cb]) hmr_bad |= pp[cb];
            }
            uint64_t v_bad = 0ULL;
            for (int i = 0; i < n; i++) {
                for (int b = 0; b < degree; b++) v_bad |= (state[c.S_q[i][b]] ^ syn_in[i][b]);
            }
            for (int i = 0; i < n_anc; i++) v_bad |= state[anc_q[i]];
            v_bad &= active_mask;
            hmr_bad &= active_mask;

            uint64_t p_bad = ((phase_odd ^ expected_phase) & active_mask & ~v_bad);
            hmr_errs += popcnt64(hmr_bad);
            val_errs += popcnt64(v_bad);
            phase_errs += popcnt64(p_bad);
        }

        free(pp); free(cdet); free(ba); free(bdet);
        free(pos_arr); free(err_pos); free(err_val);
    }

    long long tot_errs = val_errs + phase_errs + hmr_errs;
    double eps_hat = (double)tot_errs / (double)shots;
    double eps_plus = clopper_pearson_upper(tot_errs, shots, -128.0);
    int passed = (eps_plus < 1.0 / 16.0) && (hmr_errs == 0);
    double rep = passed ? (log(2.0) / -log(0.5 + 2.0 * sqrt(eps_plus))) : INFINITY;
    double t_mean = total_toff_exec / (double)shots;
    double score = passed ? (rep * (double)c.num_qubits * (double)c.num_qubits * t_mean) : INFINITY;
    double elapsed = jtech_now_sec() - t0;

    printf("DQI_MBUC_VERIFY: file=%s threads=%d shots=%lld passed=%s val_errs=%lld phase_errs=%lld "
           "hmr_errs=%lld eps_hat=%.6e eps_plus=%.6e R=%.4f Q=%d T_mean=%.2f T_static=%d "
           "score=%.4e elapsed=%.3fs\n",
           kmx_path, used_threads, shots, passed ? "PASS" : "FAIL",
           val_errs, phase_errs, hmr_errs, eps_hat, eps_plus,
           isfinite(rep) ? rep : -1.0, c.num_qubits, t_mean, c.static_toffolis,
           isfinite(score) ? score : -1.0, elapsed);

    if (json_path) {
        FILE *jf = fopen(json_path, "wb");
        if (jf) {
            fprintf(jf,
                    "{\n"
                    "  \"passed\": %s,\n"
                    "  \"m\": %d,\n  \"n\": %d,\n  \"degree\": %d,\n  \"modulus\": \"0x%x\",\n"
                    "  \"r\": %d,\n  \"shots\": %lld,\n  \"threads\": %d,\n"
                    "  \"Q\": %d,\n  \"num_cbits\": %d,\n"
                    "  \"T_mean\": %.4f,\n  \"T_static\": %d,\n"
                    "  \"value_errors\": %lld,\n  \"phase_errors\": %lld,\n  \"hmr_errors\": %lld,\n"
                    "  \"empirical_error_rate\": %.10e,\n"
                    "  \"effective_error_rate\": %.10e,\n"
                    "  \"repetition_factor\": %.6f,\n"
                    "  \"mean_error_weight\": %.4f,\n"
                    "  \"score\": %.6e,\n"
                    "  \"elapsed_sec\": %.4f\n}\n",
                    passed ? "true" : "false", m, n, degree, modulus, r_val, shots, used_threads,
                    c.num_qubits, c.num_cbits, t_mean, c.static_toffolis,
                    val_errs, phase_errs, hmr_errs, eps_hat, eps_plus,
                    isfinite(rep) ? rep : -1.0, mean_weight, isfinite(score) ? score : -1.0, elapsed);
            fclose(jf);
        }
    }

    free(antilog); free(log_tbl); free(c.ops);
    return passed ? 0 : 42;
}
