/*
 * invsqrt_exhaustive_verify.c — Exhaustive 4,194,303-Input C11/OpenMP Benchmark I (.kmx) Verifier
 * -------------------------------------------------------------------------------------------------
 * Verifies ALL nonzero 22-bit inputs x = 1 .. 4,194,303 (2^22 - 1) on any Benchmark I .kmx circuit:
 *   1. Strict instruction & register contract check (Kaggle 161954 metric schema)
 *   2. Exact |x> restoration + all non-x ancilla qubits restored cleanly to |0>
 *   3. Deterministic HMR phase-repair invariant (exact pp[cb] cancellation over all 2^#HMR outcomes)
 *   4. Per-input circular phase error check: err(x) < 2^-24 / sqrt(x) turns
 *   5. Exact T-cost & Q*C scoring matching kickmix_lite.score_invsqrt() / Benchmark I
 *
 * Build (Windows ARM64 / Linux ARM64):
 *   clang/gcc -O3 -mcpu=native -fopenmp -I qec_realtime ftqc_stack/invsqrt_exhaustive_verify.c -lm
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

#define MAX_QUBITS 512
#define MAX_X_BITS 22
#define MAX_INPUT_X ((1u << MAX_X_BITS) - 1u) /* 4,194,303 */
#define MAX_QUBIT_OR_BIT_ID ((1LL << 30) / 1536LL) /* 699,050 */
#define MAX_COND_STACK 64
#define REF_INVSQRT 2076774.233715282

typedef enum {
    OP_X = 0,
    OP_CX,
    OP_CCX,
    OP_Z,
    OP_CZ,
    OP_CCZ,
    OP_Z_POW,
    OP_NEG,
    OP_SWAP,
    OP_CSWAP,
    OP_R,
    OP_HMR,
    OP_BIT_INVERT,
    OP_BIT_STORE0,
    OP_BIT_STORE1,
    OP_PUSH_COND,
    OP_POP_COND
} KmOpcode;

typedef struct {
    KmOpcode kind;
    int32_t q0;
    int32_t q1;
    int32_t q2;
    int32_t cb;     /* inline `if b<cb>` or target cbit for HMR/BIT_*; -1 if unconditional */
    double turns;   /* for Z_POW: turns in [0, 1) */
} KmOp;

typedef struct {
    KmOp *ops;
    size_t n_ops;
    size_t cap_ops;

    int num_qubits;
    int num_cbits;
    int max_q_id;
    int max_b_id;

    int n_registers;
    char reg0_name[64];
    int reg0_len;
    int x_qubits[MAX_QUBITS];

    int toffolis;
    int t_rot_fixed;
    int n_fine;
    int n_hmr;
    int n_inline_if;
    int n_push_pop;
    int n_info_debug;
    int n_unknown_ops;
    char first_unknown_op[64];
} KmCircuit;

static void strip_eol(char *s) {
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == '\n' || s[n - 1] == '\r' || s[n - 1] == ' ' || s[n - 1] == '\t')) {
        s[--n] = '\0';
    }
}

static int parse_q_tok(const char *tok, int *out_idx) {
    if (!tok || (tok[0] != 'q' && tok[0] != 'Q')) return 0;
    char *endp = NULL;
    long v = strtol(tok + 1, &endp, 10);
    if (endp == tok + 1 || *endp != '\0' || v < 0) return 0;
    *out_idx = (int)v;
    return 1;
}

static int parse_b_tok(const char *tok, int *out_idx) {
    if (!tok || (tok[0] != 'b' && tok[0] != 'B')) return 0;
    char *endp = NULL;
    long v = strtol(tok + 1, &endp, 10);
    if (endp == tok + 1 || *endp != '\0' || v < 0) return 0;
    *out_idx = (int)v;
    return 1;
}

static int parse_r_tok(const char *tok, int *out_idx) {
    if (!tok || (tok[0] != 'r' && tok[0] != 'R')) return 0;
    char *endp = NULL;
    long v = strtol(tok + 1, &endp, 10);
    if (endp == tok + 1 || *endp != '\0' || v < 0) return 0;
    *out_idx = (int)v;
    return 1;
}

static void push_op(KmCircuit *c, KmOp op) {
    if (c->n_ops == c->cap_ops) {
        c->cap_ops = c->cap_ops ? c->cap_ops * 2 : 4096;
        c->ops = (KmOp *)realloc(c->ops, c->cap_ops * sizeof(KmOp));
        if (!c->ops) {
            fprintf(stderr, "OOM allocating ops\n");
            exit(2);
        }
    }
    c->ops[c->n_ops++] = op;
}

static void track_q(KmCircuit *c, int q) {
    if (q > c->max_q_id) c->max_q_id = q;
    if (q + 1 > c->num_qubits) c->num_qubits = q + 1;
}

static void track_b(KmCircuit *c, int b) {
    if (b > c->max_b_id) c->max_b_id = b;
    if (b + 1 > c->num_cbits) c->num_cbits = b + 1;
}

static int load_kmx(const char *path, KmCircuit *c) {
    memset(c, 0, sizeof(*c));
    c->max_q_id = -1;
    c->max_b_id = -1;

    FILE *fp = fopen(path, "rb");
    if (!fp) {
        perror("fopen kmx");
        return 1;
    }

    char line[1024];
    char *toks[16];
    int line_no = 0;

    while (fgets(line, sizeof(line), fp)) {
        line_no++;
        strip_eol(line);
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '\0' || *p == '#') continue;

        int ntok = 0;
        while (*p && ntok < 16) {
            while (*p == ' ' || *p == '\t') p++;
            if (!*p) break;
            if (*p == '#') break;
            if (*p == '"') {
                p++;
                toks[ntok++] = p;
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
        if (strcmp(opname, "REGISTER") == 0) {
            int ridx = -1;
            if (ntok >= 3 && parse_r_tok(toks[1], &ridx)) {
                if (c->n_registers == 0) {
                    snprintf(c->reg0_name, sizeof(c->reg0_name), "%s", toks[2]);
                }
                c->n_registers++;
            } else {
                c->n_unknown_ops++;
            }
            continue;
        }
        if (strcmp(opname, "APPEND_TO_REGISTER") == 0) {
            int q = -1, ridx = -1;
            if (ntok >= 3 && parse_q_tok(toks[1], &q) && parse_r_tok(toks[2], &ridx)) {
                track_q(c, q);
                if (ridx == 0 && c->reg0_len < MAX_QUBITS) {
                    c->x_qubits[c->reg0_len++] = q;
                }
            } else {
                c->n_unknown_ops++;
            }
            continue;
        }
        if (strcmp(opname, "INFO_TAG") == 0 || strcmp(opname, "DEBUG_PRINT") == 0) {
            c->n_info_debug++;
            continue;
        }

        /* Optional trailing `if b<cb>` */
        int inline_cb = -1;
        if (ntok >= 3 && strcmp(toks[ntok - 2], "if") == 0) {
            if (!parse_b_tok(toks[ntok - 1], &inline_cb)) {
                fprintf(stderr, "Parse error line %d: bad condition token\n", line_no);
                fclose(fp);
                return 2;
            }
            track_b(c, inline_cb);
            c->n_inline_if++;
            ntok -= 2;
        }

        KmOp op;
        memset(&op, 0, sizeof(op));
        op.cb = inline_cb;

        if (strcmp(opname, "X") == 0 && ntok == 2 && parse_q_tok(toks[1], &op.q0)) {
            op.kind = OP_X;
            track_q(c, op.q0);
        } else if (strcmp(opname, "CX") == 0 && ntok == 3 && parse_q_tok(toks[1], &op.q0) && parse_q_tok(toks[2], &op.q1)) {
            op.kind = OP_CX;
            track_q(c, op.q0); track_q(c, op.q1);
        } else if (strcmp(opname, "CCX") == 0 && ntok == 4 && parse_q_tok(toks[1], &op.q0) && parse_q_tok(toks[2], &op.q1) && parse_q_tok(toks[3], &op.q2)) {
            op.kind = OP_CCX;
            track_q(c, op.q0); track_q(c, op.q1); track_q(c, op.q2);
            c->toffolis++;
        } else if (strcmp(opname, "Z") == 0 && ntok == 2 && parse_q_tok(toks[1], &op.q0)) {
            op.kind = OP_Z;
            track_q(c, op.q0);
        } else if (strcmp(opname, "CZ") == 0 && ntok == 3 && parse_q_tok(toks[1], &op.q0) && parse_q_tok(toks[2], &op.q1)) {
            op.kind = OP_CZ;
            track_q(c, op.q0); track_q(c, op.q1);
        } else if (strcmp(opname, "CCZ") == 0 && ntok == 4 && parse_q_tok(toks[1], &op.q0) && parse_q_tok(toks[2], &op.q1) && parse_q_tok(toks[3], &op.q2)) {
            op.kind = OP_CCZ;
            track_q(c, op.q0); track_q(c, op.q1); track_q(c, op.q2);
            c->toffolis++;
        } else if (strcmp(opname, "Z_POW") == 0 && ntok == 3 && parse_q_tok(toks[1], &op.q0)) {
            op.kind = OP_Z_POW;
            track_q(c, op.q0);
            double half_turns = strtod(toks[2], NULL);
            double t = fmod(0.5 * half_turns, 1.0);
            if (t < 0.0) t += 1.0;
            op.turns = t;
            if (t != 0.0) {
                double a8 = t * 8.0;
                double r8 = floor(a8 + 0.5);
                if (fabs(a8 - r8) < 1e-12) {
                    long long k8 = ((long long)r8 % 8 + 8) % 8;
                    if ((k8 & 1LL) != 0) c->t_rot_fixed++;
                } else {
                    c->n_fine++;
                }
            }
        } else if (strcmp(opname, "NEG") == 0 && ntok == 1) {
            op.kind = OP_NEG;
        } else if (strcmp(opname, "SWAP") == 0 && ntok == 3 && parse_q_tok(toks[1], &op.q0) && parse_q_tok(toks[2], &op.q1)) {
            op.kind = OP_SWAP;
            track_q(c, op.q0); track_q(c, op.q1);
        } else if (strcmp(opname, "CSWAP") == 0 && ntok == 4 && parse_q_tok(toks[1], &op.q0) && parse_q_tok(toks[2], &op.q1) && parse_q_tok(toks[3], &op.q2)) {
            op.kind = OP_CSWAP;
            track_q(c, op.q0); track_q(c, op.q1); track_q(c, op.q2);
            c->toffolis++;
        } else if (strcmp(opname, "R") == 0 && ntok == 2 && parse_q_tok(toks[1], &op.q0)) {
            op.kind = OP_R;
            track_q(c, op.q0);
        } else if (strcmp(opname, "HMR") == 0 && ntok == 3 && parse_q_tok(toks[1], &op.q0) && parse_b_tok(toks[2], &op.cb)) {
            op.kind = OP_HMR;
            track_q(c, op.q0);
            track_b(c, op.cb);
            c->n_hmr++;
        } else if (strcmp(opname, "BIT_INVERT") == 0 && ntok == 2 && parse_b_tok(toks[1], &op.cb)) {
            op.kind = OP_BIT_INVERT;
            track_b(c, op.cb);
        } else if (strcmp(opname, "BIT_STORE0") == 0 && ntok == 2 && parse_b_tok(toks[1], &op.cb)) {
            op.kind = OP_BIT_STORE0;
            track_b(c, op.cb);
        } else if (strcmp(opname, "BIT_STORE1") == 0 && ntok == 2 && parse_b_tok(toks[1], &op.cb)) {
            op.kind = OP_BIT_STORE1;
            track_b(c, op.cb);
        } else if (strcmp(opname, "PUSH_CONDITION") == 0 && ntok == 2 && parse_b_tok(toks[1], &op.cb)) {
            op.kind = OP_PUSH_COND;
            track_b(c, op.cb);
            c->n_push_pop++;
        } else if (strcmp(opname, "POP_CONDITION") == 0 && ntok == 1) {
            op.kind = OP_POP_COND;
            c->n_push_pop++;
        } else {
            if (c->n_unknown_ops == 0) {
                snprintf(c->first_unknown_op, sizeof(c->first_unknown_op), "%s", opname);
            }
            c->n_unknown_ops++;
            continue;
        }

        if (c->num_qubits > MAX_QUBITS) {
            fprintf(stderr, "Circuit exceeds MAX_QUBITS=%d (got %d)\n", MAX_QUBITS, c->num_qubits);
            fclose(fp);
            return 2;
        }
        push_op(c, op);
    }

    fclose(fp);
    return 0;
}

typedef struct {
    long long n_tested;
    long long n_failed;
    long long n_x_errs;
    long long n_anc_errs;
    long long n_hmr_errs;
    long long n_tol_errs;
    long long n_cond_nondiag_errs;
    double min_margin;
    uint32_t worst_margin_x;
    double max_rel_err;
    uint32_t worst_rel_x;
    uint32_t first_fail_x;
    double first_fail_err;
    double first_fail_tol;
    const char *first_fail_reason;
} ThreadStats;

static void merge_stats(ThreadStats *dst, const ThreadStats *src) {
    dst->n_tested += src->n_tested;
    dst->n_failed += src->n_failed;
    dst->n_x_errs += src->n_x_errs;
    dst->n_anc_errs += src->n_anc_errs;
    dst->n_hmr_errs += src->n_hmr_errs;
    dst->n_tol_errs += src->n_tol_errs;
    dst->n_cond_nondiag_errs += src->n_cond_nondiag_errs;
    if (src->min_margin < dst->min_margin) {
        dst->min_margin = src->min_margin;
        dst->worst_margin_x = src->worst_margin_x;
    }
    if (src->max_rel_err > dst->max_rel_err) {
        dst->max_rel_err = src->max_rel_err;
        dst->worst_rel_x = src->worst_rel_x;
    }
    if (src->first_fail_x != 0 && (dst->first_fail_x == 0 || src->first_fail_x < dst->first_fail_x)) {
        dst->first_fail_x = src->first_fail_x;
        dst->first_fail_err = src->first_fail_err;
        dst->first_fail_tol = src->first_fail_tol;
        dst->first_fail_reason = src->first_fail_reason;
    }
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <circuit.kmx> [--limit N|--max-x N] [--threads T] [--json out.json]\n", argv[0]);
        return 1;
    }

    const char *kmx_path = argv[1];
    const char *json_path = NULL;
    uint32_t limit_x = MAX_INPUT_X;
    int req_threads = 0;

    for (int i = 2; i < argc; i++) {
        if ((strcmp(argv[i], "--limit") == 0 || strcmp(argv[i], "--max-x") == 0) && i + 1 < argc) {
            unsigned long v = strtoul(argv[++i], NULL, 10);
            if (v >= 1 && v <= MAX_INPUT_X) limit_x = (uint32_t)v;
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            req_threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
            json_path = argv[++i];
        } else {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 1;
        }
    }

#ifdef _OPENMP
    if (req_threads > 0) omp_set_num_threads(req_threads);
#else
    (void)req_threads;
#endif

    double t0 = jtech_now_sec();
    KmCircuit c;
    if (load_kmx(kmx_path, &c) != 0) return 2;

    int largest_id = (c.max_q_id > c.max_b_id) ? c.max_q_id : c.max_b_id;
    int contract_ok = (c.n_unknown_ops == 0) &&
                      (largest_id < MAX_QUBIT_OR_BIT_ID) &&
                      (c.n_registers == 1) &&
                      (strcmp(c.reg0_name, "x") == 0) &&
                      (c.reg0_len == MAX_X_BITS);

    if (!contract_ok) {
        fprintf(stderr,
                "CONTRACT_FAIL file=%s unknown_ops=%d (%s) largest_id=%d/%lld regs=%d reg0=\"%s\" len=%d\n",
                kmx_path, c.n_unknown_ops, c.first_unknown_op, largest_id,
                (long long)MAX_QUBIT_OR_BIT_ID, c.n_registers, c.reg0_name, c.reg0_len);
        free(c.ops);
        return 42;
    }

    int x_map[MAX_X_BITS];
    int is_x_q[MAX_QUBITS];
    memset(is_x_q, 0, sizeof(is_x_q));
    for (int b = 0; b < MAX_X_BITS; b++) {
        x_map[b] = c.x_qubits[b];
        is_x_q[x_map[b]] = 1;
    }

    int anc_qubits[MAX_QUBITS];
    int n_anc = 0;
    for (int q = 0; q < c.num_qubits; q++) {
        if (!is_x_q[q]) anc_qubits[n_anc++] = q;
    }

    long long total_inputs = (long long)limit_x;
    long long n_chunks = (total_inputs + 63LL) / 64LL;
    int cb_alloc = (c.num_cbits > 0) ? c.num_cbits : 1;

    ThreadStats global_stats;
    memset(&global_stats, 0, sizeof(global_stats));
    global_stats.min_margin = 1e30;
    global_stats.max_rel_err = 0.0;

    int used_threads = 1;

    #pragma omp parallel
    {
        #ifdef _OPENMP
        #pragma omp single
        used_threads = omp_get_num_threads();
        #endif

        ThreadStats local;
        memset(&local, 0, sizeof(local));
        local.min_margin = 1e30;
        local.max_rel_err = 0.0;

        uint64_t state[MAX_QUBITS];
        uint64_t *pp = (uint64_t *)calloc((size_t)cb_alloc, sizeof(uint64_t));
        uint64_t *cdet_val = (uint64_t *)calloc((size_t)cb_alloc, sizeof(uint64_t));
        uint8_t *ba = (uint8_t *)calloc((size_t)cb_alloc, sizeof(uint8_t));
        uint8_t *bdet = (uint8_t *)calloc((size_t)cb_alloc, sizeof(uint8_t));
        double phase[64];

        int cond_cb[MAX_COND_STACK];

        #pragma omp for schedule(dynamic, 16)
        for (long long chunk = 0; chunk < n_chunks; chunk++) {
            uint32_t x_base = (uint32_t)(chunk * 64LL + 1LL);
            int n_lanes = 64;
            if ((long long)x_base + 63LL > total_inputs) {
                n_lanes = (int)(total_inputs - (long long)x_base + 1LL);
            }
            uint64_t active_mask = (n_lanes == 64) ? ~0ULL : ((1ULL << n_lanes) - 1ULL);

            memset(state, 0, (size_t)c.num_qubits * sizeof(uint64_t));
            memset(pp, 0, (size_t)cb_alloc * sizeof(uint64_t));
            memset(cdet_val, 0, (size_t)cb_alloc * sizeof(uint64_t));
            memset(ba, 0, (size_t)cb_alloc * sizeof(uint8_t));
            memset(bdet, 0, (size_t)cb_alloc * sizeof(uint8_t));
            memset(phase, 0, sizeof(phase));

            for (int lane = 0; lane < n_lanes; lane++) {
                uint32_t xval = x_base + (uint32_t)lane;
                uint64_t bit = 1ULL << lane;
                for (int b = 0; b < MAX_X_BITS; b++) {
                    if ((xval >> b) & 1u) {
                        state[x_map[b]] |= bit;
                    }
                }
            }

            uint64_t hmr_reuse_bad = 0ULL;
            uint64_t cond_nondiag_bad = 0ULL;
            int cond_sp = 0;

            for (size_t k = 0; k < c.n_ops; k++) {
                const KmOp *op = &c.ops[k];

                if (op->kind == OP_PUSH_COND) {
                    if (cond_sp < MAX_COND_STACK) cond_cb[cond_sp++] = op->cb;
                    continue;
                }
                if (op->kind == OP_POP_COND) {
                    if (cond_sp > 0) cond_sp--;
                    continue;
                }

                /* Determine active condition cbit if any */
                int eff_cb = op->cb;
                if (eff_cb < 0 && cond_sp == 1) {
                    eff_cb = cond_cb[0];
                }

                if (eff_cb >= 0 && op->kind != OP_HMR &&
                    op->kind != OP_BIT_INVERT && op->kind != OP_BIT_STORE0 && op->kind != OP_BIT_STORE1) {
                    if (ba[eff_cb]) {
                        /* Conditioned on HMR random measurement outcome b[eff_cb] */
                        if (op->kind == OP_Z) {
                            pp[eff_cb] ^= state[op->q0];
                        } else if (op->kind == OP_CZ) {
                            pp[eff_cb] ^= (state[op->q0] & state[op->q1]);
                        } else if (op->kind == OP_NEG) {
                            pp[eff_cb] ^= active_mask;
                        } else {
                            cond_nondiag_bad |= active_mask;
                        }
                        continue;
                    } else if (bdet[eff_cb]) {
                        /* Deterministic classical control */
                        uint64_t cm = cdet_val[eff_cb] & active_mask;
                        if (!cm) continue;
                        switch (op->kind) {
                            case OP_X: state[op->q0] ^= cm; break;
                            case OP_CX: state[op->q1] ^= (state[op->q0] & cm); break;
                            case OP_CCX: state[op->q2] ^= (state[op->q0] & state[op->q1] & cm); break;
                            case OP_SWAP: {
                                uint64_t d = (state[op->q0] ^ state[op->q1]) & cm;
                                state[op->q0] ^= d;
                                state[op->q1] ^= d;
                                break;
                            }
                            case OP_CSWAP: {
                                uint64_t d = (state[op->q1] ^ state[op->q2]) & state[op->q0] & cm;
                                state[op->q1] ^= d;
                                state[op->q2] ^= d;
                                break;
                            }
                            case OP_Z: {
                                uint64_t m = state[op->q0] & cm;
                                while (m) { int l = jtech_ctz64(m); m &= m - 1; phase[l] += 0.5; }
                                break;
                            }
                            case OP_CZ: {
                                uint64_t m = state[op->q0] & state[op->q1] & cm;
                                while (m) { int l = jtech_ctz64(m); m &= m - 1; phase[l] += 0.5; }
                                break;
                            }
                            case OP_CCZ: {
                                uint64_t m = state[op->q0] & state[op->q1] & state[op->q2] & cm;
                                while (m) { int l = jtech_ctz64(m); m &= m - 1; phase[l] += 0.5; }
                                break;
                            }
                            case OP_Z_POW: {
                                uint64_t m = state[op->q0] & cm;
                                double t = op->turns;
                                while (m) { int l = jtech_ctz64(m); m &= m - 1; phase[l] += t; }
                                break;
                            }
                            case OP_NEG: {
                                uint64_t m = cm;
                                while (m) { int l = jtech_ctz64(m); m &= m - 1; phase[l] += 0.5; }
                                break;
                            }
                            case OP_R: state[op->q0] &= ~cm; break;
                            default: break;
                        }
                        continue;
                    } else {
                        /* Default classical bit initialized to 0 -> condition false */
                        continue;
                    }
                }

                switch (op->kind) {
                    case OP_X:
                        state[op->q0] ^= active_mask;
                        break;
                    case OP_CX:
                        state[op->q1] ^= state[op->q0];
                        break;
                    case OP_CCX:
                        state[op->q2] ^= (state[op->q0] & state[op->q1]);
                        break;
                    case OP_SWAP: {
                        uint64_t a = state[op->q0];
                        state[op->q0] = state[op->q1];
                        state[op->q1] = a;
                        break;
                    }
                    case OP_CSWAP: {
                        uint64_t d = (state[op->q1] ^ state[op->q2]) & state[op->q0];
                        state[op->q1] ^= d;
                        state[op->q2] ^= d;
                        break;
                    }
                    case OP_Z: {
                        uint64_t m = state[op->q0] & active_mask;
                        while (m) {
                            int l = jtech_ctz64(m);
                            m &= m - 1;
                            phase[l] += 0.5;
                        }
                        break;
                    }
                    case OP_CZ: {
                        uint64_t m = state[op->q0] & state[op->q1] & active_mask;
                        while (m) {
                            int l = jtech_ctz64(m);
                            m &= m - 1;
                            phase[l] += 0.5;
                        }
                        break;
                    }
                    case OP_CCZ: {
                        uint64_t m = state[op->q0] & state[op->q1] & state[op->q2] & active_mask;
                        while (m) {
                            int l = jtech_ctz64(m);
                            m &= m - 1;
                            phase[l] += 0.5;
                        }
                        break;
                    }
                    case OP_Z_POW: {
                        uint64_t m = state[op->q0] & active_mask;
                        double t = op->turns;
                        while (m) {
                            int l = jtech_ctz64(m);
                            m &= m - 1;
                            phase[l] += t;
                        }
                        break;
                    }
                    case OP_NEG:
                        for (int l = 0; l < n_lanes; l++) phase[l] += 0.5;
                        break;
                    case OP_R:
                        state[op->q0] = 0ULL;
                        break;
                    case OP_HMR: {
                        int cb = op->cb;
                        if (ba[cb]) {
                            hmr_reuse_bad |= pp[cb];
                        }
                        pp[cb] = state[op->q0];
                        ba[cb] = 1;
                        bdet[cb] = 0;
                        state[op->q0] = 0ULL;
                        break;
                    }
                    case OP_BIT_STORE0:
                        ba[op->cb] = 0;
                        bdet[op->cb] = 1;
                        cdet_val[op->cb] = 0ULL;
                        break;
                    case OP_BIT_STORE1:
                        ba[op->cb] = 0;
                        bdet[op->cb] = 1;
                        cdet_val[op->cb] = active_mask;
                        break;
                    case OP_BIT_INVERT:
                        if (!ba[op->cb]) {
                            if (!bdet[op->cb]) cdet_val[op->cb] = 0ULL;
                            bdet[op->cb] = 1;
                            cdet_val[op->cb] ^= active_mask;
                        }
                        break;
                    default:
                        break;
                }
            }

            /* Aggregate masks across all ancillas and HMR phase registers */
            uint64_t anc_bad = 0ULL;
            for (int i = 0; i < n_anc; i++) {
                anc_bad |= state[anc_qubits[i]];
            }
            uint64_t hmr_bad = hmr_reuse_bad;
            for (int cb = 0; cb < c.num_cbits; cb++) {
                if (ba[cb]) hmr_bad |= pp[cb];
            }

            /* Reconstruct x_out and score each active lane */
            for (int lane = 0; lane < n_lanes; lane++) {
                uint32_t xval = x_base + (uint32_t)lane;
                uint64_t bit = 1ULL << lane;

                uint32_t x_out = 0;
                for (int b = 0; b < MAX_X_BITS; b++) {
                    if (state[x_map[b]] & bit) x_out |= (1u << b);
                }

                int x_ok = (x_out == xval);
                int anc_ok = ((anc_bad & bit) == 0ULL);
                int hmr_ok = ((hmr_bad & bit) == 0ULL);
                int cnd_ok = ((cond_nondiag_bad & bit) == 0ULL);

                double sx = sqrt((double)xval);
                double exact = fmod(1.0 / sx, 1.0);
                double d = phase[lane] - exact;
                d -= floor(d + 0.5);
                double err = fabs(d);
                double tol = ldexp(1.0, -24) / sx;
                double margin = tol - err;
                double rel = err * sx;

                local.n_tested++;
                if (margin < local.min_margin) {
                    local.min_margin = margin;
                    local.worst_margin_x = xval;
                }
                if (rel > local.max_rel_err) {
                    local.max_rel_err = rel;
                    local.worst_rel_x = xval;
                }

                int tol_ok = (margin > 0.0);
                if (!x_ok || !anc_ok || !hmr_ok || !cnd_ok || !tol_ok) {
                    local.n_failed++;
                    if (!x_ok) local.n_x_errs++;
                    if (!anc_ok) local.n_anc_errs++;
                    if (!hmr_ok) local.n_hmr_errs++;
                    if (!cnd_ok) local.n_cond_nondiag_errs++;
                    if (!tol_ok) local.n_tol_errs++;
                    if (local.first_fail_x == 0) {
                        local.first_fail_x = xval;
                        local.first_fail_err = err;
                        local.first_fail_tol = tol;
                        local.first_fail_reason = !x_ok ? "x_restore"
                                                : (!anc_ok ? "ancilla_dirty"
                                                : (!hmr_ok ? "hmr_phase_err"
                                                : (!cnd_ok ? "nondiag_hmr_cond" : "tol_exceeded")));
                    }
                }
            }
        }

        free(pp);
        free(cdet_val);
        free(ba);
        free(bdet);

        #pragma omp critical
        {
            merge_stats(&global_stats, &local);
        }
    }

    double elapsed_sec = jtech_now_sec() - t0;
    int passed = (global_stats.n_failed == 0) && (global_stats.min_margin > 0.0);

    double t_fine = 0.0;
    double eps = 0.0;
    if (passed && c.n_fine > 0) {
        eps = 3.14159265358979323846 * global_stats.min_margin / (double)c.n_fine;
        t_fine = (double)c.n_fine * (0.56 * log2(1.0 / eps) + 5.3);
    } else if (c.n_fine > 0) {
        t_fine = INFINITY;
    }

    double t_total = (double)c.t_rot_fixed + t_fine;
    double c_equiv = (double)c.toffolis + t_total / 4.0;
    double q_times_c = (double)c.num_qubits * c_equiv;
    double speedup = isfinite(q_times_c) ? (REF_INVSQRT / q_times_c) : 0.0;
    double max_rel_log2 = (global_stats.max_rel_err > 0.0) ? log2(global_stats.max_rel_err) : -99.0;

    printf("INVSQRT_EXHAUSTIVE: file=%s threads=%d tested=%lld/%u passed=%s failed=%lld "
           "x_errs=%lld anc_errs=%lld hmr_errs=%lld tol_errs=%lld Q=%d toff=%d t_rot=%d n_fine=%d "
           "t_total=%.2f C_equiv=%.2f Q_times_C=%.1f speedup=%.4fx max_rel=2^%.4f (worst_rel_x=%u) "
           "min_margin=%.6e (worst_margin_x=%u) inline_if=%d push_pop=%d elapsed=%.3fs\n",
           kmx_path, used_threads, global_stats.n_tested, limit_x,
           passed ? "PASS" : "FAIL", global_stats.n_failed,
           global_stats.n_x_errs, global_stats.n_anc_errs, global_stats.n_hmr_errs, global_stats.n_tol_errs,
           c.num_qubits, c.toffolis, c.t_rot_fixed, c.n_fine,
           t_total, c_equiv, q_times_c, speedup, max_rel_log2, global_stats.worst_rel_x,
           global_stats.min_margin, global_stats.worst_margin_x,
           c.n_inline_if, c.n_push_pop, elapsed_sec);

    if (!passed && global_stats.first_fail_x != 0) {
        printf("FIRST_FAIL: x=%u reason=%s err=%.9e tol=%.9e\n",
               global_stats.first_fail_x,
               global_stats.first_fail_reason ? global_stats.first_fail_reason : "unknown",
               global_stats.first_fail_err, global_stats.first_fail_tol);
    }

    if (json_path) {
        FILE *jf = fopen(json_path, "wb");
        if (jf) {
            fputs("{\n  \"file\": \"", jf);
            for (const char *s = kmx_path; *s; s++) {
                if (*s == '\\' || *s == '"') fputc('\\', jf);
                fputc(*s, jf);
            }
            fprintf(jf,
                    "\",\n"
                    "  \"threads\": %d,\n"
                    "  \"n_tested\": %lld,\n"
                    "  \"limit_x\": %u,\n"
                    "  \"passed\": %s,\n"
                    "  \"n_failed\": %lld,\n"
                    "  \"n_x_errs\": %lld,\n"
                    "  \"n_anc_errs\": %lld,\n"
                    "  \"n_hmr_errs\": %lld,\n"
                    "  \"n_tol_errs\": %lld,\n"
                    "  \"n_cond_nondiag_errs\": %lld,\n"
                    "  \"Q\": %d,\n"
                    "  \"toffolis\": %d,\n"
                    "  \"t_rot_fixed\": %d,\n"
                    "  \"n_fine_zpow\": %d,\n"
                    "  \"n_hmr\": %d,\n"
                    "  \"t_total\": %.6f,\n"
                    "  \"C_equiv\": %.6f,\n"
                    "  \"Q_times_C\": %.3f,\n"
                    "  \"speedup\": %.6f,\n"
                    "  \"max_rel_err\": %.12e,\n"
                    "  \"max_rel_log2\": %.6f,\n"
                    "  \"worst_rel_x\": %u,\n"
                    "  \"min_margin\": %.12e,\n"
                    "  \"worst_margin_x\": %u,\n"
                    "  \"inline_if_count\": %d,\n"
                    "  \"push_pop_count\": %d,\n"
                    "  \"first_fail_x\": %u,\n"
                    "  \"elapsed_sec\": %.4f\n"
                    "}\n",
                    used_threads, global_stats.n_tested, limit_x,
                    passed ? "true" : "false", global_stats.n_failed,
                    global_stats.n_x_errs, global_stats.n_anc_errs,
                    global_stats.n_hmr_errs, global_stats.n_tol_errs,
                    global_stats.n_cond_nondiag_errs,
                    c.num_qubits, c.toffolis, c.t_rot_fixed, c.n_fine, c.n_hmr,
                    isfinite(t_total) ? t_total : -1.0,
                    isfinite(c_equiv) ? c_equiv : -1.0,
                    isfinite(q_times_c) ? q_times_c : -1.0,
                    speedup,
                    global_stats.max_rel_err, max_rel_log2, global_stats.worst_rel_x,
                    global_stats.min_margin, global_stats.worst_margin_x,
                    c.n_inline_if, c.n_push_pop,
                    global_stats.first_fail_x, elapsed_sec);
            fclose(jf);
        } else {
            perror("fopen json_path");
        }
    }

    free(c.ops);
    return passed ? 0 : 42;
}
