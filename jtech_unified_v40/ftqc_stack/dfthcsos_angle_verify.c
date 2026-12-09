/*
 * dfthcsos_angle_verify.c — C11/OpenMP Benchmark III (dfthcsos) ANGLE_k Family Verifier
 * --------------------------------------------------------------------------------------
 * Enforces the exact contract in `verifiers/dfthcsos/scoreinfra/circuits.py` & `verify.py`:
 *   - Public registers strictly: `"selection"` (ceil(log2(num_vectors)) qubits) and
 *     `"word_0".."word_{J-1}"` (brot qubits each, identical mapping across all K circuits)
 *   - QUBIT_CAP <= 128 per circuit, zero Z_POW instructions, ALLOWED_INSTRUCTIONS only
 *   - Deterministic HMR phase-repair check (pp[cb] == 0 across all 2^#HMR branches)
 *   - Forward pass k = 0..K-1: checks selection unchanged, workspace clean, phase == 0,
 *     reads recovered `(num_vectors, num_angles)` integer table, enforces 0 padding
 *   - Reverse pass k = K-1..0: checks selection unchanged, workspace clean, phase == 0,
 *     and all `word_j` registers restored to |0> after k = 0 reverse pass
 *   - Outputs exact `Q_max`, `J`, `brot`, `toffolis_per_pass`, `toffolis_roundtrip`,
 *     optional `--dump-words <int64.bin>` and `--json <report.json>`.
 */

#include "platform_compat.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifdef _OPENMP
  #include <omp.h>
#endif

#define MAX_QUBITS 256
#define MAX_WORDS 64
#define MAX_CIRCUITS 128
#define MAX_QUBIT_OR_BIT_ID ((1LL << 30) / 1536LL)
#define MAX_COND_STACK 64
#define DFTHC_QUBIT_CAP 128

static inline int jtech_popcnt64(uint64_t x) {
    return jtech_popcnt32((uint32_t)x) + jtech_popcnt32((uint32_t)(x >> 32));
}

typedef enum {
    OP_X = 0, OP_CX, OP_CCX,
    OP_Z, OP_CZ, OP_CCZ,
    OP_Z_POW, OP_NEG,
    OP_SWAP, OP_CSWAP,
    OP_R, OP_HMR,
    OP_BIT_INVERT, OP_BIT_STORE0, OP_BIT_STORE1,
    OP_PUSH_COND, OP_POP_COND
} KmOpcode;

typedef struct {
    KmOpcode kind;
    int32_t q0, q1, q2;
    int32_t cb;
} KmOp;

typedef struct {
    int exists;
    char name[64];
    int len;
    int qubits[64];
} RegDef;

typedef struct {
    KmOp *ops;
    size_t n_ops, cap_ops;
    int num_qubits, num_cbits;
    int max_q_id, max_b_id;
    int toffolis, n_hmr, n_zpow;
    int n_inline_if, n_push_pop, n_unknown_ops;
    char first_unknown_op[64];

    RegDef regs[MAX_WORDS + 16];
    int n_regs;
    int sel_reg_idx;
    int word_reg_idx[MAX_WORDS];
    int J;
    int brot;
} AngleCircuit;

static void strip_eol(char *s) {
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == '\n' || s[n - 1] == '\r' || s[n - 1] == ' ' || s[n - 1] == '\t')) {
        s[--n] = '\0';
    }
}

static int parse_pref_int(const char *tok, char c0, char c1, int *out) {
    if (!tok || (tok[0] != c0 && tok[0] != c1)) return 0;
    char *endp = NULL;
    long v = strtol(tok + 1, &endp, 10);
    if (endp == tok + 1 || *endp != '\0' || v < 0) return 0;
    *out = (int)v;
    return 1;
}

static void push_op(AngleCircuit *c, KmOp op) {
    if (c->n_ops == c->cap_ops) {
        c->cap_ops = c->cap_ops ? c->cap_ops * 2 : 4096;
        c->ops = (KmOp *)realloc(c->ops, c->cap_ops * sizeof(KmOp));
        if (!c->ops) { fprintf(stderr, "OOM\n"); exit(2); }
    }
    c->ops[c->n_ops++] = op;
}

static void track_q(AngleCircuit *c, int q) {
    if (q > c->max_q_id) c->max_q_id = q;
    if (q + 1 > c->num_qubits) c->num_qubits = q + 1;
}

static void track_b(AngleCircuit *c, int b) {
    if (b > c->max_b_id) c->max_b_id = b;
    if (b + 1 > c->num_cbits) c->num_cbits = b + 1;
}

static int load_angle_kmx(const char *path, AngleCircuit *c) {
    memset(c, 0, sizeof(*c));
    c->max_q_id = -1;
    c->max_b_id = -1;
    c->sel_reg_idx = -1;
    for (int i = 0; i < MAX_WORDS; i++) c->word_reg_idx[i] = -1;

    FILE *fp = fopen(path, "rb");
    if (!fp) { perror(path); return 1; }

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
            if (ntok >= 3 && parse_pref_int(toks[1], 'r', 'R', &ridx) && ridx < MAX_WORDS + 16) {
                c->regs[ridx].exists = 1;
                snprintf(c->regs[ridx].name, sizeof(c->regs[ridx].name), "%s", toks[2]);
                if (ridx + 1 > c->n_regs) c->n_regs = ridx + 1;
                if (strcmp(toks[2], "selection") == 0) {
                    c->sel_reg_idx = ridx;
                } else if (strncmp(toks[2], "word_", 5) == 0) {
                    char *ep = NULL;
                    long wj = strtol(toks[2] + 5, &ep, 10);
                    if (ep != toks[2] + 5 && *ep == '\0' && wj >= 0 && wj < MAX_WORDS) {
                        c->word_reg_idx[wj] = ridx;
                        if ((int)wj + 1 > c->J) c->J = (int)wj + 1;
                    }
                }
            } else {
                c->n_unknown_ops++;
            }
            continue;
        }
        if (strcmp(opname, "APPEND_TO_REGISTER") == 0) {
            int q = -1, ridx = -1;
            if (ntok >= 3 && parse_pref_int(toks[1], 'q', 'Q', &q) && parse_pref_int(toks[2], 'r', 'R', &ridx)) {
                track_q(c, q);
                if (ridx < MAX_WORDS + 16 && c->regs[ridx].exists && c->regs[ridx].len < 64) {
                    c->regs[ridx].qubits[c->regs[ridx].len++] = q;
                }
            } else {
                c->n_unknown_ops++;
            }
            continue;
        }
        if (strcmp(opname, "INFO_TAG") == 0 || strcmp(opname, "DEBUG_PRINT") == 0) continue;

        int inline_cb = -1;
        if (ntok >= 3 && strcmp(toks[ntok - 2], "if") == 0) {
            if (!parse_pref_int(toks[ntok - 1], 'b', 'B', &inline_cb)) {
                fclose(fp); return 2;
            }
            track_b(c, inline_cb);
            c->n_inline_if++;
            ntok -= 2;
        }

        KmOp op;
        memset(&op, 0, sizeof(op));
        op.cb = inline_cb;

        if (strcmp(opname, "X") == 0 && ntok == 2 && parse_pref_int(toks[1], 'q', 'Q', &op.q0)) {
            op.kind = OP_X; track_q(c, op.q0);
        } else if (strcmp(opname, "CX") == 0 && ntok == 3 && parse_pref_int(toks[1], 'q', 'Q', &op.q0) && parse_pref_int(toks[2], 'q', 'Q', &op.q1)) {
            op.kind = OP_CX; track_q(c, op.q0); track_q(c, op.q1);
        } else if (strcmp(opname, "CCX") == 0 && ntok == 4 && parse_pref_int(toks[1], 'q', 'Q', &op.q0) && parse_pref_int(toks[2], 'q', 'Q', &op.q1) && parse_pref_int(toks[3], 'q', 'Q', &op.q2)) {
            op.kind = OP_CCX; track_q(c, op.q0); track_q(c, op.q1); track_q(c, op.q2); c->toffolis++;
        } else if (strcmp(opname, "Z") == 0 && ntok == 2 && parse_pref_int(toks[1], 'q', 'Q', &op.q0)) {
            op.kind = OP_Z; track_q(c, op.q0);
        } else if (strcmp(opname, "CZ") == 0 && ntok == 3 && parse_pref_int(toks[1], 'q', 'Q', &op.q0) && parse_pref_int(toks[2], 'q', 'Q', &op.q1)) {
            op.kind = OP_CZ; track_q(c, op.q0); track_q(c, op.q1);
        } else if (strcmp(opname, "CCZ") == 0 && ntok == 4 && parse_pref_int(toks[1], 'q', 'Q', &op.q0) && parse_pref_int(toks[2], 'q', 'Q', &op.q1) && parse_pref_int(toks[3], 'q', 'Q', &op.q2)) {
            op.kind = OP_CCZ; track_q(c, op.q0); track_q(c, op.q1); track_q(c, op.q2); c->toffolis++;
        } else if (strcmp(opname, "Z_POW") == 0 && ntok >= 3 && parse_pref_int(toks[1], 'q', 'Q', &op.q0)) {
            op.kind = OP_Z_POW; track_q(c, op.q0); c->n_zpow++;
        } else if (strcmp(opname, "NEG") == 0 && ntok == 1) {
            op.kind = OP_NEG;
        } else if (strcmp(opname, "SWAP") == 0 && ntok == 3 && parse_pref_int(toks[1], 'q', 'Q', &op.q0) && parse_pref_int(toks[2], 'q', 'Q', &op.q1)) {
            op.kind = OP_SWAP; track_q(c, op.q0); track_q(c, op.q1);
        } else if (strcmp(opname, "CSWAP") == 0 && ntok == 4 && parse_pref_int(toks[1], 'q', 'Q', &op.q0) && parse_pref_int(toks[2], 'q', 'Q', &op.q1) && parse_pref_int(toks[3], 'q', 'Q', &op.q2)) {
            op.kind = OP_CSWAP; track_q(c, op.q0); track_q(c, op.q1); track_q(c, op.q2); c->toffolis++;
        } else if (strcmp(opname, "R") == 0 && ntok == 2 && parse_pref_int(toks[1], 'q', 'Q', &op.q0)) {
            op.kind = OP_R; track_q(c, op.q0);
        } else if (strcmp(opname, "HMR") == 0 && ntok == 3 && parse_pref_int(toks[1], 'q', 'Q', &op.q0) && parse_pref_int(toks[2], 'b', 'B', &op.cb)) {
            op.kind = OP_HMR; track_q(c, op.q0); track_b(c, op.cb); c->n_hmr++;
        } else if (strcmp(opname, "BIT_INVERT") == 0 && ntok == 2 && parse_pref_int(toks[1], 'b', 'B', &op.cb)) {
            op.kind = OP_BIT_INVERT; track_b(c, op.cb);
        } else if (strcmp(opname, "BIT_STORE0") == 0 && ntok == 2 && parse_pref_int(toks[1], 'b', 'B', &op.cb)) {
            op.kind = OP_BIT_STORE0; track_b(c, op.cb);
        } else if (strcmp(opname, "BIT_STORE1") == 0 && ntok == 2 && parse_pref_int(toks[1], 'b', 'B', &op.cb)) {
            op.kind = OP_BIT_STORE1; track_b(c, op.cb);
        } else if (strcmp(opname, "PUSH_CONDITION") == 0 && ntok == 2 && parse_pref_int(toks[1], 'b', 'B', &op.cb)) {
            op.kind = OP_PUSH_COND; track_b(c, op.cb); c->n_push_pop++;
        } else if (strcmp(opname, "POP_CONDITION") == 0 && ntok == 1) {
            op.kind = OP_POP_COND; c->n_push_pop++;
        } else {
            if (c->n_unknown_ops == 0) snprintf(c->first_unknown_op, sizeof(c->first_unknown_op), "%s", opname);
            c->n_unknown_ops++;
            continue;
        }
        if (c->num_qubits > MAX_QUBITS) {
            fprintf(stderr, "Circuit %s exceeds MAX_QUBITS=%d\n", path, MAX_QUBITS);
            fclose(fp); return 2;
        }
        push_op(c, op);
    }
    fclose(fp);

    if (c->J > 0 && c->word_reg_idx[0] >= 0) {
        c->brot = c->regs[c->word_reg_idx[0]].len;
    }
    return 0;
}

static void exec_circuit(
    const AngleCircuit *c,
    uint64_t active_mask,
    uint64_t *state,
    uint64_t *phase_odd,
    uint64_t *pp,
    uint64_t *cdet_val,
    uint8_t *ba,
    uint8_t *bdet,
    int cb_alloc,
    uint64_t *hmr_reuse_bad,
    uint64_t *cnd_nondiag_bad
) {
    int cond_cb[MAX_COND_STACK];
    int cond_sp = 0;
    memset(pp, 0, (size_t)cb_alloc * sizeof(uint64_t));
    memset(cdet_val, 0, (size_t)cb_alloc * sizeof(uint64_t));
    memset(ba, 0, (size_t)cb_alloc * sizeof(uint8_t));
    memset(bdet, 0, (size_t)cb_alloc * sizeof(uint8_t));

    for (size_t k = 0; k < c->n_ops; k++) {
        const KmOp *op = &c->ops[k];
        if (op->kind == OP_PUSH_COND) {
            if (cond_sp < MAX_COND_STACK) cond_cb[cond_sp++] = op->cb;
            continue;
        }
        if (op->kind == OP_POP_COND) {
            if (cond_sp > 0) cond_sp--;
            continue;
        }
        int eff_cb = op->cb;
        if (eff_cb < 0 && cond_sp == 1) eff_cb = cond_cb[0];

        if (eff_cb >= 0 && op->kind != OP_HMR &&
            op->kind != OP_BIT_INVERT && op->kind != OP_BIT_STORE0 && op->kind != OP_BIT_STORE1) {
            if (ba[eff_cb]) {
                if (op->kind == OP_Z) pp[eff_cb] ^= state[op->q0];
                else if (op->kind == OP_CZ) pp[eff_cb] ^= (state[op->q0] & state[op->q1]);
                else if (op->kind == OP_CCZ) pp[eff_cb] ^= (state[op->q0] & state[op->q1] & state[op->q2]);
                else if (op->kind == OP_NEG) pp[eff_cb] ^= active_mask;
                else *cnd_nondiag_bad |= active_mask;
                continue;
            } else if (bdet[eff_cb]) {
                uint64_t cm = cdet_val[eff_cb] & active_mask;
                if (!cm) continue;
                switch (op->kind) {
                    case OP_X: state[op->q0] ^= cm; break;
                    case OP_CX: state[op->q1] ^= (state[op->q0] & cm); break;
                    case OP_CCX: state[op->q2] ^= (state[op->q0] & state[op->q1] & cm); break;
                    case OP_SWAP: {
                        uint64_t d = (state[op->q0] ^ state[op->q1]) & cm;
                        state[op->q0] ^= d; state[op->q1] ^= d; break;
                    }
                    case OP_CSWAP: {
                        uint64_t d = (state[op->q1] ^ state[op->q2]) & state[op->q0] & cm;
                        state[op->q1] ^= d; state[op->q2] ^= d; break;
                    }
                    case OP_Z: *phase_odd ^= (state[op->q0] & cm); break;
                    case OP_CZ: *phase_odd ^= (state[op->q0] & state[op->q1] & cm); break;
                    case OP_CCZ: *phase_odd ^= (state[op->q0] & state[op->q1] & state[op->q2] & cm); break;
                    case OP_NEG: *phase_odd ^= cm; break;
                    case OP_R: state[op->q0] &= ~cm; break;
                    default: break;
                }
                continue;
            } else {
                continue;
            }
        }

        switch (op->kind) {
            case OP_X: state[op->q0] ^= active_mask; break;
            case OP_CX: state[op->q1] ^= state[op->q0]; break;
            case OP_CCX: state[op->q2] ^= (state[op->q0] & state[op->q1]); break;
            case OP_SWAP: {
                uint64_t a = state[op->q0]; state[op->q0] = state[op->q1]; state[op->q1] = a; break;
            }
            case OP_CSWAP: {
                uint64_t d = (state[op->q1] ^ state[op->q2]) & state[op->q0];
                state[op->q1] ^= d; state[op->q2] ^= d; break;
            }
            case OP_Z: *phase_odd ^= (state[op->q0] & active_mask); break;
            case OP_CZ: *phase_odd ^= (state[op->q0] & state[op->q1] & active_mask); break;
            case OP_CCZ: *phase_odd ^= (state[op->q0] & state[op->q1] & state[op->q2] & active_mask); break;
            case OP_NEG: *phase_odd ^= active_mask; break;
            case OP_R: state[op->q0] = 0ULL; break;
            case OP_HMR: {
                int cb = op->cb;
                if (ba[cb]) *hmr_reuse_bad |= pp[cb];
                pp[cb] = state[op->q0];
                ba[cb] = 1; bdet[cb] = 0;
                state[op->q0] = 0ULL;
                break;
            }
            case OP_BIT_STORE0: ba[op->cb] = 0; bdet[op->cb] = 1; cdet_val[op->cb] = 0ULL; break;
            case OP_BIT_STORE1: ba[op->cb] = 0; bdet[op->cb] = 1; cdet_val[op->cb] = active_mask; break;
            case OP_BIT_INVERT:
                if (!ba[op->cb]) {
                    if (!bdet[op->cb]) cdet_val[op->cb] = 0ULL;
                    bdet[op->cb] = 1; cdet_val[op->cb] ^= active_mask;
                }
                break;
            default: break;
        }
    }
    for (int cb = 0; cb < c->num_cbits; cb++) {
        if (ba[cb]) *hmr_reuse_bad |= pp[cb];
    }
}

static int ceil_log2(int n) {
    int b = 0;
    int v = n - 1;
    while (v > 0) { b++; v >>= 1; }
    return b;
}

static int file_exists(const char *p) {
    struct stat st;
    return stat(p, &st) == 0 && (st.st_mode & S_IFREG);
}

static int dir_exists(const char *p) {
    struct stat st;
    return stat(p, &st) == 0 && (st.st_mode & S_IFDIR);
}

static void write_json_escaped(FILE *jf, const char *s) {
    fputc('"', jf);
    for (; *s; s++) {
        if (*s == '\\' || *s == '"') fputc('\\', jf);
        fputc(*s, jf);
    }
    fputc('"', jf);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <dir|kmx0> [kmx1 ...] [--num-vectors A] [--num-angles 75] [--threads T] [--dump-words out.bin] [--json out.json]\n", argv[0]);
        return 1;
    }

    char path_buf[MAX_CIRCUITS][512];
    int K = 0;
    int num_vectors = -1;
    int num_angles = 75;
    int req_threads = 0;
    const char *dump_path = NULL;
    const char *json_path = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--num-vectors") == 0 && i + 1 < argc) {
            num_vectors = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--num-angles") == 0 && i + 1 < argc) {
            num_angles = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            req_threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--dump-words") == 0 && i + 1 < argc) {
            dump_path = argv[++i];
        } else if (strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
            json_path = argv[++i];
        } else if (argv[i][0] == '-') {
            fprintf(stderr, "Unknown flag: %s\n", argv[i]);
            return 1;
        } else {
            if (K == 0 && dir_exists(argv[i])) {
                for (int idx = 0; idx < MAX_CIRCUITS; idx++) {
                    snprintf(path_buf[idx], sizeof(path_buf[idx]), "%s/angle_k_%d.kmx", argv[i], idx);
                    if (!file_exists(path_buf[idx])) { K = idx; break; }
                    K = idx + 1;
                }
            } else {
                if (K >= MAX_CIRCUITS) { fprintf(stderr, "Too many circuits\n"); return 2; }
                snprintf(path_buf[K++], sizeof(path_buf[K]), "%s", argv[i]);
            }
        }
    }

    if (K <= 0) { fprintf(stderr, "No angle_k_*.kmx circuits found\n"); return 1; }
#ifdef _OPENMP
    if (req_threads > 0) omp_set_num_threads(req_threads);
#else
    (void)req_threads;
#endif

    double t0 = jtech_now_sec();
    AngleCircuit *circs = (AngleCircuit *)calloc((size_t)K, sizeof(AngleCircuit));
    if (!circs) return 2;

    int q_max = 0, max_cb = 1, toff_pass = 0;
    long long largest_id = -1;
    int contract_ok = 1;
    char contract_err[256] = "";

    for (int k = 0; k < K; k++) {
        if (load_angle_kmx(path_buf[k], &circs[k]) != 0) return 2;
        if (circs[k].num_qubits > q_max) q_max = circs[k].num_qubits;
        if (circs[k].num_cbits > max_cb) max_cb = circs[k].num_cbits;
        if (circs[k].max_q_id > largest_id) largest_id = circs[k].max_q_id;
        if (circs[k].max_b_id > largest_id) largest_id = circs[k].max_b_id;
        toff_pass += circs[k].toffolis;
        if (circs[k].n_unknown_ops > 0) {
            contract_ok = 0;
            snprintf(contract_err, sizeof(contract_err), "ANGLE_%d unknown op %s", k, circs[k].first_unknown_op);
        }
        if (circs[k].n_zpow > 0) {
            contract_ok = 0;
            snprintf(contract_err, sizeof(contract_err), "ANGLE_%d has %d forbidden Z_POW ops", k, circs[k].n_zpow);
        }
        if (circs[k].num_qubits > DFTHC_QUBIT_CAP) {
            contract_ok = 0;
            snprintf(contract_err, sizeof(contract_err), "ANGLE_%d Q=%d > QUBIT_CAP=%d", k, circs[k].num_qubits, DFTHC_QUBIT_CAP);
        }
    }

    int J = circs[0].J;
    int brot = circs[0].brot;
    int n_sel = (circs[0].sel_reg_idx >= 0) ? circs[0].regs[circs[0].sel_reg_idx].len : 0;
    if (circs[0].sel_reg_idx < 0 || n_sel <= 0 || J <= 0 || brot <= 0) {
        contract_ok = 0;
        snprintf(contract_err, sizeof(contract_err), "Missing selection/word registers");
    }
    if (contract_ok && ceil((double)num_angles / (double)J) != K) {
        contract_ok = 0;
        snprintf(contract_err, sizeof(contract_err), "K=%d != ceil(%d / %d)", K, num_angles, J);
    }
    if (num_vectors <= 0) num_vectors = (1 << n_sel);
    if (contract_ok && ceil_log2(num_vectors) != n_sel) {
        contract_ok = 0;
        snprintf(contract_err, sizeof(contract_err), "n_sel=%d != ceil_log2(%d)", n_sel, num_vectors);
    }

    int sel_q[64];
    int word_q[MAX_WORDS][64];
    uint8_t is_public[MAX_QUBITS];
    memset(is_public, 0, sizeof(is_public));
    if (contract_ok) {
        for (int b = 0; b < n_sel; b++) {
            sel_q[b] = circs[0].regs[circs[0].sel_reg_idx].qubits[b];
            if (is_public[sel_q[b]]) { contract_ok = 0; snprintf(contract_err, sizeof(contract_err), "overlapping public qubits"); }
            is_public[sel_q[b]] = 1;
        }
        for (int j = 0; j < J; j++) {
            int ridx = circs[0].word_reg_idx[j];
            if (ridx < 0 || circs[0].regs[ridx].len != brot) {
                contract_ok = 0; snprintf(contract_err, sizeof(contract_err), "bad word_%d register", j); break;
            }
            for (int b = 0; b < brot; b++) {
                word_q[j][b] = circs[0].regs[ridx].qubits[b];
                if (is_public[word_q[j][b]]) { contract_ok = 0; snprintf(contract_err, sizeof(contract_err), "overlapping word_%d qubits", j); }
                is_public[word_q[j][b]] = 1;
            }
        }
        for (int k = 1; k < K && contract_ok; k++) {
            if (circs[k].J != J || circs[k].sel_reg_idx < 0 || circs[k].regs[circs[k].sel_reg_idx].len != n_sel) {
                contract_ok = 0; snprintf(contract_err, sizeof(contract_err), "ANGLE_%d register schema mismatch", k); break;
            }
            for (int b = 0; b < n_sel; b++) {
                if (circs[k].regs[circs[k].sel_reg_idx].qubits[b] != sel_q[b]) {
                    contract_ok = 0; snprintf(contract_err, sizeof(contract_err), "ANGLE_%d selection mismatch", k); break;
                }
            }
            for (int j = 0; j < J && contract_ok; j++) {
                int ridx = circs[k].word_reg_idx[j];
                if (ridx < 0 || circs[k].regs[ridx].len != brot) {
                    contract_ok = 0; snprintf(contract_err, sizeof(contract_err), "ANGLE_%d word_%d mismatch", k, j); break;
                }
                for (int b = 0; b < brot; b++) {
                    if (circs[k].regs[ridx].qubits[b] != word_q[j][b]) {
                        contract_ok = 0; snprintf(contract_err, sizeof(contract_err), "ANGLE_%d word_%d qubit mismatch", k, j); break;
                    }
                }
            }
        }
    }

    if (!contract_ok || largest_id >= MAX_QUBIT_OR_BIT_ID) {
        fprintf(stderr, "DFTHCSOS_CONTRACT_FAIL: %s\n", contract_err[0] ? contract_err : "id bound");
        for (int k = 0; k < K; k++) free(circs[k].ops);
        free(circs);
        return 42;
    }

    int64_t *words_out = (int64_t *)calloc((size_t)num_vectors * (size_t)num_angles, sizeof(int64_t));
    long long n_chunks = ((long long)num_vectors + 63LL) / 64LL;
    long long sel_errs = 0, work_errs = 0, hmr_errs = 0, cnd_errs = 0, pad_errs = 0, rev_word_errs = 0, phase_errs = 0;
    int used_threads = 1;

    #pragma omp parallel reduction(+:sel_errs,work_errs,hmr_errs,cnd_errs,pad_errs,rev_word_errs,phase_errs)
    {
        #ifdef _OPENMP
        #pragma omp single
        used_threads = omp_get_num_threads();
        #endif

        uint64_t state[MAX_QUBITS];
        uint64_t *pp = (uint64_t *)calloc((size_t)max_cb, sizeof(uint64_t));
        uint64_t *cdet = (uint64_t *)calloc((size_t)max_cb, sizeof(uint64_t));
        uint8_t *ba = (uint8_t *)calloc((size_t)max_cb, sizeof(uint8_t));
        uint8_t *bdet = (uint8_t *)calloc((size_t)max_cb, sizeof(uint8_t));

        #pragma omp for schedule(dynamic, 4)
        for (long long chunk = 0; chunk < n_chunks; chunk++) {
            int a_base = (int)(chunk * 64LL);
            int n_lanes = 64;
            if (a_base + 64 > num_vectors) n_lanes = num_vectors - a_base;
            uint64_t active_mask = (n_lanes == 64) ? ~0ULL : ((1ULL << n_lanes) - 1ULL);

            memset(state, 0, (size_t)q_max * sizeof(uint64_t));
            for (int l = 0; l < n_lanes; l++) {
                int aval = a_base + l;
                uint64_t bit = 1ULL << l;
                for (int b = 0; b < n_sel; b++) {
                    if ((aval >> b) & 1) state[sel_q[b]] |= bit;
                }
            }
            uint64_t phase_odd = 0ULL;

            /* Forward traversal: k = 0 .. K-1 */
            for (int k = 0; k < K; k++) {
                uint64_t hb = 0ULL, cb_bad = 0ULL;
                exec_circuit(&circs[k], active_mask, state, &phase_odd, pp, cdet, ba, bdet, max_cb, &hb, &cb_bad);
                if (hb & active_mask) hmr_errs += jtech_popcnt64(hb & active_mask);
                if (cb_bad & active_mask) cnd_errs += jtech_popcnt64(cb_bad & active_mask);
                if (phase_odd & active_mask) phase_errs += jtech_popcnt64(phase_odd & active_mask);

                for (int q = 0; q < circs[k].num_qubits; q++) {
                    if (!is_public[q] && (state[q] & active_mask)) {
                        work_errs += jtech_popcnt64(state[q] & active_mask);
                        break;
                    }
                }
                for (int l = 0; l < n_lanes; l++) {
                    int aval = a_base + l;
                    uint64_t bit = 1ULL << l;
                    int sel_out = 0;
                    for (int b = 0; b < n_sel; b++) if (state[sel_q[b]] & bit) sel_out |= (1 << b);
                    if (sel_out != aval) sel_errs++;

                    for (int j = 0; j < J; j++) {
                        int64_t wval = 0;
                        for (int b = 0; b < brot; b++) {
                            if (state[word_q[j][b]] & bit) wval |= (1LL << b);
                        }
                        int ang_idx = k * J + j;
                        if (ang_idx < num_angles) {
                            words_out[(size_t)aval * (size_t)num_angles + (size_t)ang_idx] = wval;
                        } else if (wval != 0) {
                            pad_errs++;
                        }
                    }
                }
            }

            /* Reverse traversal: k = K-1 .. 0 */
            for (int k = K - 1; k >= 0; k--) {
                uint64_t hb = 0ULL, cb_bad = 0ULL;
                exec_circuit(&circs[k], active_mask, state, &phase_odd, pp, cdet, ba, bdet, max_cb, &hb, &cb_bad);
                if (hb & active_mask) hmr_errs += jtech_popcnt64(hb & active_mask);
                if (cb_bad & active_mask) cnd_errs += jtech_popcnt64(cb_bad & active_mask);
                if (phase_odd & active_mask) phase_errs += jtech_popcnt64(phase_odd & active_mask);

                for (int q = 0; q < circs[k].num_qubits; q++) {
                    if (!is_public[q] && (state[q] & active_mask)) {
                        work_errs += jtech_popcnt64(state[q] & active_mask);
                        break;
                    }
                }
                for (int l = 0; l < n_lanes; l++) {
                    int aval = a_base + l;
                    uint64_t bit = 1ULL << l;
                    int sel_out = 0;
                    for (int b = 0; b < n_sel; b++) if (state[sel_q[b]] & bit) sel_out |= (1 << b);
                    if (sel_out != aval) sel_errs++;
                }
            }

            for (int j = 0; j < J; j++) {
                for (int b = 0; b < brot; b++) {
                    if (state[word_q[j][b]] & active_mask) {
                        rev_word_errs += jtech_popcnt64(state[word_q[j][b]] & active_mask);
                    }
                }
            }
        }
        free(pp); free(cdet); free(ba); free(bdet);
    }

    if (dump_path) {
        FILE *df = fopen(dump_path, "wb");
        if (df) {
            fwrite(words_out, sizeof(int64_t), (size_t)num_vectors * (size_t)num_angles, df);
            fclose(df);
        }
    }

    long long total_errs = sel_errs + work_errs + hmr_errs + cnd_errs + pad_errs + rev_word_errs + phase_errs;
    int passed = (total_errs == 0);
    int angles_temp = q_max - n_sel - J * brot;
    double elapsed_sec = jtech_now_sec() - t0;

    printf("DFTHCSOS_VERIFY: K=%d A=%d threads=%d passed=%s Q_max=%d/%d n_sel=%d J=%d brot=%d "
           "angles_temp=%d toff_pass=%d toff_roundtrip=%d errs=%lld "
           "(sel=%lld work=%lld hmr=%lld cnd=%lld pad=%lld rev_word=%lld phase=%lld) elapsed=%.3fs\n",
           K, num_vectors, used_threads, passed ? "PASS" : "FAIL",
           q_max, DFTHC_QUBIT_CAP, n_sel, J, brot, angles_temp,
           toff_pass, 2 * toff_pass, total_errs,
           sel_errs, work_errs, hmr_errs, cnd_errs, pad_errs, rev_word_errs, phase_errs,
           elapsed_sec);

    if (json_path) {
        FILE *jf = fopen(json_path, "wb");
        if (jf) {
            fprintf(jf,
                    "{\n"
                    "  \"passed\": %s,\n"
                    "  \"K\": %d,\n"
                    "  \"num_vectors\": %d,\n"
                    "  \"num_angles\": %d,\n"
                    "  \"Q_max\": %d,\n"
                    "  \"qubit_cap\": %d,\n"
                    "  \"n_sel\": %d,\n"
                    "  \"J\": %d,\n"
                    "  \"brot\": %d,\n"
                    "  \"angles_temp\": %d,\n"
                    "  \"toffolis_per_pass\": %d,\n"
                    "  \"toffolis_roundtrip\": %d,\n"
                    "  \"total_errs\": %lld,\n"
                    "  \"sel_errs\": %lld,\n"
                    "  \"work_errs\": %lld,\n"
                    "  \"hmr_errs\": %lld,\n"
                    "  \"cnd_errs\": %lld,\n"
                    "  \"pad_errs\": %lld,\n"
                    "  \"rev_word_errs\": %lld,\n"
                    "  \"phase_errs\": %lld,\n"
                    "  \"first_file\": ",
                    passed ? "true" : "false", K, num_vectors, num_angles,
                    q_max, DFTHC_QUBIT_CAP, n_sel, J, brot, angles_temp,
                    toff_pass, 2 * toff_pass, total_errs,
                    sel_errs, work_errs, hmr_errs, cnd_errs, pad_errs, rev_word_errs, phase_errs);
            write_json_escaped(jf, path_buf[0]);
            fprintf(jf, ",\n  \"elapsed_sec\": %.4f\n}\n", elapsed_sec);
            fclose(jf);
        }
    }

    free(words_out);
    for (int k = 0; k < K; k++) free(circs[k].ops);
    free(circs);
    return passed ? 0 : 42;
}
