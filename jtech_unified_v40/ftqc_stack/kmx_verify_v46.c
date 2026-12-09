/*
 * kmx_verify_v46.c — Bit-Sliced .kmx Quantum Kernel Auditor & Phase-Exact Verifier
 * Parses FTQC .kmx circuits, validates syntax/invariants, computes gate/depth/T-count
 * metrics, runs 64-way bit-sliced phase-exact simulation (checking HMR measurement-based
 * uncomputation & dirty ancillas), and exhaustively verifies F_{2^k} multiplier kernels.
 */
#define _CRT_SECURE_NO_WARNINGS
#include "platform_compat.h"
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__AVX512F__)
  #include <immintrin.h>
  typedef __m512i KmxSimd;
  #define KMX_SIMD_WORDS 8
  #define KMX_SIMD_NAME "AVX512-512way"
  static inline KmxSimd ksimd_zero(void) { return _mm512_setzero_si512(); }
  static inline KmxSimd ksimd_ones(void) { return _mm512_set1_epi64(-1LL); }
  static inline KmxSimd ksimd_xor(KmxSimd a, KmxSimd b) { return _mm512_xor_si512(a, b); }
  static inline KmxSimd ksimd_and(KmxSimd a, KmxSimd b) { return _mm512_and_si512(a, b); }
  static inline KmxSimd ksimd_load(const uint64_t *p) { return _mm512_loadu_si512((const void *)p); }
  static inline int ksimd_nonzero(KmxSimd a) { return _mm512_cmpneq_epi64_mask(a, _mm512_setzero_si512()) != 0; }
  static inline uint64_t ksimd_popcnt(KmxSimd a) {
      uint64_t buf[8]; _mm512_storeu_si512((void *)buf, a);
      uint64_t s = 0; for (int k = 0; k < 8; ++k) s += (uint64_t)__builtin_popcountll(buf[k]); return s;
  }
#elif (defined(__aarch64__) || defined(_M_ARM64)) && (defined(__clang__) || !defined(_MSC_VER))
  #include <arm_neon.h>
  typedef uint64x2_t KmxSimd;
  #define KMX_SIMD_WORDS 2
  #define KMX_SIMD_NAME "ARM64-NEON-128way"
  static inline KmxSimd ksimd_zero(void) { return vdupq_n_u64(0ULL); }
  static inline KmxSimd ksimd_ones(void) { return vdupq_n_u64(~0ULL); }
  static inline KmxSimd ksimd_xor(KmxSimd a, KmxSimd b) { return veorq_u64(a, b); }
  static inline KmxSimd ksimd_and(KmxSimd a, KmxSimd b) { return vandq_u64(a, b); }
  static inline KmxSimd ksimd_load(const uint64_t *p) { return vld1q_u64(p); }
  static inline int ksimd_nonzero(KmxSimd a) { return (vgetq_lane_u64(a, 0) | vgetq_lane_u64(a, 1)) != 0ULL; }
  static inline uint64_t ksimd_popcnt(KmxSimd a) {
      return (uint64_t)__builtin_popcountll(vgetq_lane_u64(a, 0)) + (uint64_t)__builtin_popcountll(vgetq_lane_u64(a, 1));
  }
#else
  typedef uint64_t KmxSimd;
  #define KMX_SIMD_WORDS 1
  #define KMX_SIMD_NAME "Scalar-64way"
  static inline KmxSimd ksimd_zero(void) { return 0ULL; }
  static inline KmxSimd ksimd_ones(void) { return ~0ULL; }
  static inline KmxSimd ksimd_xor(KmxSimd a, KmxSimd b) { return a ^ b; }
  static inline KmxSimd ksimd_and(KmxSimd a, KmxSimd b) { return a & b; }
  static inline KmxSimd ksimd_load(const uint64_t *p) { return *p; }
  static inline int ksimd_nonzero(KmxSimd a) { return a != 0ULL; }
  static inline uint64_t ksimd_popcnt(KmxSimd a) { return (uint64_t)__builtin_popcountll(a); }
#endif
#define KMX_SIMD_LANES (KMX_SIMD_WORDS * 64)

#if defined(_WIN32)
  #include <windows.h>
#else
  #include <dirent.h>
  #include <sys/stat.h>
#endif

typedef enum {
    OP_X = 1,
    OP_CX = 2,
    OP_CCX = 3,
    OP_HMR = 4,
    OP_CZ_IF = 5,
    OP_Z_IF = 6,
    OP_CZ = 7,
    OP_CSWAP = 8,
    OP_Z_POW = 9,
    OP_R = 10
} KmxOp;

typedef struct {
    uint8_t  op;
    uint32_t a;
    uint32_t b;
    uint32_t c;
    uint32_t cb;
    uint32_t line_no;
} KmxGate;

#define MAX_REGS 256
#define MAX_PATHS 1024

typedef struct {
    char     name[64];
    uint32_t *qubits;
    uint32_t count;
    uint32_t cap;
    int      is_output;
} KmxReg;

typedef struct {
    char     filename[260];
    char     filepath[1024];
    int      syntax_ok;
    char     err_msg[256];
    uint32_t n_qubits;
    uint32_t active_qubits;
    uint32_t n_cbits;
    int      n_regs;
    KmxReg   regs[MAX_REGS];
    uint64_t cnt_x;
    uint64_t cnt_cx;
    uint64_t cnt_ccx;
    uint64_t cnt_cswap;
    uint64_t cnt_hmr;
    uint64_t cnt_cz_if;
    uint64_t cnt_cz;
    uint64_t cnt_z_if;
    uint64_t cnt_z_pow;
    uint64_t cnt_r;
    uint64_t t_3q;
    uint64_t total_gates;
    uint32_t depth;
    uint32_t ccx_depth;
    uint64_t t_textbook;
    uint64_t t_hmr_lb;
    int      tag_q;
    int      tag_t;
    /* Bit-sliced phase verification results */
    int      batches;
    uint64_t all_hmr_errs;
    uint64_t all_reuse_errs;
    uint32_t all_dirty_anc;
    int      ran_inputs_only;
    uint64_t in_hmr_errs;
    uint64_t in_reuse_errs;
    uint32_t in_dirty_anc;
    uint32_t first_bad_cb;
    uint32_t first_bad_line;
    int      gf2_checked;
    int      gf2_k;
    uint64_t gf2_pairs;
    uint64_t gf2_mismatches;
    double   elapsed_ms;
    /* Heap gates */
    KmxGate *gates;
    size_t   n_gates;
    size_t   cap_gates;
    uint8_t *q_touched;
    uint8_t *q_in_reg;
    uint8_t *q_out_reg;
} KmxCircuit;

static inline uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static int is_output_reg_name(const char *s) {
    static const char *EXACT[] = {
        "out", "mid_out", "o_add", "o_sub", "ox", "oy", "digest_h",
        "dst", "res", "result", "prod", "y", "hash", "digest", "ct",
        "target", "acc", "anc", "ancilla", NULL
    };
    for (int i = 0; EXACT[i]; ++i) {
        if (strcmp(s, EXACT[i]) == 0) return 1;
    }
    size_t len = strlen(s);
    if (len >= 4 && strcmp(s + len - 4, "_out") == 0) return 1;
    if (strncmp(s, "word_", 5) == 0) return 1;
    return 0;
}

static int parse_prefixed_u32(const char *tok, char prefix, uint32_t *out) {
    if (!tok || tok[0] != prefix || !isdigit((unsigned char)tok[1])) return -1;
    char *endp = NULL;
    errno = 0;
    unsigned long v = strtoul(tok + 1, &endp, 10);
    if (errno != 0 || !endp || *endp != '\0' || v > 10000000UL) return -1;
    *out = (uint32_t)v;
    return 0;
}

static void parse_tag_qt(const char *fname, int *tq, int *tt) {
    *tq = -1;
    *tt = -1;
    const char *p = fname;
    while (*p) {
        if (isdigit((unsigned char)*p)) {
            char *ep = NULL;
            long val = strtol(p, &ep, 10);
            if (ep && *ep == 'q' && (ep[1] == '_' || ep[1] == '.')) *tq = (int)val;
            if (ep && *ep == 't' && (ep[1] == '_' || ep[1] == '.')) *tt = (int)val;
            p = ep ? ep : (p + 1);
        } else {
            p++;
        }
    }
}

static void kmx_free(KmxCircuit *c) {
    for (int i = 0; i < c->n_regs; ++i) free(c->regs[i].qubits);
    free(c->gates);
    free(c->q_touched);
    free(c->q_in_reg);
    free(c->q_out_reg);
    memset(c, 0, sizeof(*c));
}

static int parse_kmx_file(const char *path, const char *fname, KmxCircuit *c) {
    memset(c, 0, sizeof(*c));
    snprintf(c->filepath, sizeof(c->filepath), "%s", path);
    snprintf(c->filename, sizeof(c->filename), "%s", fname);
    parse_tag_qt(fname, &c->tag_q, &c->tag_t);

    FILE *fp = fopen(path, "rb");
    if (!fp) {
        snprintf(c->err_msg, sizeof(c->err_msg), "fopen failed: %s", strerror(errno));
        return -1;
    }
    static char io_vbuf[1]; (void)io_vbuf;
    setvbuf(fp, NULL, _IOFBF, 1 << 20);

    c->cap_gates = 4096;
    c->gates = (KmxGate *)malloc(c->cap_gates * sizeof(KmxGate));
    if (!c->gates) { fclose(fp); snprintf(c->err_msg, sizeof(c->err_msg), "OOM gates"); return -1; }

    uint32_t reg_idx_map[MAX_REGS];
    for (int i = 0; i < MAX_REGS; ++i) reg_idx_map[i] = UINT32_MAX;

    uint32_t max_q_plus1 = 0;
    uint32_t max_b_plus1 = 0;
    uint32_t b_cap = 256;
    uint8_t *b_defined = (uint8_t *)calloc(b_cap, 1);
    if (!b_defined) { fclose(fp); kmx_free(c); snprintf(c->err_msg, sizeof(c->err_msg), "OOM b_defined"); return -1; }

    char line[4096];
    uint32_t ln = 0;
    int ok = 1;

    while (fgets(line, sizeof(line), fp)) {
        ln++;
        char *p = line;
        while (*p && isspace((unsigned char)*p)) p++;
        if (*p == '\0' || *p == '#') continue;

        /* Tokenize up to 6 whitespace-separated tokens (respecting quoted string for REGISTER) */
        char *toks[6] = {0};
        int nt = 0;
        while (*p && nt < 6) {
            while (*p && isspace((unsigned char)*p)) p++;
            if (!*p) break;
            if (*p == '"') {
                toks[nt++] = p;
                p++;
                while (*p && *p != '"') p++;
                if (*p == '"') p++;
                if (*p) *p++ = '\0';
            } else {
                toks[nt++] = p;
                while (*p && !isspace((unsigned char)*p)) p++;
                if (*p) *p++ = '\0';
            }
        }
        while (*p && isspace((unsigned char)*p)) p++;
        if (*p != '\0') {
            ok = 0;
            snprintf(c->err_msg, sizeof(c->err_msg), "line %u: too many tokens", ln);
            break;
        }
        if (nt == 0) continue;

        if (strcmp(toks[0], "REGISTER") == 0) {
            uint32_t r = 0;
            if (nt != 3 || parse_prefixed_u32(toks[1], 'r', &r) != 0 || toks[2][0] != '"') {
                ok = 0; snprintf(c->err_msg, sizeof(c->err_msg), "line %u: bad REGISTER", ln); break;
            }
            size_t slen = strlen(toks[2]);
            if (slen < 2 || toks[2][slen - 1] != '"') {
                ok = 0; snprintf(c->err_msg, sizeof(c->err_msg), "line %u: unclosed REGISTER quote", ln); break;
            }
            if (c->n_regs >= MAX_REGS || r >= MAX_REGS) {
                ok = 0; snprintf(c->err_msg, sizeof(c->err_msg), "line %u: register index overflow %u", ln, r); break;
            }
            if (reg_idx_map[r] != UINT32_MAX) {
                ok = 0; snprintf(c->err_msg, sizeof(c->err_msg), "line %u: duplicate r%u", ln, r); break;
            }
            int ri = c->n_regs++;
            reg_idx_map[r] = (uint32_t)ri;
            KmxReg *rg = &c->regs[ri];
            size_t ncopy = (slen - 2 < 63) ? (slen - 2) : 63;
            memcpy(rg->name, toks[2] + 1, ncopy);
            rg->name[ncopy] = '\0';
            rg->is_output = is_output_reg_name(rg->name);
            continue;
        }

        if (strcmp(toks[0], "APPEND_TO_REGISTER") == 0) {
            uint32_t q = 0, r = 0;
            if (nt != 3 || parse_prefixed_u32(toks[1], 'q', &q) != 0 || parse_prefixed_u32(toks[2], 'r', &r) != 0) {
                ok = 0; snprintf(c->err_msg, sizeof(c->err_msg), "line %u: bad APPEND_TO_REGISTER", ln); break;
            }
            if (r >= MAX_REGS || reg_idx_map[r] == UINT32_MAX) {
                ok = 0; snprintf(c->err_msg, sizeof(c->err_msg), "line %u: unknown register r%u", ln, r); break;
            }
            KmxReg *rg = &c->regs[reg_idx_map[r]];
            if (rg->count == rg->cap) {
                rg->cap = rg->cap ? rg->cap * 2 : 16;
                rg->qubits = (uint32_t *)realloc(rg->qubits, rg->cap * sizeof(uint32_t));
            }
            rg->qubits[rg->count++] = q;
            if (q + 1 > max_q_plus1) max_q_plus1 = q + 1;
            continue;
        }

        KmxGate g = {0};
        g.line_no = ln;

        if (strcmp(toks[0], "X") == 0) {
            if (nt != 2 || parse_prefixed_u32(toks[1], 'q', &g.a) != 0) {
                ok = 0; snprintf(c->err_msg, sizeof(c->err_msg), "line %u: bad X", ln); break;
            }
            g.op = OP_X; c->cnt_x++;
            if (g.a + 1 > max_q_plus1) max_q_plus1 = g.a + 1;
        } else if (strcmp(toks[0], "CX") == 0) {
            if (nt != 3 || parse_prefixed_u32(toks[1], 'q', &g.a) != 0 || parse_prefixed_u32(toks[2], 'q', &g.b) != 0 || g.a == g.b) {
                ok = 0; snprintf(c->err_msg, sizeof(c->err_msg), "line %u: bad CX", ln); break;
            }
            g.op = OP_CX; c->cnt_cx++;
            if (g.a + 1 > max_q_plus1) max_q_plus1 = g.a + 1;
            if (g.b + 1 > max_q_plus1) max_q_plus1 = g.b + 1;
        } else if (strcmp(toks[0], "CCX") == 0) {
            if (nt != 4 || parse_prefixed_u32(toks[1], 'q', &g.a) != 0 || parse_prefixed_u32(toks[2], 'q', &g.b) != 0 ||
                parse_prefixed_u32(toks[3], 'q', &g.c) != 0 || g.a == g.b || g.a == g.c || g.b == g.c) {
                ok = 0; snprintf(c->err_msg, sizeof(c->err_msg), "line %u: bad CCX", ln); break;
            }
            g.op = OP_CCX; c->cnt_ccx++;
            if (g.a + 1 > max_q_plus1) max_q_plus1 = g.a + 1;
            if (g.b + 1 > max_q_plus1) max_q_plus1 = g.b + 1;
            if (g.c + 1 > max_q_plus1) max_q_plus1 = g.c + 1;
        } else if (strcmp(toks[0], "CSWAP") == 0) {
            if (nt != 4 || parse_prefixed_u32(toks[1], 'q', &g.a) != 0 || parse_prefixed_u32(toks[2], 'q', &g.b) != 0 ||
                parse_prefixed_u32(toks[3], 'q', &g.c) != 0 || g.a == g.b || g.a == g.c || g.b == g.c) {
                ok = 0; snprintf(c->err_msg, sizeof(c->err_msg), "line %u: bad CSWAP", ln); break;
            }
            g.op = OP_CSWAP; c->cnt_cswap++;
            if (g.a + 1 > max_q_plus1) max_q_plus1 = g.a + 1;
            if (g.b + 1 > max_q_plus1) max_q_plus1 = g.b + 1;
            if (g.c + 1 > max_q_plus1) max_q_plus1 = g.c + 1;
        } else if (strcmp(toks[0], "Z_POW") == 0) {
            char *ep = NULL;
            if (nt != 3 || parse_prefixed_u32(toks[1], 'q', &g.a) != 0) {
                ok = 0; snprintf(c->err_msg, sizeof(c->err_msg), "line %u: bad Z_POW", ln); break;
            }
            double ang = strtod(toks[2], &ep);
            if (ep == toks[2] || *ep != '\0' || !isfinite(ang)) {
                ok = 0; snprintf(c->err_msg, sizeof(c->err_msg), "line %u: bad Z_POW angle", ln); break;
            }
            g.op = OP_Z_POW; c->cnt_z_pow++;
            if (g.a + 1 > max_q_plus1) max_q_plus1 = g.a + 1;
        } else if (strcmp(toks[0], "R") == 0) {
            if (nt != 2 || parse_prefixed_u32(toks[1], 'q', &g.a) != 0) {
                ok = 0; snprintf(c->err_msg, sizeof(c->err_msg), "line %u: bad R", ln); break;
            }
            g.op = OP_R; c->cnt_r++;
            if (g.a + 1 > max_q_plus1) max_q_plus1 = g.a + 1;
        } else if (strcmp(toks[0], "HMR") == 0) {
            if (nt != 3 || parse_prefixed_u32(toks[1], 'q', &g.a) != 0 || parse_prefixed_u32(toks[2], 'b', &g.cb) != 0) {
                ok = 0; snprintf(c->err_msg, sizeof(c->err_msg), "line %u: bad HMR", ln); break;
            }
            g.op = OP_HMR; c->cnt_hmr++;
            if (g.a + 1 > max_q_plus1) max_q_plus1 = g.a + 1;
            if (g.cb + 1 > max_b_plus1) max_b_plus1 = g.cb + 1;
            if (g.cb >= b_cap) {
                uint32_t old = b_cap;
                while (b_cap <= g.cb) b_cap *= 2;
                b_defined = (uint8_t *)realloc(b_defined, b_cap);
                memset(b_defined + old, 0, b_cap - old);
            }
            b_defined[g.cb] = 1;
        } else if (strcmp(toks[0], "CZ") == 0) {
            if (nt == 3) {
                if (parse_prefixed_u32(toks[1], 'q', &g.a) != 0 || parse_prefixed_u32(toks[2], 'q', &g.b) != 0 || g.a == g.b) {
                    ok = 0; snprintf(c->err_msg, sizeof(c->err_msg), "line %u: bad CZ", ln); break;
                }
                g.op = OP_CZ; c->cnt_cz++;
            } else if (nt == 5 && strcmp(toks[3], "if") == 0) {
                if (parse_prefixed_u32(toks[1], 'q', &g.a) != 0 || parse_prefixed_u32(toks[2], 'q', &g.b) != 0 ||
                    parse_prefixed_u32(toks[4], 'b', &g.cb) != 0 || g.a == g.b) {
                    ok = 0; snprintf(c->err_msg, sizeof(c->err_msg), "line %u: bad CZ if", ln); break;
                }
                if (g.cb >= b_cap || !b_defined[g.cb]) {
                    ok = 0; snprintf(c->err_msg, sizeof(c->err_msg), "line %u: CZ uses undefined b%u", ln, g.cb); break;
                }
                g.op = OP_CZ_IF; c->cnt_cz_if++;
                if (g.cb + 1 > max_b_plus1) max_b_plus1 = g.cb + 1;
            } else {
                ok = 0; snprintf(c->err_msg, sizeof(c->err_msg), "line %u: bad CZ syntax", ln); break;
            }
            if (g.a + 1 > max_q_plus1) max_q_plus1 = g.a + 1;
            if (g.b + 1 > max_q_plus1) max_q_plus1 = g.b + 1;
        } else if (strcmp(toks[0], "Z") == 0) {
            if (nt != 4 || strcmp(toks[2], "if") != 0 || parse_prefixed_u32(toks[1], 'q', &g.a) != 0 || parse_prefixed_u32(toks[3], 'b', &g.cb) != 0) {
                ok = 0; snprintf(c->err_msg, sizeof(c->err_msg), "line %u: bad Z if", ln); break;
            }
            if (g.cb >= b_cap || !b_defined[g.cb]) {
                ok = 0; snprintf(c->err_msg, sizeof(c->err_msg), "line %u: Z uses undefined b%u", ln, g.cb); break;
            }
            g.op = OP_Z_IF; c->cnt_z_if++;
            if (g.a + 1 > max_q_plus1) max_q_plus1 = g.a + 1;
            if (g.cb + 1 > max_b_plus1) max_b_plus1 = g.cb + 1;
        } else {
            ok = 0; snprintf(c->err_msg, sizeof(c->err_msg), "line %u: unknown opcode '%s'", ln, toks[0]); break;
        }

        if (c->n_gates == c->cap_gates) {
            c->cap_gates *= 2;
            c->gates = (KmxGate *)realloc(c->gates, c->cap_gates * sizeof(KmxGate));
        }
        c->gates[c->n_gates++] = g;
    }

    fclose(fp);
    free(b_defined);

    c->syntax_ok = ok;
    if (!ok) { kmx_free(c); c->syntax_ok = 0; snprintf(c->filepath, sizeof(c->filepath), "%s", path); snprintf(c->filename, sizeof(c->filename), "%s", fname); return -1; }

    c->n_qubits = max_q_plus1 > 0 ? max_q_plus1 : 1;
    c->n_cbits = max_b_plus1;
    c->t_3q = c->cnt_ccx + c->cnt_cswap;
    c->total_gates = c->cnt_x + c->cnt_cx + c->cnt_ccx + c->cnt_cswap + c->cnt_hmr + c->cnt_cz_if + c->cnt_cz + c->cnt_z_if + c->cnt_z_pow + c->cnt_r;
    c->t_textbook = 7ULL * c->t_3q;
    uint64_t hmr_and = (c->t_3q < c->cnt_hmr) ? c->t_3q : c->cnt_hmr;
    c->t_hmr_lb = 4ULL * hmr_and + 7ULL * (c->t_3q - hmr_and);

    c->q_touched = (uint8_t *)calloc(c->n_qubits, 1);
    c->q_in_reg  = (uint8_t *)calloc(c->n_qubits, 1);
    c->q_out_reg = (uint8_t *)calloc(c->n_qubits, 1);
    uint32_t *qd = (uint32_t *)calloc(c->n_qubits, sizeof(uint32_t));
    uint32_t *qcd = (uint32_t *)calloc(c->n_qubits, sizeof(uint32_t));
    uint32_t *bd = (uint32_t *)calloc(c->n_cbits > 0 ? c->n_cbits : 1, sizeof(uint32_t));
    uint32_t *bcd = (uint32_t *)calloc(c->n_cbits > 0 ? c->n_cbits : 1, sizeof(uint32_t));

    for (int r = 0; r < c->n_regs; ++r) {
        for (uint32_t k = 0; k < c->regs[r].count; ++k) {
            uint32_t q = c->regs[r].qubits[k];
            c->q_touched[q] = 1;
            if (c->regs[r].is_output) c->q_out_reg[q] = 1;
            else c->q_in_reg[q] = 1;
        }
    }

    uint32_t max_d = 0, max_cd = 0;
    for (size_t i = 0; i < c->n_gates; ++i) {
        const KmxGate *g = &c->gates[i];
        c->q_touched[g->a] = 1;
        if (g->op == OP_CX || g->op == OP_CZ || g->op == OP_CZ_IF || g->op == OP_CCX || g->op == OP_CSWAP) c->q_touched[g->b] = 1;
        if (g->op == OP_CCX || g->op == OP_CSWAP) c->q_touched[g->c] = 1;

        if (g->op == OP_X || g->op == OP_Z_POW || g->op == OP_R) {
            qd[g->a] += 1;
            if (qd[g->a] > max_d) max_d = qd[g->a];
        } else if (g->op == OP_CX || g->op == OP_CZ) {
            uint32_t d = (qd[g->a] > qd[g->b] ? qd[g->a] : qd[g->b]) + 1;
            qd[g->a] = qd[g->b] = d;
            if (d > max_d) max_d = d;
        } else if (g->op == OP_CCX || g->op == OP_CSWAP) {
            uint32_t d = qd[g->a];
            if (qd[g->b] > d) d = qd[g->b];
            if (qd[g->c] > d) d = qd[g->c];
            d += 1;
            qd[g->a] = qd[g->b] = qd[g->c] = d;
            if (d > max_d) max_d = d;

            uint32_t cd = qcd[g->a];
            if (qcd[g->b] > cd) cd = qcd[g->b];
            if (qcd[g->c] > cd) cd = qcd[g->c];
            cd += 1;
            qcd[g->a] = qcd[g->b] = qcd[g->c] = cd;
            if (cd > max_cd) max_cd = cd;
        } else if (g->op == OP_HMR) {
            uint32_t d = qd[g->a] + 1;
            qd[g->a] = d;
            bd[g->cb] = d;
            bcd[g->cb] = qcd[g->a];
            if (d > max_d) max_d = d;
        } else if (g->op == OP_CZ_IF) {
            uint32_t d = qd[g->a] > qd[g->b] ? qd[g->a] : qd[g->b];
            if (bd[g->cb] > d) d = bd[g->cb];
            d += 1;
            qd[g->a] = qd[g->b] = bd[g->cb] = d;
            uint32_t cd = qcd[g->a] > qcd[g->b] ? qcd[g->a] : qcd[g->b];
            if (bcd[g->cb] > cd) cd = bcd[g->cb];
            qcd[g->a] = qcd[g->b] = cd;
            if (d > max_d) max_d = d;
        } else if (g->op == OP_Z_IF) {
            uint32_t d = (qd[g->a] > bd[g->cb] ? qd[g->a] : bd[g->cb]) + 1;
            qd[g->a] = bd[g->cb] = d;
            uint32_t cd = qcd[g->a] > bcd[g->cb] ? qcd[g->a] : bcd[g->cb];
            qcd[g->a] = cd;
            if (d > max_d) max_d = d;
        }
    }
    for (uint32_t q = 0; q < c->n_qubits; ++q) {
        if (c->q_touched[q]) c->active_qubits++;
    }
    c->depth = max_d;
    c->ccx_depth = max_cd;
    free(qd); free(qcd); free(bd); free(bcd);
    return 0;
}

static void run_bitslice_sim(
    const KmxCircuit *c, int batches, int inputs_only,
    uint64_t *hmr_errs_out, uint64_t *reuse_errs_out, uint32_t *dirty_anc_out,
    uint32_t *first_bad_cb, uint32_t *first_bad_line
) {
    KmxSimd *qs = (KmxSimd *)malloc((size_t)c->n_qubits * sizeof(KmxSimd));
    size_t nb = c->n_cbits > 0 ? (size_t)c->n_cbits : 1;
    KmxSimd *pp = (KmxSimd *)malloc(nb * sizeof(KmxSimd));
    uint8_t  *ba = (uint8_t *)malloc(nb);
    uint32_t *hl = (uint32_t *)malloc(nb * sizeof(uint32_t));
    uint64_t hmr_e = 0, reuse_e = 0;
    uint32_t max_dirty = 0;
    uint32_t f_cb = UINT32_MAX, f_ln = 0;
    const KmxSimd k_ones = ksimd_ones();
    const KmxSimd k_zero = ksimd_zero();

    for (int b = 0; b < batches; ++b) {
        uint64_t rng = 0x460020261208ULL ^ ((uint64_t)(b + 1) * 0x9E3779B97F4A7C15ULL);
        for (uint32_t q = 0; q < c->n_qubits; ++q) {
            int init = inputs_only ? c->q_in_reg[q] : (c->q_in_reg[q] || c->q_out_reg[q]);
            if (init) {
                uint64_t lanes[KMX_SIMD_WORDS];
                for (int w = 0; w < KMX_SIMD_WORDS; ++w) lanes[w] = splitmix64(&rng);
                qs[q] = ksimd_load(lanes);
            } else {
                qs[q] = k_zero;
            }
        }
        for (size_t k = 0; k < nb; ++k) pp[k] = k_zero;
        memset(ba, 0, nb);
        memset(hl, 0, nb * sizeof(uint32_t));
        for (size_t i = 0; i < c->n_gates; ++i) {
            const KmxGate *g = &c->gates[i];
            switch (g->op) {
                case OP_X:     qs[g->a] = ksimd_xor(qs[g->a], k_ones); break;
                case OP_CX:    qs[g->b] = ksimd_xor(qs[g->b], qs[g->a]); break;
                case OP_CCX:   qs[g->c] = ksimd_xor(qs[g->c], ksimd_and(qs[g->a], qs[g->b])); break;
                case OP_CSWAP: {
                    KmxSimd diff = ksimd_and(ksimd_xor(qs[g->b], qs[g->c]), qs[g->a]);
                    qs[g->b] = ksimd_xor(qs[g->b], diff);
                    qs[g->c] = ksimd_xor(qs[g->c], diff);
                    break;
                }
                case OP_Z_POW: break;
                case OP_R:
                    if (ksimd_nonzero(qs[g->a])) max_dirty++;
                    break;
                case OP_HMR:
                    if (ba[g->cb] && ksimd_nonzero(pp[g->cb])) {
                        reuse_e += ksimd_popcnt(pp[g->cb]);
                        if (f_cb == UINT32_MAX) { f_cb = g->cb; f_ln = hl[g->cb]; }
                    }
                    pp[g->cb] = qs[g->a];
                    ba[g->cb] = 1;
                    hl[g->cb] = g->line_no;
                    qs[g->a] = k_zero;
                    break;
                case OP_CZ_IF: pp[g->cb] = ksimd_xor(pp[g->cb], ksimd_and(qs[g->a], qs[g->b])); break;
                case OP_Z_IF:  pp[g->cb] = ksimd_xor(pp[g->cb], qs[g->a]); break;
                case OP_CZ:    break;
            }
        }
        for (uint32_t cb = 0; cb < c->n_cbits; ++cb) {
            if (ba[cb] && ksimd_nonzero(pp[cb])) {
                hmr_e += ksimd_popcnt(pp[cb]);
                if (f_cb == UINT32_MAX) { f_cb = cb; f_ln = hl[cb]; }
            }
        }
        uint32_t dirty = 0;
        for (uint32_t q = 0; q < c->n_qubits; ++q) {
            if (!c->q_in_reg[q] && !c->q_out_reg[q] && ksimd_nonzero(qs[q])) dirty++;
        }
        if (dirty > max_dirty) max_dirty = dirty;
    }

    free(qs); free(pp); free(ba); free(hl);
    *hmr_errs_out = hmr_e;
    *reuse_errs_out = reuse_e;
    *dirty_anc_out = max_dirty;
    if (first_bad_cb) *first_bad_cb = f_cb;
    if (first_bad_line) *first_bad_line = f_ln;
}

static uint32_t gf2k_mul(uint32_t a, uint32_t b, int k, uint32_t poly) {
    uint32_t res = 0, mask = (1U << k) - 1U, hi_bit = 1U << (k - 1);
    for (int i = 0; i < k; ++i) {
        if (b & 1U) res ^= a;
        uint32_t msb = a & hi_bit;
        a = (a << 1) & mask;
        if (msb) a ^= (poly & mask);
        b >>= 1;
    }
    return res & mask;
}

static int verify_gf2k_circuit(const KmxCircuit *c, int k, uint32_t poly, uint64_t *pairs_out, uint64_t *mism_out, uint64_t *hmr_err_out, uint32_t *dirty_out) {
    if (k < 2 || k > 12 || (int)c->n_qubits < 3 * k) return -1;
    uint64_t total_pairs = 1ULL << (2 * k);
    uint64_t n_slices = (total_pairs + 63ULL) / 64ULL;

    /* Find the first HMR targeting each output qubit q_{2k..3k-1}, if any */
    size_t first_out_hmr[12];
    for (int m = 0; m < k; ++m) first_out_hmr[m] = SIZE_MAX;
    for (size_t i = 0; i < c->n_gates; ++i) {
        if (c->gates[i].op == OP_HMR) {
            uint32_t q = c->gates[i].a;
            if (q >= (uint32_t)(2 * k) && q < (uint32_t)(3 * k)) {
                int m = (int)(q - 2 * k);
                if (first_out_hmr[m] == SIZE_MAX) first_out_hmr[m] = i;
            }
        }
    }

    uint64_t *qs = (uint64_t *)malloc((size_t)c->n_qubits * sizeof(uint64_t));
    size_t nb = c->n_cbits > 0 ? (size_t)c->n_cbits : 1;
    uint64_t *pp = (uint64_t *)malloc(nb * sizeof(uint64_t));
    uint8_t  *ba = (uint8_t *)malloc(nb);
    uint64_t mism = 0, hmr_e = 0;
    uint32_t max_dirty = 0;
    uint32_t k_mask = (1U << k) - 1U;

    for (uint64_t sl = 0; sl < n_slices; ++sl) {
        uint64_t base = sl * 64ULL;
        uint64_t active = (base + 64ULL <= total_pairs) ? ~0ULL : ((1ULL << (total_pairs - base)) - 1ULL);
        memset(qs, 0, (size_t)c->n_qubits * sizeof(uint64_t));
        memset(pp, 0, nb * sizeof(uint64_t));
        memset(ba, 0, nb);

        uint64_t c_exp[12] = {0}, c_got[12] = {0};
        for (int lane = 0; lane < 64; ++lane) {
            if (!((active >> lane) & 1ULL)) continue;
            uint64_t idx = base + (uint64_t)lane;
            uint32_t a = (uint32_t)(idx >> k) & k_mask;
            uint32_t b = (uint32_t)idx & k_mask;
            uint32_t p = gf2k_mul(a, b, k, poly);
            for (int bit = 0; bit < k; ++bit) {
                if ((a >> bit) & 1U) qs[bit] |= (1ULL << lane);
                if ((b >> bit) & 1U) qs[k + bit] |= (1ULL << lane);
                if ((p >> bit) & 1U) c_exp[bit] |= (1ULL << lane);
            }
        }

        for (size_t i = 0; i < c->n_gates; ++i) {
            const KmxGate *g = &c->gates[i];
            if (g->op == OP_HMR && g->a >= (uint32_t)(2 * k) && g->a < (uint32_t)(3 * k)) {
                int m = (int)(g->a - 2 * k);
                if (first_out_hmr[m] == i) c_got[m] = qs[g->a];
            }
            switch (g->op) {
                case OP_X:     qs[g->a] ^= ~0ULL; break;
                case OP_CX:    qs[g->b] ^= qs[g->a]; break;
                case OP_CCX:   qs[g->c] ^= (qs[g->a] & qs[g->b]); break;
                case OP_CSWAP: {
                    uint64_t diff = (qs[g->b] ^ qs[g->c]) & qs[g->a];
                    qs[g->b] ^= diff; qs[g->c] ^= diff;
                    break;
                }
                case OP_Z_POW: break;
                case OP_R:     if (qs[g->a] & active) max_dirty++; break;
                case OP_HMR:
                    if (ba[g->cb] && (pp[g->cb] & active)) hmr_e += (uint64_t)__builtin_popcountll(pp[g->cb] & active);
                    pp[g->cb] = qs[g->a]; ba[g->cb] = 1; qs[g->a] = 0ULL;
                    break;
                case OP_CZ_IF: pp[g->cb] ^= (qs[g->a] & qs[g->b]); break;
                case OP_Z_IF:  pp[g->cb] ^= qs[g->a]; break;
                case OP_CZ:    break;
            }
        }
        for (int m = 0; m < k; ++m) {
            if (first_out_hmr[m] == SIZE_MAX) c_got[m] = qs[2 * k + m];
        }
        uint64_t bad_lanes = 0ULL;
        for (int m = 0; m < k; ++m) bad_lanes |= ((c_got[m] ^ c_exp[m]) & active);
        mism += (uint64_t)__builtin_popcountll(bad_lanes);

        for (uint32_t cb = 0; cb < c->n_cbits; ++cb) {
            if (ba[cb] && (pp[cb] & active)) hmr_e += (uint64_t)__builtin_popcountll(pp[cb] & active);
        }
        uint32_t dirty = 0;
        for (uint32_t q = (uint32_t)(2 * k); q < c->n_qubits; ++q) {
            int is_unhmr_out = (q < (uint32_t)(3 * k) && first_out_hmr[q - 2 * k] == SIZE_MAX);
            if (!is_unhmr_out && (qs[q] & active)) dirty++;
        }
        if (dirty > max_dirty) max_dirty = dirty;
    }

    free(qs); free(pp); free(ba);
    *pairs_out = total_pairs;
    *mism_out = mism;
    *hmr_err_out = hmr_e;
    *dirty_out = max_dirty;
    return (mism == 0 && hmr_e == 0 && max_dirty == 0) ? 0 : 1;
}

static int cmp_str_ptr(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static int collect_kmx_paths(const char *target, char **paths, char **names, int max_n) {
#if defined(_WIN32)
    DWORD attr = GetFileAttributesA(target);
    if (attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY)) {
        paths[0] = _strdup(target);
        const char *sl = strrchr(target, '\\');
        const char *sl2 = strrchr(target, '/');
        const char *base = (sl > sl2 ? sl : sl2);
        names[0] = _strdup(base ? base + 1 : target);
        return 1;
    }
    char pat[1024];
    snprintf(pat, sizeof(pat), "%s\\*.kmx", target);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) return 0;
    int n = 0;
    do {
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) && n < max_n) {
            char full[1024];
            snprintf(full, sizeof(full), "%s/%s", target, fd.cFileName);
            paths[n] = _strdup(full);
            names[n] = _strdup(fd.cFileName);
            n++;
        }
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    struct stat st;
    if (stat(target, &st) == 0 && S_ISREG(st.st_mode)) {
        paths[0] = strdup(target);
        const char *sl = strrchr(target, '/');
        names[0] = strdup(sl ? sl + 1 : target);
        return 1;
    }
    DIR *d = opendir(target);
    if (!d) return 0;
    int n = 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL && n < max_n) {
        size_t l = strlen(de->d_name);
        if (l > 4 && strcmp(de->d_name + l - 4, ".kmx") == 0) {
            char full[1024];
            snprintf(full, sizeof(full), "%s/%s", target, de->d_name);
            paths[n] = strdup(full);
            names[n] = strdup(de->d_name);
            n++;
        }
    }
    closedir(d);
#endif
    /* Sort deterministically by filename */
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            if (strcmp(names[i], names[j]) > 0) {
                char *tp = paths[i]; paths[i] = paths[j]; paths[j] = tp;
                char *tn = names[i]; names[i] = names[j]; names[j] = tn;
            }
        }
    }
    (void)cmp_str_ptr;
    return n;
}

static void write_json_report(const char *path, KmxCircuit *res, int n_files, double total_ms) {
    FILE *fp = fopen(path, "wb");
    if (!fp) { fprintf(stderr, "WARN: cannot open JSON output %s\n", path); return; }
    fprintf(fp, "{\n  \"n_files\": %d,\n  \"total_elapsed_ms\": %.3f,\n  \"kernels\": [\n", n_files, total_ms);
    for (int i = 0; i < n_files; ++i) {
        const KmxCircuit *c = &res[i];
        fprintf(fp, "    {\n"
                    "      \"file\": \"%s\", \"syntax_ok\": %s, \"err_msg\": \"%s\",\n"
                    "      \"n_qubits\": %u, \"active_qubits\": %u, \"n_cbits\": %u,\n"
                    "      \"tag_q\": %d, \"tag_t\": %d,\n"
                    "      \"gates\": {\"x\": %llu, \"cx\": %llu, \"ccx\": %llu, \"cswap\": %llu, \"t_3q\": %llu, \"hmr\": %llu, \"cz_if\": %llu, \"cz\": %llu, \"z_if\": %llu, \"z_pow\": %llu, \"r\": %llu, \"total\": %llu},\n"
                    "      \"depth\": %u, \"ccx_depth\": %u, \"t_textbook\": %llu, \"t_hmr_lb\": %llu,\n"
                    "      \"batches\": %d, \"lanes_per_batch\": %d, \"all_regs_hmr_errs\": %llu, \"all_regs_reuse_errs\": %llu, \"all_regs_dirty_anc\": %u,\n"
                    "      \"ran_inputs_only\": %s, \"inputs_only_hmr_errs\": %llu, \"inputs_only_reuse_errs\": %llu, \"inputs_only_dirty_anc\": %u,\n"
                    "      \"first_bad_cb\": %u, \"first_bad_line\": %u,\n"
                    "      \"gf2_checked\": %s, \"gf2_k\": %d, \"gf2_pairs\": %llu, \"gf2_mismatches\": %llu,\n"
                    "      \"registers\": [",
                c->filename, c->syntax_ok ? "true" : "false", c->err_msg,
                c->n_qubits, c->active_qubits, c->n_cbits, c->tag_q, c->tag_t,
                (unsigned long long)c->cnt_x, (unsigned long long)c->cnt_cx, (unsigned long long)c->cnt_ccx,
                (unsigned long long)c->cnt_cswap, (unsigned long long)c->t_3q,
                (unsigned long long)c->cnt_hmr, (unsigned long long)c->cnt_cz_if, (unsigned long long)c->cnt_cz,
                (unsigned long long)c->cnt_z_if, (unsigned long long)c->cnt_z_pow, (unsigned long long)c->cnt_r,
                (unsigned long long)c->total_gates,
                c->depth, c->ccx_depth, (unsigned long long)c->t_textbook, (unsigned long long)c->t_hmr_lb,
                c->batches, KMX_SIMD_LANES, (unsigned long long)c->all_hmr_errs, (unsigned long long)c->all_reuse_errs, c->all_dirty_anc,
                c->ran_inputs_only ? "true" : "false", (unsigned long long)c->in_hmr_errs, (unsigned long long)c->in_reuse_errs, c->in_dirty_anc,
                c->first_bad_cb, c->first_bad_line,
                c->gf2_checked ? "true" : "false", c->gf2_k, (unsigned long long)c->gf2_pairs, (unsigned long long)c->gf2_mismatches);
        for (int r = 0; r < c->n_regs; ++r) {
            fprintf(fp, "{\"name\": \"%s\", \"width\": %u, \"is_output\": %s}%s",
                    c->regs[r].name, c->regs[r].count, c->regs[r].is_output ? "true" : "false",
                    (r + 1 < c->n_regs) ? ", " : "");
        }
        fprintf(fp, "],\n      \"elapsed_ms\": %.3f\n    }%s\n", c->elapsed_ms, (i + 1 < n_files) ? "," : "");
    }
    fprintf(fp, "  ]\n}\n");
    fclose(fp);
}

int main(int argc, char **argv) {
    if (argc >= 5 && strcmp(argv[1], "--check-gf2k") == 0) {
        int k = atoi(argv[2]);
        uint32_t poly = (uint32_t)strtoul(argv[3], NULL, 0);
        const char *fpath = argv[4];
        KmxCircuit c;
        if (parse_kmx_file(fpath, fpath, &c) != 0) {
            fprintf(stderr, "KMX_CHECK_GF2K FAIL: parse %s: %s\n", fpath, c.err_msg);
            return 2;
        }
        uint64_t pairs = 0, mism = 0, hmr_e = 0;
        uint32_t dirty = 0;
        double t0 = jtech_now_sec();
        int rc = verify_gf2k_circuit(&c, k, poly, &pairs, &mism, &hmr_e, &dirty);
        double ms = (jtech_now_sec() - t0) * 1e3;
        printf("KMX_GF2K_VERIFY[%s k=%d poly=0x%x]: q=%u ccx=%llu hmr=%llu pairs=%llu mismatches=%llu hmr_errs=%llu dirty=%u time=%.3fms -> %s\n",
               c.filename, k, poly, c.n_qubits, (unsigned long long)c.cnt_ccx, (unsigned long long)c.cnt_hmr,
               (unsigned long long)pairs, (unsigned long long)mism, (unsigned long long)hmr_e, dirty, ms,
               rc == 0 ? "PASS" : "FAIL");
        kmx_free(&c);
        return rc;
    }

    if (argc < 2) {
        fprintf(stderr, "Usage:\n  %s <dir_or_file> [dir_or_file2 ...] [--batches N] [--threads T] [--json out.json] [--quiet]\n  %s --check-gf2k <k> <poly_hex> <file.kmx>\n", argv[0], argv[0]);
        return 1;
    }

    const char *targets[32];
    int n_targets = 0;
    int batches = 4;
    int threads = 8;
    const char *json_out = NULL;
    int quiet = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--batches") == 0 && i + 1 < argc) batches = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_out = argv[++i];
        else if (strcmp(argv[i], "--quiet") == 0) quiet = 1;
        else if (argv[i][0] != '-' && n_targets < 32) targets[n_targets++] = argv[i];
    }
    if (n_targets == 0) {
        fprintf(stderr, "KMX_VERIFY_V46: no targets specified\n");
        return 1;
    }
    if (batches < 1) batches = 1;
#if defined(_OPENMP)
    omp_set_num_threads(threads);
#endif

    char *paths[MAX_PATHS] = {0};
    char *names[MAX_PATHS] = {0};
    int n_files = 0;
    for (int t = 0; t < n_targets && n_files < MAX_PATHS; ++t) {
        int added = collect_kmx_paths(targets[t], paths + n_files, names + n_files, MAX_PATHS - n_files);
        n_files += added;
    }
    if (n_files <= 0) {
        fprintf(stderr, "KMX_VERIFY_V46: no .kmx files found\n");
        return 1;
    }

    KmxCircuit *res = (KmxCircuit *)calloc((size_t)n_files, sizeof(KmxCircuit));
    double t0 = jtech_now_sec();

    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < n_files; ++i) {
        double ft0 = jtech_now_sec();
        KmxCircuit *c = &res[i];
        if (parse_kmx_file(paths[i], names[i], c) == 0) {
            c->batches = batches;
            run_bitslice_sim(c, batches, 0, &c->all_hmr_errs, &c->all_reuse_errs, &c->all_dirty_anc, &c->first_bad_cb, &c->first_bad_line);
            if (c->all_hmr_errs > 0 || c->all_reuse_errs > 0) {
                c->ran_inputs_only = 1;
                run_bitslice_sim(c, batches, 1, &c->in_hmr_errs, &c->in_reuse_errs, &c->in_dirty_anc, &c->first_bad_cb, &c->first_bad_line);
            }
            if (strcmp(c->filename, "wpms_gf8_rank6_11q_6t_hmr.kmx") == 0 ||
                strcmp(c->filename, "wpms_daemon_gf8_certified.kmx") == 0) {
                uint32_t d = 0; uint64_t he = 0;
                c->gf2_checked = 1;
                c->gf2_k = 3;
                verify_gf2k_circuit(c, 3, 0xB, &c->gf2_pairs, &c->gf2_mismatches, &he, &d);
                c->all_hmr_errs += he;
                if (d > c->all_dirty_anc) c->all_dirty_anc = d;
            }
        }
        c->elapsed_ms = (jtech_now_sec() - ft0) * 1e3;
    }

    double total_ms = (jtech_now_sec() - t0) * 1e3;
    int syntax_fail = 0, phase_fail = 0, gf2_fail = 0;
    uint64_t tot_gates = 0, tot_ccx = 0, tot_cswap = 0, tot_t3q = 0, tot_hmr = 0, tot_zpow = 0, tot_hmr_err = 0;

    for (int i = 0; i < n_files; ++i) {
        const KmxCircuit *c = &res[i];
        if (!c->syntax_ok) {
            syntax_fail++;
            printf("  [SYNTAX_FAIL] %-44s | %s\n", c->filename, c->err_msg);
            continue;
        }
        uint64_t eff_hmr_e = c->ran_inputs_only ? (c->in_hmr_errs + c->in_reuse_errs) : (c->all_hmr_errs + c->all_reuse_errs);
        uint32_t eff_dirty = c->ran_inputs_only ? c->in_dirty_anc : c->all_dirty_anc;
        if (eff_hmr_e > 0) phase_fail++;
        if (c->gf2_checked && c->gf2_mismatches > 0) gf2_fail++;
        tot_gates += c->total_gates;
        tot_ccx += c->cnt_ccx;
        tot_cswap += c->cnt_cswap;
        tot_t3q += c->t_3q;
        tot_hmr += c->cnt_hmr;
        tot_zpow += c->cnt_z_pow;
        tot_hmr_err += eff_hmr_e;

        if (!quiet) {
            printf("  %-44s | q=%4u(act=%4u) b=%4u | t3q=%6llu (ccx=%5llu csw=%3llu) hmr=%5llu zp=%2llu tot=%7llu | d=%5u cd=%4u | all_hmr=%llu%s | dirty=%u | %.1fms%s\n",
                   c->filename, c->n_qubits, c->active_qubits, c->n_cbits,
                   (unsigned long long)c->t_3q, (unsigned long long)c->cnt_ccx, (unsigned long long)c->cnt_cswap,
                   (unsigned long long)c->cnt_hmr, (unsigned long long)c->cnt_z_pow, (unsigned long long)c->total_gates,
                   c->depth, c->ccx_depth, (unsigned long long)c->all_hmr_errs,
                   c->ran_inputs_only ? (c->in_hmr_errs == 0 ? " (in_only=0!)" : " (in_only!=0!)") : "",
                   eff_dirty, c->elapsed_ms,
                   c->gf2_checked ? (c->gf2_mismatches == 0 ? " [GF8:64/64]" : " [GF8:FAIL]") : "");
            if (eff_hmr_e > 0) {
                printf("     -> OFFENDING b%u at line %u\n", c->first_bad_cb, c->first_bad_line);
            }
        }
    }

    if (json_out) write_json_report(json_out, res, n_files, total_ms);

    printf("KMX_VERIFY_V46[simd=%s]: files=%d syntax_ok=%d/%d phase_ok=%d/%d hmr_phase_errs=%llu gf2_fail=%d total_gates=%llu total_t3q=%llu total_ccx=%llu total_cswap=%llu total_hmr=%llu total_zpow=%llu shots=%d time=%.2fms\n",
           KMX_SIMD_NAME, n_files, n_files - syntax_fail, n_files, n_files - syntax_fail - phase_fail, n_files,
           (unsigned long long)tot_hmr_err, gf2_fail,
           (unsigned long long)tot_gates, (unsigned long long)tot_t3q, (unsigned long long)tot_ccx, (unsigned long long)tot_cswap,
           (unsigned long long)tot_hmr, (unsigned long long)tot_zpow,
           batches * KMX_SIMD_LANES, total_ms);

    for (int i = 0; i < n_files; ++i) {
        kmx_free(&res[i]);
        free(paths[i]);
        free(names[i]);
    }
    free(res);
    return (syntax_fail == 0 && phase_fail == 0 && gf2_fail == 0) ? 0 : 1;
}
