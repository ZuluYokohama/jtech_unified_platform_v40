#define _CRT_SECURE_NO_WARNINGS
/*
 * relay_bp_core_v45.c
 * Unified Phase 1 Convergent Solver Engine:
 *   - 16-Way Lockstep Disordered Relay-BP across SIMD lanes (simd16_hal.h) & OpenMP
 *   - Disjunctive Min-Sum on weighted/hard CNF + parity Min-Sum on GF(2) XOR clauses
 *   - WalkSAT intermediate reduction + Density-Gated Exact Tier-3 Snap
 *     (Exact Unit Propagation <-> GF(2) RREF Gaussian Elimination <-> Bounded DPLL)
 */
#include "relay_bp_core_v45.h"
#include "tri_machine_hal.h"
#include "platform_compat.h"
#include "simd16_hal.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

static inline uint64_t rbp_sm64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

void relay_bp_config_default(RelayBpConfig *cfg) {
    if (!cfg) return;
    cfg->bp_iters = 40;
    cfg->restarts = 8;
    cfg->n_threads = 8;
    cfg->snap_thresh = 64;
    cfg->snap_nodes = 65536;
    cfg->walksat_flips = 50000;
    cfg->seed = 0x45a1c0de9e3779b9ULL;
}

void relay_bp_init(RelayBpInstance *inst, int n_vars) {
    memset(inst, 0, sizeof(*inst));
    inst->n_vars = n_vars;
    inst->top_weight = (1ULL << 60);
    inst->cl_cap = 256;
    inst->lit_cap = 1024;
    inst->xor_cap = 128;
    inst->xor_lit_cap = 512;
    inst->clauses = (RelayBpClause *)malloc((size_t)inst->cl_cap * sizeof(RelayBpClause));
    inst->lits = (int *)malloc((size_t)inst->lit_cap * sizeof(int));
    inst->xors = (RelayBpXor *)malloc((size_t)inst->xor_cap * sizeof(RelayBpXor));
    inst->xor_lits = (int *)malloc((size_t)inst->xor_lit_cap * sizeof(int));
}

static int ensure_lits(RelayBpInstance *inst, int add_len) {
    while (inst->total_lits + add_len > inst->lit_cap) {
        inst->lit_cap *= 2;
        int *p = (int *)realloc(inst->lits, (size_t)inst->lit_cap * sizeof(int));
        if (!p) return -1;
        inst->lits = p;
    }
    return 0;
}

static int ensure_clauses(RelayBpInstance *inst) {
    if (inst->n_clauses >= inst->cl_cap) {
        inst->cl_cap *= 2;
        RelayBpClause *p = (RelayBpClause *)realloc(inst->clauses, (size_t)inst->cl_cap * sizeof(RelayBpClause));
        if (!p) return -1;
        inst->clauses = p;
    }
    return 0;
}

static int ensure_xor_lits(RelayBpInstance *inst, int add_len) {
    while (inst->total_xor_lits + add_len > inst->xor_lit_cap) {
        inst->xor_lit_cap *= 2;
        int *p = (int *)realloc(inst->xor_lits, (size_t)inst->xor_lit_cap * sizeof(int));
        if (!p) return -1;
        inst->xor_lits = p;
    }
    return 0;
}

static int ensure_xors(RelayBpInstance *inst) {
    if (inst->n_xors >= inst->xor_cap) {
        inst->xor_cap *= 2;
        RelayBpXor *p = (RelayBpXor *)realloc(inst->xors, (size_t)inst->xor_cap * sizeof(RelayBpXor));
        if (!p) return -1;
        inst->xors = p;
    }
    return 0;
}

int relay_bp_add_clause(RelayBpInstance *inst, const int *lits, int len, uint64_t weight, int is_hard) {
    if (!inst || !lits || len <= 0) return -1;
    if (ensure_clauses(inst) != 0 || ensure_lits(inst, len) != 0) return -2;
    int start = inst->total_lits;
    for (int i = 0; i < len; ++i) {
        int lit = lits[i];
        int v = (lit > 0) ? lit : -lit;
        if (v > inst->n_vars) inst->n_vars = v;
        inst->lits[inst->total_lits++] = lit;
    }
    inst->clauses[inst->n_clauses++] = (RelayBpClause){weight, is_hard, start, len};
    if (is_hard) inst->n_hard++;
    return 0;
}

int relay_bp_add_xor(RelayBpInstance *inst, const int *lits, int len, int rhs) {
    if (!inst || len < 0) return -1;
    /* Normalize signed literals: -v becomes v with rhs ^= 1 */
    int tmp[256];
    int *buf = (len <= 256) ? tmp : (int *)malloc((size_t)(len + 1) * sizeof(int));
    if (!buf) return -2;
    int r = rhs & 1;
    int out_len = 0;
    for (int i = 0; i < len; ++i) {
        int lit = lits[i];
        if (lit == 0) continue;
        int v = (lit > 0) ? lit : -lit;
        if (lit < 0) r ^= 1;
        if (v > inst->n_vars) inst->n_vars = v;
        /* Cancel duplicate variables pairwise */
        int dup = -1;
        for (int j = 0; j < out_len; ++j) {
            if (buf[j] == v) { dup = j; break; }
        }
        if (dup >= 0) {
            buf[dup] = buf[--out_len];
        } else {
            buf[out_len++] = v;
        }
    }
    if (ensure_xors(inst) != 0 || ensure_xor_lits(inst, out_len) != 0) {
        if (buf != tmp) free(buf);
        return -2;
    }
    int start = inst->total_xor_lits;
    for (int i = 0; i < out_len; ++i) inst->xor_lits[inst->total_xor_lits++] = buf[i];
    inst->xors[inst->n_xors++] = (RelayBpXor){r, start, out_len};
    if (buf != tmp) free(buf);
    return 0;
}

int relay_bp_finalize(RelayBpInstance *inst) {
    if (!inst || inst->n_vars <= 0) return -1;
    free(inst->v_off); free(inst->v_cl); free(inst->v_slot); free(inst->v_sign);
    free(inst->vx_off); free(inst->vx_id); free(inst->vx_slot);
    free(inst->soft_bias);

    int nv = inst->n_vars;
    inst->v_off = (int *)calloc((size_t)(nv + 2), sizeof(int));
    inst->vx_off = (int *)calloc((size_t)(nv + 2), sizeof(int));
    inst->soft_bias = (float *)calloc((size_t)(nv + 1), sizeof(float));
    int *deg = (int *)calloc((size_t)(nv + 1), sizeof(int));
    int *xdeg = (int *)calloc((size_t)(nv + 1), sizeof(int));
    if (!inst->v_off || !inst->vx_off || !inst->soft_bias || !deg || !xdeg) {
        free(deg); free(xdeg);
        return -2;
    }

    for (int c = 0; c < inst->n_clauses; ++c) {
        const RelayBpClause *cl = &inst->clauses[c];
        if (!cl->is_hard && cl->len == 1) {
            int lit = inst->lits[cl->start];
            int v = (lit > 0) ? lit : -lit;
            float w = (float)((cl->weight > 1000000ULL) ? 1000000ULL : cl->weight);
            inst->soft_bias[v] += (lit > 0) ? w : -w;
        }
        for (int k = 0; k < cl->len; ++k) {
            int lit = inst->lits[cl->start + k];
            deg[(lit > 0) ? lit : -lit]++;
        }
    }
    for (int x = 0; x < inst->n_xors; ++x) {
        const RelayBpXor *xr = &inst->xors[x];
        for (int k = 0; k < xr->len; ++k) xdeg[inst->xor_lits[xr->start + k]]++;
    }

    for (int v = 1; v <= nv; ++v) {
        inst->v_off[v + 1] = inst->v_off[v] + deg[v];
        inst->vx_off[v + 1] = inst->vx_off[v] + xdeg[v];
    }

    int total_occ = inst->v_off[nv + 1];
    int total_xocc = inst->vx_off[nv + 1];
    inst->v_cl = (int *)malloc((size_t)(total_occ > 0 ? total_occ : 1) * sizeof(int));
    inst->v_slot = (int *)malloc((size_t)(total_occ > 0 ? total_occ : 1) * sizeof(int));
    inst->v_sign = (int8_t *)malloc((size_t)(total_occ > 0 ? total_occ : 1) * sizeof(int8_t));
    inst->vx_id = (int *)malloc((size_t)(total_xocc > 0 ? total_xocc : 1) * sizeof(int));
    inst->vx_slot = (int *)malloc((size_t)(total_xocc > 0 ? total_xocc : 1) * sizeof(int));

    int *cur = (int *)malloc((size_t)(nv + 1) * sizeof(int));
    memcpy(cur, inst->v_off, (size_t)(nv + 1) * sizeof(int));
    for (int c = 0; c < inst->n_clauses; ++c) {
        const RelayBpClause *cl = &inst->clauses[c];
        for (int k = 0; k < cl->len; ++k) {
            int slot = cl->start + k;
            int lit = inst->lits[slot];
            int v = (lit > 0) ? lit : -lit;
            int pos = cur[v]++;
            inst->v_cl[pos] = c;
            inst->v_slot[pos] = slot;
            inst->v_sign[pos] = (lit > 0) ? 1 : -1;
        }
    }

    memcpy(cur, inst->vx_off, (size_t)(nv + 1) * sizeof(int));
    for (int x = 0; x < inst->n_xors; ++x) {
        const RelayBpXor *xr = &inst->xors[x];
        for (int k = 0; k < xr->len; ++k) {
            int slot = xr->start + k;
            int v = inst->xor_lits[slot];
            int pos = cur[v]++;
            inst->vx_id[pos] = x;
            inst->vx_slot[pos] = slot;
        }
    }

    free(cur);
    free(deg);
    free(xdeg);
    return 0;
}

int relay_bp_load_wcnf(const char *path, RelayBpInstance *inst) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    relay_bp_init(inst, 0);

    char line[65536];
    int has_header = 0;
    int lits_buf[4096];

    while (fgets(line, sizeof(line), fp)) {
        char *p = line;
        while (*p && isspace((unsigned char)*p)) ++p;
        if (*p == '\0' || *p == 'c') continue;
        if (*p == 'p') {
            int nv = 0, nc = 0;
            uint64_t top = 0;
            if (sscanf(p, "p wcnf %d %d %llu", &nv, &nc, (unsigned long long *)&top) >= 2) {
                has_header = 1;
                if (nv > inst->n_vars) inst->n_vars = nv;
                inst->top_weight = (top > 0) ? top : (1ULL << 60);
            } else if (sscanf(p, "p cnf %d %d", &nv, &nc) == 2) {
                has_header = 1;
                if (nv > inst->n_vars) inst->n_vars = nv;
                inst->top_weight = (1ULL << 60);
            }
            continue;
        }

        if (*p == 'x' && isspace((unsigned char)p[1])) {
            p += 2;
            int n = 0;
            while (*p && n < 4096) {
                while (*p && isspace((unsigned char)*p)) ++p;
                if (!*p) break;
                char *endp = NULL;
                long lit = strtol(p, &endp, 10);
                if (endp == p) break;
                p = endp;
                if (lit == 0) break;
                lits_buf[n++] = (int)lit;
            }
            /* DIMACS XOR extension: x l1 l2 ... 0 asserts XOR(lits) == 1 */
            relay_bp_add_xor(inst, lits_buf, n, 1);
            continue;
        }

        int is_hard = 0;
        uint64_t weight = 1;
        if (*p == 'h' && isspace((unsigned char)p[1])) {
            is_hard = 1;
            p += 2;
        } else {
            char *endp = NULL;
            weight = strtoull(p, &endp, 10);
            if (endp == p) continue;
            p = endp;
            if (has_header && weight >= inst->top_weight) is_hard = 1;
        }

        int n = 0;
        while (*p && n < 4096) {
            while (*p && isspace((unsigned char)*p)) ++p;
            if (!*p) break;
            char *endp = NULL;
            long lit = strtol(p, &endp, 10);
            if (endp == p) break;
            p = endp;
            if (lit == 0) break;
            lits_buf[n++] = (int)lit;
        }
        if (n > 0) {
            relay_bp_add_clause(inst, lits_buf, n, weight, is_hard);
        }
    }
    fclose(fp);
    if (inst->n_vars <= 0 || (inst->n_clauses + inst->n_xors) <= 0) {
        relay_bp_free(inst);
        return -3;
    }
    return relay_bp_finalize(inst);
}

void relay_bp_free(RelayBpInstance *inst) {
    if (!inst) return;
    free(inst->lits); free(inst->clauses);
    free(inst->xor_lits); free(inst->xors);
    free(inst->v_off); free(inst->v_cl); free(inst->v_slot); free(inst->v_sign);
    free(inst->vx_off); free(inst->vx_id); free(inst->vx_slot);
    free(inst->soft_bias);
    memset(inst, 0, sizeof(*inst));
}

void relay_bp_eval(
    const RelayBpInstance *inst,
    const uint8_t *assign,
    int *unsat_cnf_hard,
    int *unsat_xor,
    uint64_t *soft_unsat_w
) {
    int uh = 0, ux = 0;
    uint64_t usw = 0;
    for (int c = 0; c < inst->n_clauses; ++c) {
        const RelayBpClause *cl = &inst->clauses[c];
        int sat = 0;
        for (int k = 0; k < cl->len; ++k) {
            int lit = inst->lits[cl->start + k];
            int v = (lit > 0) ? lit : -lit;
            uint8_t val = assign[v];
            if ((lit > 0 && val == 1) || (lit < 0 && val == 0)) { sat = 1; break; }
        }
        if (!sat) {
            if (cl->is_hard) uh++;
            else usw += cl->weight;
        }
    }
    for (int x = 0; x < inst->n_xors; ++x) {
        const RelayBpXor *xr = &inst->xors[x];
        int par = 0;
        for (int k = 0; k < xr->len; ++k) par ^= (int)(assign[inst->xor_lits[xr->start + k]] & 1u);
        if (par != (xr->rhs & 1)) ux++;
    }
    if (unsat_cnf_hard) *unsat_cnf_hard = uh;
    if (unsat_xor) *unsat_xor = ux;
    if (soft_unsat_w) *soft_unsat_w = usw;
}

static void walksat_polish(const RelayBpInstance *inst, uint8_t *assign, uint64_t *rng, int max_flips) {
    if (inst->n_xors > 0 || inst->n_clauses == 0) return;
    int nv = inst->n_vars;
    int nc = inst->n_clauses;
    int *sat_cnt = (int *)calloc((size_t)nc, sizeof(int));
    int *unsat_list = (int *)malloc((size_t)nc * sizeof(int));
    int *unsat_pos = (int *)malloc((size_t)nc * sizeof(int));
    int n_unsat = 0;

    for (int c = 0; c < nc; ++c) {
        unsat_pos[c] = -1;
        const RelayBpClause *cl = &inst->clauses[c];
        int sc = 0;
        for (int k = 0; k < cl->len; ++k) {
            int lit = inst->lits[cl->start + k];
            int v = (lit > 0) ? lit : -lit;
            if ((lit > 0 && assign[v]) || (lit < 0 && !assign[v])) sc++;
        }
        sat_cnt[c] = sc;
        if (cl->is_hard && sc == 0) {
            unsat_pos[c] = n_unsat;
            unsat_list[n_unsat++] = c;
        }
    }

    for (int step = 0; step < max_flips && n_unsat > 0; ++step) {
        int c = unsat_list[rbp_sm64(rng) % (uint64_t)n_unsat];
        const RelayBpClause *cl = &inst->clauses[c];
        int best_v = 1, best_brk = 1 << 28;
        int zc[64], nz = 0;
        for (int k = 0; k < cl->len; ++k) {
            int lit = inst->lits[cl->start + k];
            int v = (lit > 0) ? lit : -lit;
            int brk = 0;
            uint8_t cv = assign[v];
            for (int oi = inst->v_off[v]; oi < inst->v_off[v + 1]; ++oi) {
                int oc = inst->v_cl[oi];
                if (!inst->clauses[oc].is_hard) continue;
                int was_t = (inst->v_sign[oi] > 0) ? (cv == 1) : (cv == 0);
                if (was_t && sat_cnt[oc] == 1) brk++;
            }
            if (brk == 0 && nz < 64) zc[nz++] = v;
            if (brk < best_brk) { best_brk = brk; best_v = v; }
        }
        int fv = (nz > 0) ? zc[rbp_sm64(rng) % (uint64_t)nz]
                          : (((rbp_sm64(rng) & 7ULL) == 0) ? abs(inst->lits[cl->start + (int)(rbp_sm64(rng) % (uint64_t)cl->len)]) : best_v);
        if (fv < 1 || fv > nv) continue;
        uint8_t ov = assign[fv];
        assign[fv] = (uint8_t)(ov ^ 1u);
        for (int oi = inst->v_off[fv]; oi < inst->v_off[fv + 1]; ++oi) {
            int oc = inst->v_cl[oi];
            int was_t = (inst->v_sign[oi] > 0) ? (ov == 1) : (ov == 0);
            int psc = sat_cnt[oc];
            int nsc = was_t ? (psc - 1) : (psc + 1);
            sat_cnt[oc] = nsc;
            if (inst->clauses[oc].is_hard) {
                if (psc == 0 && nsc > 0) {
                    int pos = unsat_pos[oc];
                    int lc = unsat_list[--n_unsat];
                    unsat_list[pos] = lc;
                    unsat_pos[lc] = pos;
                    unsat_pos[oc] = -1;
                } else if (psc > 0 && nsc == 0 && unsat_pos[oc] < 0) {
                    unsat_pos[oc] = n_unsat;
                    unsat_list[n_unsat++] = oc;
                }
            }
        }
    }
    free(sat_cnt); free(unsat_list); free(unsat_pos);
}

/* =========================================================================
 * Exact Tier-3 Snap: Unit Propagation <-> GF(2) RREF <-> Bounded DPLL
 * ========================================================================= */
typedef struct {
    const RelayBpInstance *inst;
    const float *llr_pref;
    int8_t *val;        /* -1 unassigned, 0 false, 1 true */
    int *trail;
    int trail_sz;
    int n_words;
    uint64_t *xor_mat;  /* nx * n_words packed GF(2) rows */
    uint8_t *xor_rhs;   /* nx */
    int *piv_col;       /* nx */
    uint64_t nodes;
    int node_budget;
    uint8_t *sol_out;
    int found;
    int *global_stop;
} Tier3Solver;

static inline void t3_enqueue(Tier3Solver *s, int v, uint8_t b) {
    if (s->val[v] == -1) {
        s->val[v] = (int8_t)b;
        s->trail[s->trail_sz++] = v;
    }
}

static void t3_rollback(Tier3Solver *s, int saved_sz) {
    while (s->trail_sz > saved_sz) {
        int v = s->trail[--s->trail_sz];
        s->val[v] = -1;
    }
}

/* Perform UP + GF(2) RREF fixpoint. Returns 1 if consistent, 0 if conflict. */
static int t3_propagate_fixpoint(Tier3Solver *s, int *all_cnf_sat_out) {
    const RelayBpInstance *inst = s->inst;
    int nv = inst->n_vars;
    int nx = inst->n_xors;
    int nw = s->n_words;
    int rref_done = 0;
    int last_rref_trail = -1;

    for (;;) {
        int changed = 0;
        int all_cnf_sat = 1;
        int prev_trail = s->trail_sz;

        /* 1. Exact Unit Propagation over all hard CNF clauses */
        for (int c = 0; c < inst->n_clauses; ++c) {
            const RelayBpClause *cl = &inst->clauses[c];
            if (!cl->is_hard) continue;
            int sat = 0, n_un = 0, last_lit = 0;
            for (int k = 0; k < cl->len; ++k) {
                int lit = inst->lits[cl->start + k];
                int v = (lit > 0) ? lit : -lit;
                int8_t tv = s->val[v];
                if (tv == -1) { n_un++; last_lit = lit; }
                else if ((lit > 0 && tv == 1) || (lit < 0 && tv == 0)) { sat = 1; break; }
            }
            if (sat) continue;
            if (n_un == 0) return 0; /* Conflict */
            all_cnf_sat = 0;
            if (n_un == 1) {
                int v = (last_lit > 0) ? last_lit : -last_lit;
                uint8_t need = (last_lit > 0) ? 1u : 0u;
                t3_enqueue(s, v, need);
                changed = 1;
            }
        }

        /* Skip duplicate RREF if already run and no new XOR-involved variable was assigned */
        int need_rref = 0;
        if (nx > 0) {
            if (!rref_done) need_rref = 1;
            else if (s->trail_sz > last_rref_trail) {
                for (int ti = last_rref_trail; ti < s->trail_sz; ++ti) {
                    int tv = s->trail[ti];
                    if (inst->vx_off[tv + 1] > inst->vx_off[tv]) { need_rref = 1; break; }
                }
            }
        }
        (void)prev_trail;

        /* 2. Exact GF(2) RREF over all XOR constraints */
        if (need_rref) {
            rref_done = 1;
            last_rref_trail = s->trail_sz;
            memset(s->xor_mat, 0, (size_t)nx * (size_t)nw * sizeof(uint64_t));
            for (int x = 0; x < nx; ++x) {
                const RelayBpXor *xr = &inst->xors[x];
                uint8_t r = (uint8_t)(xr->rhs & 1);
                uint64_t *row = s->xor_mat + (size_t)x * (size_t)nw;
                for (int k = 0; k < xr->len; ++k) {
                    int v = inst->xor_lits[xr->start + k];
                    int8_t tv = s->val[v];
                    if (tv >= 0) r ^= (uint8_t)(tv & 1);
                    else {
                        int col = v - 1;
                        row[col >> 6] ^= (1ULL << (col & 63));
                    }
                }
                s->xor_rhs[x] = r;
            }

            int r_idx = 0;
            for (int col = 0; col < nv && r_idx < nx; ++col) {
                int w = col >> 6;
                uint64_t bit = 1ULL << (col & 63);
                int piv = -1;
                for (int i = r_idx; i < nx; ++i) {
                    if (s->xor_mat[(size_t)i * (size_t)nw + w] & bit) { piv = i; break; }
                }
                if (piv < 0) continue;
                if (piv != r_idx) {
                    uint64_t *ra = s->xor_mat + (size_t)r_idx * (size_t)nw;
                    uint64_t *rb = s->xor_mat + (size_t)piv * (size_t)nw;
                    for (int k = 0; k < nw; ++k) { uint64_t tmp = ra[k]; ra[k] = rb[k]; rb[k] = tmp; }
                    uint8_t tr = s->xor_rhs[r_idx]; s->xor_rhs[r_idx] = s->xor_rhs[piv]; s->xor_rhs[piv] = tr;
                }
                uint64_t *rp = s->xor_mat + (size_t)r_idx * (size_t)nw;
                uint8_t prhs = s->xor_rhs[r_idx];
                for (int i = 0; i < nx; ++i) {
                    if (i == r_idx) continue;
                    uint64_t *ri = s->xor_mat + (size_t)i * (size_t)nw;
                    if (ri[w] & bit) {
                        for (int k = 0; k < nw; ++k) ri[k] ^= rp[k];
                        s->xor_rhs[i] ^= prhs;
                    }
                }
                s->piv_col[r_idx++] = col;
            }

            for (int i = r_idx; i < nx; ++i) {
                if (s->xor_rhs[i] & 1u) return 0; /* Inconsistent GF(2) 0 == 1 conflict */
            }
            for (int i = 0; i < r_idx; ++i) {
                const uint64_t *ri = s->xor_mat + (size_t)i * (size_t)nw;
                int pc = 0, last_col = -1;
                for (int k = 0; k < nw; ++k) {
                    uint64_t m = ri[k];
                    if (m) {
                        pc += jtech_popcnt32((uint32_t)m) + jtech_popcnt32((uint32_t)(m >> 32));
                        if (last_col < 0) last_col = (k << 6) + jtech_ctz64(m);
                    }
                }
                if (pc == 0 && (s->xor_rhs[i] & 1u)) return 0;
                if (pc == 1) {
                    int v = last_col + 1;
                    if (s->val[v] == -1) {
                        t3_enqueue(s, v, s->xor_rhs[i] & 1u);
                        changed = 1;
                    } else if ((s->val[v] & 1) != (s->xor_rhs[i] & 1)) {
                        return 0;
                    }
                }
            }
            last_rref_trail = s->trail_sz;
        }

        if (!changed) {
            if (all_cnf_sat_out) *all_cnf_sat_out = all_cnf_sat;
            return 1;
        }
    }
}

static int t3_dpll(Tier3Solver *s) {
    if (s->found || s->nodes >= (uint64_t)s->node_budget) return s->found;
    if (s->global_stop && ((s->nodes & 31ULL) == 0ULL)) {
        int gstop = 0;
        #pragma omp atomic read
        gstop = *(s->global_stop);
        if (gstop) return 0;
    }
    s->nodes++;

    int all_cnf_sat = 0;
    if (!t3_propagate_fixpoint(s, &all_cnf_sat)) return 0;

    const RelayBpInstance *inst = s->inst;
    int nv = inst->n_vars;

    /* If all hard CNF clauses already have a TRUE literal AND XOR RREF is consistent,
       free non-pivot variables + pivot back-substitution yields an exact 0-defect witness. */
    if (all_cnf_sat) {
        int nx = inst->n_xors;
        int nw = s->n_words;
        uint8_t *cand = (uint8_t *)malloc((size_t)(nv + 1));
        uint8_t *is_piv = (uint8_t *)calloc((size_t)(nv + 1), 1);
        for (int v = 1; v <= nv; ++v) {
            cand[v] = (s->val[v] >= 0) ? (uint8_t)s->val[v] : (uint8_t)((s->llr_pref[v] >= 0.0f) ? 1u : 0u);
        }
        /* Recompute RREF pivot columns and solve pivots cleanly from chosen free vars */
        for (int i = 0; i < nx; ++i) {
            const uint64_t *ri = s->xor_mat + (size_t)i * (size_t)nw;
            int piv = -1;
            for (int k = 0; k < nw; ++k) {
                if (ri[k]) { piv = (k << 6) + jtech_ctz64(ri[k]); break; }
            }
            if (piv >= 0) {
                int pv = piv + 1;
                is_piv[pv] = 1;
                uint8_t rhs = s->xor_rhs[i] & 1u;
                for (int k = 0; k < nw; ++k) {
                    uint64_t m = ri[k];
                    while (m) {
                        int b = jtech_ctz64(m);
                        int col = (k << 6) + b;
                        int v = col + 1;
                        if (v != pv) rhs ^= (cand[v] & 1u);
                        m &= (m - 1ULL);
                    }
                }
                cand[pv] = rhs;
            }
        }
        int uh = 0, ux = 0;
        relay_bp_eval(inst, cand, &uh, &ux, NULL);
        free(is_piv);
        if (uh == 0 && ux == 0) {
            memcpy(s->sol_out, cand, (size_t)(nv + 1));
            s->found = 1;
            free(cand);
            return 1;
        }
        free(cand);
    }

    /* Pick branch variable from shortest unsatisfied hard CNF clause */
    int best_v = 0, best_len = 1 << 28;
    for (int c = 0; c < inst->n_clauses; ++c) {
        const RelayBpClause *cl = &inst->clauses[c];
        if (!cl->is_hard) continue;
        int sat = 0, n_un = 0, first_un = 0;
        for (int k = 0; k < cl->len; ++k) {
            int lit = inst->lits[cl->start + k];
            int v = (lit > 0) ? lit : -lit;
            int8_t tv = s->val[v];
            if (tv == -1) { n_un++; if (!first_un) first_un = v; }
            else if ((lit > 0 && tv == 1) || (lit < 0 && tv == 0)) { sat = 1; break; }
        }
        if (!sat && n_un > 0 && n_un < best_len) {
            best_len = n_un;
            best_v = first_un;
            if (best_len == 2) break;
        }
    }
    if (best_v == 0) {
        for (int v = 1; v <= nv; ++v) {
            if (s->val[v] == -1) { best_v = v; break; }
        }
    }
    if (best_v == 0) return 0;

    uint8_t p0 = (s->llr_pref[best_v] >= 0.0f) ? 1u : 0u;
    int saved = s->trail_sz;
    t3_enqueue(s, best_v, p0);
    if (t3_dpll(s)) return 1;
    t3_rollback(s, saved);

    t3_enqueue(s, best_v, (uint8_t)(p0 ^ 1u));
    if (t3_dpll(s)) return 1;
    t3_rollback(s, saved);
    return 0;
}

static int run_tier3_single(
    const RelayBpInstance *inst,
    const float *llr_pref,
    int snap_nodes,
    uint8_t *sol_out,
    uint64_t *nodes_used,
    int *global_stop
) {
    int nv = inst->n_vars;
    int nx = inst->n_xors;
    int nw = (nv + 64) / 64;

    Tier3Solver s;
    memset(&s, 0, sizeof(s));
    s.inst = inst;
    s.llr_pref = llr_pref;
    s.val = (int8_t *)malloc((size_t)(nv + 1));
    s.trail = (int *)malloc((size_t)(nv + 1) * sizeof(int));
    s.n_words = nw;
    s.xor_mat = nx > 0 ? (uint64_t *)calloc((size_t)nx * (size_t)nw, sizeof(uint64_t)) : NULL;
    s.xor_rhs = nx > 0 ? (uint8_t *)calloc((size_t)nx, 1) : NULL;
    s.piv_col = nx > 0 ? (int *)calloc((size_t)nx, sizeof(int)) : NULL;
    s.sol_out = sol_out;
    s.global_stop = global_stop;

    /* Try backbone decimation thresholds (strong -> unconstrained) */
    const float taus[2] = {18.0f, 1e9f};
    int pass0_b = snap_nodes / 8;
    if (pass0_b > 256) pass0_b = 256;
    if (pass0_b < 64) pass0_b = 64;
    const int budgets[2] = {pass0_b, snap_nodes};
    int solved = 0;

    for (int pass = 0; pass < 2 && !solved; ++pass) {
        if (global_stop) {
            int gstop = 0;
            #pragma omp atomic read
            gstop = *global_stop;
            if (gstop) break;
        }
        memset(s.val, -1, (size_t)(nv + 1));
        s.trail_sz = 0;
        s.nodes = 0;
        s.node_budget = budgets[pass];
        s.found = 0;
        if (pass == 0) {
            for (int v = 1; v <= nv; ++v) {
                if (fabsf(llr_pref[v]) >= taus[pass]) {
                    t3_enqueue(&s, v, (llr_pref[v] >= 0.0f) ? 1u : 0u);
                }
            }
        }
        solved = t3_dpll(&s);
        *nodes_used += s.nodes;
    }

    free(s.val);
    free(s.trail);
    free(s.xor_mat);
    free(s.xor_rhs);
    free(s.piv_col);
    return solved;
}

static int run_tier3_snap(
    const RelayBpInstance *inst,
    const float *llr_pref,
    int snap_nodes,
    uint8_t *sol_out,
    uint64_t *nodes_used,
    int *global_stop
) {
    int nv = inst->n_vars;
    if (nv < 120) {
        return run_tier3_single(inst, llr_pref, snap_nodes, sol_out, nodes_used, global_stop);
    }

    /* Connected-component BFS over hard CNF clauses and XOR constraints */
    int *comp_id = (int *)malloc((size_t)(nv + 1) * sizeof(int));
    int *bfs_q = (int *)malloc((size_t)(nv + 1) * sizeof(int));
    int *v_map = (int *)malloc((size_t)(nv + 1) * sizeof(int));
    int *cl_seen = inst->n_clauses > 0 ? (int *)calloc((size_t)inst->n_clauses, sizeof(int)) : NULL;
    int *xr_seen = inst->n_xors > 0 ? (int *)calloc((size_t)inst->n_xors, sizeof(int)) : NULL;
    for (int v = 0; v <= nv; ++v) comp_id[v] = -1;

    int n_comps = 0;
    for (int start_v = 1; start_v <= nv; ++start_v) {
        if (comp_id[start_v] >= 0) continue;
        int cid = n_comps++;
        int qh = 0, qt = 0;
        comp_id[start_v] = cid;
        bfs_q[qt++] = start_v;
        while (qh < qt) {
            int u = bfs_q[qh++];
            for (int oi = inst->v_off[u]; oi < inst->v_off[u + 1]; ++oi) {
                int c = inst->v_cl[oi];
                if (!inst->clauses[c].is_hard || cl_seen[c]) continue;
                cl_seen[c] = 1;
                const RelayBpClause *cl = &inst->clauses[c];
                for (int k = 0; k < cl->len; ++k) {
                    int lit = inst->lits[cl->start + k];
                    int w = (lit > 0) ? lit : -lit;
                    if (comp_id[w] < 0) { comp_id[w] = cid; bfs_q[qt++] = w; }
                }
            }
            for (int oi = inst->vx_off[u]; oi < inst->vx_off[u + 1]; ++oi) {
                int x = inst->vx_id[oi];
                if (xr_seen[x]) continue;
                xr_seen[x] = 1;
                const RelayBpXor *xr = &inst->xors[x];
                for (int k = 0; k < xr->len; ++k) {
                    int w = inst->xor_lits[xr->start + k];
                    if (comp_id[w] < 0) { comp_id[w] = cid; bfs_q[qt++] = w; }
                }
            }
        }
    }

    if (n_comps <= 1) {
        free(comp_id); free(bfs_q); free(v_map); free(cl_seen); free(xr_seen);
        return run_tier3_single(inst, llr_pref, snap_nodes, sol_out, nodes_used, global_stop);
    }

    int all_ok = 1;
    uint8_t *merged = (uint8_t *)calloc((size_t)(nv + 1), 1);
    int tmp_lits[4096];

    for (int cid = 0; cid < n_comps && all_ok; ++cid) {
        int sub_nv = 0;
        for (int v = 1; v <= nv; ++v) {
            if (comp_id[v] == cid) { v_map[v] = ++sub_nv; }
            else v_map[v] = 0;
        }
        RelayBpInstance sub;
        relay_bp_init(&sub, sub_nv);
        float *sub_llr = (float *)calloc((size_t)(sub_nv + 1), sizeof(float));
        uint8_t *sub_sol = (uint8_t *)calloc((size_t)(sub_nv + 1), 1);
        for (int v = 1; v <= nv; ++v) if (v_map[v]) sub_llr[v_map[v]] = llr_pref[v];

        for (int c = 0; c < inst->n_clauses; ++c) {
            const RelayBpClause *cl = &inst->clauses[c];
            if (!cl->is_hard) continue;
            int lit0 = inst->lits[cl->start];
            int v0 = (lit0 > 0) ? lit0 : -lit0;
            if (comp_id[v0] != cid) continue;
            int n = cl->len < 4096 ? cl->len : 4096;
            for (int k = 0; k < n; ++k) {
                int lit = inst->lits[cl->start + k];
                int sv = v_map[(lit > 0) ? lit : -lit];
                tmp_lits[k] = (lit > 0) ? sv : -sv;
            }
            relay_bp_add_clause(&sub, tmp_lits, n, cl->weight, 1);
        }
        for (int x = 0; x < inst->n_xors; ++x) {
            const RelayBpXor *xr = &inst->xors[x];
            if (xr->len == 0) continue;
            int v0 = inst->xor_lits[xr->start];
            if (comp_id[v0] != cid) continue;
            int n = xr->len < 4096 ? xr->len : 4096;
            for (int k = 0; k < n; ++k) tmp_lits[k] = v_map[inst->xor_lits[xr->start + k]];
            relay_bp_add_xor(&sub, tmp_lits, n, xr->rhs);
        }

        if (sub.n_clauses == 0 && sub.n_xors == 0) {
            for (int v = 1; v <= nv; ++v) if (v_map[v]) merged[v] = (llr_pref[v] >= 0.0f) ? 1u : 0u;
        } else {
            relay_bp_finalize(&sub);
            if (!run_tier3_single(&sub, sub_llr, snap_nodes, sub_sol, nodes_used, global_stop)) {
                all_ok = 0;
            } else {
                for (int v = 1; v <= nv; ++v) if (v_map[v]) merged[v] = sub_sol[v_map[v]];
            }
        }
        free(sub_llr);
        free(sub_sol);
        relay_bp_free(&sub);
    }

    if (all_ok) memcpy(sol_out, merged, (size_t)(nv + 1));
    free(merged); free(comp_id); free(bfs_q); free(v_map); free(cl_seen); free(xr_seen);
    return all_ok;
}

int relay_bp_solve(const RelayBpInstance *inst, const RelayBpConfig *cfg_in, RelayBpResult *res) {
    RelayBpConfig cfg;
    if (cfg_in) cfg = *cfg_in; else relay_bp_config_default(&cfg);
    memset(res, 0, sizeof(*res));

    double t0 = jtech_now_sec();
    int nv = inst->n_vars;
    int nc = inst->n_clauses;
    int nx = inst->n_xors;
    int n_threads = cfg.n_threads > 0 ? cfg.n_threads : 1;
    int restarts = cfg.restarts > 0 ? cfg.restarts : 1;
    int bp_iters = cfg.bp_iters > 0 ? cfg.bp_iters : 4;

    res->model = (uint8_t *)calloc((size_t)(nv + 1), 1);
    res->unsat_hard = inst->n_hard + 1;
    res->unsat_xor = nx + 1;
    res->soft_unsat_weight = UINT64_MAX;

    float gam_arr[16], beta_arr[16];
    for (int l = 0; l < 16; ++l) {
        gam_arr[l] = 0.35f + 0.55f * ((float)l / 15.0f);
        beta_arr[l] = 0.10f + 0.50f * ((float)((l * 7) % 16) / 15.0f);
    }
    const v16f vzero = v16f_zero();
    const v16f vone = v16f_set1(1.0f);
    const v16f vminus1 = v16f_set1(-1.0f);
    const v16f vabs_mask = v16i_as_f(v16i_set1(0x7FFFFFFFu));
    const v16f vclamp_hi = v16f_set1(30.0f);
    const v16f vclamp_lo = v16f_set1(-30.0f);
    const v16f valpha = v16f_set1(0.75f);
    const v16f vgam = v16f_loadu(gam_arr);
    const v16f vbeta = v16f_loadu(beta_arr);
    const v16f vone_m_g = v16f_sub(vone, vgam);

    int solved_zero = 0;
    uint64_t total_lanes = 0, total_snaps = 0, total_dpll = 0;

    #pragma omp parallel num_threads(n_threads)
    {
        v16f *v2c = inst->total_lits > 0 ? (v16f *)calloc((size_t)inst->total_lits, sizeof(v16f)) : NULL;
        v16f *c2v = inst->total_lits > 0 ? (v16f *)calloc((size_t)inst->total_lits, sizeof(v16f)) : NULL;
        v16f *xv2c = inst->total_xor_lits > 0 ? (v16f *)calloc((size_t)inst->total_xor_lits, sizeof(v16f)) : NULL;
        v16f *xc2v = inst->total_xor_lits > 0 ? (v16f *)calloc((size_t)inst->total_xor_lits, sizeof(v16f)) : NULL;
        v16f *marg = (v16f *)calloc((size_t)(nv + 1), sizeof(v16f));
        v16f *mem_prev = (v16f *)calloc((size_t)(nv + 1), sizeof(v16f));

        uint8_t *cand = (uint8_t *)calloc((size_t)(nv + 1), 1);
        float *llr_lane = (float *)calloc((size_t)(nv + 1), sizeof(float));

        #pragma omp for schedule(dynamic, 1)
        for (int rst = 0; rst < restarts; ++rst) {
            int done = 0;
            #pragma omp atomic read
            done = solved_zero;
            if (done) continue;

            uint64_t rng = cfg.seed ^ ((uint64_t)(rst + 1) * 0x9e3779b97f4a7c15ULL);
            if (v2c) memset(v2c, 0, (size_t)inst->total_lits * sizeof(v16f));
            if (c2v) memset(c2v, 0, (size_t)inst->total_lits * sizeof(v16f));
            if (xv2c) memset(xv2c, 0, (size_t)inst->total_xor_lits * sizeof(v16f));
            if (xc2v) memset(xc2v, 0, (size_t)inst->total_xor_lits * sizeof(v16f));

            for (int v = 1; v <= nv; ++v) {
                float mp[16];
                for (int l = 0; l < 16; ++l) {
                    float r = ((float)(rbp_sm64(&rng) & 1023ULL) / 1024.0f) - 0.5f;
                    mp[l] = inst->soft_bias[v] * 0.1f * beta_arr[l] + r * 0.5f;
                }
                mem_prev[v] = v16f_loadu(mp);
                marg[v] = mem_prev[v];
            }

            for (int it = 0; it < bp_iters; ++it) {
                /* 1. CNF v2c and c2v */
                for (int c = 0; c < nc; ++c) {
                    const RelayBpClause *cl = &inst->clauses[c];
                    if (!cl->is_hard && cl->len == 1) continue;
                    for (int k = 0; k < cl->len; ++k) {
                        int slot = cl->start + k;
                        int lit = inst->lits[slot];
                        int v = (lit > 0) ? lit : -lit;
                        v16f ext = v16f_sub(marg[v], c2v[slot]);
                        v2c[slot] = (lit < 0) ? v16f_sub(vzero, ext) : ext;
                    }
                    v16f cap = cl->is_hard ? vclamp_hi : v16f_mul(vbeta, v16f_set1((float)((cl->weight > 30ULL) ? 30ULL : cl->weight)));
                    for (int k = 0; k < cl->len; ++k) {
                        v16f min_alt = v16f_set1(1e6f);
                        for (int j = 0; j < cl->len; ++j) {
                            if (j == k) continue;
                            v16f alt = v16f_max(vzero, v2c[cl->start + j]);
                            min_alt = v16f_min(min_alt, alt);
                        }
                        v16f msg_lit = v16f_min(cap, v16f_mul(valpha, min_alt));
                        int slot = cl->start + k;
                        int lit = inst->lits[slot];
                        c2v[slot] = (lit > 0) ? msg_lit : v16f_sub(vzero, msg_lit);
                    }
                }

                /* 2. Native GF(2) XOR parity Min-Sum (LLR convention >0 => x=1 -> sign -1.0f) */
                for (int x = 0; x < nx; ++x) {
                    const RelayBpXor *xr = &inst->xors[x];
                    if (xr->len == 0) continue;
                    v16f tot_sign = (xr->rhs & 1) ? vminus1 : vone;
                    v16f min1 = v16f_set1(1e6f);
                    v16f min2 = v16f_set1(1e6f);
                    for (int k = 0; k < xr->len; ++k) {
                        int slot = xr->start + k;
                        int v = inst->xor_lits[slot];
                        v16f ext = v16f_sub(marg[v], xc2v[slot]);
                        xv2c[slot] = ext;
                        v16f inv_sgn = v16f_select(v16f_cmp_lt_cond(ext, vzero), vone, vminus1);
                        tot_sign = v16f_mul(tot_sign, inv_sgn);
                        v16f mag = v16i_as_f(v16i_and(v16f_as_i(ext), v16f_as_i(vabs_mask)));
                        v16cond lt1 = v16f_cmp_lt_cond(mag, min1);
                        min2 = v16f_select(lt1, min1, v16f_min(min2, mag));
                        min1 = v16f_select(lt1, mag, min1);
                    }
                    for (int k = 0; k < xr->len; ++k) {
                        int slot = xr->start + k;
                        v16f ext = xv2c[slot];
                        v16f inv_sgn = v16f_select(v16f_cmp_lt_cond(ext, vzero), vone, vminus1);
                        v16f ext_s = v16f_mul(tot_sign, inv_sgn);
                        v16f mag = v16i_as_f(v16i_and(v16f_as_i(ext), v16f_as_i(vabs_mask)));
                        v16f use_m = v16f_select(v16f_cmp_eq_cond(mag, min1), min2, min1);
                        use_m = v16f_min(vclamp_hi, v16f_mul(valpha, use_m));
                        /* If other vars + rhs require v=1 (ext_s == -1.0f < 0), emit +use_m; else -use_m */
                        v16f msg_pos = v16f_select(v16f_cmp_lt_cond(ext_s, vzero), use_m, v16f_sub(vzero, use_m));
                        xc2v[slot] = msg_pos;
                    }
                }

                /* 3. Marginal + Disordered Relay Inertia update */
                for (int v = 1; v <= nv; ++v) {
                    v16f tot = v16f_fmadd(v16f_set1(inst->soft_bias[v] * 0.25f), vbeta, v16f_mul(vgam, mem_prev[v]));
                    for (int oi = inst->v_off[v]; oi < inst->v_off[v + 1]; ++oi) {
                        tot = v16f_add(tot, c2v[inst->v_slot[oi]]);
                    }
                    for (int oi = inst->vx_off[v]; oi < inst->vx_off[v + 1]; ++oi) {
                        tot = v16f_add(tot, xc2v[inst->vx_slot[oi]]);
                    }
                    marg[v] = v16f_min(vclamp_hi, v16f_max(vclamp_lo, tot));
                    mem_prev[v] = v16f_fmadd(vone_m_g, marg[v], v16f_mul(vgam, mem_prev[v]));
                }
            }

            /* Decode all 16 SIMD lanes first, track best lane, then run Tier-3 only on eligible/best lanes */
            int best_lane = 0;
            int best_lane_def = 1 << 28;
            int lane_def[16];
            float lane_vals[16];

            for (int lane = 0; lane < 16; ++lane) {
                #pragma omp atomic
                total_lanes++;

                for (int v = 1; v <= nv; ++v) {
                    v16f_storeu(lane_vals, marg[v]);
                    cand[v] = (lane_vals[lane] >= 0.0f) ? 1u : 0u;
                }
                int uh = 0, ux = 0;
                uint64_t usw = 0;
                relay_bp_eval(inst, cand, &uh, &ux, &usw);
                if (uh > 0 && nx == 0 && cfg.walksat_flips > 0) {
                    walksat_polish(inst, cand, &rng, cfg.walksat_flips);
                    relay_bp_eval(inst, cand, &uh, &ux, &usw);
                }
                int def = uh + ux;
                lane_def[lane] = def;
                if (def < best_lane_def) { best_lane_def = def; best_lane = lane; }

                #pragma omp critical
                {
                    int prev_def = res->unsat_hard + res->unsat_xor;
                    if (def < prev_def || (def == prev_def && usw < res->soft_unsat_weight)) {
                        res->unsat_hard = uh;
                        res->unsat_xor = ux;
                        res->soft_unsat_weight = usw;
                        memcpy(res->model, cand, (size_t)(nv + 1));
                        if (def == 0 && (inst->n_hard == inst->n_clauses || usw == 0)) {
                            #pragma omp atomic write
                            solved_zero = 1;
                        }
                    }
                }
                #pragma omp atomic read
                done = solved_zero;
                if (done) break;
            }

            if (!done && best_lane_def > 0) {
                for (int pass = 0; pass < 16; ++pass) {
                    int lane = (best_lane + pass) & 15;
                    if (pass > 0 && lane_def[lane] > cfg.snap_thresh) continue;
                    #pragma omp atomic read
                    done = solved_zero;
                    if (done) break;

                    for (int v = 1; v <= nv; ++v) {
                        v16f_storeu(lane_vals, marg[v]);
                        llr_lane[v] = lane_vals[lane];
                        cand[v] = (lane_vals[lane] >= 0.0f) ? 1u : 0u;
                    }
                    #pragma omp atomic
                    total_snaps++;
                    uint64_t nodes_used = 0;
                    if (run_tier3_snap(inst, llr_lane, cfg.snap_nodes, cand, &nodes_used, &solved_zero)) {
                        int uh = 0, ux = 0; uint64_t usw = 0;
                        relay_bp_eval(inst, cand, &uh, &ux, &usw);
                        #pragma omp critical
                        {
                            int def = uh + ux;
                            int prev_def = res->unsat_hard + res->unsat_xor;
                            if (def < prev_def || (def == prev_def && usw < res->soft_unsat_weight)) {
                                res->unsat_hard = uh;
                                res->unsat_xor = ux;
                                res->soft_unsat_weight = usw;
                                res->used_tier3_snap = 1;
                                memcpy(res->model, cand, (size_t)(nv + 1));
                                if (def == 0) {
                                    #pragma omp atomic write
                                    solved_zero = 1;
                                }
                            }
                        }
                    }
                    #pragma omp atomic
                    total_dpll += nodes_used;
                }
            }
        }

        free(v2c); free(c2v); free(xv2c); free(xc2v);
        free(marg); free(mem_prev); free(cand); free(llr_lane);
    }

    /* Final raw verification */
    relay_bp_eval(inst, res->model, &res->unsat_hard, &res->unsat_xor, &res->soft_unsat_weight);
    res->lanes_executed = total_lanes;
    res->snap_calls = total_snaps;
    res->dpll_nodes = total_dpll;
    res->elapsed_ms = (jtech_now_sec() - t0) * 1000.0;
    return (res->unsat_hard == 0 && res->unsat_xor == 0 && res->lanes_executed > 0) ? 0 : 3;
}

void relay_bp_result_free(RelayBpResult *res) {
    if (!res) return;
    free(res->model);
    res->model = NULL;
}

#ifdef RELAY_BP_CLI_MAIN
int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <instance.wcnf> [--iters N] [--restarts N] [--threads T] [--snap-thresh K] [--snap-nodes N] [--seed S] [--dump-model path]\n", argv[0]);
        return 1;
    }
    const char *path = argv[1];
    RelayBpConfig cfg;
    relay_bp_config_default(&cfg);
    const char *dump_path = NULL;

    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) cfg.bp_iters = atoi(argv[++i]);
        else if (strcmp(argv[i], "--restarts") == 0 && i + 1 < argc) cfg.restarts = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) cfg.n_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--snap-thresh") == 0 && i + 1 < argc) cfg.snap_thresh = atoi(argv[++i]);
        else if (strcmp(argv[i], "--snap-nodes") == 0 && i + 1 < argc) cfg.snap_nodes = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) cfg.seed = strtoull(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--dump-model") == 0 && i + 1 < argc) dump_path = argv[++i];
    }

    RelayBpInstance inst;
    if (relay_bp_load_wcnf(path, &inst) != 0) {
        fprintf(stderr, "Failed to parse WCNF/CNF file: %s\n", path);
        return 2;
    }

    RelayBpResult res;
    int rc = relay_bp_solve(&inst, &cfg, &res);
    uint32_t isa = hadukenn_detect_isa_caps();

    if (res.lanes_executed == 0) {
        fprintf(stderr, "FATAL: zero SIMD solver lanes executed\n");
        relay_bp_result_free(&res);
        relay_bp_free(&inst);
        return 1;
    }

    printf(
        "RELAY_BP_V45[hal=%s isa=0x%x thr=%d]: vars=%d clauses=%d xors=%d unsat_hard=%d unsat_xor=%d soft_unsat_weight=%llu lanes=%llu snap_calls=%llu dpll_nodes=%llu time=%.3fms\n",
        hadukenn_active_simd_backend(), isa, cfg.n_threads, inst.n_vars, inst.n_clauses, inst.n_xors,
        res.unsat_hard, res.unsat_xor, (unsigned long long)res.soft_unsat_weight,
        (unsigned long long)res.lanes_executed, (unsigned long long)res.snap_calls,
        (unsigned long long)res.dpll_nodes, res.elapsed_ms
    );

    if (dump_path) {
        FILE *fp = fopen(dump_path, "w");
        if (!fp) {
            fprintf(stderr, "Failed to write model to %s\n", dump_path);
            relay_bp_result_free(&res);
            relay_bp_free(&inst);
            return 2;
        }
        fprintf(fp, "v");
        for (int v = 1; v <= inst.n_vars; ++v) {
            fprintf(fp, " %d", res.model[v] ? v : -v);
        }
        fprintf(fp, " 0\n");
        fclose(fp);
    }

    relay_bp_result_free(&res);
    relay_bp_free(&inst);
    return rc;
}
#endif
