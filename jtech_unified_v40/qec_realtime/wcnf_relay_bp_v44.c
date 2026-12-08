#define _CRT_SECURE_NO_WARNINGS
/*
 * wcnf_relay_bp_v44.c
 * Track C / MaxSAT Solver: 16-Lane SIMD (AVX-512 / ARM64 NEON via simd16_hal.h)
 * Disordered Relay-BP + Hard-Clause WalkSAT Polishing for WCNF / GF(2) Bilinear instances.
 * Supports legacy `p wcnf <nvars> <nclauses> <top>` and modern `h <lits> 0` formats.
 */
#include "tri_machine_hal.h"
#include "platform_compat.h"
#include "simd16_hal.h"
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint64_t weight;
    int is_hard;
    int start;
    int len;
} WcnfClause;

typedef struct {
    int n_vars;
    int n_clauses;
    uint64_t top_weight;
    int total_lits;
    int *lits;          /* signed 1-based literals stored flat */
    WcnfClause *clauses;
    /* Variable-to-clause CSR */
    int *v_off;
    int *v_cl;          /* clause index */
    int *v_slot;        /* literal index inside lits[] */
    int8_t *v_sign;     /* +1 or -1 */
    float *soft_bias;   /* summed unit soft bias per var (positive favours x=1) */
} WcnfInstance;

static inline uint64_t sm64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void free_wcnf(WcnfInstance *inst) {
    free(inst->lits);
    free(inst->clauses);
    free(inst->v_off);
    free(inst->v_cl);
    free(inst->v_slot);
    free(inst->v_sign);
    free(inst->soft_bias);
    memset(inst, 0, sizeof(*inst));
}

static int parse_wcnf_file(const char *path, WcnfInstance *inst) {
    memset(inst, 0, sizeof(*inst));
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;

    int cl_cap = 1024, lit_cap = 4096;
    inst->clauses = (WcnfClause *)malloc((size_t)cl_cap * sizeof(WcnfClause));
    inst->lits = (int *)malloc((size_t)lit_cap * sizeof(int));
    if (!inst->clauses || !inst->lits) { fclose(fp); free_wcnf(inst); return -2; }

    char line[65536];
    int has_header = 0;
    int max_var = 0;

    while (fgets(line, sizeof(line), fp)) {
        char *p = line;
        while (*p && isspace((unsigned char)*p)) ++p;
        if (*p == '\0' || *p == 'c') continue;
        if (*p == 'p') {
            int nv = 0, nc = 0;
            uint64_t top = 0;
            if (sscanf(p, "p wcnf %d %d %llu", &nv, &nc, (unsigned long long *)&top) >= 2) {
                has_header = 1;
                max_var = nv;
                inst->top_weight = (top > 0) ? top : (1ULL << 60);
            }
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

        if (inst->n_clauses >= cl_cap) {
            cl_cap *= 2;
            inst->clauses = (WcnfClause *)realloc(inst->clauses, (size_t)cl_cap * sizeof(WcnfClause));
        }
        int start = inst->total_lits;
        int len = 0;
        while (*p) {
            while (*p && isspace((unsigned char)*p)) ++p;
            if (!*p) break;
            char *endp = NULL;
            long lit = strtol(p, &endp, 10);
            if (endp == p) break;
            p = endp;
            if (lit == 0) break;
            int v = (lit > 0) ? (int)lit : (int)(-lit);
            if (v > max_var) max_var = v;
            if (inst->total_lits >= lit_cap) {
                lit_cap *= 2;
                inst->lits = (int *)realloc(inst->lits, (size_t)lit_cap * sizeof(int));
            }
            inst->lits[inst->total_lits++] = (int)lit;
            len++;
        }
        if (len > 0) {
            inst->clauses[inst->n_clauses++] = (WcnfClause){weight, is_hard, start, len};
        }
    }
    fclose(fp);

    inst->n_vars = max_var;
    if (inst->n_vars <= 0 || inst->n_clauses <= 0) {
        free_wcnf(inst);
        return -3;
    }

    inst->v_off = (int *)calloc((size_t)(inst->n_vars + 2), sizeof(int));
    inst->soft_bias = (float *)calloc((size_t)(inst->n_vars + 1), sizeof(float));
    int *deg = (int *)calloc((size_t)(inst->n_vars + 1), sizeof(int));

    for (int c = 0; c < inst->n_clauses; ++c) {
        const WcnfClause *cl = &inst->clauses[c];
        if (!cl->is_hard && cl->len == 1) {
            int lit = inst->lits[cl->start];
            int v = (lit > 0) ? lit : -lit;
            float w = (float)((cl->weight > 1000000ULL) ? 1000000ULL : cl->weight);
            inst->soft_bias[v] += (lit > 0) ? w : -w;
        }
        for (int k = 0; k < cl->len; ++k) {
            int lit = inst->lits[cl->start + k];
            int v = (lit > 0) ? lit : -lit;
            deg[v]++;
        }
    }
    for (int v = 1; v <= inst->n_vars; ++v) inst->v_off[v + 1] = inst->v_off[v] + deg[v];
    int total_occ = inst->v_off[inst->n_vars + 1];
    inst->v_cl = (int *)malloc((size_t)total_occ * sizeof(int));
    inst->v_slot = (int *)malloc((size_t)total_occ * sizeof(int));
    inst->v_sign = (int8_t *)malloc((size_t)total_occ * sizeof(int8_t));
    int *cur = (int *)malloc((size_t)(inst->n_vars + 1) * sizeof(int));
    memcpy(cur, inst->v_off, (size_t)(inst->n_vars + 1) * sizeof(int));

    for (int c = 0; c < inst->n_clauses; ++c) {
        const WcnfClause *cl = &inst->clauses[c];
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
    free(cur);
    free(deg);
    return 0;
}

static void eval_solution(
    const WcnfInstance *inst,
    const uint8_t *assign,
    int *unsat_hard_out,
    uint64_t *unsat_soft_w_out
) {
    int uh = 0;
    uint64_t usw = 0;
    for (int c = 0; c < inst->n_clauses; ++c) {
        const WcnfClause *cl = &inst->clauses[c];
        int sat = 0;
        for (int k = 0; k < cl->len; ++k) {
            int lit = inst->lits[cl->start + k];
            int v = (lit > 0) ? lit : -lit;
            uint8_t val = assign[v];
            if ((lit > 0 && val == 1) || (lit < 0 && val == 0)) {
                sat = 1;
                break;
            }
        }
        if (!sat) {
            if (cl->is_hard) uh++;
            else usw += cl->weight;
        }
    }
    *unsat_hard_out = uh;
    *unsat_soft_w_out = usw;
}

static void walksat_polish(const WcnfInstance *inst, uint8_t *assign, uint64_t *rng, int max_flips) {
    int nv = inst->n_vars;
    int nc = inst->n_clauses;
    int *sat_cnt = (int *)calloc((size_t)nc, sizeof(int));
    int *unsat_list = (int *)malloc((size_t)nc * sizeof(int));
    int *unsat_pos = (int *)malloc((size_t)nc * sizeof(int));
    int n_unsat_hard = 0;

    for (int c = 0; c < nc; ++c) {
        unsat_pos[c] = -1;
        const WcnfClause *cl = &inst->clauses[c];
        int sc = 0;
        for (int k = 0; k < cl->len; ++k) {
            int lit = inst->lits[cl->start + k];
            int v = (lit > 0) ? lit : -lit;
            if ((lit > 0 && assign[v]) || (lit < 0 && !assign[v])) sc++;
        }
        sat_cnt[c] = sc;
        if (cl->is_hard && sc == 0) {
            unsat_pos[c] = n_unsat_hard;
            unsat_list[n_unsat_hard++] = c;
        }
    }

    for (int step = 0; step < max_flips && n_unsat_hard > 0; ++step) {
        int c = unsat_list[sm64(rng) % (uint64_t)n_unsat_hard];
        const WcnfClause *cl = &inst->clauses[c];
        int best_v = 1;
        int best_break = 1 << 28;
        int zero_cands[64];
        int n_zero = 0;

        for (int k = 0; k < cl->len; ++k) {
            int lit = inst->lits[cl->start + k];
            int v = (lit > 0) ? lit : -lit;
            int brk = 0;
            uint8_t cur_val = assign[v];
            for (int oi = inst->v_off[v]; oi < inst->v_off[v + 1]; ++oi) {
                int oc = inst->v_cl[oi];
                if (!inst->clauses[oc].is_hard) continue;
                int was_true = (inst->v_sign[oi] > 0) ? (cur_val == 1) : (cur_val == 0);
                if (was_true && sat_cnt[oc] == 1) brk++;
            }
            if (brk == 0 && n_zero < 64) zero_cands[n_zero++] = v;
            if (brk < best_break) { best_break = brk; best_v = v; }
        }
        int flip_v = (n_zero > 0) ? zero_cands[sm64(rng) % (uint64_t)n_zero]
                                  : (((sm64(rng) & 7ULL) == 0) ? abs(inst->lits[cl->start + (int)(sm64(rng) % (uint64_t)cl->len)]) : best_v);
        if (flip_v < 1 || flip_v > nv) continue;

        uint8_t old_val = assign[flip_v];
        assign[flip_v] = (uint8_t)(old_val ^ 1u);
        for (int oi = inst->v_off[flip_v]; oi < inst->v_off[flip_v + 1]; ++oi) {
            int oc = inst->v_cl[oi];
            int was_true = (inst->v_sign[oi] > 0) ? (old_val == 1) : (old_val == 0);
            int prev_sc = sat_cnt[oc];
            int new_sc = was_true ? (prev_sc - 1) : (prev_sc + 1);
            sat_cnt[oc] = new_sc;
            if (inst->clauses[oc].is_hard) {
                if (prev_sc == 0 && new_sc > 0) {
                    int pos = unsat_pos[oc];
                    int last_c = unsat_list[--n_unsat_hard];
                    unsat_list[pos] = last_c;
                    unsat_pos[last_c] = pos;
                    unsat_pos[oc] = -1;
                } else if (prev_sc > 0 && new_sc == 0 && unsat_pos[oc] < 0) {
                    unsat_pos[oc] = n_unsat_hard;
                    unsat_list[n_unsat_hard++] = oc;
                }
            }
        }
    }

    free(sat_cnt);
    free(unsat_list);
    free(unsat_pos);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <instance.wcnf> [bp_iters=32] [walksat_flips=200000]\n", argv[0]);
        return 1;
    }
    const char *path = argv[1];
    int bp_iters = (argc > 2) ? atoi(argv[2]) : 32;
    int max_flips = (argc > 3) ? atoi(argv[3]) : 200000;
    if (bp_iters < 4) bp_iters = 4;

    WcnfInstance inst;
    if (parse_wcnf_file(path, &inst) != 0) {
        fprintf(stderr, "Failed to parse WCNF file: %s\n", path);
        return 2;
    }

    double t0 = jtech_now_sec();
    uint32_t isa = hadukenn_detect_isa_caps();

    /* 16-lane disordered Relay-BP over signed factor graph */
    v16f *v2c = (v16f *)calloc((size_t)inst.total_lits, sizeof(v16f));
    v16f *c2v = (v16f *)calloc((size_t)inst.total_lits, sizeof(v16f));
    v16f *marg = (v16f *)calloc((size_t)(inst.n_vars + 1), sizeof(v16f));
    v16f *gamma_v = (v16f *)calloc((size_t)(inst.n_vars + 1), sizeof(v16f));
    v16f *mem_prev = (v16f *)calloc((size_t)(inst.n_vars + 1), sizeof(v16f));

    uint64_t rng = 0x9e3779b97f4a7c15ULL ^ (uint64_t)inst.n_vars * 2654435761ULL;
    for (int v = 1; v <= inst.n_vars; ++v) {
        float gam[16], mp[16];
        for (int l = 0; l < 16; ++l) {
            /* Disordered negative/positive relay damping across the 16 replicas */
            float r = (float)(sm64(&rng) & 1023ULL) / 1024.0f;
            gam[l] = -0.15f + 0.85f * r;
            mp[l] = inst.soft_bias[v] * 0.1f + (r - 0.5f) * 0.25f;
        }
        gamma_v[v] = v16f_loadu(gam);
        mem_prev[v] = v16f_loadu(mp);
        marg[v] = mem_prev[v];
    }

    const v16f vzero = v16f_zero();
    const v16f vone = v16f_set1(1.0f);
    const v16f vclamp_hi = v16f_set1(30.0f);
    const v16f vclamp_lo = v16f_set1(-30.0f);
    const v16f valpha = v16f_set1(0.75f);

    for (int it = 0; it < bp_iters; ++it) {
        /* Variable-to-clause message pass */
        for (int c = 0; c < inst.n_clauses; ++c) {
            const WcnfClause *cl = &inst.clauses[c];
            if (!cl->is_hard && cl->len == 1) continue;
            for (int k = 0; k < cl->len; ++k) {
                int slot = cl->start + k;
                int lit = inst.lits[slot];
                int v = (lit > 0) ? lit : -lit;
                v16f m_ext = v16f_sub(marg[v], c2v[slot]);
                if (lit < 0) m_ext = v16f_sub(vzero, m_ext); /* log(P(lit=1)/P(lit=0)) */
                v2c[slot] = m_ext;
            }
        }

        /* Clause-to-variable Disjunctive Min-Sum pass across 16 parallel replicas */
        for (int c = 0; c < inst.n_clauses; ++c) {
            const WcnfClause *cl = &inst.clauses[c];
            if (!cl->is_hard && cl->len == 1) continue;
            v16f cap = cl->is_hard ? vclamp_hi : v16f_set1((float)((cl->weight > 30ULL) ? 30ULL : cl->weight));
            for (int k = 0; k < cl->len; ++k) {
                /* Satisfaction incentive from other literals being false -> force lit k true */
                v16f min_alt = v16f_set1(1e6f);
                for (int j = 0; j < cl->len; ++j) {
                    if (j == k) continue;
                    /* Disjointness cost if lit j is true (+v2c) vs false (max(0, v2c)) */
                    v16f alt = v16f_max(vzero, v2c[cl->start + j]);
                    min_alt = v16f_min(min_alt, alt);
                }
                v16f msg_lit = v16f_min(cap, v16f_mul(valpha, min_alt));
                int slot = cl->start + k;
                int lit = inst.lits[slot];
                c2v[slot] = (lit > 0) ? msg_lit : v16f_sub(vzero, msg_lit);
            }
        }

        /* Marginal update + disordered Relay memory */
        for (int v = 1; v <= inst.n_vars; ++v) {
            v16f tot = v16f_add(v16f_set1(inst.soft_bias[v] * 0.25f), v16f_mul(gamma_v[v], mem_prev[v]));
            for (int oi = inst.v_off[v]; oi < inst.v_off[v + 1]; ++oi) {
                tot = v16f_add(tot, c2v[inst.v_slot[oi]]);
            }
            v16f one_m_g = v16f_sub(vone, gamma_v[v]);
            marg[v] = v16f_min(vclamp_hi, v16f_max(vclamp_lo, tot));
            mem_prev[v] = v16f_fmadd(one_m_g, marg[v], v16f_mul(gamma_v[v], mem_prev[v]));
        }
    }

    /* Decode all 16 BP lanes + WalkSAT polish, retain best solution */
    uint8_t *best_assign = (uint8_t *)calloc((size_t)(inst.n_vars + 1), 1);
    uint8_t *cand_assign = (uint8_t *)calloc((size_t)(inst.n_vars + 1), 1);
    int best_uh = inst.n_clauses + 1;
    uint64_t best_usw = UINT64_MAX;

    float lane_buf[16];
    for (int lane = 0; lane < 16; ++lane) {
        for (int v = 1; v <= inst.n_vars; ++v) {
            v16f_storeu(lane_buf, marg[v]);
            cand_assign[v] = (lane_buf[lane] >= 0.0f) ? 1u : 0u;
        }
        int uh = 0;
        uint64_t usw = 0;
        eval_solution(&inst, cand_assign, &uh, &usw);
        if (uh > 0) {
            walksat_polish(&inst, cand_assign, &rng, max_flips);
            eval_solution(&inst, cand_assign, &uh, &usw);
        }
        if (uh < best_uh || (uh == best_uh && usw < best_usw)) {
            best_uh = uh;
            best_usw = usw;
            memcpy(best_assign, cand_assign, (size_t)(inst.n_vars + 1));
            if (best_uh == 0 && best_usw == 0) break;
        }
    }

    double elapsed_ms = (jtech_now_sec() - t0) * 1000.0;
    printf(
        "WCNF_RELAY_BP_V44[hal=%s isa=0x%x]: vars=%d clauses=%d unsat_hard=%d soft_unsat_weight=%llu time=%.3fms\n",
        hadukenn_active_simd_backend(), isa, inst.n_vars, inst.n_clauses, best_uh,
        (unsigned long long)best_usw, elapsed_ms
    );

    free(cand_assign);
    free(best_assign);
    free(v2c);
    free(c2v);
    free(marg);
    free(gamma_v);
    free(mem_prev);
    free_wcnf(&inst);
    return (best_uh == 0) ? 0 : 3;
}
