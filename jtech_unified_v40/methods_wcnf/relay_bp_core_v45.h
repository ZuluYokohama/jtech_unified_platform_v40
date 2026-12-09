#ifndef JTECH_RELAY_BP_CORE_V45_H
#define JTECH_RELAY_BP_CORE_V45_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint64_t weight;
    int is_hard;
    int start;
    int len;
} RelayBpClause;

typedef struct {
    int rhs;
    int start;
    int len;
} RelayBpXor;

typedef struct {
    int n_vars;
    int n_clauses;
    int n_hard;
    int n_xors;
    uint64_t top_weight;
    int total_lits;
    int total_xor_lits;
    int *lits;
    RelayBpClause *clauses;
    int *xor_lits;
    RelayBpXor *xors;
    int cl_cap;
    int lit_cap;
    int xor_cap;
    int xor_lit_cap;
    /* Variable-to-clause CSR */
    int *v_off;
    int *v_cl;
    int *v_slot;
    int8_t *v_sign;
    /* Variable-to-XOR CSR */
    int *vx_off;
    int *vx_id;
    int *vx_slot;
    float *soft_bias;
} RelayBpInstance;

typedef struct {
    int bp_iters;
    int restarts;
    int n_threads;
    int snap_thresh;
    int snap_nodes;
    int walksat_flips;
    uint64_t seed;
} RelayBpConfig;

typedef struct {
    int unsat_hard;
    int unsat_xor;
    uint64_t soft_unsat_weight;
    uint64_t lanes_executed;
    uint64_t snap_calls;
    uint64_t dpll_nodes;
    int used_tier3_snap;
    double elapsed_ms;
    uint8_t *model;
} RelayBpResult;

void relay_bp_config_default(RelayBpConfig *cfg);
void relay_bp_init(RelayBpInstance *inst, int n_vars);
int  relay_bp_add_clause(RelayBpInstance *inst, const int *lits, int len, uint64_t weight, int is_hard);
int  relay_bp_add_xor(RelayBpInstance *inst, const int *lits, int len, int rhs);
int  relay_bp_finalize(RelayBpInstance *inst);
int  relay_bp_load_wcnf(const char *path, RelayBpInstance *inst);
void relay_bp_free(RelayBpInstance *inst);
void relay_bp_eval(const RelayBpInstance *inst, const uint8_t *assign, int *unsat_cnf_hard, int *unsat_xor, uint64_t *soft_unsat_w);
int  relay_bp_solve(const RelayBpInstance *inst, const RelayBpConfig *cfg, RelayBpResult *res);
void relay_bp_result_free(RelayBpResult *res);

#ifdef __cplusplus
}
#endif

#endif /* JTECH_RELAY_BP_CORE_V45_H */
