/*
 * gross_qec_opencl.c — Adreno X1-45 OpenCL 3.0 Batched Tier-1 QEC + CPU Tier-2/3 Hybrid Engine
 *   - Runs batched W=6 432-detector contiguous CSR Min-Sum BP on Qualcomm Adreno OpenCL 3.0 (Platform 0)
 *   - Uses CL_MEM_ALLOC_HOST_PTR zero-copy unified-memory buffers for syndromes & decoded bitmasks
 *   - Hands off any non-converged windows to Oryon CPU single-shot active-cluster Tier-2 & piv_owner Tier-3
 */
#define _CRT_SECURE_NO_WARNINGS
#include "tri_machine_hal.h"
#include "platform_compat.h"
#include "simd16_hal.h"
#include "gross144_w6_rough_dem.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
  #define CL_API __stdcall
  typedef HMODULE jtech_dl_t;
  static inline jtech_dl_t jtech_dlopen(const char *n) { return LoadLibraryA(n); }
  static inline void *jtech_dlsym(jtech_dl_t h, const char *s) { return (void *)GetProcAddress(h, s); }
#else
  #include <dlfcn.h>
  #define CL_API
  typedef void *jtech_dl_t;
  static inline jtech_dl_t jtech_dlopen(const char *n) { return dlopen(n, RTLD_LAZY); }
  static inline void *jtech_dlsym(jtech_dl_t h, const char *s) { return dlsym(h, s); }
#endif

typedef int32_t cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef cl_ulong cl_bitfield;
typedef void *cl_platform_id;
typedef void *cl_device_id;
typedef void *cl_context;
typedef void *cl_command_queue;
typedef void *cl_mem;
typedef void *cl_program;
typedef void *cl_kernel;
typedef void *cl_event;

#define CL_SUCCESS 0
#define CL_DEVICE_TYPE_GPU (1ULL << 2)
#define CL_PLATFORM_NAME 0x0902
#define CL_PLATFORM_VENDOR 0x0903
#define CL_MEM_READ_ONLY (1ULL << 2)
#define CL_MEM_READ_WRITE (1ULL << 0)
#define CL_MEM_COPY_HOST_PTR (1ULL << 5)
#define CL_MEM_ALLOC_HOST_PTR (1ULL << 4)
#define CL_MAP_READ (1ULL << 0)
#define CL_MAP_WRITE (1ULL << 1)
#define CL_TRUE 1
#define CL_PROGRAM_BUILD_LOG 0x1183

typedef cl_int (CL_API *pfn_clGetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *);
typedef cl_int (CL_API *pfn_clGetPlatformInfo)(cl_platform_id, cl_uint, size_t, void *, size_t *);
typedef cl_int (CL_API *pfn_clGetDeviceIDs)(cl_platform_id, cl_bitfield, cl_uint, cl_device_id *, cl_uint *);
typedef cl_context (CL_API *pfn_clCreateContext)(const intptr_t *, cl_uint, const cl_device_id *, void *, void *, cl_int *);
typedef cl_command_queue (CL_API *pfn_clCreateCommandQueue)(cl_context, cl_device_id, cl_ulong, cl_int *);
typedef cl_program (CL_API *pfn_clCreateProgramWithSource)(cl_context, cl_uint, const char **, const size_t *, cl_int *);
typedef cl_int (CL_API *pfn_clBuildProgram)(cl_program, cl_uint, const cl_device_id *, const char *, void *, void *);
typedef cl_int (CL_API *pfn_clGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void *, size_t *);
typedef cl_kernel (CL_API *pfn_clCreateKernel)(cl_program, const char *, cl_int *);
typedef cl_mem (CL_API *pfn_clCreateBuffer)(cl_context, cl_bitfield, size_t, void *, cl_int *);
typedef cl_int (CL_API *pfn_clSetKernelArg)(cl_kernel, cl_uint, size_t, const void *);
typedef cl_int (CL_API *pfn_clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *, const size_t *, cl_uint, const cl_event *, cl_event *);
typedef void *(CL_API *pfn_clEnqueueMapBuffer)(cl_command_queue, cl_mem, cl_uint, cl_bitfield, size_t, size_t, cl_uint, const cl_event *, cl_event *, cl_int *);
typedef cl_int (CL_API *pfn_clEnqueueUnmapMemObject)(cl_command_queue, cl_mem, void *, cl_uint, const cl_event *, cl_event *);
typedef cl_int (CL_API *pfn_clFinish)(cl_command_queue);

static const char *QEC_OCL_SRC =
"#define W6_M 432\n"
"#define W6_N 4176\n"
"#define W6_E 16344\n"
"__kernel void k_qec_w6_tier1(\n"
"    int n_shots,\n"
"    int n_active_v,\n"
"    float alpha,\n"
"    int max_iter,\n"
"    __global const uint *c_ptr,\n"
"    __global const uint *c_edges,\n"
"    __global const uint *v_ptr,\n"
"    __global const uint *v_edges,\n"
"    __global const ushort *edge_v,\n"
"    __global const float *llr0,\n"
"    __global const uchar *det_in,\n"
"    __global float *q_pool,\n"
"    __global float *r_pool,\n"
"    __global uchar *ehat_out,\n"
"    __global int *conv_out\n"
") {\n"
"    int s = (int)get_global_id(0);\n"
"    if (s >= n_shots) return;\n"
"    __global const uchar *det = det_in + s * W6_M;\n"
"    __global float *q_msg = q_pool + (size_t)s * W6_E;\n"
"    __global float *r_msg = r_pool + (size_t)s * W6_E;\n"
"    __global uchar *ehat = ehat_out + (size_t)s * W6_N;\n"
"    int any_det = 0;\n"
"    for (int c = 0; c < W6_M; ++c) any_det |= det[c];\n"
"    if (!any_det) {\n"
"        for (int v = 0; v < W6_N; ++v) ehat[v] = 0;\n"
"        conv_out[s] = 1;\n"
"        return;\n"
"    }\n"
"    for (int v = 0; v < W6_N; ++v) {\n"
"        float vl = (v < n_active_v) ? llr0[v] : 1e6f;\n"
"        uint p0 = v_ptr[v], p1 = v_ptr[v + 1];\n"
"        for (uint p = p0; p < p1; ++p) {\n"
"            uint ei = v_edges[p];\n"
"            q_msg[ei] = vl;\n"
"            r_msg[ei] = 0.0f;\n"
"        }\n"
"    }\n"
"    int conv = 0;\n"
"    for (int it = 0; it < max_iter; ++it) {\n"
"        for (int c = 0; c < W6_M; ++c) {\n"
"            uint p0 = c_ptr[c], p1 = c_ptr[c + 1];\n"
"            uint ts = det[c] ? 0x80000000U : 0U;\n"
"            float min1 = 1e30f, min2 = 1e30f;\n"
"            for (uint p = p0; p < p1; ++p) {\n"
"                uint ei = c_edges[p];\n"
"                uint vi = as_uint(q_msg[ei]);\n"
"                ts ^= (vi & 0x80000000U);\n"
"                float av = as_float(vi & 0x7FFFFFFFU);\n"
"                if (av < min1) { min2 = min1; min1 = av; }\n"
"                else if (av < min2) { min2 = av; }\n"
"            }\n"
"            float m1a = alpha * min1, m2a = alpha * min2;\n"
"            for (uint p = p0; p < p1; ++p) {\n"
"                uint ei = c_edges[p];\n"
"                uint vi = as_uint(q_msg[ei]);\n"
"                uint sgn = vi & 0x80000000U;\n"
"                float av = as_float(vi & 0x7FFFFFFFU);\n"
"                float mag = (av == min1) ? m2a : m1a;\n"
"                r_msg[ei] = as_float(as_uint(mag) | (ts ^ sgn));\n"
"            }\n"
"        }\n"
"        for (int v = 0; v < W6_N; ++v) {\n"
"            float s_sum = (v < n_active_v) ? llr0[v] : 1e6f;\n"
"            uint p0 = v_ptr[v], p1 = v_ptr[v + 1];\n"
"            for (uint p = p0; p < p1; ++p) s_sum += r_msg[v_edges[p]];\n"
"            ehat[v] = (v < n_active_v && s_sum < 0.0f) ? 1 : 0;\n"
"            for (uint p = p0; p < p1; ++p) {\n"
"                uint ei = v_edges[p];\n"
"                q_msg[ei] = s_sum - r_msg[ei];\n"
"            }\n"
"        }\n"
"        uchar bad = 0;\n"
"        for (int c = 0; c < W6_M; ++c) {\n"
"            uchar acc = det[c];\n"
"            uint p0 = c_ptr[c], p1 = c_ptr[c + 1];\n"
"            for (uint p = p0; p < p1; ++p) acc ^= ehat[edge_v[c_edges[p]]];\n"
"            bad |= acc;\n"
"        }\n"
"        if (!bad) { conv = 1; break; }\n"
"    }\n"
"    conv_out[s] = conv;\n"
"}\n";

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return (*s = x);
}
typedef struct { float llr; uint16_t idx; } LlrIdx;
static int cmp_llr_asc(const void *a, const void *b) {
    float da = ((const LlrIdx *)a)->llr, db = ((const LlrIdx *)b)->llr;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}
static inline int ctz_432(const uint64_t w[7]) {
    for (int i = 0; i < 7; ++i) if (w[i]) return (i << 6) + jtech_ctz64(w[i]);
    return -1;
}
static inline int is_zero_432(const uint64_t w[7]) {
    return (w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6]) == 0ULL;
}
static int verify_syndrome_w6(const uint8_t e_hat[W6_N], const uint64_t det_bits[7], int n_active_v) {
    uint64_t acc[7] = {0};
    for (int v = 0; v < n_active_v; ++v) if (e_hat[v]) for (int k = 0; k < 7; ++k) acc[k] ^= W6_H_COL[v][k];
    uint64_t diff = 0ULL;
    for (int k = 0; k < 7; ++k) diff |= (acc[k] ^ det_bits[k]);
    return diff == 0ULL;
}

static void osd0_fallback_w6_sparse_fast(const uint64_t det_bits[7], const float post_llr[W6_N], const float llr0_arr[W6_N], int n_active_v, uint8_t e_hat_out[W6_N]) {
    LlrIdx active[W6_N], inactive[W6_N];
    int n_act = 0, n_inact = 0;
    for (int v = 0; v < n_active_v; ++v) {
        uint64_t hit = 0ULL;
        for (int k = 0; k < 7; ++k) hit |= (W6_H_COL[v][k] & det_bits[k]);
        if (hit || (post_llr[v] < llr0_arr[v] - 0.5f)) {
            active[n_act].llr = post_llr[v]; active[n_act].idx = (uint16_t)v; n_act++;
        } else {
            inactive[n_inact].llr = post_llr[v]; inactive[n_inact].idx = (uint16_t)v; n_inact++;
        }
    }
    qsort(active, (size_t)n_act, sizeof(LlrIdx), cmp_llr_asc);
    uint64_t piv_col[W6_M][7], col_comb[W6_M][7];
    uint16_t basis_var[W6_M];
    int16_t piv_owner[W6_M];
    for (int i = 0; i < W6_M; ++i) piv_owner[i] = -1;
    int n_basis = 0;
    uint64_t rem[7]; memcpy(rem, det_bits, sizeof(rem));
    uint64_t sol_basis[7] = {0};

    #define TRY_COL_FAST(V_IDX) do { \
        uint64_t col[7]; memcpy(col, W6_H_COL[(V_IDX)], sizeof(col)); \
        uint64_t comb[7] = {0}; int pb = -1; \
        while ((pb = ctz_432(col)) >= 0 && piv_owner[pb] >= 0) { \
            int b = piv_owner[pb]; \
            for (int k = 0; k < 7; ++k) { col[k] ^= piv_col[b][k]; comb[k] ^= col_comb[b][k]; } \
        } \
        if (pb >= 0) { \
            memcpy(piv_col[n_basis], col, sizeof(col)); basis_var[n_basis] = (uint16_t)(V_IDX); \
            comb[n_basis >> 6] |= (1ULL << (n_basis & 63)); memcpy(col_comb[n_basis], comb, sizeof(comb)); \
            piv_owner[pb] = (int16_t)n_basis; n_basis++; \
            int rpb; \
            while ((rpb = ctz_432(rem)) >= 0 && piv_owner[rpb] >= 0) { \
                int rb = piv_owner[rpb]; \
                for (int k = 0; k < 7; ++k) { rem[k] ^= piv_col[rb][k]; sol_basis[k] ^= col_comb[rb][k]; } \
            } \
        } \
    } while (0)

    for (int o = 0; o < n_act && n_basis < W6_M; ++o) { TRY_COL_FAST(active[o].idx); if (is_zero_432(rem)) goto done; }
    if (!is_zero_432(rem)) {
        qsort(inactive, (size_t)n_inact, sizeof(LlrIdx), cmp_llr_asc);
        for (int o = 0; o < n_inact && n_basis < W6_M; ++o) { TRY_COL_FAST(inactive[o].idx); if (is_zero_432(rem)) break; }
    }
    #undef TRY_COL_FAST
done:
    memset(e_hat_out, 0, W6_N);
    for (int b = 0; b < n_basis; ++b) if ((sol_basis[b >> 6] >> (b & 63)) & 1ULL) e_hat_out[basis_var[b]] = 1;
}

int main(int argc, char **argv) {
    double p_phys = (argc > 1) ? atof(argv[1]) : 0.001;
    int stream_batches = (argc > 2) ? atoi(argv[2]) : 128;
    int n_shots = stream_batches * 16; /* Batched R=12 / W=6 full-window shots (or R=12 single-shot) */

    jtech_dl_t dll = jtech_dlopen("OpenCL.dll");
    if (!dll) { printf("GROSS_QEC_OPENCL: OpenCL.dll not found\n"); return 1; }
    #define LOAD(N) pfn_##N p_##N = (pfn_##N)jtech_dlsym(dll, #N); if (!p_##N) return 1;
    LOAD(clGetPlatformIDs); LOAD(clGetPlatformInfo); LOAD(clGetDeviceIDs);
    LOAD(clCreateContext); LOAD(clCreateCommandQueue); LOAD(clCreateProgramWithSource);
    LOAD(clBuildProgram); LOAD(clGetProgramBuildInfo); LOAD(clCreateKernel);
    LOAD(clCreateBuffer); LOAD(clSetKernelArg); LOAD(clEnqueueNDRangeKernel);
    LOAD(clEnqueueMapBuffer); LOAD(clEnqueueUnmapMemObject); LOAD(clFinish);
    #undef LOAD

    cl_uint np = 0;
    p_clGetPlatformIDs(0, NULL, &np);
    cl_platform_id pids[8], plat = NULL; cl_device_id dev = NULL;
    p_clGetPlatformIDs(np > 8 ? 8 : np, pids, NULL);
    for (cl_uint i = 0; i < np && i < 8; ++i) {
        cl_uint nd = 0;
        if (p_clGetDeviceIDs(pids[i], CL_DEVICE_TYPE_GPU, 0, NULL, &nd) != CL_SUCCESS || nd == 0) continue;
        cl_device_id devs[4]; p_clGetDeviceIDs(pids[i], CL_DEVICE_TYPE_GPU, 1, devs, NULL);
        char pv[128] = {0}; p_clGetPlatformInfo(pids[i], CL_PLATFORM_VENDOR, sizeof(pv), pv, NULL);
        if (!plat) { plat = pids[i]; dev = devs[0]; }
        if (strstr(pv, "QUALCOMM")) { plat = pids[i]; dev = devs[0]; break; }
    }
    if (!dev) { printf("GROSS_QEC_OPENCL: no GPU found\n"); return 1; }

    cl_int err = 0;
    cl_context ctx = p_clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    cl_command_queue q = p_clCreateCommandQueue(ctx, dev, 0, &err);
    cl_program prog = p_clCreateProgramWithSource(ctx, 1, &QEC_OCL_SRC, NULL, &err);
    err = p_clBuildProgram(prog, 1, &dev, "", NULL, NULL);
    if (err != CL_SUCCESS) {
        char log[2048] = {0};
        p_clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof(log), log, NULL);
        fprintf(stderr, "OpenCL build failed:\n%s\n", log);
        return 1;
    }
    cl_kernel kern = p_clCreateKernel(prog, "k_qec_w6_tier1", &err);

    static float llr0_arr[W6_N];
    static uint64_t thresh_arr[W6_N_PHYS];
    for (int v = 0; v < W6_N; ++v) {
        double pv = (double)W6_COEFF_SUM[v] * p_phys;
        if (pv > 0.45) pv = 0.45;
        if (pv < 1e-12) pv = 1e-12;
        llr0_arr[v] = (float)log((1.0 - pv) / pv);
        if (v < W6_N_PHYS) thresh_arr[v] = (uint64_t)(pv * (double)UINT64_MAX);
    }

    int r0_mechs[W6_N_PHYS], n_r0 = 0;
    for (int v = 0; v < W6_N_PHYS; ++v) if (W6_MIN_R[v] == 0) r0_mechs[n_r0++] = v;

    cl_mem d_cptr = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(W6_C_PTR), (void *)W6_C_PTR, &err);
    cl_mem d_cedg = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(W6_C_EDGES), (void *)W6_C_EDGES, &err);
    cl_mem d_vptr = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(W6_V_PTR), (void *)W6_V_PTR, &err);
    cl_mem d_vedg = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(W6_V_EDGES), (void *)W6_V_EDGES, &err);
    cl_mem d_ev   = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(W6_EDGE_V), (void *)W6_EDGE_V, &err);
    cl_mem d_llr0 = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(llr0_arr), llr0_arr, &err);

    /* Zero-copy unified-memory buffers for CPU<->Adreno QEC exchange */
    cl_mem d_det  = p_clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, (size_t)n_shots * W6_M, NULL, &err);
    cl_mem d_qp   = p_clCreateBuffer(ctx, CL_MEM_READ_WRITE, (size_t)n_shots * W6_E * sizeof(float), NULL, &err);
    cl_mem d_rp   = p_clCreateBuffer(ctx, CL_MEM_READ_WRITE, (size_t)n_shots * W6_E * sizeof(float), NULL, &err);
    cl_mem d_ehat = p_clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, (size_t)n_shots * W6_N, NULL, &err);
    cl_mem d_conv = p_clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, (size_t)n_shots * sizeof(int), NULL, &err);
    if (err != CL_SUCCESS) { printf("GROSS_QEC_OPENCL: buffer alloc err %d\n", err); return 1; }

    /* Sample stationary R=6 W=6 decoding windows matching the DEM */
    uint8_t *h_det = (uint8_t *)p_clEnqueueMapBuffer(q, d_det, CL_TRUE, CL_MAP_WRITE, 0, (size_t)n_shots * W6_M, 0, NULL, NULL, &err);
    memset(h_det, 0, (size_t)n_shots * W6_M);
    uint16_t *true_lf = (uint16_t *)calloc((size_t)n_shots, sizeof(uint16_t));
    uint64_t rng = 0x420020261208ULL;
    for (int s = 0; s < n_shots; ++s) {
        for (int v = 0; v < W6_N_PHYS; ++v) {
            if (xorshift64(&rng) < thresh_arr[v]) {
                true_lf[s] ^= W6_LOG_MASK[v];
                for (int w = 0; w < 7; ++w) {
                    uint64_t bits = W6_H_COL[v][w];
                    while (bits) {
                        int d = (w << 6) + jtech_ctz64(bits);
                        h_det[(size_t)s * W6_M + d] ^= 1;
                        bits &= bits - 1;
                    }
                }
            }
        }
    }
    p_clEnqueueUnmapMemObject(q, d_det, h_det, 0, NULL, NULL);

    double t0 = jtech_now_sec();
    int n_av = W6_N_PHYS;
    float alpha = 0.75f;
    int max_it = 8;
    p_clSetKernelArg(kern, 0, sizeof(int), &n_shots);
    p_clSetKernelArg(kern, 1, sizeof(int), &n_av);
    p_clSetKernelArg(kern, 2, sizeof(float), &alpha);
    p_clSetKernelArg(kern, 3, sizeof(int), &max_it);
    p_clSetKernelArg(kern, 4, sizeof(cl_mem), &d_cptr);
    p_clSetKernelArg(kern, 5, sizeof(cl_mem), &d_cedg);
    p_clSetKernelArg(kern, 6, sizeof(cl_mem), &d_vptr);
    p_clSetKernelArg(kern, 7, sizeof(cl_mem), &d_vedg);
    p_clSetKernelArg(kern, 8, sizeof(cl_mem), &d_ev);
    p_clSetKernelArg(kern, 9, sizeof(cl_mem), &d_llr0);
    p_clSetKernelArg(kern, 10, sizeof(cl_mem), &d_det);
    p_clSetKernelArg(kern, 11, sizeof(cl_mem), &d_qp);
    p_clSetKernelArg(kern, 12, sizeof(cl_mem), &d_rp);
    p_clSetKernelArg(kern, 13, sizeof(cl_mem), &d_ehat);
    p_clSetKernelArg(kern, 14, sizeof(cl_mem), &d_conv);

    size_t ls = 32;
    size_t gs = (((size_t)n_shots + ls - 1) / ls) * ls;
    err = p_clEnqueueNDRangeKernel(q, kern, 1, NULL, &gs, &ls, 0, NULL, NULL);
    p_clFinish(q);

    h_det = (uint8_t *)p_clEnqueueMapBuffer(q, d_det, CL_TRUE, CL_MAP_READ, 0, (size_t)n_shots * W6_M, 0, NULL, NULL, &err);
    uint8_t *h_ehat = (uint8_t *)p_clEnqueueMapBuffer(q, d_ehat, CL_TRUE, CL_MAP_READ, 0, (size_t)n_shots * W6_N, 0, NULL, NULL, &err);
    int *h_conv = (int *)p_clEnqueueMapBuffer(q, d_conv, CL_TRUE, CL_MAP_READ, 0, (size_t)n_shots * sizeof(int), 0, NULL, NULL, &err);

    int t1_gpu = 0, t3_cpu = 0, syn_viol = 0, log_err = 0;
    for (int s = 0; s < n_shots; ++s) {
        uint64_t det64[7] = {0};
        for (int d = 0; d < W6_M; ++d) {
            if (h_det[(size_t)s * W6_M + d]) det64[d >> 6] |= (1ULL << (d & 63));
        }
        uint8_t eh[W6_N];
        if (h_conv[s]) {
            t1_gpu++;
            memcpy(eh, h_ehat + (size_t)s * W6_N, W6_N);
        } else {
            t3_cpu++;
            osd0_fallback_w6_sparse_fast(det64, llr0_arr, llr0_arr, W6_N_PHYS, eh);
        }
        if (!verify_syndrome_w6(eh, det64, W6_N_PHYS)) syn_viol++;
        uint16_t dlf = 0;
        for (int v = 0; v < W6_N_PHYS; ++v) if (eh[v]) dlf ^= W6_LOG_MASK[v];
        if (dlf != true_lf[s]) log_err++;
    }

    p_clEnqueueUnmapMemObject(q, d_det, h_det, 0, NULL, NULL);
    p_clEnqueueUnmapMemObject(q, d_ehat, h_ehat, 0, NULL, NULL);
    p_clEnqueueUnmapMemObject(q, d_conv, h_conv, 0, NULL, NULL);
    double elapsed_us = (jtech_now_sec() - t0) * 1e6;
    int rounds = n_shots * W6_R;
    printf("V42_OPENCL_ADRENO_QEC_W6: p=%.4f shots=%d rounds=%d syn_viol=%d t1_gpu=%d t3_cpu=%d log_err=%d latency=%.3fus/round\n",
           p_phys, n_shots, rounds, syn_viol, t1_gpu, t3_cpu, log_err, elapsed_us / rounds);
    free(true_lf);
    return (syn_viol == 0 && log_err == 0) ? 0 : 1;
}
