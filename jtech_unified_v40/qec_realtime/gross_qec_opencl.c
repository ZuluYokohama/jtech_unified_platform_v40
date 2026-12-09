/*
 * gross_qec_opencl.c — Coalesced SoA FP16/FP32 Adreno X1-45 OpenCL 3.0 + Concurrent Oryon CPU Hybrid QEC
 *   - SoA coalesced memory layout (`stride` rounded to 64) for native Adreno cache-line throughput
 *   - `cl_khr_fp16` SoA Tier-1 kernel (messages clamped to [-60, +60]) with clean FP32 SoA fallback
 *   - Zero-copy `CL_MEM_ALLOC_HOST_PTR` unified-memory handoff of syndromes, ehat, conv, AND real posterior LLRs
 *   - OpenMP-parallel CPU Tier-3 (`piv_owner` OSD-0) + `--hybrid <gpu_frac>` concurrent CPU+GPU execution
 *   - Releases all OpenCL objects cleanly on exit; keeps `syn_viol == 0 && log_err == 0` bitwise lock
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

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(_WIN32)
  #define CL_API __stdcall
  typedef HMODULE jtech_dl_t;
  static inline jtech_dl_t jtech_dlopen(const char *n) { return LoadLibraryA(n); }
  static inline void *jtech_dlsym(jtech_dl_t h, const char *s) { return (void *)GetProcAddress(h, s); }
  static inline void jtech_dlclose(jtech_dl_t h) { if (h) FreeLibrary(h); }
#else
  #include <dlfcn.h>
  #define CL_API
  typedef void *jtech_dl_t;
  static inline jtech_dl_t jtech_dlopen(const char *n) { return dlopen(n, RTLD_LAZY); }
  static inline void *jtech_dlsym(jtech_dl_t h, const char *s) { return dlsym(h, s); }
  static inline void jtech_dlclose(jtech_dl_t h) { if (h) dlclose(h); }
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
#define CL_INVALID_WORK_GROUP_SIZE -54
#define CL_DEVICE_TYPE_GPU (1ULL << 2)
#define CL_PLATFORM_NAME 0x0902
#define CL_PLATFORM_VENDOR 0x0903
#define CL_DEVICE_EXTENSIONS 0x1030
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
typedef cl_int (CL_API *pfn_clGetDeviceInfo)(cl_device_id, cl_uint, size_t, void *, size_t *);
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
typedef cl_int (CL_API *pfn_clFlush)(cl_command_queue);
typedef cl_int (CL_API *pfn_clFinish)(cl_command_queue);
typedef cl_int (CL_API *pfn_clReleaseMemObject)(cl_mem);
typedef cl_int (CL_API *pfn_clReleaseKernel)(cl_kernel);
typedef cl_int (CL_API *pfn_clReleaseProgram)(cl_program);
typedef cl_int (CL_API *pfn_clReleaseCommandQueue)(cl_command_queue);
typedef cl_int (CL_API *pfn_clReleaseContext)(cl_context);

static const char *QEC_OCL_FP16_SOA_SRC =
"#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
"#define W6_M 432\n"
"#define W6_N 4176\n"
"#define W6_E 16344\n"
"__kernel void k_qec_w6_tier1_soa(\n"
"    int n_shots, int stride, int n_active_v, float alpha_f, int max_iter,\n"
"    __global const uint *c_ptr, __global const uint *c_edges,\n"
"    __global const uint *v_ptr, __global const uint *v_edges,\n"
"    __global const ushort *edge_v, __global const float *llr0,\n"
"    __global const uchar *det_soa, __global half *q_pool, __global half *r_pool,\n"
"    __global uchar *ehat_soa, __global float *post_soa, __global int *conv_out\n"
") {\n"
"    int s = (int)get_global_id(0);\n"
"    if (s >= n_shots) return;\n"
"    size_t st = (size_t)stride;\n"
"    int any_det = 0;\n"
"    for (int c = 0; c < W6_M; ++c) any_det |= det_soa[(size_t)c * st + s];\n"
"    if (!any_det) {\n"
"        for (int v = 0; v < W6_N; ++v) {\n"
"            ehat_soa[(size_t)v * st + s] = 0;\n"
"            post_soa[(size_t)v * st + s] = llr0[v];\n"
"        }\n"
"        conv_out[s] = 1;\n"
"        return;\n"
"    }\n"
"    const half h_zero = (half)0.0f;\n"
"    const half h_alpha = (half)alpha_f;\n"
"    for (int v = 0; v < W6_N; ++v) {\n"
"        half vl = (v < n_active_v) ? (half)fmin(llr0[v], 60.0f) : (half)500.0f;\n"
"        uint p0 = v_ptr[v], p1 = v_ptr[v + 1];\n"
"        for (uint p = p0; p < p1; ++p) {\n"
"            size_t idx = (size_t)v_edges[p] * st + s;\n"
"            q_pool[idx] = vl;\n"
"            r_pool[idx] = h_zero;\n"
"        }\n"
"    }\n"
"    int conv = 0;\n"
"    for (int it = 0; it < max_iter; ++it) {\n"
"        for (int c = 0; c < W6_M; ++c) {\n"
"            uint p0 = c_ptr[c], p1 = c_ptr[c + 1];\n"
"            ushort ts = det_soa[(size_t)c * st + s] ? 0x8000U : 0U;\n"
"            half min1 = (half)60000.0f, min2 = (half)60000.0f;\n"
"            for (uint p = p0; p < p1; ++p) {\n"
"                size_t idx = (size_t)c_edges[p] * st + s;\n"
"                ushort vi = as_ushort(q_pool[idx]);\n"
"                ts ^= (vi & 0x8000U);\n"
"                half av = as_half((ushort)(vi & 0x7FFFU));\n"
"                if (av < min1) { min2 = min1; min1 = av; }\n"
"                else if (av < min2) { min2 = av; }\n"
"            }\n"
"            half m1a = h_alpha * min1, m2a = h_alpha * min2;\n"
"            for (uint p = p0; p < p1; ++p) {\n"
"                size_t idx = (size_t)c_edges[p] * st + s;\n"
"                ushort vi = as_ushort(q_pool[idx]);\n"
"                ushort sgn = vi & 0x8000U;\n"
"                half av = as_half((ushort)(vi & 0x7FFFU));\n"
"                half mag = (av == min1) ? m2a : m1a;\n"
"                half rn = as_half((ushort)(as_ushort(mag) | (ts ^ sgn)));\n"
"                r_pool[idx] = clamp(rn, (half)-60.0f, (half)60.0f);\n"
"            }\n"
"        }\n"
"        for (int v = 0; v < W6_N; ++v) {\n"
"            half s_sum = (v < n_active_v) ? (half)llr0[v] : (half)500.0f;\n"
"            uint p0 = v_ptr[v], p1 = v_ptr[v + 1];\n"
"            for (uint p = p0; p < p1; ++p) s_sum += r_pool[(size_t)v_edges[p] * st + s];\n"
"            float sf = (float)s_sum;\n"
"            post_soa[(size_t)v * st + s] = sf;\n"
"            ehat_soa[(size_t)v * st + s] = (v < n_active_v && sf < 0.0f) ? 1 : 0;\n"
"            for (uint p = p0; p < p1; ++p) {\n"
"                size_t idx = (size_t)v_edges[p] * st + s;\n"
"                q_pool[idx] = clamp(s_sum - r_pool[idx], (half)-60.0f, (half)60.0f);\n"
"            }\n"
"        }\n"
"        uchar bad = 0;\n"
"        for (int c = 0; c < W6_M; ++c) {\n"
"            uchar acc = det_soa[(size_t)c * st + s];\n"
"            uint p0 = c_ptr[c], p1 = c_ptr[c + 1];\n"
"            for (uint p = p0; p < p1; ++p) acc ^= ehat_soa[(size_t)edge_v[c_edges[p]] * st + s];\n"
"            bad |= acc;\n"
"        }\n"
"        if (!bad) { conv = 1; break; }\n"
"    }\n"
"    conv_out[s] = conv;\n"
"}\n";

static const char *QEC_OCL_FP32_SOA_SRC =
"#define W6_M 432\n"
"#define W6_N 4176\n"
"#define W6_E 16344\n"
"__kernel void k_qec_w6_tier1_soa(\n"
"    int n_shots, int stride, int n_active_v, float alpha, int max_iter,\n"
"    __global const uint *c_ptr, __global const uint *c_edges,\n"
"    __global const uint *v_ptr, __global const uint *v_edges,\n"
"    __global const ushort *edge_v, __global const float *llr0,\n"
"    __global const uchar *det_soa, __global float *q_pool, __global float *r_pool,\n"
"    __global uchar *ehat_soa, __global float *post_soa, __global int *conv_out\n"
") {\n"
"    int s = (int)get_global_id(0);\n"
"    if (s >= n_shots) return;\n"
"    size_t st = (size_t)stride;\n"
"    int any_det = 0;\n"
"    for (int c = 0; c < W6_M; ++c) any_det |= det_soa[(size_t)c * st + s];\n"
"    if (!any_det) {\n"
"        for (int v = 0; v < W6_N; ++v) {\n"
"            ehat_soa[(size_t)v * st + s] = 0;\n"
"            post_soa[(size_t)v * st + s] = llr0[v];\n"
"        }\n"
"        conv_out[s] = 1;\n"
"        return;\n"
"    }\n"
"    for (int v = 0; v < W6_N; ++v) {\n"
"        float vl = (v < n_active_v) ? llr0[v] : 1e6f;\n"
"        uint p0 = v_ptr[v], p1 = v_ptr[v + 1];\n"
"        for (uint p = p0; p < p1; ++p) {\n"
"            size_t idx = (size_t)v_edges[p] * st + s;\n"
"            q_pool[idx] = vl;\n"
"            r_pool[idx] = 0.0f;\n"
"        }\n"
"    }\n"
"    int conv = 0;\n"
"    for (int it = 0; it < max_iter; ++it) {\n"
"        for (int c = 0; c < W6_M; ++c) {\n"
"            uint p0 = c_ptr[c], p1 = c_ptr[c + 1];\n"
"            uint ts = det_soa[(size_t)c * st + s] ? 0x80000000U : 0U;\n"
"            float min1 = 1e30f, min2 = 1e30f;\n"
"            for (uint p = p0; p < p1; ++p) {\n"
"                size_t idx = (size_t)c_edges[p] * st + s;\n"
"                uint vi = as_uint(q_pool[idx]);\n"
"                ts ^= (vi & 0x80000000U);\n"
"                float av = as_float(vi & 0x7FFFFFFFU);\n"
"                if (av < min1) { min2 = min1; min1 = av; }\n"
"                else if (av < min2) { min2 = av; }\n"
"            }\n"
"            float m1a = alpha * min1, m2a = alpha * min2;\n"
"            for (uint p = p0; p < p1; ++p) {\n"
"                size_t idx = (size_t)c_edges[p] * st + s;\n"
"                uint vi = as_uint(q_pool[idx]);\n"
"                uint sgn = vi & 0x80000000U;\n"
"                float av = as_float(vi & 0x7FFFFFFFU);\n"
"                float mag = (av == min1) ? m2a : m1a;\n"
"                r_pool[idx] = as_float(as_uint(mag) | (ts ^ sgn));\n"
"            }\n"
"        }\n"
"        for (int v = 0; v < W6_N; ++v) {\n"
"            float s_sum = (v < n_active_v) ? llr0[v] : 1e6f;\n"
"            uint p0 = v_ptr[v], p1 = v_ptr[v + 1];\n"
"            for (uint p = p0; p < p1; ++p) s_sum += r_pool[(size_t)v_edges[p] * st + s];\n"
"            post_soa[(size_t)v * st + s] = s_sum;\n"
"            ehat_soa[(size_t)v * st + s] = (v < n_active_v && s_sum < 0.0f) ? 1 : 0;\n"
"            for (uint p = p0; p < p1; ++p) {\n"
"                size_t idx = (size_t)v_edges[p] * st + s;\n"
"                q_pool[idx] = s_sum - r_pool[idx];\n"
"            }\n"
"        }\n"
"        uchar bad = 0;\n"
"        for (int c = 0; c < W6_M; ++c) {\n"
"            uchar acc = det_soa[(size_t)c * st + s];\n"
"            uint p0 = c_ptr[c], p1 = c_ptr[c + 1];\n"
"            for (uint p = p0; p < p1; ++p) acc ^= ehat_soa[(size_t)edge_v[c_edges[p]] * st + s];\n"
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

static int decode_cpu_16way_singlewin(
    const uint16_t det_mask[W6_M], const float llr0_arr[W6_N], int n_active_v,
    float alpha, int max_iter, v16f *q_msg, v16f *r_msg, float post_all[16][W6_N],
    uint16_t ehat_mask[W6_N]
) {
    const v16f v_zero = v16f_zero(), v_alpha = v16f_set1(alpha), v_big = v16f_set1(1e30f);
    const v16i v_signbit = v16i_set1(0x80000000U), v_absmask = v16i_set1(0x7FFFFFFFU);
    uint16_t active_lanes = 0;
    for (int c = 0; c < W6_M; ++c) active_lanes |= det_mask[c];
    memset(ehat_mask, 0, W6_N * sizeof(uint16_t));
    if (!active_lanes) {
        for (int l = 0; l < 16; ++l) memcpy(post_all[l], llr0_arr, W6_N * sizeof(float));
        return 0xFFFF;
    }
    for (int v = 0; v < W6_N; ++v) {
        v16f vl = v16f_set1((v < n_active_v) ? llr0_arr[v] : 1e6f);
        for (uint32_t k = W6_V_PTR[v]; k < W6_V_PTR[v + 1]; ++k) {
            uint32_t ei = W6_V_EDGES[k];
            q_msg[ei] = vl; r_msg[ei] = v_zero;
        }
    }
    uint16_t conv_mask = (uint16_t)(~active_lanes);
    for (int it = 0; it < max_iter && active_lanes; ++it) {
        for (int c = 0; c < W6_M; ++c) {
            uint32_t p0 = W6_C_PTR[c], p1 = W6_C_PTR[c + 1];
            v16i tot_sign = v16i_maskz_set1((v16mask)det_mask[c], 0x80000000U);
            v16f min1 = v_big, min2 = v_big;
            for (uint32_t p = p0; p < p1; ++p) {
                uint32_t ei = W6_C_EDGES[p];
                v16i vi = v16f_as_i(q_msg[ei]);
                tot_sign = v16i_xor(tot_sign, v16i_and(vi, v_signbit));
                v16f av = v16i_as_f(v16i_and(vi, v_absmask));
                v16cond lt1 = v16f_cmp_lt_cond(av, min1);
                min2 = v16f_select(lt1, min1, v16f_min(min2, av));
                min1 = v16f_select(lt1, av, min1);
            }
            v16f m1a = v16f_mul(v_alpha, min1), m2a = v16f_mul(v_alpha, min2);
            for (uint32_t p = p0; p < p1; ++p) {
                uint32_t ei = W6_C_EDGES[p];
                v16i vi = v16f_as_i(q_msg[ei]);
                v16i sgn = v16i_and(vi, v_signbit);
                v16f av = v16i_as_f(v16i_and(vi, v_absmask));
                v16f mag = v16f_select(v16f_cmp_eq_cond(av, min1), m2a, m1a);
                r_msg[ei] = v16i_as_f(v16i_or(v16f_as_i(mag), v16i_xor(tot_sign, sgn)));
            }
        }
        uint16_t cur_ehat[W6_N];
        for (int v = 0; v < W6_N; ++v) {
            v16f s = v16f_set1((v < n_active_v) ? llr0_arr[v] : 1e6f);
            uint32_t p0 = W6_V_PTR[v], p1 = W6_V_PTR[v + 1];
            for (uint32_t p = p0; p < p1; ++p) s = v16f_add(s, r_msg[W6_V_EDGES[p]]);
            float tmp[16]; v16f_storeu(tmp, s);
            for (int l = 0; l < 16; ++l) post_all[l][v] = tmp[l];
            cur_ehat[v] = (v < n_active_v) ? (uint16_t)v16f_cmp_lt_mask(s, v_zero) : 0;
            for (uint32_t p = p0; p < p1; ++p) {
                uint32_t ei = W6_V_EDGES[p];
                q_msg[ei] = v16f_sub(s, r_msg[ei]);
            }
        }
        uint16_t bad = 0;
        for (int c = 0; c < W6_M; ++c) {
            uint16_t acc = 0;
            for (uint32_t p = W6_C_PTR[c]; p < W6_C_PTR[c + 1]; ++p) acc ^= cur_ehat[W6_EDGE_V[W6_C_EDGES[p]]];
            bad |= (uint16_t)(acc ^ det_mask[c]);
        }
        uint16_t nc = (uint16_t)(active_lanes & (~bad));
        if (nc) {
            for (int v = 0; v < n_active_v; ++v) ehat_mask[v] = (uint16_t)((ehat_mask[v] & ~nc) | (cur_ehat[v] & nc));
            conv_mask |= nc;
            active_lanes &= (uint16_t)(~nc);
        }
    }
    return conv_mask;
}

int main(int argc, char **argv) {
    double p_phys = (argc > 1) ? atof(argv[1]) : 0.001;
    int stream_batches = (argc > 2) ? atoi(argv[2]) : 128;
    int n_threads = 8;
    int arg_i = 3;
    if (argc > 3 && argv[3][0] != '-') {
        n_threads = atoi(argv[3]);
        arg_i = 4;
    }
    double gpu_frac = 1.0;
    for (int i = arg_i; i < argc; ++i) {
        if (strcmp(argv[i], "--hybrid") == 0 && i + 1 < argc) {
            gpu_frac = atof(argv[++i]);
        }
    }
    if (gpu_frac < 0.0) gpu_frac = 0.0;
    if (gpu_frac > 1.0) gpu_frac = 1.0;

    int n_shots = stream_batches * 16;
    int gpu_batches = (int)llround((double)stream_batches * gpu_frac);
    if (gpu_frac > 0.0 && gpu_batches < 1 && stream_batches >= 1) gpu_batches = 1;
    if (gpu_batches > stream_batches) gpu_batches = stream_batches;
    int gpu_shots = gpu_batches * 16;
    int cpu_batches = stream_batches - gpu_batches;
    int stride = ((gpu_shots + 63) / 64) * 64;
    if (stride < 64) stride = 64;

#if defined(_OPENMP)
    omp_set_num_threads(n_threads);
#endif

    static float llr0_arr[W6_N];
    static uint64_t thresh_arr[W6_N_PHYS];
    for (int v = 0; v < W6_N; ++v) {
        double pv = (double)W6_COEFF_SUM[v] * p_phys;
        if (pv > 0.45) pv = 0.45;
        if (pv < 1e-12) pv = 1e-12;
        llr0_arr[v] = (float)log((1.0 - pv) / pv);
        if (v < W6_N_PHYS) thresh_arr[v] = (uint64_t)(pv * (double)UINT64_MAX);
    }

    jtech_dl_t dll = jtech_dlopen("OpenCL.dll");
    if (!dll) { printf("GROSS_QEC_OPENCL: OpenCL.dll not found\n"); return 1; }
    #define LOAD(N) pfn_##N p_##N = (pfn_##N)jtech_dlsym(dll, #N); if (!p_##N) return 1;
    LOAD(clGetPlatformIDs); LOAD(clGetPlatformInfo); LOAD(clGetDeviceIDs); LOAD(clGetDeviceInfo);
    LOAD(clCreateContext); LOAD(clCreateCommandQueue); LOAD(clCreateProgramWithSource);
    LOAD(clBuildProgram); LOAD(clGetProgramBuildInfo); LOAD(clCreateKernel);
    LOAD(clCreateBuffer); LOAD(clSetKernelArg); LOAD(clEnqueueNDRangeKernel);
    LOAD(clEnqueueMapBuffer); LOAD(clEnqueueUnmapMemObject); LOAD(clFlush); LOAD(clFinish);
    LOAD(clReleaseMemObject); LOAD(clReleaseKernel); LOAD(clReleaseProgram);
    LOAD(clReleaseCommandQueue); LOAD(clReleaseContext);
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
    if (!dev) { printf("GROSS_QEC_OPENCL: no GPU found\n"); jtech_dlclose(dll); return 1; }

    char exts[4096] = {0};
    p_clGetDeviceInfo(dev, CL_DEVICE_EXTENSIONS, sizeof(exts) - 1, exts, NULL);
    int has_fp16 = (strstr(exts, "cl_khr_fp16") != NULL);

    cl_int err = 0;
    cl_context ctx = p_clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    cl_command_queue q = p_clCreateCommandQueue(ctx, dev, 0, &err);

    const char *prec_tag = "fp32_soa";
    size_t msg_elem_sz = sizeof(float);
    cl_program prog = NULL;
    if (has_fp16) {
        prog = p_clCreateProgramWithSource(ctx, 1, &QEC_OCL_FP16_SOA_SRC, NULL, &err);
        err = p_clBuildProgram(prog, 1, &dev, "", NULL, NULL);
        if (err == CL_SUCCESS) {
            prec_tag = "fp16_soa";
            msg_elem_sz = sizeof(uint16_t);
        } else {
            p_clReleaseProgram(prog);
            prog = NULL;
        }
    }
    if (!prog) {
        prog = p_clCreateProgramWithSource(ctx, 1, &QEC_OCL_FP32_SOA_SRC, NULL, &err);
        err = p_clBuildProgram(prog, 1, &dev, "", NULL, NULL);
        if (err != CL_SUCCESS) {
            char log[2048] = {0};
            p_clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof(log), log, NULL);
            fprintf(stderr, "OpenCL build failed:\n%s\n", log);
            return 1;
        }
    }
    cl_kernel kern = p_clCreateKernel(prog, "k_qec_w6_tier1_soa", &err);

    cl_mem d_cptr = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(W6_C_PTR), (void *)W6_C_PTR, &err);
    cl_mem d_cedg = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(W6_C_EDGES), (void *)W6_C_EDGES, &err);
    cl_mem d_vptr = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(W6_V_PTR), (void *)W6_V_PTR, &err);
    cl_mem d_vedg = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(W6_V_EDGES), (void *)W6_V_EDGES, &err);
    cl_mem d_ev   = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(W6_EDGE_V), (void *)W6_EDGE_V, &err);
    cl_mem d_llr0 = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(llr0_arr), llr0_arr, &err);

    cl_mem d_det  = p_clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, (size_t)W6_M * stride, NULL, &err);
    cl_mem d_qp   = p_clCreateBuffer(ctx, CL_MEM_READ_WRITE, (size_t)W6_E * stride * msg_elem_sz, NULL, &err);
    cl_mem d_rp   = p_clCreateBuffer(ctx, CL_MEM_READ_WRITE, (size_t)W6_E * stride * msg_elem_sz, NULL, &err);
    cl_mem d_ehat = p_clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, (size_t)W6_N * stride, NULL, &err);
    cl_mem d_post = p_clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, (size_t)W6_N * stride * sizeof(float), NULL, &err);
    cl_mem d_conv = p_clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, (size_t)stride * sizeof(int), NULL, &err);
    if (err != CL_SUCCESS) { printf("GROSS_QEC_OPENCL: buffer alloc err %d\n", err); return 1; }

    /* Sample all n_shots deterministic bitpacked syndromes once so CPU/GPU/Hybrid run identical noise */
    uint64_t (*all_det64)[7] = (uint64_t (*)[7])calloc((size_t)n_shots, sizeof(*all_det64));
    uint16_t *true_lf = (uint16_t *)calloc((size_t)n_shots, sizeof(uint16_t));
    uint64_t rng = 0x420020261208ULL;
    for (int s = 0; s < n_shots; ++s) {
        for (int v = 0; v < W6_N_PHYS; ++v) {
            if (xorshift64(&rng) < thresh_arr[v]) {
                true_lf[s] ^= W6_LOG_MASK[v];
                for (int w = 0; w < 7; ++w) all_det64[s][w] ^= W6_H_COL[v][w];
            }
        }
    }

    uint8_t *h_det = (uint8_t *)p_clEnqueueMapBuffer(q, d_det, CL_TRUE, CL_MAP_WRITE, 0, (size_t)W6_M * stride, 0, NULL, NULL, &err);
    memset(h_det, 0, (size_t)W6_M * stride);
    for (int s = 0; s < gpu_shots; ++s) {
        for (int d = 0; d < W6_M; ++d) {
            if ((all_det64[s][d >> 6] >> (d & 63)) & 1ULL) h_det[(size_t)d * stride + s] = 1;
        }
    }
    p_clEnqueueUnmapMemObject(q, d_det, h_det, 0, NULL, NULL);

    double t0 = jtech_now_sec();
    double gpu_wait_ms = 0.0, t3_ms = 0.0;
    int t1_gpu = 0, t1_cpu = 0, t3_cpu = 0, syn_viol = 0, log_err = 0;

    if (gpu_shots > 0) {
        int n_av = W6_N_PHYS;
        float alpha = 0.75f;
        int max_it = 8;
        p_clSetKernelArg(kern, 0, sizeof(int), &gpu_shots);
        p_clSetKernelArg(kern, 1, sizeof(int), &stride);
        p_clSetKernelArg(kern, 2, sizeof(int), &n_av);
        p_clSetKernelArg(kern, 3, sizeof(float), &alpha);
        p_clSetKernelArg(kern, 4, sizeof(int), &max_it);
        p_clSetKernelArg(kern, 5, sizeof(cl_mem), &d_cptr);
        p_clSetKernelArg(kern, 6, sizeof(cl_mem), &d_cedg);
        p_clSetKernelArg(kern, 7, sizeof(cl_mem), &d_vptr);
        p_clSetKernelArg(kern, 8, sizeof(cl_mem), &d_vedg);
        p_clSetKernelArg(kern, 9, sizeof(cl_mem), &d_ev);
        p_clSetKernelArg(kern, 10, sizeof(cl_mem), &d_llr0);
        p_clSetKernelArg(kern, 11, sizeof(cl_mem), &d_det);
        p_clSetKernelArg(kern, 12, sizeof(cl_mem), &d_qp);
        p_clSetKernelArg(kern, 13, sizeof(cl_mem), &d_rp);
        p_clSetKernelArg(kern, 14, sizeof(cl_mem), &d_ehat);
        p_clSetKernelArg(kern, 15, sizeof(cl_mem), &d_post);
        p_clSetKernelArg(kern, 16, sizeof(cl_mem), &d_conv);
    }

    /* Concurrent CPU+GPU section: GPU runs asynchronously on Adreno while CPU threads process cpu_batches */
    if (cpu_batches > 0 && gpu_shots > 0 && n_threads >= 2) {
        size_t ls = 64;
        size_t gs = (((size_t)gpu_shots + ls - 1) / ls) * ls;
        err = p_clEnqueueNDRangeKernel(q, kern, 1, NULL, &gs, &ls, 0, NULL, NULL);
        if (err == CL_INVALID_WORK_GROUP_SIZE) {
            ls = 32; gs = (((size_t)gpu_shots + ls - 1) / ls) * ls;
            err = p_clEnqueueNDRangeKernel(q, kern, 1, NULL, &gs, &ls, 0, NULL, NULL);
        }
        p_clFlush(q);

        #pragma omp parallel reduction(+:t1_cpu,t3_cpu,syn_viol,log_err)
        {
            HadukennArena arena;
            hadukenn_arena_init(&arena, 8U * 1024U * 1024U);
            v16f *q_m = (v16f *)hadukenn_arena_alloc(&arena, W6_E * sizeof(v16f));
            v16f *r_m = (v16f *)hadukenn_arena_alloc(&arena, W6_E * sizeof(v16f));
            float (*post16)[W6_N] = (float (*)[W6_N])hadukenn_arena_alloc(&arena, 16U * W6_N * sizeof(float));

            #pragma omp for schedule(dynamic, 2)
            for (int b = 0; b < cpu_batches; ++b) {
                int s0 = gpu_shots + b * 16;
                uint16_t det_mask[W6_M];
                memset(det_mask, 0, sizeof(det_mask));
                for (int l = 0; l < 16; ++l) {
                    int s = s0 + l;
                    for (int d = 0; d < W6_M; ++d) {
                        if ((all_det64[s][d >> 6] >> (d & 63)) & 1ULL) det_mask[d] |= (uint16_t)(1u << l);
                    }
                }
                uint16_t ehm[W6_N];
                int cm = decode_cpu_16way_singlewin(det_mask, llr0_arr, W6_N_PHYS, 0.75f, 8, q_m, r_m, post16, ehm);
                t1_cpu += jtech_popcnt32((uint32_t)(cm & 0xFFFF));
                for (int l = 0; l < 16; ++l) {
                    int s = s0 + l;
                    uint8_t eh[W6_N];
                    if ((cm >> l) & 1) {
                        for (int v = 0; v < W6_N_PHYS; ++v) eh[v] = (uint8_t)((ehm[v] >> l) & 1u);
                        if (W6_N_PHYS < W6_N) memset(eh + W6_N_PHYS, 0, W6_N - W6_N_PHYS);
                    } else {
                        t3_cpu++;
                        osd0_fallback_w6_sparse_fast(all_det64[s], post16[l], llr0_arr, W6_N_PHYS, eh);
                    }
                    if (!verify_syndrome_w6(eh, all_det64[s], W6_N_PHYS)) syn_viol++;
                    uint16_t dlf = 0;
                    for (int v = 0; v < W6_N_PHYS; ++v) if (eh[v]) dlf ^= W6_LOG_MASK[v];
                    if (dlf != true_lf[s]) log_err++;
                }
            }
            hadukenn_arena_free(&arena);
        }
        p_clFinish(q);
        gpu_wait_ms = (jtech_now_sec() - t0) * 1e3;
    } else if (gpu_shots > 0) {
        size_t ls = 64;
        size_t gs = (((size_t)gpu_shots + ls - 1) / ls) * ls;
        err = p_clEnqueueNDRangeKernel(q, kern, 1, NULL, &gs, &ls, 0, NULL, NULL);
        if (err == CL_INVALID_WORK_GROUP_SIZE) {
            ls = 32; gs = (((size_t)gpu_shots + ls - 1) / ls) * ls;
            err = p_clEnqueueNDRangeKernel(q, kern, 1, NULL, &gs, &ls, 0, NULL, NULL);
        }
        p_clFinish(q);
        gpu_wait_ms = (jtech_now_sec() - t0) * 1e3;
    } else if (cpu_batches > 0) {
        #pragma omp parallel reduction(+:t1_cpu,t3_cpu,syn_viol,log_err)
        {
            HadukennArena arena;
            hadukenn_arena_init(&arena, 8U * 1024U * 1024U);
            v16f *q_m = (v16f *)hadukenn_arena_alloc(&arena, W6_E * sizeof(v16f));
            v16f *r_m = (v16f *)hadukenn_arena_alloc(&arena, W6_E * sizeof(v16f));
            float (*post16)[W6_N] = (float (*)[W6_N])hadukenn_arena_alloc(&arena, 16U * W6_N * sizeof(float));

            #pragma omp for schedule(dynamic, 2)
            for (int b = 0; b < cpu_batches; ++b) {
                int s0 = b * 16;
                uint16_t det_mask[W6_M];
                memset(det_mask, 0, sizeof(det_mask));
                for (int l = 0; l < 16; ++l) {
                    int s = s0 + l;
                    for (int d = 0; d < W6_M; ++d) {
                        if ((all_det64[s][d >> 6] >> (d & 63)) & 1ULL) det_mask[d] |= (uint16_t)(1u << l);
                    }
                }
                uint16_t ehm[W6_N];
                int cm = decode_cpu_16way_singlewin(det_mask, llr0_arr, W6_N_PHYS, 0.75f, 8, q_m, r_m, post16, ehm);
                t1_cpu += jtech_popcnt32((uint32_t)(cm & 0xFFFF));
                for (int l = 0; l < 16; ++l) {
                    int s = s0 + l;
                    uint8_t eh[W6_N];
                    if ((cm >> l) & 1) {
                        for (int v = 0; v < W6_N_PHYS; ++v) eh[v] = (uint8_t)((ehm[v] >> l) & 1u);
                        if (W6_N_PHYS < W6_N) memset(eh + W6_N_PHYS, 0, W6_N - W6_N_PHYS);
                    } else {
                        t3_cpu++;
                        osd0_fallback_w6_sparse_fast(all_det64[s], post16[l], llr0_arr, W6_N_PHYS, eh);
                    }
                    if (!verify_syndrome_w6(eh, all_det64[s], W6_N_PHYS)) syn_viol++;
                    uint16_t dlf = 0;
                    for (int v = 0; v < W6_N_PHYS; ++v) if (eh[v]) dlf ^= W6_LOG_MASK[v];
                    if (dlf != true_lf[s]) log_err++;
                }
            }
            hadukenn_arena_free(&arena);
        }
    }

    if (gpu_shots > 0) {
        double tt3_0 = jtech_now_sec();
        uint8_t *h_ehat = (uint8_t *)p_clEnqueueMapBuffer(q, d_ehat, CL_TRUE, CL_MAP_READ, 0, (size_t)W6_N * stride, 0, NULL, NULL, &err);
        float *h_post = (float *)p_clEnqueueMapBuffer(q, d_post, CL_TRUE, CL_MAP_READ, 0, (size_t)W6_N * stride * sizeof(float), 0, NULL, NULL, &err);
        int *h_conv = (int *)p_clEnqueueMapBuffer(q, d_conv, CL_TRUE, CL_MAP_READ, 0, (size_t)stride * sizeof(int), 0, NULL, NULL, &err);

        #pragma omp parallel for schedule(dynamic, 4) reduction(+:t1_gpu,t3_cpu,syn_viol,log_err)
        for (int s = 0; s < gpu_shots; ++s) {
            uint8_t eh[W6_N];
            if (h_conv[s]) {
                t1_gpu++;
                for (int v = 0; v < W6_N_PHYS; ++v) eh[v] = h_ehat[(size_t)v * stride + s];
                if (W6_N_PHYS < W6_N) memset(eh + W6_N_PHYS, 0, W6_N - W6_N_PHYS);
            } else {
                t3_cpu++;
                float pllr[W6_N];
                for (int v = 0; v < W6_N_PHYS; ++v) pllr[v] = h_post[(size_t)v * stride + s];
                if (W6_N_PHYS < W6_N) memset(pllr + W6_N_PHYS, 0, (size_t)(W6_N - W6_N_PHYS) * sizeof(float));
                osd0_fallback_w6_sparse_fast(all_det64[s], pllr, llr0_arr, W6_N_PHYS, eh);
            }
            if (!verify_syndrome_w6(eh, all_det64[s], W6_N_PHYS)) syn_viol++;
            uint16_t dlf = 0;
            for (int v = 0; v < W6_N_PHYS; ++v) if (eh[v]) dlf ^= W6_LOG_MASK[v];
            if (dlf != true_lf[s]) log_err++;
        }

        p_clEnqueueUnmapMemObject(q, d_ehat, h_ehat, 0, NULL, NULL);
        p_clEnqueueUnmapMemObject(q, d_post, h_post, 0, NULL, NULL);
        p_clEnqueueUnmapMemObject(q, d_conv, h_conv, 0, NULL, NULL);
        t3_ms = (jtech_now_sec() - tt3_0) * 1e3;
    }

    double elapsed_us = (jtech_now_sec() - t0) * 1e6;
    int rounds = n_shots * W6_R;
    printf("V46_OPENCL_ADRENO_QEC_W6[%s gpu_frac=%.2f thr=%d]: p=%.4f shots=%d (gpu=%d cpu=%d) rounds=%d syn_viol=%d t1_gpu=%d t1_cpu=%d t3_cpu=%d log_err=%d gpu_ms=%.2f t3_ms=%.2f latency=%.3fus/round\n",
           prec_tag, gpu_frac, n_threads, p_phys, n_shots, gpu_shots, n_shots - gpu_shots, rounds,
           syn_viol, t1_gpu, t1_cpu, t3_cpu, log_err, gpu_wait_ms, t3_ms, elapsed_us / rounds);

    p_clReleaseMemObject(d_cptr); p_clReleaseMemObject(d_cedg); p_clReleaseMemObject(d_vptr);
    p_clReleaseMemObject(d_vedg); p_clReleaseMemObject(d_ev); p_clReleaseMemObject(d_llr0);
    p_clReleaseMemObject(d_det); p_clReleaseMemObject(d_qp); p_clReleaseMemObject(d_rp);
    p_clReleaseMemObject(d_ehat); p_clReleaseMemObject(d_post); p_clReleaseMemObject(d_conv);
    p_clReleaseKernel(kern); p_clReleaseProgram(prog);
    p_clReleaseCommandQueue(q); p_clReleaseContext(ctx);
    jtech_dlclose(dll);
    free(all_det64); free(true_lf);
    return (syn_viol == 0 && log_err == 0) ? 0 : 1;
}
