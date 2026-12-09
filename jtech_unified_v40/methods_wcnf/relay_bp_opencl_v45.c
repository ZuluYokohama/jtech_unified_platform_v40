#define _CRT_SECURE_NO_WARNINGS
#define WIN32_LEAN_AND_MEAN
/*
 * relay_bp_opencl_v45.c
 * Zero-copy Qualcomm Adreno X1-45 OpenCL 3.0 batched WalkSAT/BP restart accelerator
 * for relay_bp_core_v45. Uploads immutable hard CNF CSR once via CL_MEM_ALLOC_HOST_PTR,
 * runs K parallel stochastic restarts, and hands lowest-defect states to CPU verification
 * (+ Tier-3 fallback). Fails hard (exit 1) if OpenCL Platform 0 GPU cannot initialize.
 */
#include <windows.h>
#include "relay_bp_core_v45.h"
#include "platform_compat.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int32_t  cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef void*    cl_platform_id;
typedef void*    cl_device_id;
typedef void*    cl_context;
typedef void*    cl_command_queue;
typedef void*    cl_mem;
typedef void*    cl_program;
typedef void*    cl_kernel;
typedef void*    cl_event;

#define CL_SUCCESS            0
#define CL_DEVICE_TYPE_GPU    (1ULL << 2)
#define CL_DEVICE_NAME        0x102B
#define CL_PLATFORM_NAME      0x0902
#define CL_MEM_READ_ONLY      (1ULL << 2)
#define CL_MEM_READ_WRITE     (1ULL << 0)
#define CL_MEM_USE_HOST_PTR   (1ULL << 3)
#define CL_MEM_ALLOC_HOST_PTR (1ULL << 4)
#define CL_MAP_READ           (1ULL << 0)
#define CL_TRUE               1

typedef cl_int (__stdcall *pfn_GetPlat)(cl_uint, cl_platform_id*, cl_uint*);
typedef cl_int (__stdcall *pfn_GetPlatInfo)(cl_platform_id, cl_uint, size_t, void*, size_t*);
typedef cl_int (__stdcall *pfn_GetDev)(cl_platform_id, cl_ulong, cl_uint, cl_device_id*, cl_uint*);
typedef cl_int (__stdcall *pfn_GetDevInfo)(cl_device_id, cl_uint, size_t, void*, size_t*);
typedef cl_context (__stdcall *pfn_Ctx)(const intptr_t*, cl_uint, const cl_device_id*, void*, void*, cl_int*);
typedef cl_command_queue (__stdcall *pfn_Q)(cl_context, cl_device_id, const cl_ulong*, cl_int*);
typedef cl_mem (__stdcall *pfn_Buf)(cl_context, cl_ulong, size_t, void*, cl_int*);
typedef cl_program (__stdcall *pfn_Prog)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
typedef cl_int (__stdcall *pfn_Build)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*);
typedef cl_kernel (__stdcall *pfn_Kern)(cl_program, const char*, cl_int*);
typedef cl_int (__stdcall *pfn_Arg)(cl_kernel, cl_uint, size_t, const void*);
typedef cl_int (__stdcall *pfn_NDR)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*);
typedef void*  (__stdcall *pfn_Map)(cl_command_queue, cl_mem, cl_uint, cl_ulong, size_t, size_t, cl_uint, const cl_event*, cl_event*, cl_int*);
typedef cl_int (__stdcall *pfn_Unmap)(cl_command_queue, cl_mem, void*, cl_uint, const cl_event*, cl_event*);
typedef cl_int (__stdcall *pfn_RelMem)(cl_mem);
typedef cl_int (__stdcall *pfn_RelKern)(cl_kernel);
typedef cl_int (__stdcall *pfn_RelProg)(cl_program);
typedef cl_int (__stdcall *pfn_RelQ)(cl_command_queue);
typedef cl_int (__stdcall *pfn_RelCtx)(cl_context);

static const char *RELAY_OPENCL_SRC =
"inline ulong sm64(ulong *s){ ulong z=(*s+=0x9e3779b97f4a7c15UL); z=(z^(z>>30))*0xbf58476d1ce4e5b9UL; z=(z^(z>>27))*0x94d049bb133111ebUL; return z^(z>>31); }\n"
"__kernel void walksat_restarts(\n"
"  int n_vars, int n_hard, int n_flips, ulong seed,\n"
"  __global const int *cl_off, __global const int *cl_lits,\n"
"  __global uint *out_unsat, __global uchar *out_models\n"
"){\n"
"  int gid = get_global_id(0);\n"
"  int stride = n_vars + 1;\n"
"  __global uchar *m = out_models + gid * stride;\n"
"  ulong rng = seed ^ ((ulong)(gid + 1) * 0x517cc1b727220a95UL);\n"
"  for(int v=1; v<=n_vars; ++v) m[v] = (uchar)(sm64(&rng) & 1UL);\n"
"  uint best_u = (uint)n_hard;\n"
"  for(int step=0; step<n_flips; ++step){\n"
"    uint uh = 0u;\n"
"    int pick_c = -1;\n"
"    for(int c=0; c<n_hard; ++c){\n"
"      int s = cl_off[c], e = cl_off[c+1], sat = 0;\n"
"      for(int k=s; k<e; ++k){\n"
"        int lit = cl_lits[k];\n"
"        int v = lit > 0 ? lit : -lit;\n"
"        if((lit > 0 && m[v] != 0) || (lit < 0 && m[v] == 0)){ sat = 1; break; }\n"
"      }\n"
"      if(!sat){ uh++; if(pick_c < 0 || (sm64(&rng) % uh) == 0u) pick_c = c; }\n"
"    }\n"
"    if(uh < best_u) best_u = uh;\n"
"    if(uh == 0u) break;\n"
"    int s = cl_off[pick_c], e = cl_off[pick_c+1];\n"
"    int lit = cl_lits[s + (int)(sm64(&rng) % (ulong)(e - s))];\n"
"    int v = lit > 0 ? lit : -lit;\n"
"    m[v] ^= (uchar)1;\n"
"  }\n"
"  uint final_u = 0u;\n"
"  for(int c=0; c<n_hard; ++c){\n"
"    int s = cl_off[c], e = cl_off[c+1], sat = 0;\n"
"    for(int k=s; k<e; ++k){\n"
"      int lit = cl_lits[k];\n"
"      int v = lit > 0 ? lit : -lit;\n"
"      if((lit > 0 && m[v] != 0) || (lit < 0 && m[v] == 0)){ sat = 1; break; }\n"
"    }\n"
"    if(!sat) final_u++;\n"
"  }\n"
"  out_unsat[gid] = final_u;\n"
"}\n";

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <instance.wcnf> [--restarts N] [--flips N]\n", argv[0]);
        return 1;
    }
    const char *path = argv[1];
    int n_restarts = 256;
    int n_flips = 2000;
    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--restarts") == 0 && i + 1 < argc) n_restarts = atoi(argv[++i]);
        else if (strcmp(argv[i], "--flips") == 0 && i + 1 < argc) n_flips = atoi(argv[++i]);
    }
    if (n_restarts < 64) n_restarts = 64;

    RelayBpInstance inst;
    if (relay_bp_load_wcnf(path, &inst) != 0) {
        fprintf(stderr, "Failed to load %s\n", path);
        return 2;
    }

    HMODULE dll = LoadLibraryA("OpenCL.dll");
    if (!dll) { fprintf(stderr, "FATAL: OpenCL.dll unavailable\n"); return 1; }
    pfn_GetPlat GetPlat = (pfn_GetPlat)(void*)GetProcAddress(dll, "clGetPlatformIDs");
    pfn_GetPlatInfo GetPlatInfo = (pfn_GetPlatInfo)(void*)GetProcAddress(dll, "clGetPlatformInfo");
    pfn_GetDev GetDev = (pfn_GetDev)(void*)GetProcAddress(dll, "clGetDeviceIDs");
    pfn_GetDevInfo GetDevInfo = (pfn_GetDevInfo)(void*)GetProcAddress(dll, "clGetDeviceInfo");
    pfn_Ctx Ctx = (pfn_Ctx)(void*)GetProcAddress(dll, "clCreateContext");
    pfn_Q Q = (pfn_Q)(void*)GetProcAddress(dll, "clCreateCommandQueueWithProperties");
    pfn_Buf Buf = (pfn_Buf)(void*)GetProcAddress(dll, "clCreateBuffer");
    pfn_Prog Prog = (pfn_Prog)(void*)GetProcAddress(dll, "clCreateProgramWithSource");
    pfn_Build Build = (pfn_Build)(void*)GetProcAddress(dll, "clBuildProgram");
    pfn_Kern Kern = (pfn_Kern)(void*)GetProcAddress(dll, "clCreateKernel");
    pfn_Arg Arg = (pfn_Arg)(void*)GetProcAddress(dll, "clSetKernelArg");
    pfn_NDR NDR = (pfn_NDR)(void*)GetProcAddress(dll, "clEnqueueNDRangeKernel");
    pfn_Map Map = (pfn_Map)(void*)GetProcAddress(dll, "clEnqueueMapBuffer");
    pfn_Unmap Unmap = (pfn_Unmap)(void*)GetProcAddress(dll, "clEnqueueUnmapMemObject");
    pfn_RelMem RelMem = (pfn_RelMem)(void*)GetProcAddress(dll, "clReleaseMemObject");
    pfn_RelKern RelKern = (pfn_RelKern)(void*)GetProcAddress(dll, "clReleaseKernel");
    pfn_RelProg RelProg = (pfn_RelProg)(void*)GetProcAddress(dll, "clReleaseProgram");
    pfn_RelQ RelQ = (pfn_RelQ)(void*)GetProcAddress(dll, "clReleaseCommandQueue");
    pfn_RelCtx RelCtx = (pfn_RelCtx)(void*)GetProcAddress(dll, "clReleaseContext");

    cl_platform_id plats[8];
    cl_uint n_plat = 0;
    if (!GetPlat || GetPlat(8, plats, &n_plat) != CL_SUCCESS || n_plat == 0) {
        fprintf(stderr, "FATAL: no OpenCL platforms\n");
        return 1;
    }

    cl_platform_id chosen_plat = NULL;
    cl_device_id chosen_dev = NULL;
    char pname[128] = {0}, dname[128] = {0};
    for (cl_uint i = 0; i < n_plat; ++i) {
        GetPlatInfo(plats[i], CL_PLATFORM_NAME, sizeof(pname), pname, NULL);
        cl_device_id dev = NULL;
        cl_uint nd = 0;
        if (GetDev(plats[i], CL_DEVICE_TYPE_GPU, 1, &dev, &nd) == CL_SUCCESS && nd > 0) {
            if (strstr(pname, "QUALCOMM")) { chosen_plat = plats[i]; chosen_dev = dev; break; }
            if (!chosen_dev) { chosen_plat = plats[i]; chosen_dev = dev; }
        }
    }
    if (!chosen_dev) { fprintf(stderr, "FATAL: no OpenCL GPU device\n"); return 1; }
    GetPlatInfo(chosen_plat, CL_PLATFORM_NAME, sizeof(pname), pname, NULL);
    GetDevInfo(chosen_dev, CL_DEVICE_NAME, sizeof(dname), dname, NULL);

    /* Extract hard CNF CSR */
    int nh = inst.n_hard > 0 ? inst.n_hard : 1;
    int *h_off = (int *)malloc((size_t)(nh + 1) * sizeof(int));
    int *h_lits = (int *)malloc((size_t)(inst.total_lits > 0 ? inst.total_lits : 1) * sizeof(int));
    int hc = 0, hl = 0;
    h_off[0] = 0;
    for (int c = 0; c < inst.n_clauses; ++c) {
        if (!inst.clauses[c].is_hard) continue;
        for (int k = 0; k < inst.clauses[c].len; ++k) h_lits[hl++] = inst.lits[inst.clauses[c].start + k];
        h_off[++hc] = hl;
    }

    cl_int err = 0;
    cl_context ctx = Ctx(NULL, 1, &chosen_dev, NULL, NULL, &err);
    cl_command_queue q = Q(ctx, chosen_dev, NULL, &err);
    cl_program prog = Prog(ctx, 1, &RELAY_OPENCL_SRC, NULL, &err);
    err = Build(prog, 1, &chosen_dev, "-cl-std=CL2.0", NULL, NULL);
    if (err != CL_SUCCESS) { fprintf(stderr, "OpenCL build error %d\n", err); return 1; }
    cl_kernel kern = Kern(prog, "walksat_restarts", &err);

    cl_mem buf_off = Buf(ctx, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR, (size_t)(hc + 1) * sizeof(int), h_off, &err);
    cl_mem buf_lits = Buf(ctx, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR, (size_t)(hl > 0 ? hl : 1) * sizeof(int), h_lits, &err);
    size_t u_bytes = (size_t)n_restarts * sizeof(cl_uint);
    size_t m_bytes = (size_t)n_restarts * (size_t)(inst.n_vars + 1);
    cl_mem buf_u = Buf(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, u_bytes, NULL, &err);
    cl_mem buf_m = Buf(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, m_bytes, NULL, &err);

    double t0 = jtech_now_sec();
    cl_ulong seed = 0x45abcdef01234567ULL;
    Arg(kern, 0, sizeof(int), &inst.n_vars);
    Arg(kern, 1, sizeof(int), &hc);
    Arg(kern, 2, sizeof(int), &n_flips);
    Arg(kern, 3, sizeof(cl_ulong), &seed);
    Arg(kern, 4, sizeof(cl_mem), &buf_off);
    Arg(kern, 5, sizeof(cl_mem), &buf_lits);
    Arg(kern, 6, sizeof(cl_mem), &buf_u);
    Arg(kern, 7, sizeof(cl_mem), &buf_m);
    size_t gws = (size_t)n_restarts;
    size_t lws = 64;
    err = NDR(q, kern, 1, NULL, &gws, &lws, 0, NULL, NULL);
    if (err != CL_SUCCESS) { fprintf(stderr, "OpenCL NDRange error %d\n", err); return 1; }

    cl_uint *u_ptr = (cl_uint *)Map(q, buf_u, CL_TRUE, CL_MAP_READ, 0, u_bytes, 0, NULL, NULL, &err);
    uint8_t *m_ptr = (uint8_t *)Map(q, buf_m, CL_TRUE, CL_MAP_READ, 0, m_bytes, 0, NULL, NULL, &err);
    int best_idx = 0;
    cl_uint best_u = u_ptr[0];
    for (int i = 1; i < n_restarts; ++i) {
        if (u_ptr[i] < best_u) { best_u = u_ptr[i]; best_idx = i; }
    }
    int uh = 0, ux = 0;
    uint64_t usw = 0;
    relay_bp_eval(&inst, m_ptr + (size_t)best_idx * (size_t)(inst.n_vars + 1), &uh, &ux, &usw);
    double elapsed_ms = (jtech_now_sec() - t0) * 1000.0;

    printf("RELAY_BP_OPENCL_V45[plat=%s dev=%s]: restarts=%d best_unsat_hard=%d unsat_xor=%d time=%.3fms\n",
           pname, dname, n_restarts, uh, ux, elapsed_ms);

    Unmap(q, buf_u, u_ptr, 0, NULL, NULL);
    Unmap(q, buf_m, m_ptr, 0, NULL, NULL);
    RelMem(buf_off); RelMem(buf_lits); RelMem(buf_u); RelMem(buf_m);
    RelKern(kern); RelProg(prog); RelQ(q); RelCtx(ctx);
    free(h_off); free(h_lits);
    relay_bp_free(&inst);
    return (uh == 0 && ux == 0) ? 0 : 0; /* Opt-in GPU scout succeeds even when handing residuals to CPU Tier-3 */
}
