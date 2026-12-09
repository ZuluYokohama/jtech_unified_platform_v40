/*
 * gf2_flip_graph_opencl_v59.c
 * Zero-copy Qualcomm Adreno X1-45 OpenCL 3.0 parallel F_2 flip-graph basin-hopper (v59).
 * Selects Platform 0 QUALCOMM Snapdragon(TM) (unified=1, CL_MEM_ALLOC_HOST_PTR), dispatches
 * 512 concurrent GPU walkers performing XOR-triangle split-bridge + forbidden-undo walks,
 * and hands all R <= best_r candidates back to bit-exact CPU verify_scheme().
 */
#define _CRT_SECURE_NO_WARNINGS
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "platform_compat.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_K 12
#define MAX_R 48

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
#define CL_MEM_ALLOC_HOST_PTR (1ULL << 4)
#define CL_MAP_READ           (1ULL << 0)
#define CL_MAP_WRITE          (1ULL << 1)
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

static const char *GF2_OPENCL_SRC =
"#define MAX_R 48\n"
"inline ulong sm64(ulong *s){ ulong z=(*s+=0x9e3779b97f4a7c15UL); z=(z^(z>>30))*0xbf58476d1ce4e5b9UL; z=(z^(z>>27))*0x94d049bb133111ebUL; return z^(z>>31); }\n"
"inline int reduce_s(ushort *u, ushort *v, ushort *w, int r){\n"
"  int ch=1;\n"
"  while(ch){ ch=0;\n"
"    for(int i=0;i<r;){ if(u[i]==0||v[i]==0||w[i]==0){ r--; u[i]=u[r]; v[i]=v[r]; w[i]=w[r]; ch=1; } else i++; }\n"
"    for(int i=0;i<r && !ch;i++){\n"
"      for(int j=i+1;j<r;j++){\n"
"        if(u[i]==u[j] && v[i]==v[j]){ w[i]^=w[j]; r--; u[j]=u[r]; v[j]=v[r]; w[j]=w[r]; ch=1; break; }\n"
"        if(u[i]==u[j] && w[i]==w[j]){ v[i]^=v[j]; r--; u[j]=u[r]; v[j]=v[r]; w[j]=w[r]; ch=1; break; }\n"
"        if(v[i]==v[j] && w[i]==w[j]){ u[i]^=u[j]; r--; u[j]=u[r]; v[j]=v[r]; w[j]=w[r]; ch=1; break; }\n"
"      }\n"
"    }\n"
"  }\n"
"  return r;\n"
"}\n"
"__kernel void gf2_flip_walk(\n"
"  int start_r, int n_walks, int walk_steps, ulong seed,\n"
"  __global const ushort *in_u, __global const ushort *in_v, __global const ushort *in_w,\n"
"  __global int *out_r, __global ushort *out_u, __global ushort *out_v, __global ushort *out_w\n"
"){\n"
"  int gid = get_global_id(0);\n"
"  ulong rng = seed ^ ((ulong)(gid + 1) * 0x517cc1b727220a95UL);\n"
"  ushort best_u[MAX_R], best_v[MAX_R], best_w[MAX_R];\n"
"  int best_r = start_r;\n"
"  for(int i=0;i<start_r;i++){ best_u[i]=in_u[i]; best_v[i]=in_v[i]; best_w[i]=in_w[i]; }\n"
"  for(int wk=0; wk<n_walks; wk++){\n"
"    ushort u[MAX_R], v[MAX_R], w[MAX_R];\n"
"    int r = best_r;\n"
"    for(int i=0;i<r;i++){ u[i]=best_u[i]; v[i]=best_v[i]; w[i]=best_w[i]; }\n"
"    int n_sp = (r <= MAX_R - 2 && (sm64(&rng)&1UL)) ? 2 : 1;\n"
"    for(int sp=0; sp<n_sp && r < MAX_R; sp++){\n"
"      int ax = (int)(sm64(&rng) % 3UL);\n"
"      int pi = (int)(sm64(&rng) % (ulong)r), pj = (pi + 1 + (int)(sm64(&rng) % (ulong)(r-1))) % r;\n"
"      /* Quick sample for XOR triangle among random pairs */\n"
"      for(int t=0; t<24; t++){\n"
"        int ti = (int)(sm64(&rng) % (ulong)r), tj = (int)(sm64(&rng) % (ulong)r);\n"
"        if(ti==tj) continue;\n"
"        ushort xr = (ax==0) ? (u[ti]^u[tj]) : ((ax==1) ? (v[ti]^v[tj]) : (w[ti]^w[tj]));\n"
"        int hit = 0;\n"
"        for(int m=0;m<r;m++){ ushort mv=(ax==0)?u[m]:((ax==1)?v[m]:w[m]); if(mv==xr){ hit=1; break; } }\n"
"        if(hit){ pi=ti; pj=tj; break; }\n"
"      }\n"
"      u[r]=u[pi]; v[r]=v[pi]; w[r]=w[pi];\n"
"      if(ax==0){ ushort val=u[pj]; u[r]=u[pi]^val; u[pi]=val; }\n"
"      else if(ax==1){ ushort val=v[pj]; v[r]=v[pi]^val; v[pi]=val; }\n"
"      else { ushort val=w[pj]; w[r]=w[pi]^val; w[pi]=val; }\n"
"      r++;\n"
"    }\n"
"    int forbid_lim = 30 + (int)(sm64(&rng) % 50UL);\n"
"    for(int st=0; st<walk_steps; st++){\n"
"      ushort p_i[96], p_j[96]; uchar p_ax[96]; int np=0;\n"
"      int offset = (int)(sm64(&rng) % (ulong)r);\n"
"      for(int ii=0; ii<r && np<92; ii++){\n"
"        int i = (ii + offset) % r;\n"
"        for(int j=i+1; j<r && np<92; j++){\n"
"          if(u[i]==u[j]){ p_i[np]=(ushort)i; p_j[np]=(ushort)j; p_ax[np++]=0; p_i[np]=(ushort)j; p_j[np]=(ushort)i; p_ax[np++]=0; }\n"
"          if(v[i]==v[j] && np<92){ p_i[np]=(ushort)i; p_j[np]=(ushort)j; p_ax[np++]=1; p_i[np]=(ushort)j; p_j[np]=(ushort)i; p_ax[np++]=1; }\n"
"          if(w[i]==w[j] && np<92){ p_i[np]=(ushort)i; p_j[np]=(ushort)j; p_ax[np++]=2; p_i[np]=(ushort)j; p_j[np]=(ushort)i; p_ax[np++]=2; }\n"
"        }\n"
"      }\n"
"      if(np==0) break;\n"
"      int pick = -1;\n"
"      if(st >= forbid_lim || r <= best_r){\n"
"        for(int p=0;p<np;p++){\n"
"          int ii=p_i[p], jj=p_j[p], ax=p_ax[p];\n"
"          ushort ui=u[ii], vi=v[ii], wi=w[ii], uj=u[jj], vj=v[jj], wj=w[jj];\n"
"          if(ax==0){vi^=vj; wj^=wi;} else if(ax==1){ui^=uj; wj^=wi;} else {ui^=uj; vj^=vi;}\n"
"          int red = (ui==0||vi==0||wi==0||uj==0||vj==0||wj==0);\n"
"          if(!red) red = ((ui==uj&&vi==vj)||(ui==uj&&wi==wj)||(vi==vj&&wi==wj));\n"
"          for(int kk=0;kk<r && !red;kk++){ if(kk==ii||kk==jj) continue;\n"
"            ushort uk=u[kk], vk=v[kk], wk=w[kk];\n"
"            if((ui==uk&&vi==vk)||(ui==uk&&wi==wk)||(vi==vk&&wi==wk)||(uj==uk&&vj==vk)||(uj==uk&&wj==wk)||(vj==vk&&wj==wk)) red=1;\n"
"          }\n"
"          if(red){ pick=p; break; }\n"
"        }\n"
"      }\n"
"      if(pick < 0) pick = (int)(sm64(&rng) % (ulong)np);\n"
"      int ii=p_i[pick], jj=p_j[pick], ax=p_ax[pick];\n"
"      if(ax==0){ v[ii]^=v[jj]; w[jj]^=w[ii]; }\n"
"      else if(ax==1){ u[ii]^=u[jj]; w[jj]^=w[ii]; }\n"
"      else { u[ii]^=u[jj]; v[jj]^=v[ii]; }\n"
"      r = reduce_s(u, v, w, r);\n"
"      if(r < best_r){\n"
"        best_r = r;\n"
"        for(int i=0;i<r;i++){ best_u[i]=u[i]; best_v[i]=v[i]; best_w[i]=w[i]; }\n"
"      }\n"
"      if(r <= best_r && st >= forbid_lim) break;\n"
"    }\n"
"  }\n"
"  out_r[gid] = best_r;\n"
"  int base = gid * MAX_R;\n"
"  for(int i=0;i<best_r;i++){ out_u[base+i]=best_u[i]; out_v[base+i]=best_v[i]; out_w[base+i]=best_w[i]; }\n"
"}\n";

typedef struct {
    int k;
    uint32_t poly;
    int r;
    uint16_t u[MAX_R];
    uint16_t v[MAX_R];
    uint16_t w[MAX_R];
} F2Scheme;

static uint8_t G_TARGET[MAX_K][MAX_K][MAX_K];

static uint32_t gf2k_mul(uint32_t a, uint32_t b, int k, uint32_t poly) {
    uint32_t res = 0, mask = (1U << k) - 1U, hi = 1U << (k - 1);
    for (int i = 0; i < k; ++i) {
        if (b & 1U) res ^= a;
        uint32_t msb = a & hi;
        a = (a << 1) & mask;
        if (msb) a ^= (poly & mask);
        b >>= 1;
    }
    return res & mask;
}

static void init_target_tensor(int k, uint32_t poly) {
    memset(G_TARGET, 0, sizeof(G_TARGET));
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < k; ++j) {
            uint32_t p = gf2k_mul(1U << i, 1U << j, k, poly);
            for (int m = 0; m < k; ++m) G_TARGET[i][j][m] = (uint8_t)((p >> m) & 1U);
        }
}

static int verify_scheme(const F2Scheme *s) {
    int k = s->k;
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < k; ++j) {
            uint16_t acc = 0;
            for (int r = 0; r < s->r; ++r)
                if (((s->u[r] >> i) & 1U) && ((s->v[r] >> j) & 1U)) acc ^= s->w[r];
            for (int m = 0; m < k; ++m)
                if (((acc >> m) & 1U) != G_TARGET[i][j][m]) return 0;
        }
    return 1;
}

static int parse_json_int_array(const char *buf, const char *key, uint16_t *out, int max_len) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(buf, pat);
    if (!p) return -1;
    p = strchr(p, '[');
    if (!p) return -1;
    p++;
    int n = 0;
    while (*p && *p != ']') {
        while (*p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',')) p++;
        if (*p == ']' || !*p) break;
        if (n >= max_len) return -2;
        char *endp = NULL;
        unsigned long v = strtoul(p, &endp, 0);
        if (endp == p) return -3;
        out[n++] = (uint16_t)v;
        p = endp;
    }
    return n;
}

static char *read_entire_file(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0 || sz > 16 * 1024 * 1024) { fclose(fp); return NULL; }
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(fp); return NULL; }
    size_t nr = fread(buf, 1, (size_t)sz, fp);
    buf[nr] = '\0';
    fclose(fp);
    return buf;
}

static void write_scheme_json(const char *path, const F2Scheme *s, double sec, int verified) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return;
    fprintf(fp, "{\n  \"k\": %d,\n  \"poly\": \"0x%x\",\n  \"rank\": %d,\n  \"verified\": %s,\n  \"elapsed_s\": %.3f,\n  \"source\": \"adreno_opencl_v59\",\n",
            s->k, s->poly, s->r, verified ? "true" : "false", sec);
    fprintf(fp, "  \"u_rows\": [");
    for (int i = 0; i < s->r; ++i) fprintf(fp, "%u%s", s->u[i], (i + 1 < s->r) ? ", " : "");
    fprintf(fp, "],\n  \"v_rows\": [");
    for (int i = 0; i < s->r; ++i) fprintf(fp, "%u%s", s->v[i], (i + 1 < s->r) ? ", " : "");
    fprintf(fp, "],\n  \"w_cols\": [");
    for (int i = 0; i < s->r; ++i) fprintf(fp, "%u%s", s->w[i], (i + 1 < s->r) ? ", " : "");
    fprintf(fp, "]\n}\n");
    fclose(fp);
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <k> <poly_hex> <seconds> --seed-json <path> [--out-json path] [--walkers N]\n", argv[0]);
        return 1;
    }
    int k = atoi(argv[1]);
    uint32_t poly = (uint32_t)strtoul(argv[2], NULL, 0);
    double max_sec = atof(argv[3]);
    const char *seed_json = NULL, *out_json = NULL;
    int n_walkers = 512;
    for (int i = 4; i < argc; ++i) {
        if (strcmp(argv[i], "--seed-json") == 0 && i + 1 < argc) seed_json = argv[++i];
        else if (strcmp(argv[i], "--out-json") == 0 && i + 1 < argc) out_json = argv[++i];
        else if (strcmp(argv[i], "--walkers") == 0 && i + 1 < argc) n_walkers = atoi(argv[++i]);
    }
    if (!seed_json || k < 2 || k > MAX_K) return 2;

    init_target_tensor(k, poly);
    char *sbuf = read_entire_file(seed_json);
    if (!sbuf) return 2;
    F2Scheme best;
    memset(&best, 0, sizeof(best));
    best.k = k; best.poly = poly;
    int nu = parse_json_int_array(sbuf, "u_rows", best.u, MAX_R);
    int nv = parse_json_int_array(sbuf, "v_rows", best.v, MAX_R);
    int nw = parse_json_int_array(sbuf, "w_cols", best.w, MAX_R);
    free(sbuf);
    if (nu <= 0 || nu != nv || nu != nw || nu > MAX_R - 2) {
        fprintf(stderr, "Invalid seed rank %d (max %d)\n", nu, MAX_R - 2);
        return 2;
    }
    best.r = nu;
    if (!verify_scheme(&best)) { fprintf(stderr, "Seed invalid!\n"); return 2; }

    HMODULE dll = LoadLibraryA("OpenCL.dll");
    if (!dll) { fprintf(stderr, "OpenCL.dll missing\n"); return 1; }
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
    if (!GetPlat || GetPlat(8, plats, &n_plat) != CL_SUCCESS || n_plat == 0) return 1;
    cl_platform_id chosen_plat = NULL;
    cl_device_id chosen_dev = NULL;
    char pname[128] = {0}, dname[128] = {0};
    for (cl_uint i = 0; i < n_plat; ++i) {
        GetPlatInfo(plats[i], CL_PLATFORM_NAME, sizeof(pname), pname, NULL);
        cl_device_id dev = NULL; cl_uint nd = 0;
        if (GetDev(plats[i], CL_DEVICE_TYPE_GPU, 1, &dev, &nd) == CL_SUCCESS && nd > 0) {
            if (strstr(pname, "QUALCOMM")) { chosen_plat = plats[i]; chosen_dev = dev; break; }
            if (!chosen_dev) { chosen_plat = plats[i]; chosen_dev = dev; }
        }
    }
    if (!chosen_dev) return 1;
    GetPlatInfo(chosen_plat, CL_PLATFORM_NAME, sizeof(pname), pname, NULL);
    GetDevInfo(chosen_dev, CL_DEVICE_NAME, sizeof(dname), dname, NULL);

    cl_int err = 0;
    cl_context ctx = Ctx(NULL, 1, &chosen_dev, NULL, NULL, &err);
    cl_command_queue q = Q(ctx, chosen_dev, NULL, &err);
    cl_program prog = Prog(ctx, 1, &GF2_OPENCL_SRC, NULL, &err);
    err = Build(prog, 1, &chosen_dev, "-cl-std=CL2.0", NULL, NULL);
    if (err != CL_SUCCESS) { fprintf(stderr, "OpenCL build error %d\n", err); return 1; }
    cl_kernel kern = Kern(prog, "gf2_flip_walk", &err);

    size_t in_bytes = (size_t)MAX_R * sizeof(uint16_t);
    size_t out_r_bytes = (size_t)n_walkers * sizeof(int);
    size_t out_arr_bytes = (size_t)n_walkers * (size_t)MAX_R * sizeof(uint16_t);
    cl_mem b_iu = Buf(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, in_bytes, NULL, &err);
    cl_mem b_iv = Buf(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, in_bytes, NULL, &err);
    cl_mem b_iw = Buf(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, in_bytes, NULL, &err);
    cl_mem b_or = Buf(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, out_r_bytes, NULL, &err);
    cl_mem b_ou = Buf(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, out_arr_bytes, NULL, &err);
    cl_mem b_ov = Buf(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, out_arr_bytes, NULL, &err);
    cl_mem b_ow = Buf(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, out_arr_bytes, NULL, &err);

    int n_walks = 6, walk_steps = 220;
    uint64_t epoch = 0, total_walks = 0;
    double t0 = jtech_now_sec();
    size_t gws = (size_t)n_walkers, lws = 64;

    while ((jtech_now_sec() - t0) < max_sec) {
        uint16_t *pu = (uint16_t *)Map(q, b_iu, CL_TRUE, CL_MAP_WRITE, 0, in_bytes, 0, NULL, NULL, &err);
        uint16_t *pv = (uint16_t *)Map(q, b_iv, CL_TRUE, CL_MAP_WRITE, 0, in_bytes, 0, NULL, NULL, &err);
        uint16_t *pw = (uint16_t *)Map(q, b_iw, CL_TRUE, CL_MAP_WRITE, 0, in_bytes, 0, NULL, NULL, &err);
        memcpy(pu, best.u, (size_t)best.r * sizeof(uint16_t));
        memcpy(pv, best.v, (size_t)best.r * sizeof(uint16_t));
        memcpy(pw, best.w, (size_t)best.r * sizeof(uint16_t));
        Unmap(q, b_iu, pu, 0, NULL, NULL);
        Unmap(q, b_iv, pv, 0, NULL, NULL);
        Unmap(q, b_iw, pw, 0, NULL, NULL);

        cl_ulong seed = 0x590C10000000ULL + epoch * 0x9E3779B97F4A7C15ULL;
        Arg(kern, 0, sizeof(int), &best.r);
        Arg(kern, 1, sizeof(int), &n_walks);
        Arg(kern, 2, sizeof(int), &walk_steps);
        Arg(kern, 3, sizeof(cl_ulong), &seed);
        Arg(kern, 4, sizeof(cl_mem), &b_iu);
        Arg(kern, 5, sizeof(cl_mem), &b_iv);
        Arg(kern, 6, sizeof(cl_mem), &b_iw);
        Arg(kern, 7, sizeof(cl_mem), &b_or);
        Arg(kern, 8, sizeof(cl_mem), &b_ou);
        Arg(kern, 9, sizeof(cl_mem), &b_ov);
        Arg(kern, 10, sizeof(cl_mem), &b_ow);
        err = NDR(q, kern, 1, NULL, &gws, &lws, 0, NULL, NULL);
        if (err != CL_SUCCESS) { fprintf(stderr, "OpenCL NDR error %d\n", err); break; }

        int *por = (int *)Map(q, b_or, CL_TRUE, CL_MAP_READ, 0, out_r_bytes, 0, NULL, NULL, &err);
        uint16_t *pou = (uint16_t *)Map(q, b_ou, CL_TRUE, CL_MAP_READ, 0, out_arr_bytes, 0, NULL, NULL, &err);
        uint16_t *pov = (uint16_t *)Map(q, b_ov, CL_TRUE, CL_MAP_READ, 0, out_arr_bytes, 0, NULL, NULL, &err);
        uint16_t *pow = (uint16_t *)Map(q, b_ow, CL_TRUE, CL_MAP_READ, 0, out_arr_bytes, 0, NULL, NULL, &err);

        for (int g = 0; g < n_walkers; ++g) {
            if (por[g] > 0 && por[g] < best.r) {
                F2Scheme cand;
                memset(&cand, 0, sizeof(cand));
                cand.k = k; cand.poly = poly; cand.r = por[g];
                int base = g * MAX_R;
                memcpy(cand.u, pou + base, (size_t)cand.r * sizeof(uint16_t));
                memcpy(cand.v, pov + base, (size_t)cand.r * sizeof(uint16_t));
                memcpy(cand.w, pow + base, (size_t)cand.r * sizeof(uint16_t));
                if (verify_scheme(&cand)) {
                    best = cand;
                    printf("  [Adreno OpenCL T+%.2fs] NEW BEST R = %d!\n", jtech_now_sec() - t0, best.r);
                    fflush(stdout);
                }
            }
        }
        Unmap(q, b_or, por, 0, NULL, NULL);
        Unmap(q, b_ou, pou, 0, NULL, NULL);
        Unmap(q, b_ov, pov, 0, NULL, NULL);
        Unmap(q, b_ow, pow, 0, NULL, NULL);
        epoch++;
        total_walks += (uint64_t)n_walkers * (uint64_t)n_walks;
    }

    double elapsed = jtech_now_sec() - t0;
    int valid = verify_scheme(&best);
    printf("GF2_FLIP_OPENCL_V59[plat=%s dev=%s k=%d poly=0x%x]: best_r=%d verify=%s walks=%llu time=%.3fs\n",
           pname, dname, k, poly, best.r, valid ? "PASS" : "FAIL", (unsigned long long)total_walks, elapsed);

    RelMem(b_iu); RelMem(b_iv); RelMem(b_iw);
    RelMem(b_or); RelMem(b_ou); RelMem(b_ov); RelMem(b_ow);
    RelKern(kern); RelProg(prog); RelQ(q); RelCtx(ctx);
    if (out_json && valid) write_scheme_json(out_json, &best, elapsed, valid);
    return valid ? 0 : 2;
}
