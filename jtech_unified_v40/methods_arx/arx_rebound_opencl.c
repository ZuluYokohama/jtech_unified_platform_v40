/*
 * arx_rebound_opencl.c
 * Phase 3 Adreno X1-45 OpenCL 3.0 zero-copy batched backward-inverted internal state-match
 * scanner (`coupled_bwd_state_match`: S_R == S'_R with distinct IVs S_0 != S'_0; NOT SFS).
 * Loads OpenCL.dll dynamically, picks Platform 0 (QUALCOMM Snapdragon(TM)), scans
 * coupled FIPS 180-4 message schedules across R=25 and R=32 via CL_MEM_ALLOC_HOST_PTR,
 * and appends the top GPU-discovered candidates to build/v43_sfs_candidates.json.
 */
#define _CRT_SECURE_NO_WARNINGS
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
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

#define CL_SUCCESS              0
#define CL_DEVICE_TYPE_GPU      (1ULL << 2)
#define CL_DEVICE_NAME          0x102B
#define CL_PLATFORM_NAME        0x0902
#define CL_MEM_READ_WRITE       (1ULL << 0)
#define CL_MEM_ALLOC_HOST_PTR   (1ULL << 4)
#define CL_MAP_READ             (1ULL << 0)
#define CL_TRUE                 1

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

typedef struct {
    HMODULE dll;
    pfn_GetPlat GetPlat; pfn_GetPlatInfo GetPlatInfo;
    pfn_GetDev GetDev; pfn_GetDevInfo GetDevInfo;
    pfn_Ctx Ctx; pfn_Q Q; pfn_Buf Buf;
    pfn_Prog Prog; pfn_Build Build; pfn_Kern Kern; pfn_Arg Arg; pfn_NDR NDR;
    pfn_Map Map; pfn_Unmap Unmap;
    pfn_RelMem RelMem; pfn_RelKern RelKern; pfn_RelProg RelProg; pfn_RelQ RelQ; pfn_RelCtx RelCtx;
} OclFns;

static int load_ocl(OclFns *f) {
    memset(f, 0, sizeof(*f));
    f->dll = LoadLibraryA("OpenCL.dll");
    if (!f->dll) return 0;
    f->GetPlat = (pfn_GetPlat)(void*)GetProcAddress(f->dll, "clGetPlatformIDs");
    f->GetPlatInfo = (pfn_GetPlatInfo)(void*)GetProcAddress(f->dll, "clGetPlatformInfo");
    f->GetDev = (pfn_GetDev)(void*)GetProcAddress(f->dll, "clGetDeviceIDs");
    f->GetDevInfo = (pfn_GetDevInfo)(void*)GetProcAddress(f->dll, "clGetDeviceInfo");
    f->Ctx = (pfn_Ctx)(void*)GetProcAddress(f->dll, "clCreateContext");
    f->Q = (pfn_Q)(void*)GetProcAddress(f->dll, "clCreateCommandQueueWithProperties");
    f->Buf = (pfn_Buf)(void*)GetProcAddress(f->dll, "clCreateBuffer");
    f->Prog = (pfn_Prog)(void*)GetProcAddress(f->dll, "clCreateProgramWithSource");
    f->Build = (pfn_Build)(void*)GetProcAddress(f->dll, "clBuildProgram");
    f->Kern = (pfn_Kern)(void*)GetProcAddress(f->dll, "clCreateKernel");
    f->Arg = (pfn_Arg)(void*)GetProcAddress(f->dll, "clSetKernelArg");
    f->NDR = (pfn_NDR)(void*)GetProcAddress(f->dll, "clEnqueueNDRangeKernel");
    f->Map = (pfn_Map)(void*)GetProcAddress(f->dll, "clEnqueueMapBuffer");
    f->Unmap = (pfn_Unmap)(void*)GetProcAddress(f->dll, "clEnqueueUnmapMemObject");
    f->RelMem = (pfn_RelMem)(void*)GetProcAddress(f->dll, "clReleaseMemObject");
    f->RelKern = (pfn_RelKern)(void*)GetProcAddress(f->dll, "clReleaseKernel");
    f->RelProg = (pfn_RelProg)(void*)GetProcAddress(f->dll, "clReleaseProgram");
    f->RelQ = (pfn_RelQ)(void*)GetProcAddress(f->dll, "clReleaseCommandQueue");
    f->RelCtx = (pfn_RelCtx)(void*)GetProcAddress(f->dll, "clReleaseContext");
    return f->GetPlat && f->Ctx && f->Q && f->Buf && f->Prog && f->Build && f->Kern && f->Arg && f->NDR && f->Map;
}

typedef struct {
    uint32_t score;
    uint32_t hw_iv;
    uint32_t hw_dw16;
    uint32_t hw_sched;
    uint32_t hw_ds16;
    uint32_t s0_a[8];
    uint32_t s0_b[8];
    uint32_t m_a[16];
    uint32_t m_b[16];
    uint32_t s_end[8];
} GpuCandidate;

static const char *ARX_REBOUND_CL =
"__constant uint K64[64] = {\n"
"  0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,\n"
"  0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,\n"
"  0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,\n"
"  0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,\n"
"  0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,\n"
"  0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,\n"
"  0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,\n"
"  0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u\n"
"};\n"
"inline ulong sm64(ulong *s){ ulong z=(*s+=0x9e3779b97f4a7c15UL); z=(z^(z>>30))*0xbf58476d1ce4e5b9UL; z=(z^(z>>27))*0x94d049bb133111ebUL; return z^(z>>31); }\n"
"inline uint r32(uint x,int n){ return rotate(x,(uint)(32-n)); }\n"
"inline uint S0(uint x){ return r32(x,2)^r32(x,13)^r32(x,22); }\n"
"inline uint S1(uint x){ return r32(x,6)^r32(x,11)^r32(x,25); }\n"
"inline uint g0(uint x){ return r32(x,7)^r32(x,18)^(x>>3); }\n"
"inline uint g1(uint x){ return r32(x,17)^r32(x,19)^(x>>10); }\n"
"inline void bwd1(uint s[8], uint w, int r){\n"
"  uint a=s[1],b=s[2],c=s[3],e=s[5],f=s[6],g=s[7];\n"
"  uint t2 = S0(a) + ((a&b)^(a&c)^(b&c));\n"
"  uint t1 = s[0] - t2;\n"
"  uint d = s[4] - t1;\n"
"  uint h = t1 - S1(e) - ((e&f)^((~e)&g)) - K64[r] - w;\n"
"  s[0]=a; s[1]=b; s[2]=c; s[3]=d; s[4]=e; s[5]=f; s[6]=g; s[7]=h;\n"
"}\n"
"typedef struct {\n"
"  uint score, hw_iv, hw_dw16, hw_sched, hw_ds16;\n"
"  uint s0_a[8], s0_b[8], m_a[16], m_b[16], s_end[8];\n"
"} GpuCand;\n"
"__kernel void bwd_state_match_scan(uint rounds, ulong base_seed, uint iters_per_wi, __global GpuCand *out){\n"
"  uint gid = get_global_id(0);\n"
"  ulong rng = base_seed ^ ((ulong)gid * 0x517cc1b727220a95UL) ^ ((ulong)rounds << 40);\n"
"  GpuCand best; best.score = 0x0FFFFFFFu;\n"
"  for(uint it=0; it<iters_per_wi; ++it){\n"
"    uint ma[16], mb[16], wa[32], wb[32], sa[8], sb[8], send[8];\n"
"    for(int i=0;i<16;++i){ ma[i]=(uint)sm64(&rng); mb[i]=ma[i]; }\n"
"    uint idx = (uint)(sm64(&rng) % (rounds <= 25 ? 4UL : 8UL));\n"
"    mb[idx] ^= (1u << (uint)(sm64(&rng) & 31UL));\n"
"    if(it & 1u) mb[(idx+1u)&15u] ^= g0(ma[idx]) ^ g0(mb[idx]);\n"
"    for(int i=0;i<16;++i){ wa[i]=ma[i]; wb[i]=mb[i]; }\n"
"    for(uint i=16;i<rounds;++i){\n"
"      wa[i] = g1(wa[i-2]) + wa[i-7] + g0(wa[i-15]) + wa[i-16];\n"
"      wb[i] = g1(wb[i-2]) + wb[i-7] + g0(wb[i-15]) + wb[i-16];\n"
"    }\n"
"    for(int i=0;i<8;++i){ send[i]=(uint)sm64(&rng); sa[i]=send[i]; sb[i]=send[i]; }\n"
"    uint hw_ds16 = 0u;\n"
"    for(int r=(int)rounds-1; r>=0; --r){\n"
"      bwd1(sa, wa[r], r); bwd1(sb, wb[r], r);\n"
"      if(r == 16){ for(int k=0;k<8;++k) hw_ds16 += popcount(sa[k]^sb[k]); }\n"
"    }\n"
"    uint hw_iv=0u, hw_dw=0u, hw_sc=0u;\n"
"    for(int k=0;k<8;++k) hw_iv += popcount(sa[k]^sb[k]);\n"
"    for(int i=0;i<16;++i) hw_dw += popcount(ma[i]^mb[i]);\n"
"    for(uint r=16;r<rounds;++r) hw_sc += popcount(wa[r]^wb[r]);\n"
"    uint sc = hw_iv*2u + hw_dw + hw_sc;\n"
"    if(sc < best.score){\n"
"      best.score=sc; best.hw_iv=hw_iv; best.hw_dw16=hw_dw; best.hw_sched=hw_sc; best.hw_ds16=hw_ds16;\n"
"      for(int i=0;i<8;++i){ best.s0_a[i]=sa[i]; best.s0_b[i]=sb[i]; best.s_end[i]=send[i]; }\n"
"      for(int i=0;i<16;++i){ best.m_a[i]=ma[i]; best.m_b[i]=mb[i]; }\n"
"    }\n"
"  }\n"
"  out[gid] = best;\n"
"}\n";

static uint32_t pop32(uint32_t x) {
    uint32_t c = 0;
    while (x) { x &= (x - 1); ++c; }
    return c;
}

static void fmt_hex_array(char *dst, size_t cap, const uint32_t *a, int n) {
    size_t pos = 0;
    pos += (size_t)snprintf(dst + pos, cap - pos, "[");
    for (int i = 0; i < n; ++i) {
        pos += (size_t)snprintf(dst + pos, cap - pos, "\"0x%08x\"%s", a[i], (i + 1 < n) ? "," : "");
    }
    snprintf(dst + pos, cap - pos, "]");
}

static void append_gpu_candidates_json(const char *path, const GpuCandidate *c25, const GpuCandidate *c32) {
    FILE *fp = fopen(path, "rb");
    char *orig = NULL;
    long len = 0;
    if (fp) {
        fseek(fp, 0, SEEK_END);
        len = ftell(fp);
        fseek(fp, 0, SEEK_SET);
        orig = (char *)malloc((size_t)len + 1);
        if (orig && len > 0) fread(orig, 1, (size_t)len, fp);
        if (orig) orig[len] = '\0';
        fclose(fp);
    }

    char prefix[131072];
    size_t keep_len = 0;
    int had_existing = 0;
    if (orig) {
        char *arr_end = strrchr(orig, ']');
        if (arr_end) {
            keep_len = (size_t)(arr_end - orig);
            while (keep_len > 0 && (orig[keep_len - 1] == '\n' || orig[keep_len - 1] == '\r' || orig[keep_len - 1] == ' ')) {
                keep_len--;
            }
            if (keep_len > 0 && orig[keep_len - 1] == '}') had_existing = 1;
        }
    }

    fp = fopen(path, "wb");
    if (!fp) { free(orig); return; }
    if (had_existing) {
        fwrite(orig, 1, keep_len, fp);
        fprintf(fp, ",\n");
    } else {
        fprintf(fp, "{\n  \"version\": \"v43\",\n  \"candidates\": [\n");
    }

    const GpuCandidate *list[2] = {c25, c32};
    const int rds[2] = {25, 32};
    for (int idx = 0; idx < 2; ++idx) {
        const GpuCandidate *c = list[idx];
        uint32_t ivd[8], dma_u32[8], dmb_u32[8];
        uint32_t hw_dm = 0;
        for (int i = 0; i < 8; ++i) {
            ivd[i] = c->s0_a[i] ^ c->s0_b[i];
            dma_u32[i] = c->s0_a[i] + c->s_end[i];
            dmb_u32[i] = c->s0_b[i] + c->s_end[i];
            hw_dm += pop32(dma_u32[i] ^ dmb_u32[i]);
        }
        int is_true_sfs = (c->hw_iv == 0u && hw_dm == 0u);
        char s0a[256], s0b[256], ivs[256], ma[512], mb[512], send[256], dma[256], dmb[256];
        fmt_hex_array(s0a, sizeof(s0a), c->s0_a, 8);
        fmt_hex_array(s0b, sizeof(s0b), c->s0_b, 8);
        fmt_hex_array(ivs, sizeof(ivs), ivd, 8);
        fmt_hex_array(ma, sizeof(ma), c->m_a, 16);
        fmt_hex_array(mb, sizeof(mb), c->m_b, 16);
        fmt_hex_array(send, sizeof(send), c->s_end, 8);
        fmt_hex_array(dma, sizeof(dma), dma_u32, 8);
        fmt_hex_array(dmb, sizeof(dmb), dmb_u32, 8);
        fprintf(fp,
            "    {\n"
            "      \"mode\": \"mode_b_coupled_bwd_state_match_opencl_r%d\",\n"
            "      \"classification\": \"coupled_bwd_state_match\",\n"
            "      \"source\": \"adreno_opencl\",\n"
            "      \"rounds\": %d,\n"
            "      \"hw_iv_delta\": %u,\n"
            "      \"hw_dw16\": %u,\n"
            "      \"hw_dw_sched\": %u,\n"
            "      \"hw_ds16\": %u,\n"
            "      \"hw_ds_out\": 0,\n"
            "      \"hw_dm_out\": %u,\n"
            "      \"is_true_sfs\": %s,\n"
            "      \"s0_a\": %s,\n"
            "      \"s0_b\": %s,\n"
            "      \"iv_delta\": %s,\n"
            "      \"m_a\": %s,\n"
            "      \"m_b\": %s,\n"
            "      \"s_out_a\": %s,\n"
            "      \"s_out_b\": %s,\n"
            "      \"dm_out_a\": %s,\n"
            "      \"dm_out_b\": %s\n"
            "    }%s\n",
            rds[idx], rds[idx], c->hw_iv, c->hw_dw16, c->hw_sched, c->hw_ds16,
            hw_dm, is_true_sfs ? "true" : "false",
            s0a, s0b, ivs, ma, mb, send, send, dma, dmb, (idx == 0) ? "," : ""
        );
    }
    fprintf(fp, "  ]\n}\n");
    fclose(fp);
    (void)prefix;
    free(orig);
}

int main(void) {
    OclFns f;
    if (!load_ocl(&f)) {
        fprintf(stderr, "OpenCL.dll missing or incomplete\n");
        return 1;
    }
    cl_platform_id plats[8];
    cl_uint n_plat = 0;
    if (f.GetPlat(8, plats, &n_plat) != CL_SUCCESS || n_plat == 0) return 1;

    cl_platform_id chosen_plat = plats[0];
    cl_device_id chosen_dev = NULL;
    char pname[128] = {0}, dname[128] = {0};
    for (cl_uint i = 0; i < n_plat; ++i) {
        f.GetPlatInfo(plats[i], CL_PLATFORM_NAME, sizeof(pname), pname, NULL);
        cl_device_id dev = NULL;
        cl_uint nd = 0;
        if (f.GetDev(plats[i], CL_DEVICE_TYPE_GPU, 1, &dev, &nd) == CL_SUCCESS && nd > 0) {
            if (strstr(pname, "QUALCOMM")) {
                chosen_plat = plats[i];
                chosen_dev = dev;
                break;
            }
            if (!chosen_dev) { chosen_plat = plats[i]; chosen_dev = dev; }
        }
    }
    if (!chosen_dev) return 1;
    f.GetPlatInfo(chosen_plat, CL_PLATFORM_NAME, sizeof(pname), pname, NULL);
    f.GetDevInfo(chosen_dev, CL_DEVICE_NAME, sizeof(dname), dname, NULL);

    cl_int err = 0;
    cl_context ctx = f.Ctx(NULL, 1, &chosen_dev, NULL, NULL, &err);
    cl_command_queue q = f.Q(ctx, chosen_dev, NULL, &err);
    cl_program prog = f.Prog(ctx, 1, &ARX_REBOUND_CL, NULL, &err);
    err = f.Build(prog, 1, &chosen_dev, "-cl-std=CL2.0", NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "OpenCL build error: %d\n", err);
        return 2;
    }
    cl_kernel kern = f.Kern(prog, "bwd_state_match_scan", &err);

    const size_t n_wi = 4096;
    const cl_uint iters_per_wi = 64; /* 262,144 GPU rebound states per round count */
    size_t buf_bytes = n_wi * sizeof(GpuCandidate);
    cl_mem out_buf = f.Buf(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, buf_bytes, NULL, &err);

    GpuCandidate best25 = {0}, best32 = {0};
    best25.score = best32.score = 0x0FFFFFFFu;
    const cl_ulong seed = 0x89abcdef01234567ULL;

    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t0);

    for (int pass = 0; pass < 2; ++pass) {
        cl_uint rds = (pass == 0) ? 25u : 32u;
        f.Arg(kern, 0, sizeof(cl_uint), &rds);
        f.Arg(kern, 1, sizeof(cl_ulong), &seed);
        f.Arg(kern, 2, sizeof(cl_uint), &iters_per_wi);
        f.Arg(kern, 3, sizeof(cl_mem), &out_buf);
        size_t lws = 64;
        f.NDR(q, kern, 1, NULL, &n_wi, &lws, 0, NULL, NULL);
        GpuCandidate *ptr = (GpuCandidate *)f.Map(q, out_buf, CL_TRUE, CL_MAP_READ, 0, buf_bytes, 0, NULL, NULL, &err);
        GpuCandidate *dst = (pass == 0) ? &best25 : &best32;
        for (size_t i = 0; i < n_wi; ++i) {
            if (ptr[i].score < dst->score) *dst = ptr[i];
        }
        f.Unmap(q, out_buf, ptr, 0, NULL, NULL);
    }

    QueryPerformanceCounter(&t1);
    double elapsed = (double)(t1.QuadPart - t0.QuadPart) / (double)freq.QuadPart;

    append_gpu_candidates_json("build/v43_sfs_candidates.json", &best25, &best32);

    uint32_t chk_iv25 = 0, chk_iv32 = 0, chk_dm25 = 0, chk_dm32 = 0;
    for (int i = 0; i < 8; ++i) {
        chk_iv25 += pop32(best25.s0_a[i] ^ best25.s0_b[i]);
        chk_iv32 += pop32(best32.s0_a[i] ^ best32.s0_b[i]);
        chk_dm25 += pop32((best25.s0_a[i] + best25.s_end[i]) ^ (best25.s0_b[i] + best25.s_end[i]));
        chk_dm32 += pop32((best32.s0_a[i] + best32.s_end[i]) ^ (best32.s0_b[i] + best32.s_end[i]));
    }
    int is_sfs25 = (chk_iv25 == 0u && chk_dm25 == 0u);
    int is_sfs32 = (chk_iv32 == 0u && chk_dm32 == 0u);
    printf("V43_OPENCL_REBOUND [plat=%s | dev=%s | 2x262144_trials | %.3fs]\n", pname, dname, elapsed);
    printf("  GPU_COUPLED_BWD_STATE_MATCH_R25: dS25=0 | hw(dIV)=%u | hw(dDM)=%u | is_true_sfs=%d | hw(dW16)=%u | hw(dW16..24)=%u\n", chk_iv25, chk_dm25, is_sfs25, best25.hw_dw16, best25.hw_sched);
    printf("  GPU_COUPLED_BWD_STATE_MATCH_R32: dS32=0 | hw(dIV)=%u | hw(dDM)=%u | is_true_sfs=%d | hw(dW16)=%u | hw(dW16..31)=%u\n", chk_iv32, chk_dm32, is_sfs32, best32.hw_dw16, best32.hw_sched);

    f.RelMem(out_buf);
    f.RelKern(kern);
    f.RelProg(prog);
    f.RelQ(q);
    f.RelCtx(ctx);
    return 0;
}
