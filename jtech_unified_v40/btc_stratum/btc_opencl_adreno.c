/*
 * btc_opencl_adreno.c — Zero-SDK Dynamic OpenCL 3.0 Bitcoin SHA-256d Worker for Qualcomm Adreno X1-45
 *   - Dynamically loads OpenCL.dll / libOpenCL.so at runtime (zero external SDK dependency)
 *   - Explicitly targets QUALCOMM GPU Platform (Platform 0: 3 CUs, 7991 MB, unified=1)
 *   - Zero-copy unified-memory output buffers via CL_MEM_ALLOC_HOST_PTR + clEnqueueMapBuffer
 *   - 16-word sliding ring schedule W[i & 15] + Block-2 R61 early exit + TDR-safe chunking
 *   - Exposes exact Track A C ABI: btc_sha256d_header + btc_scan_midstate_range
 */
#define _CRT_SECURE_NO_WARNINGS
#include "../qec_realtime/platform_compat.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
  #define CL_API __stdcall
  typedef HMODULE jtech_dl_t;
  static inline jtech_dl_t jtech_dlopen(const char *name) { return LoadLibraryA(name); }
  static inline void *jtech_dlsym(jtech_dl_t h, const char *sym) { return (void *)GetProcAddress(h, sym); }
#else
  #include <dlfcn.h>
  #define CL_API
  typedef void *jtech_dl_t;
  static inline jtech_dl_t jtech_dlopen(const char *name) { return dlopen(name, RTLD_LAZY); }
  static inline void *jtech_dlsym(jtech_dl_t h, const char *sym) { return dlsym(h, sym); }
#endif

/* Minimal OpenCL 3.0 ABI types & constants */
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
#define CL_DEVICE_TYPE_ALL 0xFFFFFFFFULL
#define CL_PLATFORM_NAME 0x0902
#define CL_PLATFORM_VENDOR 0x0903
#define CL_DEVICE_NAME 0x102B
#define CL_MEM_READ_WRITE (1ULL << 0)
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
typedef cl_int (CL_API *pfn_clFinish)(cl_command_queue);
typedef cl_int (CL_API *pfn_clReleaseMemObject)(cl_mem);

static struct {
    int ready;
    int failed;
    jtech_dl_t dll;
    pfn_clGetPlatformIDs getPlatformIDs;
    pfn_clGetPlatformInfo getPlatformInfo;
    pfn_clGetDeviceIDs getDeviceIDs;
    pfn_clGetDeviceInfo getDeviceInfo;
    pfn_clCreateContext createContext;
    pfn_clCreateCommandQueue createCommandQueue;
    pfn_clCreateProgramWithSource createProgramWithSource;
    pfn_clBuildProgram buildProgram;
    pfn_clGetProgramBuildInfo getProgramBuildInfo;
    pfn_clCreateKernel createKernel;
    pfn_clCreateBuffer createBuffer;
    pfn_clSetKernelArg setKernelArg;
    pfn_clEnqueueNDRangeKernel enqueueNDRangeKernel;
    pfn_clEnqueueMapBuffer enqueueMapBuffer;
    pfn_clEnqueueUnmapMemObject enqueueUnmapMemObject;
    pfn_clFinish finish;
    pfn_clReleaseMemObject releaseMemObject;

    cl_platform_id plat;
    cl_device_id dev;
    cl_context ctx;
    cl_command_queue q;
    cl_program prog;
    cl_kernel kern;
    cl_mem buf_nonces;
    cl_mem buf_cnt;
    size_t buf_cap;
    size_t local_size;
    uint32_t nonces_per_wi;
    char info[256];
} g_cl;

static const char *OCL_SRC =
"__constant uint K[64] = {\n"
"  0x428A2F98U,0x71374491U,0xB5C0FBCFU,0xE9B5DBA5U,0x3956C25BU,0x59F111F1U,0x923F82A4U,0xAB1C5ED5U,\n"
"  0xD807AA98U,0x12835B01U,0x243185BEU,0x550C7DC3U,0x72BE5D74U,0x80DEB1FEU,0x9BDC06A7U,0xC19BF174U,\n"
"  0xE49B69C1U,0xEFBE4786U,0x0FC19DC6U,0x240CA1CCU,0x2DE92C6FU,0x4A7484AAU,0x5CB0A9DCU,0x76F988DAU,\n"
"  0x983E5152U,0xA831C66DU,0xB00327C8U,0xBF597FC7U,0xC6E00BF3U,0xD5A79147U,0x06CA6351U,0x14292967U,\n"
"  0x27B70A85U,0x2E1B2138U,0x4D2C6DFCU,0x53380D13U,0x650A7354U,0x766A0ABBU,0x81C2C92EU,0x92722C85U,\n"
"  0xA2BFE8A1U,0xA81A664BU,0xC24B8B70U,0xC76C51A3U,0xD192E819U,0xD6990624U,0xF40E3585U,0x106AA070U,\n"
"  0x19A4C116U,0x1E376C08U,0x2748774CU,0x34B0BCB5U,0x391C0CB3U,0x4ED8AA4AU,0x5B9CCA4FU,0x682E6FF3U,\n"
"  0x748F82EEU,0x78A5636FU,0x84C87814U,0x8CC70208U,0x90BEFFFAU,0xA4506CEBU,0xBEF9A3F7U,0xC67178F2U\n"
"};\n"
"inline uint bswap32(uint x) { return as_uint(as_uchar4(x).s3210); }\n"
"inline uint rotr32(uint x, uint n) { return rotate(x, 32U - n); }\n"
"inline uint s0(uint x) { return rotr32(x,7U)^rotr32(x,18U)^(x>>3); }\n"
"inline uint s1(uint x) { return rotr32(x,17U)^rotr32(x,19U)^(x>>10); }\n"
"inline uint S0(uint x) { return rotr32(x,2U)^rotr32(x,13U)^rotr32(x,22U); }\n"
"inline uint S1(uint x) { return rotr32(x,6U)^rotr32(x,11U)^rotr32(x,25U); }\n"
"inline uint ch32(uint e, uint f, uint g) { return bitselect(g, f, e); }\n"
"inline uint maj32(uint a, uint b, uint c) { return bitselect(a, c, a ^ b); }\n"
"__kernel void k_btc_sha256d_midstate_r61(\n"
"    uint m0, uint m1, uint m2, uint m3, uint m4, uint m5, uint m6, uint m7,\n"
"    uint t0, uint t1, uint t2,\n"
"    uint nonce_start, uint count, uint nonces_per_wi, int min_lz,\n"
"    __global uint *out_nonces, __global volatile int *out_cnt, int max_out\n"
") {\n"
"    uint gid = (uint)get_global_id(0);\n"
"    uint base = gid * nonces_per_wi;\n"
"    if (base >= count) return;\n"
"    for (uint k = 0; k < nonces_per_wi; ++k) {\n"
"        uint idx = base + k;\n"
"        if (idx >= count) break;\n"
"        uint nonce = nonce_start + idx;\n"
"        uint W[16];\n"
"        W[0]=t0; W[1]=t1; W[2]=t2; W[3]=bswap32(nonce); W[4]=0x80000000U;\n"
"        W[5]=0U; W[6]=0U; W[7]=0U; W[8]=0U; W[9]=0U; W[10]=0U; W[11]=0U; W[12]=0U; W[13]=0U; W[14]=0U;\n"
"        W[15]=0x00000280U;\n"
"        uint a=m0, b=m1, c=m2, d=m3, e=m4, f=m5, g=m6, h=m7;\n"
"        for (uint r = 0; r < 64U; ++r) {\n"
"            uint w;\n"
"            if (r < 16U) { w = W[r]; }\n"
"            else {\n"
"                uint j = r & 15U;\n"
"                w = W[j] + s0(W[(r-15U)&15U]) + W[(r-7U)&15U] + s1(W[(r-2U)&15U]);\n"
"                W[j] = w;\n"
"            }\n"
"            uint t1v = h + S1(e) + ch32(e,f,g) + K[r] + w;\n"
"            uint t2v = S0(a) + maj32(a,b,c);\n"
"            h=g; g=f; f=e; e=d+t1v; d=c; c=b; b=a; a=t1v+t2v;\n"
"        }\n"
"        W[0]=m0+a; W[1]=m1+b; W[2]=m2+c; W[3]=m3+d; W[4]=m4+e; W[5]=m5+f; W[6]=m6+g; W[7]=m7+h;\n"
"        W[8]=0x80000000U; W[9]=0U; W[10]=0U; W[11]=0U; W[12]=0U; W[13]=0U; W[14]=0U; W[15]=0x00000100U;\n"
"        a=0x6A09E667U; b=0xBB67AE85U; c=0x3C6EF372U; d=0xA54FF53AU;\n"
"        e=0x510E527FU; f=0x9B05688CU; g=0x1F83D9ABU; h=0x5BE0CD19U;\n"
"        for (uint r = 0; r < 61U; ++r) {\n"
"            uint w;\n"
"            if (r < 16U) { w = W[r]; }\n"
"            else {\n"
"                uint j = r & 15U;\n"
"                w = W[j] + s0(W[(r-15U)&15U]) + W[(r-7U)&15U] + s1(W[(r-2U)&15U]);\n"
"                W[j] = w;\n"
"            }\n"
"            uint t1v = h + S1(e) + ch32(e,f,g) + K[r] + w;\n"
"            uint t2v = S0(a) + maj32(a,b,c);\n"
"            h=g; g=f; f=e; e=d+t1v; d=c; c=b; b=a; a=t1v+t2v;\n"
"        }\n"
"        uint top = bswap32(0x5BE0CD19U + e);\n"
"        int lz = (top == 0U) ? 32 : clz(top);\n"
"        if (lz >= min_lz || (top == 0U && min_lz > 32)) {\n"
"            int pos = atomic_inc(out_cnt);\n"
"            if (pos < max_out) out_nonces[pos] = nonce;\n"
"        }\n"
"    }\n"
"}\n";

static const uint32_t SHA_IV[8] = {
    0x6A09E667U, 0xBB67AE85U, 0x3C6EF372U, 0xA54FF53AU,
    0x510E527FU, 0x9B05688CU, 0x1F83D9ABU, 0x5BE0CD19U
};
static const uint32_t SHA_K[64] = {
    0x428A2F98U, 0x71374491U, 0xB5C0FBCFU, 0xE9B5DBA5U, 0x3956C25BU, 0x59F111F1U, 0x923F82A4U, 0xAB1C5ED5U,
    0xD807AA98U, 0x12835B01U, 0x243185BEU, 0x550C7DC3U, 0x72BE5D74U, 0x80DEB1FEU, 0x9BDC06A7U, 0xC19BF174U,
    0xE49B69C1U, 0xEFBE4786U, 0x0FC19DC6U, 0x240CA1CCU, 0x2DE92C6FU, 0x4A7484AAU, 0x5CB0A9DCU, 0x76F988DAU,
    0x983E5152U, 0xA831C66DU, 0xB00327C8U, 0xBF597FC7U, 0xC6E00BF3U, 0xD5A79147U, 0x06CA6351U, 0x14292967U,
    0x27B70A85U, 0x2E1B2138U, 0x4D2C6DFCU, 0x53380D13U, 0x650A7354U, 0x766A0ABBU, 0x81C2C92EU, 0x92722C85U,
    0xA2BFE8A1U, 0xA81A664BU, 0xC24B8B70U, 0xC76C51A3U, 0xD192E819U, 0xD6990624U, 0xF40E3585U, 0x106AA070U,
    0x19A4C116U, 0x1E376C08U, 0x2748774CU, 0x34B0BCB5U, 0x391C0CB3U, 0x4ED8AA4AU, 0x5B9CCA4FU, 0x682E6FF3U,
    0x748F82EEU, 0x78A5636FU, 0x84C87814U, 0x8CC70208U, 0x90BEFFFAU, 0xA4506CEBU, 0xBEF9A3F7U, 0xC67178F2U
};
static inline uint32_t h_rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

static void h_sha256_compress(const uint32_t st_in[8], const uint32_t w16[16], uint32_t st_out[8]) {
    uint32_t W[64];
    for (int i = 0; i < 16; ++i) W[i] = w16[i];
    for (int i = 16; i < 64; ++i) {
        uint32_t s0v = h_rotr(W[i-15], 7) ^ h_rotr(W[i-15], 18) ^ (W[i-15] >> 3);
        uint32_t s1v = h_rotr(W[i-2], 17) ^ h_rotr(W[i-2], 19) ^ (W[i-2] >> 10);
        W[i] = W[i-16] + s0v + W[i-7] + s1v;
    }
    uint32_t a=st_in[0],b=st_in[1],c=st_in[2],d=st_in[3],e=st_in[4],f=st_in[5],g=st_in[6],h=st_in[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t t1 = h + (h_rotr(e,6)^h_rotr(e,11)^h_rotr(e,25)) + ((e&f)^((~e)&g)) + SHA_K[i] + W[i];
        uint32_t t2 = (h_rotr(a,2)^h_rotr(a,13)^h_rotr(a,22)) + ((a&b)^(a&c)^(b&c));
        h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
    }
    st_out[0]=st_in[0]+a; st_out[1]=st_in[1]+b; st_out[2]=st_in[2]+c; st_out[3]=st_in[3]+d;
    st_out[4]=st_in[4]+e; st_out[5]=st_in[5]+f; st_out[6]=st_in[6]+g; st_out[7]=st_in[7]+h;
}

static void h_midstate(const uint8_t header80[80], uint32_t mid[8], uint32_t tail3[3]) {
    uint32_t blk1[16];
    for (int i = 0; i < 16; ++i) {
        blk1[i] = ((uint32_t)header80[4*i]<<24)|((uint32_t)header80[4*i+1]<<16)|((uint32_t)header80[4*i+2]<<8)|header80[4*i+3];
    }
    h_sha256_compress(SHA_IV, blk1, mid);
    for (int i = 0; i < 3; ++i) {
        int o = 64 + 4*i;
        tail3[i] = ((uint32_t)header80[o]<<24)|((uint32_t)header80[o+1]<<16)|((uint32_t)header80[o+2]<<8)|header80[o+3];
    }
}

JTECH_EXPORT void btc_sha256d_header(const uint8_t header80[80], uint8_t hash32_out[32]) {
    uint32_t mid[8], tail3[3], h1[8], h2[8];
    h_midstate(header80, mid, tail3);
    uint32_t nonce_be = ((uint32_t)header80[76]<<24)|((uint32_t)header80[77]<<16)|((uint32_t)header80[78]<<8)|header80[79];
    uint32_t blk2[16] = {tail3[0],tail3[1],tail3[2],nonce_be,0x80000000U,0,0,0,0,0,0,0,0,0,0,0x00000280U};
    h_sha256_compress(mid, blk2, h1);
    uint32_t blk3[16] = {h1[0],h1[1],h1[2],h1[3],h1[4],h1[5],h1[6],h1[7],0x80000000U,0,0,0,0,0,0,0x00000100U};
    h_sha256_compress(SHA_IV, blk3, h2);
    for (int i = 0; i < 8; ++i) {
        hash32_out[4*i]=(uint8_t)(h2[i]>>24); hash32_out[4*i+1]=(uint8_t)(h2[i]>>16);
        hash32_out[4*i+2]=(uint8_t)(h2[i]>>8); hash32_out[4*i+3]=(uint8_t)h2[i];
    }
}

static int verify_host_lz(const uint8_t header80[80], uint32_t nonce_host, int min_lz) {
    uint8_t hdr[80], h32[32];
    memcpy(hdr, header80, 80);
    hdr[76] = (uint8_t)(nonce_host & 0xFFU);
    hdr[77] = (uint8_t)((nonce_host >> 8) & 0xFFU);
    hdr[78] = (uint8_t)((nonce_host >> 16) & 0xFFU);
    hdr[79] = (uint8_t)((nonce_host >> 24) & 0xFFU);
    btc_sha256d_header(hdr, h32);
    int lz = 0;
    for (int b = 31; b >= 0; --b) {
        uint8_t v = h32[b];
        if (v == 0) { lz += 8; continue; }
        lz += jtech_clz32((uint32_t)v) - 24;
        break;
    }
    return lz >= min_lz;
}

static int ensure_opencl_init(size_t need_cap) {
    if (g_cl.failed) return 0;
    if (!g_cl.ready) {
        g_cl.dll = jtech_dlopen(
#if defined(_WIN32)
            "OpenCL.dll"
#else
            "libOpenCL.so"
#endif
        );
        if (!g_cl.dll) { g_cl.failed = 1; return 0; }
        #define LOAD(F, N) g_cl.F = (pfn_##N)jtech_dlsym(g_cl.dll, #N); if (!g_cl.F) { g_cl.failed = 1; return 0; }
        LOAD(getPlatformIDs, clGetPlatformIDs);
        LOAD(getPlatformInfo, clGetPlatformInfo);
        LOAD(getDeviceIDs, clGetDeviceIDs);
        LOAD(getDeviceInfo, clGetDeviceInfo);
        LOAD(createContext, clCreateContext);
        LOAD(createCommandQueue, clCreateCommandQueue);
        LOAD(createProgramWithSource, clCreateProgramWithSource);
        LOAD(buildProgram, clBuildProgram);
        LOAD(getProgramBuildInfo, clGetProgramBuildInfo);
        LOAD(createKernel, clCreateKernel);
        LOAD(createBuffer, clCreateBuffer);
        LOAD(setKernelArg, clSetKernelArg);
        LOAD(enqueueNDRangeKernel, clEnqueueNDRangeKernel);
        LOAD(enqueueMapBuffer, clEnqueueMapBuffer);
        LOAD(enqueueUnmapMemObject, clEnqueueUnmapMemObject);
        LOAD(finish, clFinish);
        LOAD(releaseMemObject, clReleaseMemObject);
        #undef LOAD

        cl_uint np = 0;
        if (g_cl.getPlatformIDs(0, NULL, &np) != CL_SUCCESS || np == 0) { g_cl.failed = 1; return 0; }
        cl_platform_id pids[16];
        if (np > 16) np = 16;
        g_cl.getPlatformIDs(np, pids, NULL);

        const char *env_plat = getenv("JTECH_OPENCL_PLATFORM");
        int forced_plat = env_plat ? atoi(env_plat) : -1;
        cl_platform_id chosen_p = NULL;
        cl_device_id chosen_d = NULL;
        char pname[128] = {0}, pvendor[128] = {0}, dname[128] = {0};

        for (cl_uint i = 0; i < np; ++i) {
            if (forced_plat >= 0 && (cl_uint)forced_plat != i) continue;
            cl_uint nd = 0;
            if (g_cl.getDeviceIDs(pids[i], CL_DEVICE_TYPE_GPU, 0, NULL, &nd) != CL_SUCCESS || nd == 0) continue;
            cl_device_id devs[8];
            g_cl.getDeviceIDs(pids[i], CL_DEVICE_TYPE_GPU, (nd > 8 ? 8 : nd), devs, NULL);
            g_cl.getPlatformInfo(pids[i], CL_PLATFORM_NAME, sizeof(pname), pname, NULL);
            g_cl.getPlatformInfo(pids[i], CL_PLATFORM_VENDOR, sizeof(pvendor), pvendor, NULL);
            if (!chosen_p) { chosen_p = pids[i]; chosen_d = devs[0]; }
            if (strstr(pvendor, "QUALCOMM") || strstr(pname, "QUALCOMM")) {
                chosen_p = pids[i];
                chosen_d = devs[0];
                break;
            }
        }
        if (!chosen_p || !chosen_d) { g_cl.failed = 1; return 0; }
        g_cl.plat = chosen_p;
        g_cl.dev = chosen_d;
        g_cl.getPlatformInfo(chosen_p, CL_PLATFORM_NAME, sizeof(pname), pname, NULL);
        g_cl.getDeviceInfo(chosen_d, CL_DEVICE_NAME, sizeof(dname), dname, NULL);
        snprintf(g_cl.info, sizeof(g_cl.info), "%s | %s", pname, dname);

        cl_int err = 0;
        g_cl.ctx = g_cl.createContext(NULL, 1, &chosen_d, NULL, NULL, &err);
        if (!g_cl.ctx || err != CL_SUCCESS) { g_cl.failed = 1; return 0; }
        g_cl.q = g_cl.createCommandQueue(g_cl.ctx, chosen_d, 0, &err);
        if (!g_cl.q || err != CL_SUCCESS) { g_cl.failed = 1; return 0; }
        g_cl.prog = g_cl.createProgramWithSource(g_cl.ctx, 1, &OCL_SRC, NULL, &err);
        if (!g_cl.prog || err != CL_SUCCESS) { g_cl.failed = 1; return 0; }
        err = g_cl.buildProgram(g_cl.prog, 1, &chosen_d, "-cl-std=CL2.0", NULL, NULL);
        if (err != CL_SUCCESS) {
            err = g_cl.buildProgram(g_cl.prog, 1, &chosen_d, "", NULL, NULL);
        }
        if (err != CL_SUCCESS) {
            char blog[2048] = {0};
            g_cl.getProgramBuildInfo(g_cl.prog, chosen_d, CL_PROGRAM_BUILD_LOG, sizeof(blog), blog, NULL);
            fprintf(stderr, "[btc_opencl_adreno] OpenCL build error %d:\n%s\n", err, blog);
            g_cl.failed = 1;
            return 0;
        }
        g_cl.kern = g_cl.createKernel(g_cl.prog, "k_btc_sha256d_midstate_r61", &err);
        if (!g_cl.kern || err != CL_SUCCESS) { g_cl.failed = 1; return 0; }

        const char *env_ls = getenv("JTECH_OPENCL_LOCAL_SIZE");
        const char *env_npw = getenv("JTECH_OPENCL_NONCES_PER_WI");
        g_cl.local_size = env_ls ? (size_t)atoi(env_ls) : 64U;
        if (g_cl.local_size < 32U || g_cl.local_size > 256U) g_cl.local_size = 64U;
        g_cl.nonces_per_wi = env_npw ? (uint32_t)atoi(env_npw) : 1U;
        if (g_cl.nonces_per_wi < 1U || g_cl.nonces_per_wi > 16U) g_cl.nonces_per_wi = 1U;

        g_cl.buf_cnt = g_cl.createBuffer(g_cl.ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, sizeof(cl_int), NULL, &err);
        if (!g_cl.buf_cnt || err != CL_SUCCESS) { g_cl.failed = 1; return 0; }
        g_cl.ready = 1;
    }

    if (need_cap > g_cl.buf_cap) {
        if (g_cl.buf_nonces) g_cl.releaseMemObject(g_cl.buf_nonces);
        cl_int err = 0;
        size_t cap = (need_cap < 256U) ? 256U : need_cap;
        g_cl.buf_nonces = g_cl.createBuffer(g_cl.ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, cap * sizeof(cl_uint), NULL, &err);
        if (!g_cl.buf_nonces || err != CL_SUCCESS) { g_cl.failed = 1; return 0; }
        g_cl.buf_cap = cap;
    }
    return 1;
}

JTECH_EXPORT const char *btc_opencl_device_info(void) {
    if (!ensure_opencl_init(64)) return "unavailable";
    return g_cl.info;
}

JTECH_EXPORT int btc_scan_midstate_range(
    const uint8_t header80[80],
    uint32_t nonce_start,
    uint32_t count,
    int min_leading_zero_bits,
    int n_threads,
    uint32_t *out_nonces,
    int max_out,
    double *elapsed_ms_out
) {
    (void)n_threads;
    if (count == 0U || max_out <= 0) {
        if (elapsed_ms_out) *elapsed_ms_out = 0.0;
        return 0;
    }
    if (!ensure_opencl_init((size_t)max_out)) {
        if (elapsed_ms_out) *elapsed_ms_out = 0.0;
        return 0;
    }

    uint32_t mid[8], tail3[3];
    h_midstate(header80, mid, tail3);

    double t0 = jtech_now_sec();

    /* Zero-copy reset of atomic counter via mapped unified host ptr */
    cl_int err = 0;
    cl_int *p_cnt = (cl_int *)g_cl.enqueueMapBuffer(g_cl.q, g_cl.buf_cnt, CL_TRUE, CL_MAP_WRITE, 0, sizeof(cl_int), 0, NULL, NULL, &err);
    if (!p_cnt || err != CL_SUCCESS) return 0;
    *p_cnt = 0;
    g_cl.enqueueUnmapMemObject(g_cl.q, g_cl.buf_cnt, p_cnt, 0, NULL, NULL);

    /* WDDM TDR-safe dispatch chunking: <= 8,388,608 nonces per kernel launch */
    const uint32_t CHUNK_MAX = (1U << 23);
    uint32_t done = 0;
    cl_uint npw = (cl_uint)g_cl.nonces_per_wi;
    cl_int m_out = (cl_int)max_out;
    cl_int m_lz  = (cl_int)min_leading_zero_bits;

    for (int i = 0; i < 8; ++i) g_cl.setKernelArg(g_cl.kern, (cl_uint)i, sizeof(cl_uint), &mid[i]);
    g_cl.setKernelArg(g_cl.kern, 8, sizeof(cl_uint), &tail3[0]);
    g_cl.setKernelArg(g_cl.kern, 9, sizeof(cl_uint), &tail3[1]);
    g_cl.setKernelArg(g_cl.kern, 10, sizeof(cl_uint), &tail3[2]);
    g_cl.setKernelArg(g_cl.kern, 13, sizeof(cl_uint), &npw);
    g_cl.setKernelArg(g_cl.kern, 14, sizeof(cl_int), &m_lz);
    g_cl.setKernelArg(g_cl.kern, 15, sizeof(cl_mem), &g_cl.buf_nonces);
    g_cl.setKernelArg(g_cl.kern, 16, sizeof(cl_mem), &g_cl.buf_cnt);
    g_cl.setKernelArg(g_cl.kern, 17, sizeof(cl_int), &m_out);

    while (done < count) {
        uint32_t chunk = count - done;
        if (chunk > CHUNK_MAX) chunk = CHUNK_MAX;
        cl_uint c_start = (cl_uint)(nonce_start + done);
        cl_uint c_cnt   = (cl_uint)chunk;
        g_cl.setKernelArg(g_cl.kern, 11, sizeof(cl_uint), &c_start);
        g_cl.setKernelArg(g_cl.kern, 12, sizeof(cl_uint), &c_cnt);

        size_t n_wi = ((size_t)chunk + npw - 1U) / npw;
        size_t ls = g_cl.local_size;
        size_t gs = ((n_wi + ls - 1U) / ls) * ls;
        err = g_cl.enqueueNDRangeKernel(g_cl.q, g_cl.kern, 1, NULL, &gs, &ls, 0, NULL, NULL);
        if (err != CL_SUCCESS) {
            fprintf(stderr, "[btc_opencl_adreno] NDRange error %d\n", err);
            break;
        }
        done += chunk;
    }
    g_cl.finish(g_cl.q);

    p_cnt = (cl_int *)g_cl.enqueueMapBuffer(g_cl.q, g_cl.buf_cnt, CL_TRUE, CL_MAP_READ, 0, sizeof(cl_int), 0, NULL, NULL, &err);
    int raw_cnt = p_cnt ? (int)(*p_cnt) : 0;
    if (p_cnt) g_cl.enqueueUnmapMemObject(g_cl.q, g_cl.buf_cnt, p_cnt, 0, NULL, NULL);
    if (raw_cnt > max_out) raw_cnt = max_out;

    int verified_cnt = 0;
    if (raw_cnt > 0) {
        cl_uint *p_nonces = (cl_uint *)g_cl.enqueueMapBuffer(g_cl.q, g_cl.buf_nonces, CL_TRUE, CL_MAP_READ, 0, (size_t)raw_cnt * sizeof(cl_uint), 0, NULL, NULL, &err);
        if (p_nonces) {
            for (int i = 0; i < raw_cnt; ++i) {
                uint32_t cand = (uint32_t)p_nonces[i];
                if (verify_host_lz(header80, cand, min_leading_zero_bits)) {
                    out_nonces[verified_cnt++] = cand;
                }
            }
            g_cl.enqueueUnmapMemObject(g_cl.q, g_cl.buf_nonces, p_nonces, 0, NULL, NULL);
        }
    }

    double t1 = jtech_now_sec();
    if (elapsed_ms_out) *elapsed_ms_out = (t1 - t0) * 1e3;
    return verified_cnt;
}
