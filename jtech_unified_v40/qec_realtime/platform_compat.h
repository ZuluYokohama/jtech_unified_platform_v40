/*
 * platform_compat.h — Cross-Compiler & Cross-OS Compatibility Primitives
 * Supports: GCC, Clang, clang-cl, and MSVC 14.44+ across Windows ARM64/x64 and Linux ARM64/x64.
 */
#ifndef JTECH_PLATFORM_COMPAT_H
#define JTECH_PLATFORM_COMPAT_H

#include <stdint.h>
#include <stddef.h>

#if defined(_WIN32)
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
  #define JTECH_EXPORT __declspec(dllexport)
#else
  #include <time.h>
  #define JTECH_EXPORT __attribute__((visibility("default")))
#endif

#if defined(_MSC_VER) && !defined(__clang__)
  #include <intrin.h>
  #define JTECH_RESTRICT __restrict
  #define JTECH_FORCEINLINE __forceinline
  #define JTECH_ALIGN64 __declspec(align(64))
#else
  #define JTECH_RESTRICT restrict
  #define JTECH_FORCEINLINE static inline __attribute__((always_inline))
  #define JTECH_ALIGN64 __attribute__((aligned(64)))
#endif

static inline double jtech_now_sec(void) {
#if defined(_WIN32)
    static LARGE_INTEGER freq;
    static int init = 0;
    if (!init) {
        QueryPerformanceFrequency(&freq);
        init = 1;
    }
    LARGE_INTEGER cnt;
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static inline void jtech_prefetch(const void *p) {
#if defined(_MSC_VER) && !defined(__clang__)
  #if defined(_M_ARM64)
    __prefetch(p);
  #elif defined(_M_X64) || defined(_M_IX86)
    _mm_prefetch((const char *)p, _MM_HINT_T0);
  #else
    (void)p;
  #endif
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 3);
#else
    (void)p;
#endif
}

static inline uint32_t jtech_bswap32(uint32_t x) {
#if defined(_MSC_VER) && !defined(__clang__)
    return (uint32_t)_byteswap_ulong((unsigned long)x);
#else
    return __builtin_bswap32(x);
#endif
}

static inline int jtech_clz32(uint32_t x) {
    if (x == 0U) return 32;
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long idx = 0;
    _BitScanReverse(&idx, (unsigned long)x);
    return 31 - (int)idx;
#else
    return __builtin_clz(x);
#endif
}

static inline int jtech_ctz32(uint32_t x) {
    if (x == 0U) return 32;
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long idx = 0;
    _BitScanForward(&idx, (unsigned long)x);
    return (int)idx;
#else
    return __builtin_ctz(x);
#endif
}

static inline int jtech_ctz64(uint64_t x) {
    if (x == 0ULL) return 64;
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long idx = 0;
    _BitScanForward64(&idx, (unsigned __int64)x);
    return (int)idx;
#else
    return __builtin_ctzll(x);
#endif
}

static inline int jtech_popcnt32(uint32_t x) {
#if defined(_MSC_VER) && !defined(__clang__)
    x = x - ((x >> 1) & 0x55555555U);
    x = (x & 0x33333333U) + ((x >> 2) & 0x33333333U);
    x = (x + (x >> 4)) & 0x0F0F0F0FU;
    return (int)((x * 0x01010101U) >> 24);
#else
    return __builtin_popcount(x);
#endif
}

static inline int jtech_parity32(uint32_t x) {
#if defined(_MSC_VER) && !defined(__clang__)
    x ^= x >> 16;
    x ^= x >> 8;
    x ^= x >> 4;
    x &= 0xFU;
    return (0x6996 >> x) & 1;
#else
    return __builtin_parity(x);
#endif
}

#endif /* JTECH_PLATFORM_COMPAT_H */
