/*
 * btc_sha256d_avx512_worker_v36.c — Multi-ISA Bitcoin SHA-256d Midstate + Block-2 R61 Early-Exit Worker
 *   - x86_64 AVX-512F (16-way vpternlogd + OpenMP)
 *   - ARM64 Oryon Hardware SHA-256 Crypto (vsha256hq_u32/h2q + 2x/4x interleave + OpenMP)
 *   - Portable ARM64 NEON 4-way & OpenMP Midstate+R61 scalar tail fallback
 *   - Verified bit-exact against Bitcoin Genesis Block #0 (nonce = 2083236893)
 * Exposes the exact C ABI (`btc_scan_midstate_range`, `btc_sha256d_header`) for Python ctypes & fleet workers.
 */
#include "../qec_realtime/platform_compat.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__AVX512F__)
#include <immintrin.h>
#define HAS_AVX512 1
#else
#define HAS_AVX512 0
#endif

#if (defined(__aarch64__) || defined(_M_ARM64))
  #if defined(_MSC_VER) && !defined(__clang__)
    #include <arm64_neon.h>
  #else
    #include <arm_neon.h>
  #endif
  #if defined(__ARM_FEATURE_SHA2) || defined(__ARM_FEATURE_CRYPTO)
    #define HAS_ARM_SHA2 1
  #else
    #define HAS_ARM_SHA2 0
  #endif
#else
  #define HAS_ARM_SHA2 0
#endif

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

static inline uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

static void sha256_compress_scalar(const uint32_t state_in[8], const uint32_t w16[16], uint32_t state_out[8]) {
    uint32_t W[64];
    for (int i = 0; i < 16; ++i) W[i] = w16[i];
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(W[i - 15], 7) ^ rotr32(W[i - 15], 18) ^ (W[i - 15] >> 3);
        uint32_t s1 = rotr32(W[i - 2], 17) ^ rotr32(W[i - 2], 19) ^ (W[i - 2] >> 10);
        W[i] = W[i - 16] + s0 + W[i - 7] + s1;
    }
    uint32_t a = state_in[0], b = state_in[1], c = state_in[2], d = state_in[3];
    uint32_t e = state_in[4], f = state_in[5], g = state_in[6], h = state_in[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA_K[i] + W[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state_out[0] = state_in[0] + a; state_out[1] = state_in[1] + b;
    state_out[2] = state_in[2] + c; state_out[3] = state_in[3] + d;
    state_out[4] = state_in[4] + e; state_out[5] = state_in[5] + f;
    state_out[6] = state_in[6] + g; state_out[7] = state_in[7] + h;
}

static inline uint32_t sha256_block2_r61_scalar(const uint32_t mid[8], const uint32_t tail3[3], uint32_t nonce_host) {
    uint32_t W[64], h1[8];
    W[0] = tail3[0]; W[1] = tail3[1]; W[2] = tail3[2]; W[3] = jtech_bswap32(nonce_host);
    W[4] = 0x80000000U;
    for (int i = 5; i < 15; ++i) W[i] = 0U;
    W[15] = 0x00000280U;
    sha256_compress_scalar(mid, W, h1);

    for (int i = 0; i < 8; ++i) W[i] = h1[i];
    W[8] = 0x80000000U;
    for (int i = 9; i < 15; ++i) W[i] = 0U;
    W[15] = 0x00000100U;
    for (int i = 16; i < 61; ++i) {
        uint32_t s0 = rotr32(W[i - 15], 7) ^ rotr32(W[i - 15], 18) ^ (W[i - 15] >> 3);
        uint32_t s1 = rotr32(W[i - 2], 17) ^ rotr32(W[i - 2], 19) ^ (W[i - 2] >> 10);
        W[i] = W[i - 16] + s0 + W[i - 7] + s1;
    }
    uint32_t a = SHA_IV[0], b = SHA_IV[1], c = SHA_IV[2], d = SHA_IV[3];
    uint32_t e = SHA_IV[4], f = SHA_IV[5], g = SHA_IV[6], h = SHA_IV[7];
    for (int i = 0; i < 61; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA_K[i] + W[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + S0 + maj;
    }
    return SHA_IV[7] + e;
}

/* Compute exact Bitcoin Block-1 Midstate from first 64 bytes of 80-byte header */
JTECH_EXPORT void btc_compute_midstate(const uint8_t header80[80], uint32_t midstate[8], uint32_t tail3[3]) {
    uint32_t blk1[16];
    for (int i = 0; i < 16; ++i) {
        blk1[i] = ((uint32_t)header80[4*i] << 24) | ((uint32_t)header80[4*i+1] << 16)
                | ((uint32_t)header80[4*i+2] << 8) | (uint32_t)header80[4*i+3];
    }
    sha256_compress_scalar(SHA_IV, blk1, midstate);
    for (int i = 0; i < 3; ++i) {
        int off = 64 + 4 * i;
        tail3[i] = ((uint32_t)header80[off] << 24) | ((uint32_t)header80[off+1] << 16)
                 | ((uint32_t)header80[off+2] << 8) | (uint32_t)header80[off+3];
    }
}

/* Scalar exact double-SHA256 for single-nonce verification (returns 32-byte raw digest) */
JTECH_EXPORT void btc_sha256d_header(const uint8_t header80[80], uint8_t hash32_out[32]) {
    uint32_t mid[8], tail3[3], h1[8], h2[8];
    btc_compute_midstate(header80, mid, tail3);
    uint32_t nonce_be = ((uint32_t)header80[76] << 24) | ((uint32_t)header80[77] << 16)
                      | ((uint32_t)header80[78] << 8)  | (uint32_t)header80[79];
    uint32_t blk2[16] = {
        tail3[0], tail3[1], tail3[2], nonce_be,
        0x80000000U, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00000280U /* 80 bytes = 640 bits */
    };
    sha256_compress_scalar(mid, blk2, h1);
    uint32_t blk3[16] = {
        h1[0], h1[1], h1[2], h1[3], h1[4], h1[5], h1[6], h1[7],
        0x80000000U, 0, 0, 0, 0, 0, 0, 0x00000100U /* 32 bytes = 256 bits */
    };
    sha256_compress_scalar(SHA_IV, blk3, h2);
    for (int i = 0; i < 8; ++i) {
        hash32_out[4*i]   = (uint8_t)(h2[i] >> 24);
        hash32_out[4*i+1] = (uint8_t)(h2[i] >> 16);
        hash32_out[4*i+2] = (uint8_t)(h2[i] >> 8);
        hash32_out[4*i+3] = (uint8_t)(h2[i]);
    }
}

static inline int full_hash_meets_lz(const uint8_t header80[80], uint32_t nonce_host, int min_lz) {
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

#if HAS_AVX512
static inline __m512i v_rotr32(__m512i x, int n) {
    return _mm512_or_si512(_mm512_srli_epi32(x, n), _mm512_slli_epi32(x, 32 - n));
}
static inline __m512i v_Sigma0(__m512i x) {
    return _mm512_xor_si512(_mm512_xor_si512(v_rotr32(x, 2), v_rotr32(x, 13)), v_rotr32(x, 22));
}
static inline __m512i v_Sigma1(__m512i x) {
    return _mm512_xor_si512(_mm512_xor_si512(v_rotr32(x, 6), v_rotr32(x, 11)), v_rotr32(x, 25));
}
static inline __m512i v_sigma0(__m512i x) {
    return _mm512_xor_si512(_mm512_xor_si512(v_rotr32(x, 7), v_rotr32(x, 18)), _mm512_srli_epi32(x, 3));
}
static inline __m512i v_sigma1(__m512i x) {
    return _mm512_xor_si512(_mm512_xor_si512(v_rotr32(x, 17), v_rotr32(x, 19)), _mm512_srli_epi32(x, 10));
}
static inline __m512i v_Ch(__m512i e, __m512i f, __m512i g) { return _mm512_ternarylogic_epi32(e, f, g, 0xCA); }
static inline __m512i v_Maj(__m512i a, __m512i b, __m512i c) { return _mm512_ternarylogic_epi32(a, b, c, 0xE8); }

static inline __m512i sha256_compress_16way_block2_r61(const __m512i st_in[8], __m512i W[64]) {
    for (int i = 16; i < 61; ++i) {
        W[i] = _mm512_add_epi32(
            _mm512_add_epi32(W[i - 16], v_sigma0(W[i - 15])),
            _mm512_add_epi32(W[i - 7],  v_sigma1(W[i - 2]))
        );
    }
    __m512i a = st_in[0], b = st_in[1], c = st_in[2], d = st_in[3];
    __m512i e = st_in[4], f = st_in[5], g = st_in[6], h = st_in[7];
    for (int i = 0; i < 61; ++i) {
        __m512i t1 = _mm512_add_epi32(
            _mm512_add_epi32(h, v_Sigma1(e)),
            _mm512_add_epi32(v_Ch(e, f, g), _mm512_add_epi32(_mm512_set1_epi32((int)SHA_K[i]), W[i]))
        );
        __m512i t2 = _mm512_add_epi32(v_Sigma0(a), v_Maj(a, b, c));
        h = g; g = f; f = e; e = _mm512_add_epi32(d, t1);
        d = c; c = b; b = a; a = _mm512_add_epi32(t1, t2);
    }
    return _mm512_add_epi32(st_in[7], e);
}

static inline void sha256_compress_16way(const __m512i st_in[8], __m512i W[64], __m512i st_out[8]) {
    for (int i = 16; i < 64; ++i) {
        W[i] = _mm512_add_epi32(
            _mm512_add_epi32(W[i - 16], v_sigma0(W[i - 15])),
            _mm512_add_epi32(W[i - 7],  v_sigma1(W[i - 2]))
        );
    }
    __m512i a = st_in[0], b = st_in[1], c = st_in[2], d = st_in[3];
    __m512i e = st_in[4], f = st_in[5], g = st_in[6], h = st_in[7];
    for (int i = 0; i < 64; ++i) {
        __m512i t1 = _mm512_add_epi32(
            _mm512_add_epi32(h, v_Sigma1(e)),
            _mm512_add_epi32(v_Ch(e, f, g), _mm512_add_epi32(_mm512_set1_epi32((int)SHA_K[i]), W[i]))
        );
        __m512i t2 = _mm512_add_epi32(v_Sigma0(a), v_Maj(a, b, c));
        h = g; g = f; f = e; e = _mm512_add_epi32(d, t1);
        d = c; c = b; b = a; a = _mm512_add_epi32(t1, t2);
    }
    st_out[0] = _mm512_add_epi32(st_in[0], a); st_out[1] = _mm512_add_epi32(st_in[1], b);
    st_out[2] = _mm512_add_epi32(st_in[2], c); st_out[3] = _mm512_add_epi32(st_in[3], d);
    st_out[4] = _mm512_add_epi32(st_in[4], e); st_out[5] = _mm512_add_epi32(st_in[5], f);
    st_out[6] = _mm512_add_epi32(st_in[6], g); st_out[7] = _mm512_add_epi32(st_in[7], h);
}
#endif

#if HAS_ARM_SHA2
/* ARMv8-A Hardware SHA-256 Crypto: 4-round compression + schedule step */
#define SHA2_STEP(ABCD, EFGH, WVEC, KOFF) do {               \
    uint32x4_t t_abcd_ = (ABCD);                             \
    uint32x4_t wk_ = vaddq_u32((WVEC), vld1q_u32(SHA_K + (KOFF))); \
    (ABCD) = vsha256hq_u32(t_abcd_, (EFGH), wk_);            \
    (EFGH) = vsha256h2q_u32((EFGH), t_abcd_, wk_);           \
} while (0)

#define SHA2_SCHED(W0, W1, W2, W3) \
    vsha256su1q_u32(vsha256su0q_u32((W0), (W1)), (W2), (W3))

/* Compute exact Block-2 h2[7] = IV[7] + h_64 using ARMv8 SHA-256 hardware instructions */
static inline uint32_t sha256d_hw_one(
    uint32x4_t mid_abcd, uint32x4_t mid_efgh,
    uint32x4_t iv_abcd, uint32x4_t iv_efgh,
    uint32x4_t blk1_w0, uint32x4_t blk1_w1, uint32x4_t blk1_w2, uint32x4_t blk1_w3
) {
    /* Pass 1: Compress 80-byte Block-2 from precomputed midstate */
    uint32x4_t abcd = mid_abcd, efgh = mid_efgh;
    uint32x4_t w0 = blk1_w0, w1 = blk1_w1, w2 = blk1_w2, w3 = blk1_w3;
    SHA2_STEP(abcd, efgh, w0, 0);
    w0 = SHA2_SCHED(w0, w1, w2, w3); SHA2_STEP(abcd, efgh, w1, 4);
    w1 = SHA2_SCHED(w1, w2, w3, w0); SHA2_STEP(abcd, efgh, w2, 8);
    w2 = SHA2_SCHED(w2, w3, w0, w1); SHA2_STEP(abcd, efgh, w3, 12);
    w3 = SHA2_SCHED(w3, w0, w1, w2); SHA2_STEP(abcd, efgh, w0, 16);
    w0 = SHA2_SCHED(w0, w1, w2, w3); SHA2_STEP(abcd, efgh, w1, 20);
    w1 = SHA2_SCHED(w1, w2, w3, w0); SHA2_STEP(abcd, efgh, w2, 24);
    w2 = SHA2_SCHED(w2, w3, w0, w1); SHA2_STEP(abcd, efgh, w3, 28);
    w3 = SHA2_SCHED(w3, w0, w1, w2); SHA2_STEP(abcd, efgh, w0, 32);
    w0 = SHA2_SCHED(w0, w1, w2, w3); SHA2_STEP(abcd, efgh, w1, 36);
    w1 = SHA2_SCHED(w1, w2, w3, w0); SHA2_STEP(abcd, efgh, w2, 40);
    w2 = SHA2_SCHED(w2, w3, w0, w1); SHA2_STEP(abcd, efgh, w3, 44);
    w3 = SHA2_SCHED(w3, w0, w1, w2); SHA2_STEP(abcd, efgh, w0, 48);
    SHA2_STEP(abcd, efgh, w1, 52);
    SHA2_STEP(abcd, efgh, w2, 56);
    SHA2_STEP(abcd, efgh, w3, 60);
    abcd = vaddq_u32(abcd, mid_abcd);
    efgh = vaddq_u32(efgh, mid_efgh);

    /* Pass 2: Double-SHA256 compression (early exit: skip vsha256hq on final 4 rounds!) */
    w0 = abcd;
    w1 = efgh;
    const uint32_t pad0[4] = {0x80000000U, 0U, 0U, 0U};
    const uint32_t pad1[4] = {0U, 0U, 0U, 0x00000100U};
    w2 = vld1q_u32(pad0);
    w3 = vld1q_u32(pad1);

    abcd = iv_abcd; efgh = iv_efgh;
    SHA2_STEP(abcd, efgh, w0, 0);
    w0 = SHA2_SCHED(w0, w1, w2, w3); SHA2_STEP(abcd, efgh, w1, 4);
    w1 = SHA2_SCHED(w1, w2, w3, w0); SHA2_STEP(abcd, efgh, w2, 8);
    w2 = SHA2_SCHED(w2, w3, w0, w1); SHA2_STEP(abcd, efgh, w3, 12);
    w3 = SHA2_SCHED(w3, w0, w1, w2); SHA2_STEP(abcd, efgh, w0, 16);
    w0 = SHA2_SCHED(w0, w1, w2, w3); SHA2_STEP(abcd, efgh, w1, 20);
    w1 = SHA2_SCHED(w1, w2, w3, w0); SHA2_STEP(abcd, efgh, w2, 24);
    w2 = SHA2_SCHED(w2, w3, w0, w1); SHA2_STEP(abcd, efgh, w3, 28);
    w3 = SHA2_SCHED(w3, w0, w1, w2); SHA2_STEP(abcd, efgh, w0, 32);
    w0 = SHA2_SCHED(w0, w1, w2, w3); SHA2_STEP(abcd, efgh, w1, 36);
    w1 = SHA2_SCHED(w1, w2, w3, w0); SHA2_STEP(abcd, efgh, w2, 40);
    w2 = SHA2_SCHED(w2, w3, w0, w1); SHA2_STEP(abcd, efgh, w3, 44);
    w3 = SHA2_SCHED(w3, w0, w1, w2); SHA2_STEP(abcd, efgh, w0, 48);
    SHA2_STEP(abcd, efgh, w1, 52);
    SHA2_STEP(abcd, efgh, w2, 56);
    /* Final group (rounds 60..63): only efgh[3] (h2[7]) is needed for leading-zero check */
    uint32x4_t wk60 = vaddq_u32(w3, vld1q_u32(SHA_K + 60));
    efgh = vsha256h2q_u32(efgh, abcd, wk60);
    return SHA_IV[7] + vgetq_lane_u32(efgh, 3);
}

/* 4-way interleaved ARMv8 SHA-256 hardware pipeline per core to saturate Oryon dual SHA pipelines */
static inline void sha256d_hw_4x(
    uint32x4_t mid_abcd, uint32x4_t mid_efgh,
    uint32x4_t iv_abcd, uint32x4_t iv_efgh,
    uint32x4_t w0_base, uint32x4_t w1_base, uint32x4_t w2_base, uint32x4_t w3_base,
    uint32_t nonce0, uint32_t out_h7[4]
) {
    uint32x4_t w0a = vsetq_lane_u32(jtech_bswap32(nonce0 + 0U), w0_base, 3);
    uint32x4_t w0b = vsetq_lane_u32(jtech_bswap32(nonce0 + 1U), w0_base, 3);
    uint32x4_t w0c = vsetq_lane_u32(jtech_bswap32(nonce0 + 2U), w0_base, 3);
    uint32x4_t w0d = vsetq_lane_u32(jtech_bswap32(nonce0 + 3U), w0_base, 3);
    uint32x4_t w1a = w1_base, w1b = w1_base, w1c = w1_base, w1d = w1_base;
    uint32x4_t w2a = w2_base, w2b = w2_base, w2c = w2_base, w2d = w2_base;
    uint32x4_t w3a = w3_base, w3b = w3_base, w3c = w3_base, w3d = w3_base;

    uint32x4_t aa = mid_abcd, ea = mid_efgh;
    uint32x4_t ab = mid_abcd, eb = mid_efgh;
    uint32x4_t ac = mid_abcd, ec = mid_efgh;
    uint32x4_t ad = mid_abcd, ed = mid_efgh;

    #define STEP4(W0, W1, W2, W3, KO) do { \
        SHA2_STEP(aa, ea, (W0), (KO)); SHA2_STEP(ab, eb, (W1), (KO)); \
        SHA2_STEP(ac, ec, (W2), (KO)); SHA2_STEP(ad, ed, (W3), (KO)); \
    } while (0)
    #define SCHED4(A0,A1,A2,A3, B0,B1,B2,B3, C0,C1,C2,C3, D0,D1,D2,D3) do { \
        A0 = SHA2_SCHED(A0,A1,A2,A3); B0 = SHA2_SCHED(B0,B1,B2,B3); \
        C0 = SHA2_SCHED(C0,C1,C2,C3); D0 = SHA2_SCHED(D0,D1,D2,D3); \
    } while (0)

    STEP4(w0a, w0b, w0c, w0d, 0);
    SCHED4(w0a,w1a,w2a,w3a, w0b,w1b,w2b,w3b, w0c,w1c,w2c,w3c, w0d,w1d,w2d,w3d); STEP4(w1a,w1b,w1c,w1d, 4);
    SCHED4(w1a,w2a,w3a,w0a, w1b,w2b,w3b,w0b, w1c,w2c,w3c,w0c, w1d,w2d,w3d,w0d); STEP4(w2a,w2b,w2c,w2d, 8);
    SCHED4(w2a,w3a,w0a,w1a, w2b,w3b,w0b,w1b, w2c,w3c,w0c,w1c, w2d,w3d,w0d,w1d); STEP4(w3a,w3b,w3c,w3d, 12);
    SCHED4(w3a,w0a,w1a,w2a, w3b,w0b,w1b,w2b, w3c,w0c,w1c,w2c, w3d,w0d,w1d,w2d); STEP4(w0a,w0b,w0c,w0d, 16);
    SCHED4(w0a,w1a,w2a,w3a, w0b,w1b,w2b,w3b, w0c,w1c,w2c,w3c, w0d,w1d,w2d,w3d); STEP4(w1a,w1b,w1c,w1d, 20);
    SCHED4(w1a,w2a,w3a,w0a, w1b,w2b,w3b,w0b, w1c,w2c,w3c,w0c, w1d,w2d,w3d,w0d); STEP4(w2a,w2b,w2c,w2d, 24);
    SCHED4(w2a,w3a,w0a,w1a, w2b,w3b,w0b,w1b, w2c,w3c,w0c,w1c, w2d,w3d,w0d,w1d); STEP4(w3a,w3b,w3c,w3d, 28);
    SCHED4(w3a,w0a,w1a,w2a, w3b,w0b,w1b,w2b, w3c,w0c,w1c,w2c, w3d,w0d,w1d,w2d); STEP4(w0a,w0b,w0c,w0d, 32);
    SCHED4(w0a,w1a,w2a,w3a, w0b,w1b,w2b,w3b, w0c,w1c,w2c,w3c, w0d,w1d,w2d,w3d); STEP4(w1a,w1b,w1c,w1d, 36);
    SCHED4(w1a,w2a,w3a,w0a, w1b,w2b,w3b,w0b, w1c,w2c,w3c,w0c, w1d,w2d,w3d,w0d); STEP4(w2a,w2b,w2c,w2d, 40);
    SCHED4(w2a,w3a,w0a,w1a, w2b,w3b,w0b,w1b, w2c,w3c,w0c,w1c, w2d,w3d,w0d,w1d); STEP4(w3a,w3b,w3c,w3d, 44);
    SCHED4(w3a,w0a,w1a,w2a, w3b,w0b,w1b,w2b, w3c,w0c,w1c,w2c, w3d,w0d,w1d,w2d); STEP4(w0a,w0b,w0c,w0d, 48);
    STEP4(w1a,w1b,w1c,w1d, 52);
    STEP4(w2a,w2b,w2c,w2d, 56);
    STEP4(w3a,w3b,w3c,w3d, 60);

    w0a = vaddq_u32(aa, mid_abcd); w1a = vaddq_u32(ea, mid_efgh);
    w0b = vaddq_u32(ab, mid_abcd); w1b = vaddq_u32(eb, mid_efgh);
    w0c = vaddq_u32(ac, mid_abcd); w1c = vaddq_u32(ec, mid_efgh);
    w0d = vaddq_u32(ad, mid_abcd); w1d = vaddq_u32(ed, mid_efgh);

    const uint32_t pad0[4] = {0x80000000U, 0U, 0U, 0U};
    const uint32_t pad1[4] = {0U, 0U, 0U, 0x00000100U};
    uint32x4_t p0v = vld1q_u32(pad0), p1v = vld1q_u32(pad1);
    w2a = p0v; w2b = p0v; w2c = p0v; w2d = p0v;
    w3a = p1v; w3b = p1v; w3c = p1v; w3d = p1v;

    aa = iv_abcd; ea = iv_efgh;
    ab = iv_abcd; eb = iv_efgh;
    ac = iv_abcd; ec = iv_efgh;
    ad = iv_abcd; ed = iv_efgh;

    STEP4(w0a, w0b, w0c, w0d, 0);
    SCHED4(w0a,w1a,w2a,w3a, w0b,w1b,w2b,w3b, w0c,w1c,w2c,w3c, w0d,w1d,w2d,w3d); STEP4(w1a,w1b,w1c,w1d, 4);
    SCHED4(w1a,w2a,w3a,w0a, w1b,w2b,w3b,w0b, w1c,w2c,w3c,w0c, w1d,w2d,w3d,w0d); STEP4(w2a,w2b,w2c,w2d, 8);
    SCHED4(w2a,w3a,w0a,w1a, w2b,w3b,w0b,w1b, w2c,w3c,w0c,w1c, w2d,w3d,w0d,w1d); STEP4(w3a,w3b,w3c,w3d, 12);
    SCHED4(w3a,w0a,w1a,w2a, w3b,w0b,w1b,w2b, w3c,w0c,w1c,w2c, w3d,w0d,w1d,w2d); STEP4(w0a,w0b,w0c,w0d, 16);
    SCHED4(w0a,w1a,w2a,w3a, w0b,w1b,w2b,w3b, w0c,w1c,w2c,w3c, w0d,w1d,w2d,w3d); STEP4(w1a,w1b,w1c,w1d, 20);
    SCHED4(w1a,w2a,w3a,w0a, w1b,w2b,w3b,w0b, w1c,w2c,w3c,w0c, w1d,w2d,w3d,w0d); STEP4(w2a,w2b,w2c,w2d, 24);
    SCHED4(w2a,w3a,w0a,w1a, w2b,w3b,w0b,w1b, w2c,w3c,w0c,w1c, w2d,w3d,w0d,w1d); STEP4(w3a,w3b,w3c,w3d, 28);
    SCHED4(w3a,w0a,w1a,w2a, w3b,w0b,w1b,w2b, w3c,w0c,w1c,w2c, w3d,w0d,w1d,w2d); STEP4(w0a,w0b,w0c,w0d, 32);
    SCHED4(w0a,w1a,w2a,w3a, w0b,w1b,w2b,w3b, w0c,w1c,w2c,w3c, w0d,w1d,w2d,w3d); STEP4(w1a,w1b,w1c,w1d, 36);
    SCHED4(w1a,w2a,w3a,w0a, w1b,w2b,w3b,w0b, w1c,w2c,w3c,w0c, w1d,w2d,w3d,w0d); STEP4(w2a,w2b,w2c,w2d, 40);
    SCHED4(w2a,w3a,w0a,w1a, w2b,w3b,w0b,w1b, w2c,w3c,w0c,w1c, w2d,w3d,w0d,w1d); STEP4(w3a,w3b,w3c,w3d, 44);
    SCHED4(w3a,w0a,w1a,w2a, w3b,w0b,w1b,w2b, w3c,w0c,w1c,w2c, w3d,w0d,w1d,w2d); STEP4(w0a,w0b,w0c,w0d, 48);
    STEP4(w1a,w1b,w1c,w1d, 52);
    STEP4(w2a,w2b,w2c,w2d, 56);

    uint32x4_t k60 = vld1q_u32(SHA_K + 60);
    ea = vsha256h2q_u32(ea, aa, vaddq_u32(w3a, k60));
    eb = vsha256h2q_u32(eb, ab, vaddq_u32(w3b, k60));
    ec = vsha256h2q_u32(ec, ac, vaddq_u32(w3c, k60));
    ed = vsha256h2q_u32(ed, ad, vaddq_u32(w3d, k60));

    out_h7[0] = SHA_IV[7] + vgetq_lane_u32(ea, 3);
    out_h7[1] = SHA_IV[7] + vgetq_lane_u32(eb, 3);
    out_h7[2] = SHA_IV[7] + vgetq_lane_u32(ec, 3);
    out_h7[3] = SHA_IV[7] + vgetq_lane_u32(ed, 3);
    #undef STEP4
    #undef SCHED4
}
#endif

/* =========================================================================
 * External C ABI: Scan [nonce_start, nonce_start + count) for shares where
 * Bitcoin display-endian SHA-256d hash has >= `min_leading_zero_bits` zeros.
 * ========================================================================= */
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
    uint32_t mid[8], tail3[3];
    btc_compute_midstate(header80, mid, tail3);
    int found_cnt = 0;
    if (count == 0U || max_out <= 0) {
        if (elapsed_ms_out) *elapsed_ms_out = 0.0;
        return 0;
    }

#if defined(_OPENMP)
    if (n_threads > 0) omp_set_num_threads(n_threads);
#else
    (void)n_threads;
#endif
    double t0 = jtech_now_sec();

#if HAS_AVX512
    uint32_t n_batches = count / 16U;
    uint32_t rem_start = n_batches * 16U;
    #pragma omp parallel shared(found_cnt, out_nonces)
    {
        __m512i v_mid[8], v_iv[8];
        for (int i = 0; i < 8; ++i) {
            v_mid[i] = _mm512_set1_epi32((int)mid[i]);
            v_iv[i]  = _mm512_set1_epi32((int)SHA_IV[i]);
        }
        const __m512i v_t0 = _mm512_set1_epi32((int)tail3[0]);
        const __m512i v_t1 = _mm512_set1_epi32((int)tail3[1]);
        const __m512i v_t2 = _mm512_set1_epi32((int)tail3[2]);
        const __m512i v_pad = _mm512_set1_epi32((int)0x80000000U);
        const __m512i v_zero = _mm512_setzero_si512();
        const __m512i v_len1 = _mm512_set1_epi32(0x00000280);
        const __m512i v_len2 = _mm512_set1_epi32(0x00000100);

        #pragma omp for schedule(static)
        for (uint32_t b = 0; b < n_batches; ++b) {
            uint32_t base_n = nonce_start + b * 16U;
            uint32_t n_be[16];
            for (int l = 0; l < 16; ++l) n_be[l] = jtech_bswap32(base_n + (uint32_t)l);

            __m512i W[64], h1[8];
            W[0] = v_t0; W[1] = v_t1; W[2] = v_t2;
            W[3] = _mm512_loadu_si512((const __m512i *)n_be);
            W[4] = v_pad;
            for (int i = 5; i < 15; ++i) W[i] = v_zero;
            W[15] = v_len1;
            sha256_compress_16way(v_mid, W, h1);

            for (int i = 0; i < 8; ++i) W[i] = h1[i];
            W[8] = v_pad;
            for (int i = 9; i < 15; ++i) W[i] = v_zero;
            W[15] = v_len2;
            __m512i v_h7 = sha256_compress_16way_block2_r61(v_iv, W);

            uint32_t h7[16];
            _mm512_storeu_si512((__m512i *)h7, v_h7);
            for (int l = 0; l < 16; ++l) {
                uint32_t top = jtech_bswap32(h7[l]);
                int lz = jtech_clz32(top);
                if (lz >= min_leading_zero_bits || (top == 0U && min_leading_zero_bits > 32 && full_hash_meets_lz(header80, base_n + (uint32_t)l, min_leading_zero_bits))) {
                    if (top == 0U && min_leading_zero_bits > 32 && !full_hash_meets_lz(header80, base_n + (uint32_t)l, min_leading_zero_bits)) continue;
                    #pragma omp critical
                    {
                        if (found_cnt < max_out) out_nonces[found_cnt++] = base_n + (uint32_t)l;
                    }
                }
            }
        }
    }
#elif HAS_ARM_SHA2
    uint32_t n_batches = count / 4U;
    uint32_t rem_start = n_batches * 4U;
    const uint32x4_t mid_abcd = vld1q_u32(mid);
    const uint32x4_t mid_efgh = vld1q_u32(mid + 4);
    const uint32x4_t iv_abcd  = vld1q_u32(SHA_IV);
    const uint32x4_t iv_efgh  = vld1q_u32(SHA_IV + 4);
    const uint32_t w0_arr[4] = {tail3[0], tail3[1], tail3[2], 0U};
    const uint32_t w1_arr[4] = {0x80000000U, 0U, 0U, 0U};
    const uint32_t w2_arr[4] = {0U, 0U, 0U, 0U};
    const uint32_t w3_arr[4] = {0U, 0U, 0U, 0x00000280U};
    const uint32x4_t w0_base = vld1q_u32(w0_arr);
    const uint32x4_t w1_base = vld1q_u32(w1_arr);
    const uint32x4_t w2_base = vld1q_u32(w2_arr);
    const uint32x4_t w3_base = vld1q_u32(w3_arr);

    #pragma omp parallel for schedule(static) shared(found_cnt, out_nonces)
    for (int64_t b = 0; b < (int64_t)n_batches; ++b) {
        uint32_t base_n = nonce_start + (uint32_t)b * 4U;
        uint32_t h7[4];
        sha256d_hw_4x(mid_abcd, mid_efgh, iv_abcd, iv_efgh, w0_base, w1_base, w2_base, w3_base, base_n, h7);
        for (int l = 0; l < 4; ++l) {
            uint32_t top = jtech_bswap32(h7[l]);
            int lz = jtech_clz32(top);
            if (lz >= min_leading_zero_bits || (top == 0U && min_leading_zero_bits > 32)) {
                if (top == 0U && min_leading_zero_bits > 32 && !full_hash_meets_lz(header80, base_n + (uint32_t)l, min_leading_zero_bits)) continue;
                #pragma omp critical
                {
                    if (found_cnt < max_out) out_nonces[found_cnt++] = base_n + (uint32_t)l;
                }
            }
        }
    }
#else
    uint32_t rem_start = 0U;
    #pragma omp parallel for schedule(static) shared(found_cnt, out_nonces)
    for (int64_t i = 0; i < (int64_t)count; ++i) {
        uint32_t n = nonce_start + (uint32_t)i;
        uint32_t h7 = sha256_block2_r61_scalar(mid, tail3, n);
        uint32_t top = jtech_bswap32(h7);
        int lz = jtech_clz32(top);
        if (lz >= min_leading_zero_bits || (top == 0U && min_leading_zero_bits > 32)) {
            if (top == 0U && min_leading_zero_bits > 32 && !full_hash_meets_lz(header80, n, min_leading_zero_bits)) continue;
            #pragma omp critical
            {
                if (found_cnt < max_out) out_nonces[found_cnt++] = n;
            }
        }
    }
    rem_start = count;
#endif

    /* Exact tail scan for count % batch_width != 0 */
    for (uint32_t i = rem_start; i < count; ++i) {
        uint32_t n = nonce_start + i;
        uint32_t h7 = sha256_block2_r61_scalar(mid, tail3, n);
        uint32_t top = jtech_bswap32(h7);
        int lz = jtech_clz32(top);
        if (lz >= min_leading_zero_bits || (top == 0U && min_leading_zero_bits > 32)) {
            if (top == 0U && min_leading_zero_bits > 32 && !full_hash_meets_lz(header80, n, min_leading_zero_bits)) continue;
            if (found_cnt < max_out) out_nonces[found_cnt++] = n;
        }
    }

    double t1 = jtech_now_sec();
    if (elapsed_ms_out) {
        *elapsed_ms_out = (t1 - t0) * 1e3;
    }
    return found_cnt;
}
