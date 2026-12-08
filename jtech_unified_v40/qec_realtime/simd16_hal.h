/*
 * simd16_hal.h — Portable 16-Lane FP32 / INT32 SIMD Layer
 * Covers all 25 AVX-512 primitives uniformly across:
 *   1. x86_64 AVX-512F  (1 x __m512)
 *   2. x86_64 AVX2+FMA3 (2 x __m256)
 *   3. ARM64 NEON       (4 x float32x4_t / uint32x4_t, + SHA3 EOR3 when enabled)
 *   4. Portable C11     (16-element scalar loop)
 */
#ifndef JTECH_SIMD16_HAL_H
#define JTECH_SIMD16_HAL_H

#include "platform_compat.h"
#include <stdint.h>
#include <string.h>

#define JTECH_HAS_SIMD16 1

#if defined(__AVX512F__)
  #include <immintrin.h>
  #define JTECH_SIMD16_BACKEND "avx512"
  typedef __m512   v16f;
  typedef __m512i  v16i;
  typedef __mmask16 v16mask;
  typedef __mmask16 v16cond;

  static inline v16f v16f_zero(void) { return _mm512_setzero_ps(); }
  static inline v16f v16f_set1(float x) { return _mm512_set1_ps(x); }
  static inline v16f v16f_loadu(const float *p) { return _mm512_loadu_ps(p); }
  static inline void v16f_storeu(float *p, v16f a) { _mm512_storeu_ps(p, a); }
  static inline v16f v16f_add(v16f a, v16f b) { return _mm512_add_ps(a, b); }
  static inline v16f v16f_sub(v16f a, v16f b) { return _mm512_sub_ps(a, b); }
  static inline v16f v16f_mul(v16f a, v16f b) { return _mm512_mul_ps(a, b); }
  static inline v16f v16f_fmadd(v16f a, v16f b, v16f c) { return _mm512_fmadd_ps(a, b, c); }
  static inline v16f v16f_min(v16f a, v16f b) { return _mm512_min_ps(a, b); }
  static inline v16f v16f_max(v16f a, v16f b) { return _mm512_max_ps(a, b); }
  static inline v16cond v16f_cmp_lt_cond(v16f a, v16f b) { return _mm512_cmp_ps_mask(a, b, _CMP_LT_OQ); }
  static inline v16cond v16f_cmp_eq_cond(v16f a, v16f b) { return _mm512_cmp_ps_mask(a, b, _CMP_EQ_OQ); }
  static inline v16mask v16f_cmp_lt_mask(v16f a, v16f b) { return _mm512_cmp_ps_mask(a, b, _CMP_LT_OQ); }
  static inline v16mask v16f_cmp_eq_mask(v16f a, v16f b) { return _mm512_cmp_ps_mask(a, b, _CMP_EQ_OQ); }
  static inline v16f v16f_select(v16cond c, v16f if_t, v16f if_f) { return _mm512_mask_mov_ps(if_f, c, if_t); }
  static inline v16f v16f_mask_mov(v16f src, v16mask m, v16f a) { return _mm512_mask_mov_ps(src, m, a); }
  static inline v16mask v16_cond_to_mask(v16cond c) { return c; }

  static inline v16i v16i_zero(void) { return _mm512_setzero_si512(); }
  static inline v16i v16i_set1(uint32_t x) { return _mm512_set1_epi32((int)x); }
  static inline v16i v16i_loadu(const uint32_t *p) { return _mm512_loadu_si512((const __m512i *)p); }
  static inline void v16i_storeu(uint32_t *p, v16i a) { _mm512_storeu_si512((__m512i *)p, a); }
  static inline v16i v16i_maskz_set1(v16mask m, uint32_t x) { return _mm512_maskz_set1_epi32(m, (int)x); }
  static inline v16i v16i_add(v16i a, v16i b) { return _mm512_add_epi32(a, b); }
  static inline v16i v16i_and(v16i a, v16i b) { return _mm512_and_si512(a, b); }
  static inline v16i v16i_or(v16i a, v16i b) { return _mm512_or_si512(a, b); }
  static inline v16i v16i_xor(v16i a, v16i b) { return _mm512_xor_si512(a, b); }
  static inline v16i v16i_xor3(v16i a, v16i b, v16i c) { return _mm512_ternarylogic_epi32(a, b, c, 0x96); }
  static inline v16i v16i_ch(v16i e, v16i f, v16i g) { return _mm512_ternarylogic_epi32(e, f, g, 0xCA); }
  static inline v16i v16i_maj(v16i a, v16i b, v16i c) { return _mm512_ternarylogic_epi32(a, b, c, 0xE8); }
  static inline v16i v16i_slli(v16i a, int n) { return _mm512_slli_epi32(a, (unsigned)n); }
  static inline v16i v16i_srli(v16i a, int n) { return _mm512_srli_epi32(a, (unsigned)n); }
  static inline v16i v16f_as_i(v16f a) { return _mm512_castps_si512(a); }
  static inline v16f v16i_as_f(v16i a) { return _mm512_castsi512_ps(a); }

#elif defined(__AVX2__) && defined(__FMA__)
  #include <immintrin.h>
  #define JTECH_SIMD16_BACKEND "avx2"
  typedef struct { __m256 lo, hi; } v16f;
  typedef struct { __m256i lo, hi; } v16i;
  typedef uint16_t v16mask;
  typedef struct { __m256 lo, hi; } v16cond;

  static inline v16f v16f_zero(void) { return (v16f){_mm256_setzero_ps(), _mm256_setzero_ps()}; }
  static inline v16f v16f_set1(float x) { return (v16f){_mm256_set1_ps(x), _mm256_set1_ps(x)}; }
  static inline v16f v16f_loadu(const float *p) { return (v16f){_mm256_loadu_ps(p), _mm256_loadu_ps(p + 8)}; }
  static inline void v16f_storeu(float *p, v16f a) { _mm256_storeu_ps(p, a.lo); _mm256_storeu_ps(p + 8, a.hi); }
  static inline v16f v16f_add(v16f a, v16f b) { return (v16f){_mm256_add_ps(a.lo, b.lo), _mm256_add_ps(a.hi, b.hi)}; }
  static inline v16f v16f_sub(v16f a, v16f b) { return (v16f){_mm256_sub_ps(a.lo, b.lo), _mm256_sub_ps(a.hi, b.hi)}; }
  static inline v16f v16f_mul(v16f a, v16f b) { return (v16f){_mm256_mul_ps(a.lo, b.lo), _mm256_mul_ps(a.hi, b.hi)}; }
  static inline v16f v16f_fmadd(v16f a, v16f b, v16f c) {
      return (v16f){_mm256_fmadd_ps(a.lo, b.lo, c.lo), _mm256_fmadd_ps(a.hi, b.hi, c.hi)};
  }
  static inline v16f v16f_min(v16f a, v16f b) { return (v16f){_mm256_min_ps(a.lo, b.lo), _mm256_min_ps(a.hi, b.hi)}; }
  static inline v16f v16f_max(v16f a, v16f b) { return (v16f){_mm256_max_ps(a.lo, b.lo), _mm256_max_ps(a.hi, b.hi)}; }
  static inline v16cond v16f_cmp_lt_cond(v16f a, v16f b) {
      return (v16cond){_mm256_cmp_ps(a.lo, b.lo, _CMP_LT_OQ), _mm256_cmp_ps(a.hi, b.hi, _CMP_LT_OQ)};
  }
  static inline v16cond v16f_cmp_eq_cond(v16f a, v16f b) {
      return (v16cond){_mm256_cmp_ps(a.lo, b.lo, _CMP_EQ_OQ), _mm256_cmp_ps(a.hi, b.hi, _CMP_EQ_OQ)};
  }
  static inline v16mask v16_cond_to_mask(v16cond c) {
      return (uint16_t)(((unsigned)_mm256_movemask_ps(c.lo)) | ((unsigned)_mm256_movemask_ps(c.hi) << 8));
  }
  static inline v16mask v16f_cmp_lt_mask(v16f a, v16f b) { return v16_cond_to_mask(v16f_cmp_lt_cond(a, b)); }
  static inline v16mask v16f_cmp_eq_mask(v16f a, v16f b) { return v16_cond_to_mask(v16f_cmp_eq_cond(a, b)); }
  static inline v16f v16f_select(v16cond c, v16f if_t, v16f if_f) {
      return (v16f){_mm256_blendv_ps(if_f.lo, if_t.lo, c.lo), _mm256_blendv_ps(if_f.hi, if_t.hi, c.hi)};
  }
  static inline v16f v16f_mask_mov(v16f src, v16mask m, v16f a) {
      static const int32_t LUT[16][8] = {
          {0,0,0,0,0,0,0,0},{-1,0,0,0,0,0,0,0},{0,-1,0,0,0,0,0,0},{-1,-1,0,0,0,0,0,0},
          {0,0,-1,0,0,0,0,0},{-1,0,-1,0,0,0,0,0},{0,-1,-1,0,0,0,0,0},{-1,-1,-1,0,0,0,0,0},
          {0,0,0,-1,0,0,0,0},{-1,0,0,-1,0,0,0,0},{0,-1,0,-1,0,0,0,0},{-1,-1,0,-1,0,0,0,0},
          {0,0,-1,-1,0,0,0,0},{-1,0,-1,-1,0,0,0,0},{0,-1,-1,-1,0,0,0,0},{-1,-1,-1,-1,0,0,0,0}
      };
      __m256i ml0 = _mm256_or_si256(
          _mm256_loadu_si256((const __m256i *)LUT[m & 15u]),
          _mm256_slli_si256(_mm256_loadu_si256((const __m256i *)LUT[(m >> 4) & 15u]), 0)
      );
      (void)ml0;
      float buf_s[16], buf_a[16];
      v16f_storeu(buf_s, src);
      v16f_storeu(buf_a, a);
      for (int i = 0; i < 16; ++i) if ((m >> i) & 1u) buf_s[i] = buf_a[i];
      return v16f_loadu(buf_s);
  }
  static inline v16i v16i_zero(void) { return (v16i){_mm256_setzero_si256(), _mm256_setzero_si256()}; }
  static inline v16i v16i_set1(uint32_t x) { return (v16i){_mm256_set1_epi32((int)x), _mm256_set1_epi32((int)x)}; }
  static inline v16i v16i_loadu(const uint32_t *p) {
      return (v16i){_mm256_loadu_si256((const __m256i *)p), _mm256_loadu_si256((const __m256i *)(p + 8))};
  }
  static inline void v16i_storeu(uint32_t *p, v16i a) {
      _mm256_storeu_si256((__m256i *)p, a.lo);
      _mm256_storeu_si256((__m256i *)(p + 8), a.hi);
  }
  static inline v16i v16i_maskz_set1(v16mask m, uint32_t x) {
      uint32_t tmp[16];
      for (int i = 0; i < 16; ++i) tmp[i] = ((m >> i) & 1u) ? x : 0U;
      return v16i_loadu(tmp);
  }
  static inline v16i v16i_add(v16i a, v16i b) { return (v16i){_mm256_add_epi32(a.lo, b.lo), _mm256_add_epi32(a.hi, b.hi)}; }
  static inline v16i v16i_and(v16i a, v16i b) { return (v16i){_mm256_and_si256(a.lo, b.lo), _mm256_and_si256(a.hi, b.hi)}; }
  static inline v16i v16i_or(v16i a, v16i b)  { return (v16i){_mm256_or_si256(a.lo, b.lo), _mm256_or_si256(a.hi, b.hi)}; }
  static inline v16i v16i_xor(v16i a, v16i b) { return (v16i){_mm256_xor_si256(a.lo, b.lo), _mm256_xor_si256(a.hi, b.hi)}; }
  static inline v16i v16i_xor3(v16i a, v16i b, v16i c) { return v16i_xor(v16i_xor(a, b), c); }
  static inline v16i v16i_ch(v16i e, v16i f, v16i g) {
      return (v16i){
          _mm256_xor_si256(_mm256_and_si256(e.lo, f.lo), _mm256_andnot_si256(e.lo, g.lo)),
          _mm256_xor_si256(_mm256_and_si256(e.hi, f.hi), _mm256_andnot_si256(e.hi, g.hi))
      };
  }
  static inline v16i v16i_maj(v16i a, v16i b, v16i c) {
      return v16i_xor(v16i_and(a, b), v16i_and(c, v16i_xor(a, b)));
  }
  static inline v16i v16i_slli(v16i a, int n) { return (v16i){_mm256_slli_epi32(a.lo, n), _mm256_slli_epi32(a.hi, n)}; }
  static inline v16i v16i_srli(v16i a, int n) { return (v16i){_mm256_srli_epi32(a.lo, n), _mm256_srli_epi32(a.hi, n)}; }
  static inline v16i v16f_as_i(v16f a) { return (v16i){_mm256_castps_si256(a.lo), _mm256_castps_si256(a.hi)}; }
  static inline v16f v16i_as_f(v16i a) { return (v16f){_mm256_castsi256_ps(a.lo), _mm256_castsi256_ps(a.hi)}; }

#elif defined(__aarch64__) || defined(_M_ARM64)
  #if defined(_MSC_VER) && !defined(__clang__)
    #include <arm64_neon.h>
  #else
    #include <arm_neon.h>
  #endif
  #define JTECH_SIMD16_BACKEND "arm64_neon"

  typedef struct JTECH_ALIGN64 { float32x4_t q[4]; } v16f;
  typedef struct JTECH_ALIGN64 { uint32x4_t  q[4]; } v16i;
  typedef uint16_t v16mask;
  typedef struct JTECH_ALIGN64 { uint32x4_t  q[4]; } v16cond;

  static const uint32_t JTECH_NIBBLE_LUT[16][4] = {
      {0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U},
      {0xFFFFFFFFU, 0x00000000U, 0x00000000U, 0x00000000U},
      {0x00000000U, 0xFFFFFFFFU, 0x00000000U, 0x00000000U},
      {0xFFFFFFFFU, 0xFFFFFFFFU, 0x00000000U, 0x00000000U},
      {0x00000000U, 0x00000000U, 0xFFFFFFFFU, 0x00000000U},
      {0xFFFFFFFFU, 0x00000000U, 0xFFFFFFFFU, 0x00000000U},
      {0x00000000U, 0xFFFFFFFFU, 0xFFFFFFFFU, 0x00000000U},
      {0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU, 0x00000000U},
      {0x00000000U, 0x00000000U, 0x00000000U, 0xFFFFFFFFU},
      {0xFFFFFFFFU, 0x00000000U, 0x00000000U, 0xFFFFFFFFU},
      {0x00000000U, 0xFFFFFFFFU, 0x00000000U, 0xFFFFFFFFU},
      {0xFFFFFFFFU, 0xFFFFFFFFU, 0x00000000U, 0xFFFFFFFFU},
      {0x00000000U, 0x00000000U, 0xFFFFFFFFU, 0xFFFFFFFFU},
      {0xFFFFFFFFU, 0x00000000U, 0xFFFFFFFFU, 0xFFFFFFFFU},
      {0x00000000U, 0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU},
      {0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU}
  };

  static inline v16f v16f_zero(void) {
      float32x4_t z = vdupq_n_f32(0.0f);
      v16f r = {{z, z, z, z}};
      return r;
  }
  static inline v16f v16f_set1(float x) {
      float32x4_t v = vdupq_n_f32(x);
      v16f r = {{v, v, v, v}};
      return r;
  }
  static inline v16f v16f_loadu(const float *p) {
      v16f r = {{vld1q_f32(p), vld1q_f32(p + 4), vld1q_f32(p + 8), vld1q_f32(p + 12)}};
      return r;
  }
  static inline void v16f_storeu(float *p, v16f a) {
      vst1q_f32(p, a.q[0]); vst1q_f32(p + 4, a.q[1]);
      vst1q_f32(p + 8, a.q[2]); vst1q_f32(p + 12, a.q[3]);
  }
  static inline v16f v16f_add(v16f a, v16f b) {
      v16f r = {{vaddq_f32(a.q[0], b.q[0]), vaddq_f32(a.q[1], b.q[1]),
                 vaddq_f32(a.q[2], b.q[2]), vaddq_f32(a.q[3], b.q[3])}};
      return r;
  }
  static inline v16f v16f_sub(v16f a, v16f b) {
      v16f r = {{vsubq_f32(a.q[0], b.q[0]), vsubq_f32(a.q[1], b.q[1]),
                 vsubq_f32(a.q[2], b.q[2]), vsubq_f32(a.q[3], b.q[3])}};
      return r;
  }
  static inline v16f v16f_mul(v16f a, v16f b) {
      v16f r = {{vmulq_f32(a.q[0], b.q[0]), vmulq_f32(a.q[1], b.q[1]),
                 vmulq_f32(a.q[2], b.q[2]), vmulq_f32(a.q[3], b.q[3])}};
      return r;
  }
  /* NOTE: vfmaq_f32(acc, a, b) computes acc + a*b (accumulator FIRST!) */
  static inline v16f v16f_fmadd(v16f a, v16f b, v16f c) {
      v16f r = {{vfmaq_f32(c.q[0], a.q[0], b.q[0]), vfmaq_f32(c.q[1], a.q[1], b.q[1]),
                 vfmaq_f32(c.q[2], a.q[2], b.q[2]), vfmaq_f32(c.q[3], a.q[3], b.q[3])}};
      return r;
  }
  static inline v16f v16f_min(v16f a, v16f b) {
      v16f r = {{vminq_f32(a.q[0], b.q[0]), vminq_f32(a.q[1], b.q[1]),
                 vminq_f32(a.q[2], b.q[2]), vminq_f32(a.q[3], b.q[3])}};
      return r;
  }
  static inline v16f v16f_max(v16f a, v16f b) {
      v16f r = {{vmaxq_f32(a.q[0], b.q[0]), vmaxq_f32(a.q[1], b.q[1]),
                 vmaxq_f32(a.q[2], b.q[2]), vmaxq_f32(a.q[3], b.q[3])}};
      return r;
  }
  static inline v16cond v16f_cmp_lt_cond(v16f a, v16f b) {
      v16cond r = {{vcltq_f32(a.q[0], b.q[0]), vcltq_f32(a.q[1], b.q[1]),
                    vcltq_f32(a.q[2], b.q[2]), vcltq_f32(a.q[3], b.q[3])}};
      return r;
  }
  static inline v16cond v16f_cmp_eq_cond(v16f a, v16f b) {
      v16cond r = {{vceqq_f32(a.q[0], b.q[0]), vceqq_f32(a.q[1], b.q[1]),
                    vceqq_f32(a.q[2], b.q[2]), vceqq_f32(a.q[3], b.q[3])}};
      return r;
  }
  static inline v16mask v16_cond_to_mask(v16cond c) {
      static const uint32_t W[4] = {1U, 2U, 4U, 8U};
      uint32x4_t vw = vld1q_u32(W);
      uint32_t m0 = vaddvq_u32(vandq_u32(c.q[0], vw));
      uint32_t m1 = vaddvq_u32(vandq_u32(c.q[1], vw));
      uint32_t m2 = vaddvq_u32(vandq_u32(c.q[2], vw));
      uint32_t m3 = vaddvq_u32(vandq_u32(c.q[3], vw));
      return (uint16_t)(m0 | (m1 << 4) | (m2 << 8) | (m3 << 12));
  }
  static inline v16mask v16f_cmp_lt_mask(v16f a, v16f b) { return v16_cond_to_mask(v16f_cmp_lt_cond(a, b)); }
  static inline v16mask v16f_cmp_eq_mask(v16f a, v16f b) { return v16_cond_to_mask(v16f_cmp_eq_cond(a, b)); }
  static inline v16f v16f_select(v16cond c, v16f if_t, v16f if_f) {
      v16f r = {{vbslq_f32(c.q[0], if_t.q[0], if_f.q[0]), vbslq_f32(c.q[1], if_t.q[1], if_f.q[1]),
                 vbslq_f32(c.q[2], if_t.q[2], if_f.q[2]), vbslq_f32(c.q[3], if_t.q[3], if_f.q[3])}};
      return r;
  }
  static inline v16f v16f_mask_mov(v16f src, v16mask m, v16f a) {
      v16cond c = {{
          vld1q_u32(JTECH_NIBBLE_LUT[m & 15U]),
          vld1q_u32(JTECH_NIBBLE_LUT[(m >> 4) & 15U]),
          vld1q_u32(JTECH_NIBBLE_LUT[(m >> 8) & 15U]),
          vld1q_u32(JTECH_NIBBLE_LUT[(m >> 12) & 15U])
      }};
      return v16f_select(c, a, src);
  }

  static inline v16i v16i_zero(void) {
      uint32x4_t z = vdupq_n_u32(0U);
      v16i r = {{z, z, z, z}};
      return r;
  }
  static inline v16i v16i_set1(uint32_t x) {
      uint32x4_t v = vdupq_n_u32(x);
      v16i r = {{v, v, v, v}};
      return r;
  }
  static inline v16i v16i_loadu(const uint32_t *p) {
      v16i r = {{vld1q_u32(p), vld1q_u32(p + 4), vld1q_u32(p + 8), vld1q_u32(p + 12)}};
      return r;
  }
  static inline void v16i_storeu(uint32_t *p, v16i a) {
      vst1q_u32(p, a.q[0]); vst1q_u32(p + 4, a.q[1]);
      vst1q_u32(p + 8, a.q[2]); vst1q_u32(p + 12, a.q[3]);
  }
  static inline v16i v16i_maskz_set1(v16mask m, uint32_t x) {
      uint32x4_t vx = vdupq_n_u32(x);
      v16i r = {{
          vandq_u32(vld1q_u32(JTECH_NIBBLE_LUT[m & 15U]), vx),
          vandq_u32(vld1q_u32(JTECH_NIBBLE_LUT[(m >> 4) & 15U]), vx),
          vandq_u32(vld1q_u32(JTECH_NIBBLE_LUT[(m >> 8) & 15U]), vx),
          vandq_u32(vld1q_u32(JTECH_NIBBLE_LUT[(m >> 12) & 15U]), vx)
      }};
      return r;
  }
  static inline v16i v16i_add(v16i a, v16i b) {
      v16i r = {{vaddq_u32(a.q[0], b.q[0]), vaddq_u32(a.q[1], b.q[1]),
                 vaddq_u32(a.q[2], b.q[2]), vaddq_u32(a.q[3], b.q[3])}};
      return r;
  }
  static inline v16i v16i_and(v16i a, v16i b) {
      v16i r = {{vandq_u32(a.q[0], b.q[0]), vandq_u32(a.q[1], b.q[1]),
                 vandq_u32(a.q[2], b.q[2]), vandq_u32(a.q[3], b.q[3])}};
      return r;
  }
  static inline v16i v16i_or(v16i a, v16i b) {
      v16i r = {{vorrq_u32(a.q[0], b.q[0]), vorrq_u32(a.q[1], b.q[1]),
                 vorrq_u32(a.q[2], b.q[2]), vorrq_u32(a.q[3], b.q[3])}};
      return r;
  }
  static inline v16i v16i_xor(v16i a, v16i b) {
      v16i r = {{veorq_u32(a.q[0], b.q[0]), veorq_u32(a.q[1], b.q[1]),
                 veorq_u32(a.q[2], b.q[2]), veorq_u32(a.q[3], b.q[3])}};
      return r;
  }
  static inline v16i v16i_xor3(v16i a, v16i b, v16i c) {
#if defined(__ARM_FEATURE_SHA3)
      v16i r = {{veor3q_u32(a.q[0], b.q[0], c.q[0]), veor3q_u32(a.q[1], b.q[1], c.q[1]),
                 veor3q_u32(a.q[2], b.q[2], c.q[2]), veor3q_u32(a.q[3], b.q[3], c.q[3])}};
      return r;
#else
      return v16i_xor(v16i_xor(a, b), c);
#endif
  }
  static inline v16i v16i_ch(v16i e, v16i f, v16i g) {
      v16i r = {{vbslq_u32(e.q[0], f.q[0], g.q[0]), vbslq_u32(e.q[1], f.q[1], g.q[1]),
                 vbslq_u32(e.q[2], f.q[2], g.q[2]), vbslq_u32(e.q[3], f.q[3], g.q[3])}};
      return r;
  }
  static inline v16i v16i_maj(v16i a, v16i b, v16i c) {
      v16i r = {{
          vbslq_u32(veorq_u32(a.q[0], b.q[0]), c.q[0], a.q[0]),
          vbslq_u32(veorq_u32(a.q[1], b.q[1]), c.q[1], a.q[1]),
          vbslq_u32(veorq_u32(a.q[2], b.q[2]), c.q[2], a.q[2]),
          vbslq_u32(veorq_u32(a.q[3], b.q[3]), c.q[3], a.q[3])
      }};
      return r;
  }
  static inline v16i v16i_slli(v16i a, int n) {
      int32x4_t s = vdupq_n_s32(n);
      v16i r = {{vshlq_u32(a.q[0], s), vshlq_u32(a.q[1], s),
                 vshlq_u32(a.q[2], s), vshlq_u32(a.q[3], s)}};
      return r;
  }
  static inline v16i v16i_srli(v16i a, int n) {
      int32x4_t s = vdupq_n_s32(-n);
      v16i r = {{vshlq_u32(a.q[0], s), vshlq_u32(a.q[1], s),
                 vshlq_u32(a.q[2], s), vshlq_u32(a.q[3], s)}};
      return r;
  }
  static inline v16i v16f_as_i(v16f a) {
      v16i r = {{vreinterpretq_u32_f32(a.q[0]), vreinterpretq_u32_f32(a.q[1]),
                 vreinterpretq_u32_f32(a.q[2]), vreinterpretq_u32_f32(a.q[3])}};
      return r;
  }
  static inline v16f v16i_as_f(v16i a) {
      v16f r = {{vreinterpretq_f32_u32(a.q[0]), vreinterpretq_f32_u32(a.q[1]),
                 vreinterpretq_f32_u32(a.q[2]), vreinterpretq_f32_u32(a.q[3])}};
      return r;
  }

#else
  #define JTECH_SIMD16_BACKEND "scalar"
  typedef struct JTECH_ALIGN64 { float f[16]; } v16f;
  typedef struct JTECH_ALIGN64 { uint32_t u[16]; } v16i;
  typedef uint16_t v16mask;
  typedef uint16_t v16cond;

  static inline v16f v16f_zero(void) { v16f r = {{0}}; return r; }
  static inline v16f v16f_set1(float x) { v16f r; for (int i=0;i<16;++i) r.f[i]=x; return r; }
  static inline v16f v16f_loadu(const float *p) { v16f r; memcpy(r.f, p, sizeof(r.f)); return r; }
  static inline void v16f_storeu(float *p, v16f a) { memcpy(p, a.f, sizeof(a.f)); }
  static inline v16f v16f_add(v16f a, v16f b) { v16f r; for(int i=0;i<16;++i) r.f[i]=a.f[i]+b.f[i]; return r; }
  static inline v16f v16f_sub(v16f a, v16f b) { v16f r; for(int i=0;i<16;++i) r.f[i]=a.f[i]-b.f[i]; return r; }
  static inline v16f v16f_mul(v16f a, v16f b) { v16f r; for(int i=0;i<16;++i) r.f[i]=a.f[i]*b.f[i]; return r; }
  static inline v16f v16f_fmadd(v16f a, v16f b, v16f c) { v16f r; for(int i=0;i<16;++i) r.f[i]=a.f[i]*b.f[i]+c.f[i]; return r; }
  static inline v16f v16f_min(v16f a, v16f b) { v16f r; for(int i=0;i<16;++i) r.f[i]=(a.f[i]<b.f[i])?a.f[i]:b.f[i]; return r; }
  static inline v16f v16f_max(v16f a, v16f b) { v16f r; for(int i=0;i<16;++i) r.f[i]=(a.f[i]>b.f[i])?a.f[i]:b.f[i]; return r; }
  static inline v16cond v16f_cmp_lt_cond(v16f a, v16f b) {
      v16cond m = 0; for(int i=0;i<16;++i) if(a.f[i]<b.f[i]) m |= (uint16_t)(1U<<i); return m;
  }
  static inline v16cond v16f_cmp_eq_cond(v16f a, v16f b) {
      v16cond m = 0; for(int i=0;i<16;++i) if(a.f[i]==b.f[i]) m |= (uint16_t)(1U<<i); return m;
  }
  static inline v16mask v16_cond_to_mask(v16cond c) { return c; }
  static inline v16mask v16f_cmp_lt_mask(v16f a, v16f b) { return v16f_cmp_lt_cond(a, b); }
  static inline v16mask v16f_cmp_eq_mask(v16f a, v16f b) { return v16f_cmp_eq_cond(a, b); }
  static inline v16f v16f_select(v16cond c, v16f if_t, v16f if_f) {
      v16f r; for(int i=0;i<16;++i) r.f[i]=((c>>i)&1U)?if_t.f[i]:if_f.f[i]; return r;
  }
  static inline v16f v16f_mask_mov(v16f src, v16mask m, v16f a) { return v16f_select(m, a, src); }

  static inline v16i v16i_zero(void) { v16i r = {{0}}; return r; }
  static inline v16i v16i_set1(uint32_t x) { v16i r; for(int i=0;i<16;++i) r.u[i]=x; return r; }
  static inline v16i v16i_loadu(const uint32_t *p) { v16i r; memcpy(r.u, p, sizeof(r.u)); return r; }
  static inline void v16i_storeu(uint32_t *p, v16i a) { memcpy(p, a.u, sizeof(a.u)); }
  static inline v16i v16i_maskz_set1(v16mask m, uint32_t x) {
      v16i r; for(int i=0;i<16;++i) r.u[i]=((m>>i)&1U)?x:0U; return r;
  }
  static inline v16i v16i_add(v16i a, v16i b) { v16i r; for(int i=0;i<16;++i) r.u[i]=a.u[i]+b.u[i]; return r; }
  static inline v16i v16i_and(v16i a, v16i b) { v16i r; for(int i=0;i<16;++i) r.u[i]=a.u[i]&b.u[i]; return r; }
  static inline v16i v16i_or(v16i a, v16i b)  { v16i r; for(int i=0;i<16;++i) r.u[i]=a.u[i]|b.u[i]; return r; }
  static inline v16i v16i_xor(v16i a, v16i b) { v16i r; for(int i=0;i<16;++i) r.u[i]=a.u[i]^b.u[i]; return r; }
  static inline v16i v16i_xor3(v16i a, v16i b, v16i c) { v16i r; for(int i=0;i<16;++i) r.u[i]=a.u[i]^b.u[i]^c.u[i]; return r; }
  static inline v16i v16i_ch(v16i e, v16i f, v16i g) { v16i r; for(int i=0;i<16;++i) r.u[i]=(e.u[i]&f.u[i])|((~e.u[i])&g.u[i]); return r; }
  static inline v16i v16i_maj(v16i a, v16i b, v16i c) { v16i r; for(int i=0;i<16;++i) r.u[i]=(a.u[i]&b.u[i])^(a.u[i]&c.u[i])^(b.u[i]&c.u[i]); return r; }
  static inline v16i v16i_slli(v16i a, int n) { v16i r; for(int i=0;i<16;++i) r.u[i]=a.u[i]<<n; return r; }
  static inline v16i v16i_srli(v16i a, int n) { v16i r; for(int i=0;i<16;++i) r.u[i]=a.u[i]>>n; return r; }
  static inline v16i v16f_as_i(v16f a) { v16i r; memcpy(&r, &a, sizeof(r)); return r; }
  static inline v16f v16i_as_f(v16i a) { v16f r; memcpy(&r, &a, sizeof(r)); return r; }
#endif

static inline v16i v16i_rotr(v16i x, int n) {
    return v16i_or(v16i_srli(x, n), v16i_slli(x, 32 - n));
}

#endif /* JTECH_SIMD16_HAL_H */
