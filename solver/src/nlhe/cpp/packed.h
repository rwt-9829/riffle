// Scaled IEEE binary16 regrets/sums and normalized uint16 policies. All
// update arithmetic is float32; probability decoding preserves both
// roundings used by the tested two-pass decoder. No fast-math is required.
// Update scales bound t times the largest possible instantaneous regret or
// own reach, so the hot kernel needs neither a max-reduction nor a repack pass.
// Import/accumulate paths use per-table scales and the ordinary float kernel.
#pragma once
#include "simd.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
namespace nlhe {
NLHE_X86_TARGET("avx2,f16c,fma") inline uint16_t pack_one(float x) { return _cvtss_sh(x, 0); }
NLHE_X86_TARGET("avx2,f16c,fma") inline void unpack_rows(const uint16_t* src, float* dst, int n, float scale) {
  int i = 0;
  const __m256 sc = _mm256_set1_ps(scale);
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_ps(dst + i, _mm256_mul_ps(sc, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)))));
  for (; i < n; ++i) dst[i] = _cvtsh_ss(src[i]) * scale;
}
NLHE_X86_TARGET("avx2,f16c,fma") inline void pack_rows(const float* src, uint16_t* dst, int n, float inv) {
  int i = 0;
  const __m256 sc = _mm256_set1_ps(inv);
  for (; i + 8 <= n; i += 8)
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm256_cvtps_ph(_mm256_mul_ps(sc, _mm256_loadu_ps(src + i)), 0));
  for (; i < n; ++i) dst[i] = pack_one(src[i] * inv);
}
NLHE_X86_TARGET("avx2,f16c,fma") inline float packed_scale(const float* src, int n) {
  float m = 0;
#pragma omp simd reduction(max:m)
  for (int i = 0; i < n; ++i) m = std::max(m, std::fabs(src[i]));
  // Keep the reciprocal finite without erasing uniformly tiny root ranges.
  return std::max(m / 32752.0f, std::numeric_limits<float>::min());
}
NLHE_X86_TARGET("avx2,f16c,fma") inline uint16_t pack_probability(float x) { return static_cast<uint16_t>(std::lrint(x * 65535.0f)); }
NLHE_X86_TARGET("avx2,f16c,fma") inline __m128i pack_prob8(__m256 x) {
  const __m256i i = _mm256_cvtps_epi32(_mm256_mul_ps(x, _mm256_set1_ps(65535.0f)));
  return _mm_packus_epi32(_mm256_castsi256_si128(i), _mm256_extracti128_si256(i, 1));
}
NLHE_X86_TARGET("avx2,f16c,fma") inline void pack_probabilities(const float* src, uint16_t* dst, int n) {
  int i = 0;
  for (; i + 8 <= n; i += 8) _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), pack_prob8(_mm256_loadu_ps(src + i)));
  for (; i < n; ++i) dst[i] = pack_probability(src[i]);
}
NLHE_X86_TARGET("avx2,f16c,fma") inline void unpack_probabilities(const uint16_t* src, float* dst, int n) {
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256i x = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)));
    _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_cvtepi32_ps(x), _mm256_set1_ps(1.0f / 65535.0f)));
  }
  for (; i < n; ++i) dst[i] = src[i] * (1.0f / 65535.0f);
}
template <int A>
NLHE_X86_TARGET("avx2,f16c,fma") void unpack_policy(const uint16_t* p, float* sigma, int n) {
  int h = 0;
  for (; h + 8 <= n; h += 8) {
    __m256 x[A], total = _mm256_setzero_ps();
    for (int a = 0; a < A; ++a) {
      x[a] = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + a * n + h))));
      x[a] = _mm256_mul_ps(x[a], _mm256_set1_ps(1.0f / 65535.0f));
      total = _mm256_add_ps(total, x[a]);
    }
    const __m256 inv = _mm256_div_ps(_mm256_set1_ps(1.0f), total);
    for (int a = 0; a < A; ++a) _mm256_storeu_ps(sigma + a * n + h, _mm256_mul_ps(x[a], inv));
  }
  for (; h < n; ++h) {
    float total = 0, x[A];
    for (int a = 0; a < A; ++a) { x[a] = p[a * n + h] * (1.0f / 65535.0f); total += x[a]; }
    for (int a = 0; a < A; ++a) sigma[a * n + h] = x[a] * (1.0f / total);
  }
}
// Decode a fixed opponent policy directly into its child reaches. Preserve
// both probability roundings, but avoid materializing the policy scratch.
template <int A>
NLHE_X86_TARGET("avx2,f16c,fma") void packed_reaches(
    const uint16_t* p, const float* reach, float* const* child, float* maxima, int n) {
  __m256 mx[A];
  for (int a = 0; a < A; ++a) mx[a] = _mm256_setzero_ps();
  int h = 0;
  for (; h + 8 <= n; h += 8) {
    __m256 x[A], total = _mm256_setzero_ps();
    for (int a = 0; a < A; ++a) {
      x[a] = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + a * n + h))));
      x[a] = _mm256_mul_ps(x[a], _mm256_set1_ps(1.0f / 65535.0f));
      total = _mm256_add_ps(total, x[a]);
    }
    const __m256 inv = _mm256_div_ps(_mm256_set1_ps(1.0f), total);
    const __m256 r = _mm256_loadu_ps(reach + h);
    for (int a = 0; a < A; ++a) {
      const __m256 v = _mm256_mul_ps(r, _mm256_mul_ps(x[a], inv));
      _mm256_storeu_ps(child[a] + h, v);
      mx[a] = _mm256_max_ps(mx[a], v);
    }
  }
  for (int a = 0; a < A; ++a) {
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, mx[a]);
    maxima[a] = *std::max_element(lanes, lanes + 8);
  }
  for (; h < n; ++h) {
    float total = 0, x[A];
    for (int a = 0; a < A; ++a) { x[a] = p[a * n + h] * (1.0f / 65535.0f); total += x[a]; }
    for (int a = 0; a < A; ++a) {
      const float v = reach[h] * (x[a] * (1.0f / total));
      child[a][h] = v;
      maxima[a] = std::max(maxima[a], v);
    }
  }
}

template <int A, bool Sum = true>
NLHE_X86_TARGET("avx2,f16c,fma") void packed_update(uint16_t* R, uint16_t* S, uint16_t* P,
                   const float* sigma, const float* cv, const float* rp, float* out,
                   int n, float dp, float dn, float ds,
                   float old_rscale, float old_sscale, float rscale, float sscale) {
  const __m256 zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f);
  const __m256 rsc = _mm256_set1_ps(old_rscale), ssc = _mm256_set1_ps(old_sscale);
  const __m256 ri = _mm256_set1_ps(1.0f / rscale), si = _mm256_set1_ps(1.0f / sscale);
  const __m256 pos = _mm256_set1_ps(dp), neg = _mm256_set1_ps(dn), disc = _mm256_set1_ps(ds);
  int h = 0;
  for (; h + 8 <= n; h += 8) {
    __m256 value = zero;
    __m256 x[A];
    for (int a = 0; a < A; ++a) {
      const size_t i = static_cast<size_t>(a) * n + h;
      value = _mm256_fmadd_ps(_mm256_loadu_ps(sigma + i), _mm256_loadu_ps(cv + i), value);
    }
    __m256 total = zero, reach = _mm256_loadu_ps(rp + h);
    for (int a = 0; a < A; ++a) {
      const size_t i = static_cast<size_t>(a) * n + h;
      const __m256 old = _mm256_mul_ps(rsc, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(R + i))));
      const __m256 discount = _mm256_blendv_ps(neg, pos, _mm256_cmp_ps(old, zero, _CMP_GT_OQ));
      const __m256 r = _mm256_fmadd_ps(old, discount, _mm256_sub_ps(_mm256_loadu_ps(cv + i), value));
      if constexpr (Sum) {
        const __m256 sm = _mm256_mul_ps(ssc, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(S + i))));
        const __m256 s = _mm256_fmadd_ps(_mm256_loadu_ps(sigma + i), reach, _mm256_mul_ps(sm, disc));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(S + i), _mm256_cvtps_ph(_mm256_mul_ps(s, si), 0));
      }
      _mm_storeu_si128(reinterpret_cast<__m128i*>(R + i), _mm256_cvtps_ph(_mm256_mul_ps(r, ri), 0));
      x[a] = _mm256_max_ps(r, zero);
      total = _mm256_add_ps(total, x[a]);
    }
    const __m256 valid = _mm256_cmp_ps(total, _mm256_set1_ps(std::numeric_limits<float>::min()), _CMP_GE_OQ);  // see kMinTotal in solver.cpp
    const __m256 inv = _mm256_and_ps(valid, _mm256_div_ps(one, _mm256_blendv_ps(one, total, valid)));
    const __m256 base = _mm256_andnot_ps(valid, _mm256_set1_ps(1.0f / A));
    for (int a = 0; a < A; ++a) {
      const size_t i = static_cast<size_t>(a) * n + h;
      if (P) _mm_storeu_si128(reinterpret_cast<__m128i*>(P + i), pack_prob8(_mm256_fmadd_ps(x[a], inv, base)));
    }
    _mm256_storeu_ps(out + h, value);
  }
  for (; h < n; ++h) {
    float value = 0, x[A], total = 0;
    for (int a = 0; a < A; ++a) value += sigma[a * n + h] * cv[a * n + h];
    for (int a = 0; a < A; ++a) {
      const int i = a * n + h;
      const float old = _cvtsh_ss(R[i]) * old_rscale;
      const float r = old * (old > 0 ? dp : dn) + (cv[i] - value);
      if constexpr (Sum) {
        const float s = _cvtsh_ss(S[i]) * old_sscale * ds + sigma[i] * rp[h];
        S[i] = pack_one(s / sscale);
      }
      R[i] = pack_one(r / rscale);
      x[a] = std::max(r, 0.0f); total += x[a];
    }
    const bool pos = total >= std::numeric_limits<float>::min();  // see kMinTotal in solver.cpp
    const float inv = pos ? 1.0f / total : 0.0f;
    if (P) for (int a = 0; a < A; ++a) P[a * n + h] = pack_probability(x[a] * inv + (pos ? 0.0f : 1.0f / A));
    out[h] = value;
  }
}
}
