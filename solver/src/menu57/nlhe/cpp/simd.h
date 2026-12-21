#pragma once
#if defined(__aarch64__) || defined(__arm64__)
#define SIMDE_ENABLE_NATIVE_ALIASES
#include <simde/x86/avx2.h>
#include <simde/x86/f16c.h>
#include <simde/x86/fma.h>
#define NLHE_X86_TARGET(features)
inline uint16_t _cvtss_sh(float x, int) { return simde_float16_as_uint16(simde_float16_from_float32(x)); }
inline float _cvtsh_ss(uint16_t x) { return simde_float16_to_float32(simde_uint16_as_float16(x)); }
#else
#include <immintrin.h>
#define NLHE_X86_TARGET(features) __attribute__((target(features)))
#endif
