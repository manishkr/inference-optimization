#pragma once
#include "backends.h"
#include <cuda_bf16.h>
static __constant__ float c_pal[16] = {-6, -1.5f, 0, 2, -4, -1, 0.5f, 3,
                                       -3, -0.5f, 1, 4, -2, 0,  1.5f, 6};
__device__ __forceinline__ float ue5m3(uint32_t c) {
  return __uint_as_float(c << 20) * 0x1p112f;
} // exact, subnormals included
__device__ __forceinline__ float bf2f(uint16_t u) {
  return __uint_as_float((uint32_t)u << 16);
}
__device__ __forceinline__ uint16_t f2bf(float f) {
  __nv_bfloat16 b = __float2bfloat16_rn(f);
  uint16_t u;
  memcpy(&u, &b, 2);
  return u;
}
__device__ __forceinline__ uint32_t par(uint32_t v) { return __popc(v) & 1; }

__device__ inline void store(Args a, int b, int n, float v) {
  if (a.partial)
    a.partial[(blockIdx.y * a.B + b) * a.N + n] = v;
  else
    a.y[b * a.N + n] = f2bf(v);
}
