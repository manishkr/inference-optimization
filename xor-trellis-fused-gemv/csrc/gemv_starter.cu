#include "common.cuh"
namespace {
template <int B> __global__ void __launch_bounds__(256) k_starter(Args a) {
  __shared__ float pal[16];
  if (threadIdx.x < 16)
    pal[threadIdx.x] = c_pal[threadIdx.x];
  __syncthreads();
  int lane = threadIdx.x & 31, n = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (n >= a.N)
    return;
  int G = a.K >> 5, r = n & 15;
  const uint32_t *strip = a.pw + (size_t)(n >> 4) * (a.K >> 4) * 16;
  float acc[B];
#pragma unroll
  for (int b = 0; b < B; ++b)
    acc[b] = 0.f;
#pragma unroll 1
  for (int k = lane; k < a.K; k += 32) {
    const uint32_t *tile = strip + (k >> 4) * 16;
    uint32_t lo = tile[r], hi = tile[(r - 1) & 15];
    uint32_t s = __funnelshift_r(lo, hi, 30 - 2 * (k & 15)) & 0xFFFF;
    uint32_t h = s >> 2;
    uint32_t p = par(h & 0x1089) | par(h & 0x2112) << 1;
    uint32_t q = par(h & 0x0A24) | par(h & 0x2441) << 1;
    float w =
        pal[p * 4 + ((s & 3) ^ q)] * ue5m3(a.sc[(size_t)n * G + (k >> 5)]);
#pragma unroll
    for (int b = 0; b < B; ++b)
      acc[b] = fmaf(bf2f(a.x[(size_t)b * a.K + k]), w, acc[b]);
  }
#pragma unroll
  for (int b = 0; b < B; ++b) {
    float v = acc[b];
    for (int o = 16; o; o >>= 1)
      v += __shfl_xor_sync(0xffffffff, v, o);
    if (lane == 0)
      a.y[(size_t)b * a.N + n] = f2bf(v);
  }
}

} // namespace
void starter(Args a, int batch, int parts, cudaStream_t stream) {
  dim3 grid(a.N / 8, parts);
  switch (batch) {
  case 1:
    k_starter<1><<<grid, 256, 0, stream>>>(a);
    break;
  case 2:
    k_starter<2><<<grid, 256, 0, stream>>>(a);
    break;
  case 3:
    k_starter<3><<<grid, 256, 0, stream>>>(a);
    break;
  case 4:
    k_starter<4><<<grid, 256, 0, stream>>>(a);
    break;
  }
}
