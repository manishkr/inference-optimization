#include "common.cuh"
namespace {
constexpr int KC = 1024; // x chunk staged in shared memory (FP32)

template <int B> __global__ void __launch_bounds__(256) k_core(Args a) {
  __shared__ __align__(16) float xs[B][KC];
  __shared__ float2 lut2[256];
  __shared__ float red[8][16][B];
  int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, r = lane & 15,
      jj = lane >> 4;
  lut2[tid] =
      make_float2(c_pal[tid >> 4], c_pal[tid & 15]); // byte = (idx_hi, idx_lo)
  int groups = a.K / 32;
  int first = groups * blockIdx.y / gridDim.y;
  int last = groups * (blockIdx.y + 1) / gridDim.y;
  int strip = blockIdx.x, n = strip * 16 + r, G = a.K >> 5;
  const uint32_t *sp = a.pw + (size_t)strip * (a.K >> 4) * 16;
  const uint8_t *srow = a.sc + (size_t)n * G;
  int src =
      ((r + 15) & 15) | (jj << 4); // lane holding word r-1 of the same tile
  float acc[B];
#pragma unroll
  for (int b = 0; b < B; ++b)
    acc[b] = 0.f;
  // One-step prefetch: warp w visits groups w, w+8, ... (KC/32 is a multiple of
  // 8), so the next word and scale byte are loaded while the current group is
  // decoded.
  uint32_t lo_n = first + w < last ? sp[(size_t)(2 * (first + w) + jj) * 16 + r]
                                   : 0u,
           sc_n = first + w < last ? srow[first + w] : 0u;
#pragma unroll 1
  for (int k0 = first * 32; k0 < last * 32; k0 += KC) {
    int kc = min(KC, last * 32 - k0);
    __syncthreads();
#pragma unroll
    for (int b = 0; b < B;
         ++b) // 4 columns per thread step (K % 32 == 0, so kc % 4 == 0)
      for (int c = 4 * tid; c < kc; c += 1024) {
        uint2 u =
            *reinterpret_cast<const uint2 *>(a.x + (size_t)b * a.K + k0 + c);
        *reinterpret_cast<float4 *>(&xs[b][c]) =
            make_float4(bf2f(u.x & 0xFFFF), bf2f(u.x >> 16), bf2f(u.y & 0xFFFF),
                        bf2f(u.y >> 16));
      }
    __syncthreads();
#pragma unroll 1
    for (int gl = w; gl < (kc >> 5); gl += 8) {
      int g = (k0 >> 5) + gl, c0 = gl * 32 + jj * 16;
      uint32_t lo = lo_n, scb = sc_n;
      if (g + 8 < last) {
        lo_n = sp[(size_t)(2 * (g + 8) + jj) * 16 + r];
        sc_n = srow[g + 8];
      }
      uint32_t hi = __shfl_sync(0xffffffff, lo, src);
      float s = ue5m3(scb);
      float part[B];
#pragma unroll
      for (int b = 0; b < B; ++b)
        part[b] = 0.f;
      {
        // Bit-sliced parities: F(k) = low 32 bits of (V >> k). Bit (30-2c) of P
        // is p0 of column c and bit (31-2c) is p1 (mask 0x2112 = 0x1089 << 1);
        // Q holds q0 at even and q1 at odd bit positions.
        uint32_t f1 = __funnelshift_r(lo, hi, 1),
                 f2 = __funnelshift_r(lo, hi, 2),
                 f4 = __funnelshift_r(lo, hi, 4);
        uint32_t f5 = __funnelshift_r(lo, hi, 5),
                 f7 = __funnelshift_r(lo, hi, 7),
                 f9 = __funnelshift_r(lo, hi, 9);
        uint32_t f11 = __funnelshift_r(lo, hi, 11),
                 f13 = __funnelshift_r(lo, hi, 13),
                 f14 = __funnelshift_r(lo, hi, 14);
        uint32_t P = f2 ^ f5 ^ f9 ^ f14;
        uint32_t U2 = f4 ^ f7 ^ f11 ^ f13, U3 = f1 ^ f7 ^ f11 ^ f14;
        uint32_t J = lo ^ ((U2 & 0x55555555u) | (U3 & 0xAAAAAAAAu)); // slot ^ q
        uint32_t E = (P & 0xCCCCCCCCu) |
                     ((J >> 2) & 0x33333333u); // nibble 7-c/2: 4p+j, even c
        uint32_t O = ((P << 2) & 0xCCCCCCCCu) | (J & 0x33333333u); // odd c
#pragma unroll
        for (int bt = 3; bt >= 0; --bt) { // byte bt: columns 12-4bt .. 15-4bt
          int c = 12 - 4 * bt;
          float2 e = lut2[(E >> (8 * bt)) & 0xFF],
                 o = lut2[(O >> (8 * bt)) & 0xFF]; // (c, c+2), (c+1, c+3)
#pragma unroll
          for (int b = 0; b < B; ++b) {
            float4 xv = *reinterpret_cast<const float4 *>(&xs[b][c0 + c]);
            part[b] = fmaf(xv.x, e.x, part[b]);
            part[b] = fmaf(xv.y, o.x, part[b]);
            part[b] = fmaf(xv.z, e.y, part[b]);
            part[b] = fmaf(xv.w, o.y, part[b]);
          }
        }
      }
#pragma unroll
      for (int b = 0; b < B; ++b)
        acc[b] = fmaf(s, part[b], acc[b]);
    }
  }
#pragma unroll
  for (int b = 0; b < B; ++b)
    acc[b] += __shfl_xor_sync(0xffffffff, acc[b], 16);
  if (jj == 0)
#pragma unroll
    for (int b = 0; b < B; ++b)
      red[w][r][b] = acc[b];
  __syncthreads();
  if (tid < 16 * B) {
    int rr = tid & 15, b = tid >> 4;
    float v = 0.f;
    for (int ww = 0; ww < 8; ++ww)
      v += red[ww][rr][b];
    store(a, b, strip * 16 + rr, v);
  }
}

} // namespace
void portable(Args a, int batch, int parts, cudaStream_t stream) {
  dim3 grid(a.N / 16, parts);
  switch (batch) {
  case 1:
    k_core<1><<<grid, 256, 0, stream>>>(a);
    break;
  case 2:
    k_core<2><<<grid, 256, 0, stream>>>(a);
    break;
  case 3:
    k_core<3><<<grid, 256, 0, stream>>>(a);
    break;
  case 4:
    k_core<4><<<grid, 256, 0, stream>>>(a);
    break;
  }
}
