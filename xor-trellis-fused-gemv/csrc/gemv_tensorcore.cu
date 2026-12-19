#include "common.cuh"
namespace {
// Tensor cores. One CTA per strip, warp w takes groups w, w+8, ... A warp
// step is one 16x32 group (two tiles): lane (g = lane>>2, q = lane&3) decodes
// tile row R = g + 8*(q&1) of tile q>>1 (16 weights) with the bit-sliced decode
// and exchanges half of them with lane q^1 so it holds rows g and g+8, and
// feeds two k16 MMAs whose k order is a permutation of the group's columns (x
// is permuted the same way).
__device__ __forceinline__ void mma_k16(float *d, const uint32_t *A,
                                        uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ uint32_t
xpair(uint32_t u0, uint32_t u1,
      uint32_t sel) { // two activations for one operand register
  uint32_t v = __byte_perm(u0, u1, sel);
  return v;
}

// REP = 1: one 256-entry table (random bytes give 3-4-way bank conflicts); REP
// = 16: entry e, copy l at word 16e + l, read with l = lane & 15, so a warp's
// 32 lookups hit at most 2 words per bank.
template <int B, int REP> __global__ void __launch_bounds__(256) k_mma(Args a) {
  __shared__ uint32_t
      lut[256 * REP]; // byte (idx_hi, idx_lo) -> two payloads, BF16 (sm_80+)
  __shared__ float red[8][16][8];
  int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2,
      q = lane & 3, h = q & 1, t = q >> 1;
  for (int i = tid; i < 256 * REP; i += 256) {
    int e = i / REP;
    float v0 = c_pal[e >> 4], v1 = c_pal[e & 15];
    __nv_bfloat162 pr = __floats2bfloat162_rn(v0, v1);
    memcpy(&lut[i], &pr, 4);
  }
  const uint32_t *lt = lut + (REP == 1 ? 0 : (lane & (REP - 1)));
  __syncthreads();
  int groups = a.K / 32;
  int first = groups * blockIdx.y / gridDim.y;
  int last = groups * (blockIdx.y + 1) / gridDim.y;
  int strip = blockIdx.x, G = a.K >> 5, R = g + 8 * h;
  int src = g ? lane - 4
              : 28 + (q ^ 1); // lane holding row R-1 (mod 16) of the same tile
  const uint32_t *sp = a.pw + (size_t)strip * (a.K >> 4) * 16;
  const uint8_t *s0p = a.sc + (size_t)(strip * 16 + g) * G;
  const uint8_t *s1p = s0p + (size_t)8 * G;
  const uint16_t *xr = a.x + (size_t)min(g, B - 1) * a.K;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  uint32_t lo_n = first + w < last ? sp[(size_t)(2 * (first + w) + t) * 16 + R]
                                   : 0u; // one-step prefetch, as in k_core
  uint32_t s0_n = first + w < last ? s0p[first + w] : 0u,
           s1_n = first + w < last ? s1p[first + w] : 0u;
#pragma unroll 1
  for (int grp = first + w; grp < last; grp += 8) {
    uint32_t lo = lo_n, s0b = s0_n, s1b = s1_n;
    if (grp + 8 < last) {
      lo_n = sp[(size_t)(2 * (grp + 8) + t) * 16 + R];
      s0_n = s0p[grp + 8];
      s1_n = s1p[grp + 8];
    }
    uint32_t hi = __shfl_sync(0xffffffff, lo, src);
    uint32_t f1 = __funnelshift_r(lo, hi, 1), f2 = __funnelshift_r(lo, hi, 2),
             f4 = __funnelshift_r(lo, hi, 4);
    uint32_t f5 = __funnelshift_r(lo, hi, 5), f7 = __funnelshift_r(lo, hi, 7),
             f9 = __funnelshift_r(lo, hi, 9);
    uint32_t f11 = __funnelshift_r(lo, hi, 11),
             f13 = __funnelshift_r(lo, hi, 13),
             f14 = __funnelshift_r(lo, hi, 14);
    uint32_t P = f2 ^ f5 ^ f9 ^ f14;
    uint32_t J = lo ^ (((f4 ^ f7 ^ f11 ^ f13) & 0x55555555u) |
                       ((f1 ^ f7 ^ f11 ^ f14) & 0xAAAAAAAAu));
    uint32_t E = (P & 0xCCCCCCCCu) | ((J >> 2) & 0x33333333u);
    uint32_t O = ((P << 2) & 0xCCCCCCCCu) | (J & 0x33333333u);
    float s0 = ue5m3(s0b), s1 = ue5m3(s1b);
    float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      // Own columns 8i+4h .. 8i+4h+3 are byte 3-2i-h of E (c, c+2) and O (c+1,
      // c+3); the partner's are byte 3-2i-(1-h).
      int sh_own = 8 * (3 - 2 * i - h), sh_oth = 8 * (2 - 2 * i + h);
      uint32_t ownE = lt[((E >> sh_own) & 0xFF) * REP],
               ownO = lt[((O >> sh_own) & 0xFF) * REP];
      uint32_t rcvE =
          __shfl_xor_sync(0xffffffff, lt[((E >> sh_oth) & 0xFF) * REP], 1);
      uint32_t rcvO =
          __shfl_xor_sync(0xffffffff, lt[((O >> sh_oth) & 0xFF) * REP], 1);
      uint32_t A[4] = {h ? rcvE : ownE, h ? ownE : rcvE, h ? rcvO : ownO,
                       h ? ownO : rcvO};
      uint2 xv = *reinterpret_cast<const uint2 *>(xr + grp * 32 + 16 * t +
                                                  8 * i + 4 * h);
      if (g >= B)
        xv = make_uint2(0, 0);
      mma_k16(d, A, xpair(xv.x, xv.y, 0x5410), xpair(xv.x, xv.y, 0x7632));
    }
    acc[0] = fmaf(s0, d[0], acc[0]);
    acc[1] = fmaf(s0, d[1], acc[1]);
    acc[2] = fmaf(s1, d[2], acc[2]);
    acc[3] = fmaf(s1, d[3], acc[3]);
  }
  red[w][g][2 * q] = acc[0];
  red[w][g][2 * q + 1] = acc[1];
  red[w][g + 8][2 * q] = acc[2];
  red[w][g + 8][2 * q + 1] = acc[3];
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
void fast(Args a, int batch, int parts, cudaStream_t stream) {
  dim3 grid(a.N / 16, parts);
  switch (batch) {
  case 1:
    k_mma<1, 16><<<grid, 256, 0, stream>>>(a);
    break;
  case 2:
    k_mma<2, 16><<<grid, 256, 0, stream>>>(a);
    break;
  case 3:
    k_mma<3, 16><<<grid, 256, 0, stream>>>(a);
    break;
  case 4:
    k_mma<4, 16><<<grid, 256, 0, stream>>>(a);
    break;
  }
}
