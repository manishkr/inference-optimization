#include "common.cuh"

namespace fa {
namespace {
// One lane owns eight adjacent channels. Convert each vector once when
// staging it, so all queries in the block share the expanded keys and values.
struct Vec {
  float4 lo, hi;
};
__device__ inline Vec expand(uint4 v) {
  return {{__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16),
           __uint_as_float(v.y & 0xffff0000u)},
          {__uint_as_float(v.z << 16), __uint_as_float(v.z & 0xffff0000u), __uint_as_float(v.w << 16),
           __uint_as_float(v.w & 0xffff0000u)}};
}

__device__ inline float dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

__device__ inline void axpy(float4& a, float w, float4 v) {
  a.x += w * v.x;
  a.y += w * v.y;
  a.z += w * v.z;
  a.w += w * v.w;
}

__device__ inline void scale(float4& a, float w) {
  a.x *= w;
  a.y *= w;
  a.z *= w;
  a.w *= w;
}

__device__ inline unsigned pack(float a, float b) {
  return __bfloat16_as_ushort(from_f(a)) | (unsigned(__bfloat16_as_ushort(from_f(b))) << 16);
}

template <int Warps, int Rows, int Tokens>
__global__ void __launch_bounds__(Warps * 32) attend(Params p) {
  // Store the two halves separately to keep each float4 warp load conflict-free.
  __shared__ float4 tile[4][Tokens][32];
  const Shape s = p.shape;
  const Part pt = p.part;
  const TileRows tr = tile_rows(s, pt, blockIdx.y);
  const int z = blockIdx.z, b = z / s.Hkv, kv = z % s.Hkv, G = G_of(s);
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int first = warp * Rows;
  const int part = blockIdx.x, begin = part * pt.part_len, end = min(begin + pt.part_len, s.P);
  const int suffix = part == pt.nparts - 1 ? (tr.lr0 + tr.nrows - 1) / G + 1 : 0;
  const size_t prefix_base = size_t(z) * s.P * 32;
  const size_t branch_base = ((size_t(b) * s.R + tr.r) * s.Hkv + kv) * s.S * 32;
  Vec q[Rows], acc[Rows] = {};
  float m[Rows], l[Rows] = {};
  int t[Rows];
#pragma unroll
  for (int i = 0; i < Rows; ++i) {
    int row = tr.lr0 + first + i;
    t[i] = row / G;
    m[i] = -INFINITY;
    q[i] = first + i < tr.nrows
               ? expand(static_cast<const uint4*>(p.q)[q_row(s, b, tr.r, kv, row) / 8 + lane])
               : Vec{};
  }
  const int npre = (end - begin + Tokens - 1) / Tokens;
#pragma unroll 1
  for (int it = 0; it < npre + (suffix + Tokens - 1) / Tokens; ++it) {
    const bool priv = it >= npre;
    const int pos = priv ? (it - npre) * Tokens : begin + it * Tokens;
    const int limit = priv ? suffix : end;
    const size_t base = priv ? branch_base : prefix_base;
    const uint4* k = static_cast<const uint4*>(priv ? p.bk : p.sk);
    const uint4* v = static_cast<const uint4*>(priv ? p.bv : p.sv);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Tokens; j += Warps) {
      int u = j + warp;
      size_t idx = base + size_t(pos + u) * 32 + lane;
      Vec key = pos + u < limit ? expand(k[idx]) : Vec{};
      Vec val = pos + u < limit ? expand(v[idx]) : Vec{};
      tile[0][u][lane] = key.lo;
      tile[1][u][lane] = key.hi;
      tile[2][u][lane] = val.lo;
      tile[3][u][lane] = val.hi;
    }
    __syncthreads();
    if (first >= tr.nrows) continue;
    // Reduce groups of eight dot products in parallel across each warp.
#pragma unroll 1
    for (int start = 0; start < Tokens; start += 8) {
      float scores[Rows][8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float4 kl = tile[0][start + j][lane], kh = tile[1][start + j][lane];
#pragma unroll
        for (int i = 0; i < Rows; ++i) scores[i][j] = dot(q[i].lo, kl) + dot(q[i].hi, kh);
      }
#pragma unroll
      for (int i = 0; i < Rows; ++i) {
        // At step k lanes differing in bit k keep opposite halves of the
        // token list and exchange the other halves. Lane j ends with token j%8.
#pragma unroll
        for (int d = 4; d; d >>= 1) {
#pragma unroll
          for (int j = 0; j < d; ++j) {
            float a = scores[i][j], bval = scores[i][j + d];
            float other = __shfl_xor_sync(0xffffffff, (lane & d) ? a : bval, d);
            scores[i][j] = ((lane & d) ? bval : a) + other;
          }
        }
        float x = scores[i][0];
        x += __shfl_xor_sync(0xffffffff, x, 8);
        x += __shfl_xor_sync(0xffffffff, x, 16);
        const int token = pos + start + (lane & 7);
        x = token < limit && (!priv || token <= t[i]) ? x * SCALE : -INFINITY;
        float mx = fmaxf(m[i], x);
#pragma unroll
        for (int d = 4; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, d));
        float correction = __expf(m[i] - mx);
        float w = __expf(x - mx);
        float sum = w;
#pragma unroll
        for (int d = 4; d; d >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, d);
        l[i] = l[i] * correction + sum;
        m[i] = mx;
        scale(acc[i].lo, correction);
        scale(acc[i].hi, correction);
        scores[i][0] = w;
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float4 vl = tile[2][start + j][lane], vh = tile[3][start + j][lane];
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
          float w = __shfl_sync(0xffffffff, scores[i][0], j);
          axpy(acc[i].lo, w, vl);
          axpy(acc[i].hi, w, vh);
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < Rows; ++i) {
    if (first + i >= tr.nrows) continue;
    const int row = tr.lr0 + first + i;
    float4 a = acc[i].lo, v = acc[i].hi;
    if (pt.nparts == 1) {
      scale(a, 1.f / l[i]);
      scale(v, 1.f / l[i]);
      static_cast<uint4*>(p.out)[q_row(s, b, tr.r, kv, row) / 8 + lane] =
          make_uint4(pack(a.x, a.y), pack(a.z, a.w), pack(v.x, v.y), pack(v.z, v.w));
    } else {
      size_t idx = (size_t(z) * pt.nparts + part) * pt.rows_pad + size_t(tr.r) * pt.tpb * pt.TR + row;
      auto dst = reinterpret_cast<float4*>(p.numerator + idx * D + lane * 8);
      dst[0] = a;
      dst[1] = v;
      if (!lane) {
        p.maximum[idx] = m[i];
        p.denominator[idx] = l[i];
      }
    }
  }
}
}  // namespace

void portable(const Params& p, int warps, int tokens, cudaStream_t stream) {
  dim3 grid(p.part.nparts, p.shape.R * p.part.tpb, p.shape.B * p.shape.Hkv);
  if (warps == 4) {
    if (p.part.TR == 4)
      attend<4, 1, 8><<<grid, 128, 0, stream>>>(p);
    else
      attend<4, 2, 8><<<grid, 128, 0, stream>>>(p);
  } else if (tokens == 16)
    attend<8, 2, 16><<<grid, 256, 0, stream>>>(p);
  else
    attend<8, 2, 8><<<grid, 256, 0, stream>>>(p);
}
}  // namespace fa
