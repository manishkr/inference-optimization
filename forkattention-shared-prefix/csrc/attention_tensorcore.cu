#include "common.cuh"
#include <c10/cuda/CUDAException.h>

namespace fa {
namespace {
#if __CUDA_ARCH__ >= 800
__device__ inline uint32_t pack2(float lo, float hi) {
  return __bfloat16_as_ushort(from_f(lo)) | (uint32_t(__bfloat16_as_ushort(from_f(hi))) << 16);
}
__device__ inline uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ inline void ldsm_x4(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}
__device__ inline void ldsm_x4_t(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}
// c[4] += A(16x16, a[4]) * B(16x8, b[2]), FP32 accumulation
__device__ inline void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ inline void cp_async16(void* s, const void* g, bool valid) {
  int n = valid ? 16 : 0;  // zero-fill when the token is out of range
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(s)), "l"(g), "r"(n));
}
__device__ inline void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ inline void cp_async_wait1() { asm volatile("cp.async.wait_group 1;\n" ::); }
__device__ inline void cp_async_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }

#endif

// One-pass register-resident kernel. NW warps x 16 query
// rows; KT-token K/V tiles in shared memory; S, P and O stay in registers.
// The tile walks its partition of the state, then (last partition) the
// suffix of its branch up to its last token, with the causal mask.

template <int NW, int KT, int ASYNC>
constexpr size_t fa_smem() {
  return (size_t)(NW * 16 + (ASYNC ? 4 : 2) * KT) * LD * sizeof(elem);
}

template <int NW, int KT, int ASYNC>
__global__ void __launch_bounds__(NW * 32)
    fa_kernel(const elem* __restrict__ q, const elem* __restrict__ sk, const elem* __restrict__ sv,
              const elem* __restrict__ bk, const elem* __restrict__ bv, elem* __restrict__ out,
              float* __restrict__ Op, float* __restrict__ mp, float* __restrict__ lp, Shape sh,
              Part pt) {
#if __CUDA_ARCH__ >= 800
  constexpr int NT = NW * 32, TR = NW * 16;
  extern __shared__ __align__(128) unsigned char smem[];
  elem* Qs = reinterpret_cast<elem*>(smem);
  elem* KVs = Qs + TR * LD;  // [stage][K|V][KT][LD]
  const int G = G_of(sh);
  const int part = blockIdx.x, y = blockIdx.y, z = blockIdx.z;
  const int b = z / sh.Hkv, kvh = z % sh.Hkv;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int gq = lane >> 2, tq = lane & 3;
  const TileRows tr = tile_rows(sh, pt, y);
  for (int i = threadIdx.x; i < TR * (D / 8); i += NT) {
    int row = i / (D / 8), c = (i % (D / 8)) * 8;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (row < tr.nrows)
      v = *reinterpret_cast<const uint4*>(q + q_row(sh, b, tr.r, kvh, tr.lr0 + row) + c);
    *reinterpret_cast<uint4*>(Qs + row * LD + c) = v;
  }
  const elem* kb = sk + (size_t)z * sh.P * D;
  const elem* vb = sv + (size_t)z * sh.P * D;
  const size_t soff = ((size_t)(b * sh.R + tr.r) * sh.Hkv + kvh) * sh.S * D;
  const int p0 = part * pt.part_len, p1 = min(sh.P, p0 + pt.part_len);
  const bool last = part == pt.nparts - 1;
  const int u_end = last ? (tr.lr0 + tr.nrows - 1) / G + 1 : 0;
  const int nt_pre = (p1 - p0 + KT - 1) / KT, nt_suf = (u_end + KT - 1) / KT, ntiles = nt_pre + nt_suf;
  // rows gq and gq + 8 of this warp: their token index (-1: padding, state only)
  const int rA = warp * 16 + gq, rB = rA + 8;
  const int tA = rA < tr.nrows ? (tr.lr0 + rA) / G : -1;
  const int tB = rB < tr.nrows ? (tr.lr0 + rB) / G : -1;
  auto load_tile = [&](int it, int stage) {
    elem* Ks = KVs + (size_t)stage * 2 * KT * LD;
    elem* Vs = Ks + KT * LD;
    const bool suf = it >= nt_pre;
    const int t0 = suf ? (it - nt_pre) * KT : p0 + it * KT, tend = suf ? u_end : p1;
    const elem* ksrc = suf ? bk + soff : kb;
    const elem* vsrc = suf ? bv + soff : vb;
    for (int i = threadIdx.x; i < KT * (D / 8); i += NT) {
      int trw = i / (D / 8), c = (i % (D / 8)) * 8, t = t0 + trw;
      bool ok = t < tend;
      size_t off = (size_t)(ok ? t : 0) * D + c;
      if (ASYNC) {
        cp_async16(Ks + trw * LD + c, ksrc + off, ok);
        cp_async16(Vs + trw * LD + c, vsrc + off, ok);
      } else {
        *reinterpret_cast<uint4*>(Ks + trw * LD + c) =
            ok ? *reinterpret_cast<const uint4*>(ksrc + off) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(Vs + trw * LD + c) =
            ok ? *reinterpret_cast<const uint4*>(vsrc + off) : make_uint4(0, 0, 0, 0);
      }
    }
  };
  float o[D / 8][4];
#pragma unroll
  for (int n = 0; n < D / 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
  const elem* Qw = Qs + warp * 16 * LD;
  if (ASYNC) {
    load_tile(0, 0);
    cp_async_commit();
  }
#pragma unroll 1
  for (int it = 0; it < ntiles; ++it) {
    const int stage = ASYNC ? (it & 1) : 0;
    if (ASYNC) {
      // Stage (it + 1) & 1 held tile it - 1. Every warp must have finished reading it
      // before any thread refills it, so the barrier comes before the next copy is issued.
      if (it > 0) __syncthreads();
      if (it + 1 < ntiles) {
        load_tile(it + 1, (it + 1) & 1);
        cp_async_commit();
        cp_async_wait1();
      } else
        cp_async_wait0();
      __syncthreads();
    } else {
      __syncthreads();
      load_tile(it, 0);
      __syncthreads();
    }
    const elem* Ks = KVs + (size_t)stage * 2 * KT * LD;
    const elem* Vs = Ks + KT * LD;
    const bool suf = it >= nt_pre;
    const int t0 = suf ? (it - nt_pre) * KT : p0 + it * KT, tend = suf ? u_end : p1;
    float s[KT / 8][4];
#pragma unroll
    for (int j = 0; j < KT / 8; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk) {
      uint32_t a[4];
      ldsm_x4(a, Qw + (lane & 15) * LD + kk * 16 + (lane >> 4) * 8);
#pragma unroll
      for (int j = 0; j < KT / 8; j += 2) {
        uint32_t bb[4];
        ldsm_x4(bb, Ks + (j * 8 + (lane & 7) + (lane >> 4) * 8) * LD + kk * 16 + ((lane >> 3) & 1) * 8);
        mma16816(s[j], a, bb);
        mma16816(s[j + 1], a, bb + 2);
      }
    }
    float mx0 = m0, mx1 = m1;
#pragma unroll
    for (int j = 0; j < KT / 8; ++j) {
      int t = t0 + j * 8 + 2 * tq;
      bool v0A = t < tend && (!suf || t <= tA), v1A = t + 1 < tend && (!suf || t + 1 <= tA);
      bool v0B = t < tend && (!suf || t <= tB), v1B = t + 1 < tend && (!suf || t + 1 <= tB);
      s[j][0] = v0A ? s[j][0] * SCALE : -INFINITY;
      s[j][1] = v1A ? s[j][1] * SCALE : -INFINITY;
      s[j][2] = v0B ? s[j][2] * SCALE : -INFINITY;
      s[j][3] = v1B ? s[j][3] * SCALE : -INFINITY;
      mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1]));
      mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    // a row sees the state before any suffix tile, so its maximum is finite here
    const float c0 = (m0 == -INFINITY) ? 0.0f : __expf(m0 - mx0);
    const float c1 = (m1 == -INFINITY) ? 0.0f : __expf(m1 - mx1);
    m0 = mx0;
    m1 = mx1;
    l0 *= c0;
    l1 *= c1;
#pragma unroll
    for (int n = 0; n < D / 8; ++n) {
      o[n][0] *= c0;
      o[n][1] *= c0;
      o[n][2] *= c1;
      o[n][3] *= c1;
    }
    uint32_t pa[KT / 16][4];
#pragma unroll
    for (int j = 0; j < KT / 8; ++j) {
      float e0 = __expf(s[j][0] - m0), e1 = __expf(s[j][1] - m0);
      float e2 = __expf(s[j][2] - m1), e3 = __expf(s[j][3] - m1);
      l0 += e0 + e1;
      l1 += e2 + e3;
      pa[j >> 1][(j & 1) * 2 + 0] = pack2(e0, e1);
      pa[j >> 1][(j & 1) * 2 + 1] = pack2(e2, e3);
    }
#pragma unroll
    for (int kt = 0; kt < KT / 16; ++kt) {
#pragma unroll
      for (int n = 0; n < D / 8; n += 2) {
        uint32_t bb[4];
        ldsm_x4_t(bb,
                  Vs + (kt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LD + n * 8 + (lane >> 4) * 8);
        mma16816(o[n], pa[kt], bb);
        mma16816(o[n + 1], pa[kt], bb + 2);
      }
    }
  }
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  if (pt.nparts == 1) {
    const float i0 = 1.0f / l0, i1 = 1.0f / l1;
    if (rA < tr.nrows) {
      elem* oA = out + q_row(sh, b, tr.r, kvh, tr.lr0 + rA);
#pragma unroll
      for (int n = 0; n < D / 8; ++n)
        *reinterpret_cast<uint32_t*>(oA + n * 8 + 2 * tq) = pack2(o[n][0] * i0, o[n][1] * i0);
    }
    if (rB < tr.nrows) {
      elem* oB = out + q_row(sh, b, tr.r, kvh, tr.lr0 + rB);
#pragma unroll
      for (int n = 0; n < D / 8; ++n)
        *reinterpret_cast<uint32_t*>(oB + n * 8 + 2 * tq) = pack2(o[n][2] * i1, o[n][3] * i1);
    }
  } else {
    const size_t base = ((size_t)z * pt.nparts + part) * pt.rows_pad + (size_t)tr.r * pt.tpb * pt.TR +
                        tr.lr0 + warp * 16;
#pragma unroll
    for (int n = 0; n < D / 8; ++n) {
      *reinterpret_cast<float2*>(Op + (base + gq) * D + n * 8 + 2 * tq) = make_float2(o[n][0], o[n][1]);
      *reinterpret_cast<float2*>(Op + (base + gq + 8) * D + n * 8 + 2 * tq) =
          make_float2(o[n][2], o[n][3]);
    }
    if (tq == 0) {
      mp[base + gq] = m0;
      lp[base + gq] = l0;
      mp[base + gq + 8] = m1;
      lp[base + gq + 8] = l1;
    }
  }
#endif
}

template <int Warps, int Tokens, bool Async>
void launch(const Params& p, cudaStream_t stream) {
  constexpr int bytes = fa_smem<Warps, Tokens, Async>();
  C10_CUDA_CHECK(cudaFuncSetAttribute(fa_kernel<Warps, Tokens, Async>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  dim3 grid(p.part.nparts, p.shape.R * p.part.tpb, p.shape.B * p.shape.Hkv);
  fa_kernel<Warps, Tokens, Async><<<grid, Warps * 32, bytes, stream>>>(
      static_cast<const elem*>(p.q), static_cast<const elem*>(p.sk), static_cast<const elem*>(p.sv),
      static_cast<const elem*>(p.bk), static_cast<const elem*>(p.bv), static_cast<elem*>(p.out),
      p.numerator, p.maximum, p.denominator, p.shape, p.part);
}
}  // namespace

void tensorcore(const Params& p, int tokens, bool async, cudaStream_t stream) {
  if (!async) return launch<4, 64, false>(p, stream);
  if (p.part.TR == 128) {
    if (tokens == 64) return launch<8, 64, true>(p, stream);
    return launch<8, 32, true>(p, stream);
  }
  if (tokens == 64) return launch<4, 64, true>(p, stream);
  if (tokens == 32) return launch<4, 32, true>(p, stream);
  return launch<4, 16, true>(p, stream);
}
}  // namespace fa
