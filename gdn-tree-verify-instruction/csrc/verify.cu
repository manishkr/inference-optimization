#include "backends.h"
#include <c10/cuda/CUDAException.h>
#include <mma.h>
namespace wmma = nvcuda::wmma;
using BF = __nv_bfloat16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
using TC = BF;
#else
using TC = __half;
#endif
constexpr int D = 128, HK = 16;
struct Scratch {
  float *pk, *pq, *u, *kk, *qk, *c, *g;
  TC *split;
  int *sched;
};
__device__ void build_schedule(Args x, int *plan) {
  __shared__ int dep[64];
  int tid = threadIdx.x;
  for (int n = tid; n < x.n; n += blockDim.x) {
    int d = 1;
    for (int p = x.p[n]; p >= 0; p = x.p[p])
      d++;
    dep[n] = d;
  }
  __syncthreads();
  if (tid == 0) {
    int pos = 0;
    plan[64] = 0;
    for (int d = 1; d <= 16; d++) {
      plan[64 + d] = pos;
      for (int n = 0; n < x.n; n++)
        if (dep[n] == d)
          plan[pos++] = n;
    }
    plan[64 + 17] = pos;
  }
}
__global__ void prepare_schedule(Args x, int *plan) { build_schedule(x, plan); }
__device__ float rd(BF x) { return __bfloat162float(x); }
__device__ TC tc(BF x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return x;
#else
  return __float2half(rd(x) * 16384.f);
#endif
}
__device__ float sum32(float x) {
  for (int d = 16; d; d /= 2)
    x += __shfl_down_sync(0xffffffff, x, d);
  return __shfl_sync(0xffffffff, x, 0);
}
template <int WARPS, int COLS = 1>
__global__ void states(Args x, const int *plan) {
  extern __shared__ float ss[];
  __shared__ int order[64], off[18];
  int h = blockIdx.x / (D / COLS), col = COLS * (blockIdx.x % (D / COLS)),
      tid = threadIdx.x, lane = tid % 32, w = tid / 32;
  int group = x.hv / HK, kh = h / group;
  for (int z = tid; z < COLS * 128; z += blockDim.x)
    ss[z] = x.s[h * D * D + (z % 128) * D + col + z / 128];
  if (tid < x.n)
    order[tid] = plan[tid];
  if (tid < 18)
    off[tid] = plan[64 + tid];
  __syncthreads();
  for (int d = 1; d <= 16; d++) {
    int start = off[d], end = off[d + 1];
    for (int batch = start; batch < end; batch += WARPS) {
      int slot = batch + w, t = ((slot < end ? order[slot] : 0));
      bool active = (slot < end);
      float q[4], k[4], s[COLS][4], dots[COLS] = {}, outs[COLS] = {};
      if (active) {
        int parent = x.p[t] + 1;
// Input loads issue before dependent shared-state reads.
#pragma unroll
        for (int z = 0; z < 4; z++) {
          int i = lane + 32 * z;
          q[z] = rd(x.q[(kh * x.n + t) * D + i]);
          k[z] = rd(x.k[(kh * x.n + t) * D + i]);
        }
        float a = x.a[h * x.n + t], b = x.b[h * x.n + t];
#pragma unroll
        for (int c = 0; c < COLS; c++) {
#pragma unroll
          for (int z = 0; z < 4; z++) {
            int i = lane + 32 * z;
            s[c][z] = ss[(parent * COLS + c) * 128 + i];
            dots[c] = fmaf(k[z], s[c][z], dots[c]);
          }
          dots[c] = sum32(dots[c]);
          float u = b * (rd(x.v[(h * x.n + t) * D + col + c]) - a * dots[c]);
#pragma unroll
          for (int z = 0; z < 4; z++) {
            int i = lane + 32 * z;
            float sn = fmaf(k[z], u, a * s[c][z]);
            ss[((t + 1) * COLS + c) * 128 + i] = sn;
            outs[c] = fmaf(q[z], sn, outs[c]);
          }
          outs[c] = sum32(outs[c]);
          if (lane == 0)
            x.out[(h * x.n + t) * D + col + c] = __float2bfloat16(outs[c]);
        }
      }
      __syncthreads();
    }
  }
}
// Scale both operands on Turing, then undo the two powers of two.
__device__ float unscale(float x) {
#if __CUDA_ARCH__ >= 800
  return x;
#else
  return x * 0x1p-28f;
#endif
}
__device__ TC extract_part(float &r) {
#if __CUDA_ARCH__ >= 800
  TC part = __float2bfloat16(r);
  r -= rd(part);
#else
  TC part = __float2half(r * 16384.f);
  r -= __half2float(part) * 0x1p-14f;
#endif
  return part;
}
// Standard tensor-core raw Gram products, fused with value-head path factors.
__device__ void gram_body(Args x, Scratch z, int kh, int node_tile,
                          int anc_query) {
  __shared__ __align__(32) TC aa[256], bb[256];
  __shared__ __align__(32) float cc[256];
  int nt = (x.n + 15) / 16, node0 = node_tile * 16,
      anc0 = (anc_query % nt) * 16, query = anc_query / nt, lane = threadIdx.x;
  if (kh == 0 && node_tile == 0 && anc_query == 0)
    build_schedule(x, z.sched);
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 0.0f);
  for (int ki = 0; ki < D; ki += 16) {
    for (int t = lane; t < 256; t += blockDim.x) {
      int r = t / 16, c = t % 16;
      aa[t] = node0 + r < x.n
                  ? tc((query ? x.q : x.k)[(kh * x.n + node0 + r) * D + ki + c])
                  : TC(0.0f);
      bb[t] = anc0 + r < x.n ? tc(x.k[(kh * x.n + anc0 + r) * D + ki + c])
                             : TC(0.0f);
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, TC, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, TC, wmma::col_major> b;
    if (lane < 32) {
      wmma::load_matrix_sync(a, aa, 16);
      wmma::load_matrix_sync(b, bb, 16);
      wmma::mma_sync(acc, a, b, acc);
    }
    __syncthreads();
  }
  if (lane < 32)
    wmma::store_matrix_sync(cc, acc, 16, wmma::mem_row_major);
  __syncthreads();
  for (int t = lane; t < 256; t += blockDim.x) {
    int n = node0 + t / 16, anc = anc0 + t % 16;
    if (n >= x.n || anc >= x.n)
      continue;
    (query ? z.qk : z.kk)[(kh * x.n + n) * x.n + anc] = unscale(cc[t]);
    if (!query)
      for (int hg = 0; hg < x.hv / HK; hg++) {
        int h = kh * (x.hv / HK) + hg, m = n;
        float decay = 1;
        while (m >= 0 && m != anc) {
          decay *= x.a[h * x.n + m];
          m = x.p[m];
        }
        z.c[(h * x.n + n) * x.n + anc] = m == anc ? decay : 0;
        if (anc == 0) {
          decay = 1;
          for (int p = n; p >= 0; p = x.p[p])
            decay *= x.a[h * x.n + p];
          z.g[h * x.n + n] = decay;
        }
      }
  }
}
__global__ void gram_mma_coeff(Args x, Scratch z) {
  gram_body(x, z, blockIdx.x, blockIdx.y, blockIdx.z);
}
template <int PARTS> __global__ void split_state(Args x, Scratch z) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= x.hv * D * D)
    return;
  float r = x.s[i];
  for (int p = 0; p < PARTS; p++) {
    z.split[p * x.hv * D * D + i] = extract_part(r);
  }
}
// Project a 16-node tile against one or both grouped vectors.
template <int PARTS, int COLS = 16, bool INLINE = false, bool BOTH = false>
__device__ void project_body(Args x, Scratch z, int head, int node_tile,
                             int col_query) {
  __shared__ __align__(32) TC aa[2][256], bb[PARTS][16 * COLS];
  __shared__ __align__(32) float cc[2][16 * COLS];
  int tid = threadIdx.x, warp = tid / 32, h = head, nt = node_tile * 16,
      jt = (col_query % (D / COLS)) * COLS,
      query = BOTH ? 0 : col_query / (D / COLS), kh = h / (x.hv / HK);
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc, accq;
  wmma::fill_fragment(acc, 0.0f);
  if (BOTH)
    wmma::fill_fragment(accq, 0.0f);
  for (int ki = 0; ki < D; ki += 16) {
    for (int t = tid; t < 256; t += blockDim.x) {
      int r = t / 16, c = t % 16;
      aa[0][t] = (nt + r < x.n)
                     ? tc((query ? x.q : x.k)[(kh * x.n + nt + r) * D + ki + c])
                     : TC(0.0f);
      if (BOTH)
        aa[1][t] = (nt + r < x.n) ? tc(x.q[(kh * x.n + nt + r) * D + ki + c])
                                  : TC(0.0f);
    }
    for (int t = tid; t < 16 * COLS; t += blockDim.x) {
      int r = t / COLS, c = t % COLS;
      float value = 0;
      if (INLINE)
        value = x.s[(h * D + ki + r) * D + jt + c];
      for (int p = 0; p < PARTS; p++) {
        if (INLINE) {
          bb[p][t] = extract_part(value);
        } else
          bb[p][t] = z.split[p * x.hv * D * D + (h * D + ki + r) * D + jt + c];
      }
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, TC, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, TC, wmma::row_major> b;
    wmma::load_matrix_sync(a, aa[0], 16);
#pragma unroll
    for (int p = 0; p < PARTS; p++) {
      wmma::load_matrix_sync(b, bb[p] + warp * 16, COLS);
      wmma::mma_sync(acc, a, b, acc);
    }
    if (BOTH) {
      wmma::load_matrix_sync(a, aa[1], 16);
      for (int p = 0; p < PARTS; p++) {
        wmma::load_matrix_sync(b, bb[p] + warp * 16, COLS);
        wmma::mma_sync(accq, a, b, accq);
      }
    }
    __syncthreads();
  }
  wmma::store_matrix_sync(cc[0] + warp * 16, acc, COLS, wmma::mem_row_major);
  if (BOTH)
    wmma::store_matrix_sync(cc[1] + warp * 16, accq, COLS, wmma::mem_row_major);
  __syncthreads();
  for (int t = tid; t < 16 * COLS; t += blockDim.x)
    if (nt + t / COLS < x.n) {
      int index = (h * x.n + nt + t / COLS) * D + jt + t % COLS;
      (query ? z.pq : z.pk)[index] = unscale(cc[0][t]);
      if (BOTH)
        z.pq[index] = unscale(cc[1][t]);
    }
}
template <int PARTS, int COLS = 16, bool INLINE = false, bool BOTH = false>
__global__ void project_mma(Args x, Scratch z) {
  project_body<PARTS, COLS, INLINE, BOTH>(x, z, blockIdx.x, blockIdx.y,
                                          blockIdx.z);
}
template <int PARTS, int COLS = 16, bool BOTH = false>
__global__ void producer_fused(Args x, Scratch z) {
  int nt = (x.n + 15) / 16, ng = HK * nt * nt * 2, task = blockIdx.x;
  if (task < ng) {
    int kh = task % HK, rest = task / HK;
    gram_body(x, z, kh, rest % nt, rest / nt);
  } else {
    int index = task - ng, h = index % x.hv, rest = index / x.hv;
    project_body<PARTS, COLS, true, BOTH>(x, z, h, rest % nt, rest / nt);
  }
}
template <int PARTS, int COLS> __global__ void verify_all_fused(Args x) {
  extern __shared__ __align__(32) float mem[];
  int np = (x.n + 15) / 16 * 16, nt = np / 16, warps = nt * (COLS / 16),
      tid = threadIdx.x, lane = tid % 32, w = tid / 32;
  int h = blockIdx.x / (D / COLS), j0 = blockIdx.x % (D / COLS) * COLS,
      kh = h / (x.hv / HK);
  constexpr int QPITCH = 136;
  TC *qk = reinterpret_cast<TC *>(mem);
  float *gram = reinterpret_cast<float *>(qk + 2 * np * QPITCH);
  float *pk = gram + 2 * np * 16;
  float *pq = pk + np * COLS;
  float *u = pq + np * COLS;
  TC *bb = reinterpret_cast<TC *>(u + np * COLS);
  float *alpha = reinterpret_cast<float *>(bb + PARTS * 16 * COLS);
  float *beta = alpha + np;
  float *g = beta + np;
  int *plan = reinterpret_cast<int *>(g + np);
  signed char *positions = reinterpret_cast<signed char *>(plan + 82);
  int pitch = np + 4;
  int *parents = reinterpret_cast<int *>(positions + np * pitch);
  int *depths = parents + np;
  for (int chunk = tid; chunk < np * D / 8; chunk += blockDim.x) {
    int i = chunk * 8, n = i / D, col = i % D, index = n * QPITCH + col;
    bool valid = n < x.n;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const BF *kp = x.k + kh * x.n * D + (valid ? i : 0);
    const BF *qp = x.q + kh * x.n * D + (valid ? i : 0);
    if (valid &&
        ((reinterpret_cast<uintptr_t>(kp) | reinterpret_cast<uintptr_t>(qp)) &
         15) == 0) {
      *reinterpret_cast<uint4 *>(qk + index) =
          *reinterpret_cast<const uint4 *>(kp);
      *reinterpret_cast<uint4 *>(qk + np * QPITCH + index) =
          *reinterpret_cast<const uint4 *>(qp);
    } else
#endif
    {
      for (int a = 0; a < 8; a++) {
        qk[index + a] = valid ? tc(x.k[kh * x.n * D + i + a]) : TC(0.0f);
        qk[np * QPITCH + index + a] =
            valid ? tc(x.q[kh * x.n * D + i + a]) : TC(0.0f);
      }
    }
  }
  for (int i = tid; i < np * pitch / 4; i += blockDim.x)
    reinterpret_cast<int *>(positions)[i] = -1;
  if (tid < x.n) {
    alpha[tid] = x.a[h * x.n + tid];
    beta[tid] = x.b[h * x.n + tid];
    parents[tid] = x.p[tid];
  }
  __syncthreads();
  if (tid < x.n) {
    float product = 1;
    int d = 0;
    for (int a = tid; a >= 0; a = parents[a]) {
      positions[a * pitch + tid] = d++;
      product *= alpha[a];
    }
    depths[tid] = d;
    g[tid] = product;
  }
  __syncthreads();
  int rank = 0, offset = 0;
  for (int i = 0; i < x.n; i++) {
    int d = depths[i];
    if (tid < x.n)
      rank += (d < depths[tid] || (d == depths[tid] && i < tid));
    if (tid < 17)
      offset += d < tid + 1;
  }
  if (tid < x.n)
    plan[rank] = tid;
  if (tid < 17)
    plan[65 + tid] = offset;
  if (tid == 0)
    plan[64] = 0;
  __syncthreads();
  // Gram tiles reuse original key/query vectors; keep only path entries.
  for (int job = w; job < 2 * nt * nt; job += warps) {
    int nr = job % nt, ac = job / nt % nt, query = job / (nt * nt);
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int ki = 0; ki < D; ki += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, TC, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, TC, wmma::col_major> b;
      wmma::load_matrix_sync(
          a, qk + query * np * QPITCH + nr * 16 * QPITCH + ki, QPITCH);
      wmma::load_matrix_sync(b, qk + ac * 16 * QPITCH + ki, QPITCH);
      wmma::mma_sync(acc, a, b, acc);
    }
    float *tmp = pk + w * 256;
    wmma::store_matrix_sync(tmp, acc, 16, wmma::mem_row_major);
    __syncwarp();
    for (int i = lane; i < 256; i += 32) {
      int n = nr * 16 + i / 16, a = ac * 16 + i % 16;
      if (n < x.n && a < x.n) {
        int pos = positions[a * pitch + n];
        if (pos >= 0)
          gram[(query * np + n) * 16 + pos] = tmp[i];
      }
    }
    __syncwarp();
  }
  __syncthreads();
  int nr = w / (COLS / 16), jc = w % (COLS / 16) * 16;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> ak, aq;
  wmma::fill_fragment(ak, 0.0f);
  wmma::fill_fragment(aq, 0.0f);
  for (int ki = 0; ki < D; ki += 16) {
    for (int i = tid * 4; i < 16 * COLS; i += blockDim.x * 4) {
      int r = i / COLS, c = i % COLS;
      const float *src = x.s + (h * D + ki + r) * D + j0 + c;
      float4 raw;
      if ((reinterpret_cast<uintptr_t>(src) & 15) == 0)
        raw = *reinterpret_cast<const float4 *>(src);
      else
        raw = make_float4(src[0], src[1], src[2], src[3]);
      float values[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
      for (int p = 0; p < PARTS; p++) {
        BF parts[4];
#pragma unroll
        for (int a = 0; a < 4; a++) {
          parts[a] = __float2bfloat16(values[a]);
          values[a] -= rd(parts[a]);
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        __nv_bfloat162 lo, hi;
        lo.x = parts[0];
        lo.y = parts[1];
        hi.x = parts[2];
        hi.y = parts[3];
        *reinterpret_cast<__nv_bfloat162 *>(bb + p * 16 * COLS + i) = lo;
        *reinterpret_cast<__nv_bfloat162 *>(bb + p * 16 * COLS + i + 2) = hi;
#else
        *reinterpret_cast<__half2 *>(bb + p * 16 * COLS + i) =
            __floats2half2_rn(rd(parts[0]), rd(parts[1]));
        *reinterpret_cast<__half2 *>(bb + p * 16 * COLS + i + 2) =
            __floats2half2_rn(rd(parts[2]), rd(parts[3]));
#endif
      }
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, TC, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, TC, wmma::row_major> b;
    wmma::load_matrix_sync(a, qk + nr * 16 * QPITCH + ki, QPITCH);
    for (int p = 0; p < PARTS; p++) {
      wmma::load_matrix_sync(b, bb + p * 16 * COLS + jc, COLS);
      wmma::mma_sync(ak, a, b, ak);
    }
    wmma::load_matrix_sync(a, qk + np * QPITCH + nr * 16 * QPITCH + ki, QPITCH);
    for (int p = 0; p < PARTS; p++) {
      wmma::load_matrix_sync(b, bb + p * 16 * COLS + jc, COLS);
      wmma::mma_sync(aq, a, b, aq);
    }
    __syncthreads();
  }
  wmma::store_matrix_sync(pk + nr * 16 * COLS + jc, ak, COLS,
                          wmma::mem_row_major);
  wmma::store_matrix_sync(pq + nr * 16 * COLS + jc, aq, COLS,
                          wmma::mem_row_major);
  __syncthreads();
  for (int depth = 1; depth <= 16; depth++)
    for (int start = plan[64 + depth]; start < plan[64 + depth + 1];
         start += warps) {
      int slot = start + w;
      if (slot < plan[64 + depth + 1] && lane < COLS) {
        int n = plan[slot], parent = parents[n], pos = 1;
        float c = 1, pred = (parent < 0 ? 1 : g[parent]) * pk[n * COLS + lane];
        for (int a = parent; a >= 0; a = parents[a]) {
          pred = fmaf(c * gram[n * 16 + pos], u[a * COLS + lane], pred);
          c *= alpha[a];
          pos++;
        }
        float val = beta[n] *
                    (rd(x.v[(h * x.n + n) * D + j0 + lane]) - alpha[n] * pred);
        u[n * COLS + lane] = val;
        float out = fmaf(gram[(np + n) * 16], val, g[n] * pq[n * COLS + lane]);
        c = alpha[n];
        pos = 1;
        for (int a = parent; a >= 0; a = parents[a]) {
          out = fmaf(c * gram[(np + n) * 16 + pos], u[a * COLS + lane], out);
          c *= alpha[a];
          pos++;
        }
        x.out[(h * x.n + n) * D + j0 + lane] = __float2bfloat16(out);
      }
      __syncthreads();
    }
}
// One warp per ready node, one lane per output coordinate.
template <Mode mode> __global__ void solve(Args x, Scratch z) {
  __shared__ int order[64], off[18];
  extern __shared__ float cache[];
  int h = blockIdx.x, t = threadIdx.x, l = t % 32, j = blockIdx.y * 32 + l,
      n = x.n, kh = h / (x.hv / HK);
  float *c = z.c + h * n * n, *kk = z.kk + kh * n * n, *qk = z.qk + kh * n * n,
        *g = z.g + h * n;
  float *u = mode == Starter ? z.u + h * n * D : cache;
  int stride = mode == Starter ? D : 32, col = mode == Starter ? j : l;
  float *aux = cache + (mode == Starter ? 0 : n * 32);
  if (mode == Dense) {
    for (int i = t; i < n * n; i += 256) {
      aux[i] = c[i];
      aux[n * n + i] = kk[i];
      aux[2 * n * n + i] = qk[i];
    }
    if (t < n)
      aux[3 * n * n + t] = g[t];
    c = aux;
    kk = c + n * n;
    qk = kk + n * n;
    g = qk + n * n;
  }
  if (mode == Path && t < n) {
    int i = 0;
    for (int a = t; a >= 0; a = x.p[a])
      aux[t * 16 + i++] = c[t * n + a];
  }
  if (t < n)
    order[t] = z.sched[t];
  if (t < 18)
    off[t] = z.sched[64 + t];
  __syncthreads();
  for (int d = 1; d <= 16; d++)
    for (int start = off[d]; start < off[d + 1]; start += 8) {
      int slot = start + t / 32;
      if (slot < off[d + 1]) {
        int i = order[slot], idx = (h * n + i) * D + j, pos = 1;
        float pred = g[i] * z.pk[idx], out = g[i] * z.pq[idx];
        for (int a = x.p[i]; a >= 0; a = x.p[a]) {
          float weight = mode == Path ? aux[i * 16 + pos++] : c[i * n + a];
          float val = u[a * stride + col];
          pred = fmaf(weight * kk[i * n + a], val, pred);
          out = fmaf(weight * qk[i * n + a], val, out);
        }
        float val = x.b[h * n + i] * (rd(x.v[idx]) - pred);
        u[i * stride + col] = val;
        out = fmaf(qk[i * n + i], val, out);
        if (x.debug) {
          x.debug[idx] = out;
          x.debug[x.hv * n * D + idx] = val;
        }
        x.out[idx] = __float2bfloat16(out);
      }
      __syncthreads();
    }
}
template <Mode M> void launch(Args x, Scratch z, cudaStream_t stream) {
  int bytes = M == Starter ? 0 : shared(x.n, M);
  if (bytes > 48000)
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        solve<M>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  solve<M><<<dim3(x.hv, 4), 256, bytes, stream>>>(x, z);
}
void run(Args x, Mode m, float *tmp, cudaStream_t stream) {
  int n = x.n, nt = (n + 15) / 16, h = x.hv, size = h * n * D;
  if (m == Reference) {
    int *plan = (int *)tmp;
    prepare_schedule<<<1, 64, 0, stream>>>(x, plan);
    states<8><<<h * D, 256, (n + 1) * D * 4, stream>>>(x, plan);
  } else if (m == Fused) {
    int bytes = shared(n, m);
    if (bytes > 48000)
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          verify_all_fused<2, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize,
          bytes));
    verify_all_fused<2, 32><<<h * 4, nt * 64, bytes, stream>>>(x);
  } else {
    Scratch z{};
    z.pk = tmp;
    z.pq = z.pk + size;
    z.kk = z.pq + size;
    z.qk = z.kk + HK * n * n;
    z.c = z.qk + HK * n * n;
    z.g = z.c + h * n * n;
    z.sched = (int *)(z.g + h * n);
    z.u = (float *)(z.sched + 82);
    if (m == Starter) {
      z.split = (TC *)(z.u + size);
      gram_mma_coeff<<<dim3(HK, nt, 2 * nt), 32, 0, stream>>>(x, z);
      split_state<3><<<h * D * D / 256, 256, 0, stream>>>(x, z);
      project_mma<3><<<dim3(h, nt, 16), 32, 0, stream>>>(x, z);
      launch<Starter>(x, z, stream);
    } else {
      producer_fused<2, 64, true>
          <<<HK * nt * nt * 2 + h * nt * 2, 128, 0, stream>>>(x, z);
      if (m == Dense)
        launch<Dense>(x, z, stream);
      else if (m == Path)
        launch<Path>(x, z, stream);
      else
        launch<Global>(x, z, stream);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template <typename Kernel>
Resources inspect(const char *name, Kernel k, int threads, int bytes) {
  cudaFuncAttributes attr{};
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, k));
  int blocks = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k,
                                                               threads, bytes));
  return {name,         threads,
          attr.numRegs, int(attr.sharedSizeBytes),
          bytes,        int(attr.localSizeBytes),
          blocks};
}
// Report in launch order using the actual block and dynamic storage sizes.
std::vector<Resources> resources(Mode mode, int n) {
  if (mode == Reference)
    return {inspect("prepare_schedule", prepare_schedule, 64, 0),
            inspect("states", states<8>, 256, (n + 1) * D * 4)};
  if (mode == Starter)
    return {inspect("gram_mma_coeff", gram_mma_coeff, 32, 0),
            inspect("split_state", split_state<3>, 256, 0),
            inspect("project_mma", project_mma<3>, 32, 0),
            inspect("solve", solve<Starter>, 256, 0)};
  if (mode == Fused)
    return {inspect("verify_all_fused", verify_all_fused<2, 32>,
                    ((n + 15) / 16) * 64, shared(n, mode))};
  auto kernel = mode == Dense  ? solve<Dense>
                : mode == Path ? solve<Path>
                               : solve<Global>;
  return {inspect("producer_fused", producer_fused<2, 64, true>, 128, 0),
          inspect("solve", kernel, 256, shared(n, mode))};
}
