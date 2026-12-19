#include "common.cuh"

namespace fa {
// One block per physical query row, one thread per output channel.
__global__ void __launch_bounds__(256)
    merge_kernel(const float* __restrict__ Op, const float* __restrict__ mp,
                 const float* __restrict__ lp, elem* __restrict__ out, Shape sh, Part pt) {
  const int G = G_of(sh);
  const size_t rowg = blockIdx.x;  // ((b * R + r) * S + t) * Hq + hq
  const int hq = rowg % sh.Hq, t = (rowg / sh.Hq) % sh.S;
  const int r = (rowg / ((size_t)sh.Hq * sh.S)) % sh.R, b = rowg / ((size_t)sh.Hq * sh.S * sh.R);
  const int kvh = hq / G, g = hq % G, z = b * sh.Hkv + kvh, lr = t * G + g, d = threadIdx.x;
  const size_t prow = (size_t)r * pt.tpb * pt.TR + lr;
  float Mx = -INFINITY;
  for (int i = 0; i < pt.nparts; ++i)
    Mx = fmaxf(Mx, mp[((size_t)z * pt.nparts + i) * pt.rows_pad + prow]);
  float L = 0.0f, acc = 0.0f;
  for (int i = 0; i < pt.nparts; ++i) {
    size_t ri = ((size_t)z * pt.nparts + i) * pt.rows_pad + prow;
    float w = __expf(mp[ri] - Mx);
    L = fmaf(w, lp[ri], L);
    acc = fmaf(w, Op[ri * D + d], acc);
  }
  out[rowg * D + d] = from_f(acc / L);
}

void merge(const Params& p, cudaStream_t stream) {
  const Shape& s = p.shape;
  merge_kernel<<<s.B * s.R * s.S * s.Hq, D, 0, stream>>>(p.numerator, p.maximum, p.denominator,
                                                         static_cast<elem*>(p.out), s, p.part);
}
}  // namespace fa
