#pragma once
#include <cuda_bf16.h>
#include "backends.h"

namespace fa {
using elem = __nv_bfloat16;

__device__ inline elem from_f(float x) { return __float2bfloat16_rn(x); }

__device__ inline int G_of(const Shape& s) { return s.Hq / s.Hkv; }
// Row bookkeeping shared by the kernels: tile y of (b, kvh) -> branch r and
// the first local row; local row lr = t * G + g.
struct TileRows {
  int r, lr0, nrows;  // rows lr0 .. lr0 + nrows - 1 of branch r are valid
};
__device__ inline TileRows tile_rows(const Shape& s, const Part& pt, int y) {
  TileRows tr;
  tr.r = y / pt.tpb;
  tr.lr0 = (y % pt.tpb) * pt.TR;
  tr.nrows = min(pt.TR, s.S * G_of(s) - tr.lr0);
  return tr;
}
__device__ inline size_t q_row(const Shape& s, int b, int r, int kvh, int lr) {
  const int G = G_of(s), t = lr / G, g = lr % G;
  return ((((size_t)b * s.R + r) * s.S + t) * s.Hq + kvh * G + g) * D;
}

}  // namespace fa
