#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
using BF = __nv_bfloat16;
struct Args {
  int hv, n;
  const float *s;
  const int *p;
  const BF *q, *k, *v;
  const float *a, *b;
  BF *out;
  float *debug;
};
enum Mode { Reference, Starter, Dense, Path, Global, Fused };
inline int shared(int n, Mode m) {
  if (m == Fused) {
    int t = n < 16 ? 16 : n;
    return 4 * t * 136 + 128 * t + 12 * t * 32 + 2048 + 20 * t + 328 +
           t * (t + 4);
  }
  return 4 * (32 * n + (m == Dense ? 3 * n * n + n : m == Path ? 16 * n : 0));
}
void run(Args, Mode, float *, cudaStream_t);
struct Resources {
  int regs, shared_bytes, local_bytes, blocks;
};
Resources resources(Mode, int);
