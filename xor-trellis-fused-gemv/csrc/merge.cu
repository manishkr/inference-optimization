#include "common.cuh"
__global__ void reduce_parts(Args a, int parts) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= a.B * a.N)
    return;
  float v = 0;
  for (int j = 0; j < parts; j++)
    v += a.partial[j * a.B * a.N + i];
  a.y[i] = f2bf(v);
}
void merge(Args a, int batch, int parts, cudaStream_t stream) {
  reduce_parts<<<(batch * a.N + 255) / 256, 256, 0, stream>>>(a, parts);
}
