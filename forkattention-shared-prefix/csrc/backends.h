#pragma once
#include <cuda_runtime.h>
#include "params.h"

namespace fa {
void portable(const Params&, int warps, int tokens, cudaStream_t);
void tensorcore(const Params&, int tokens, bool async, cudaStream_t);
void merge(const Params&, cudaStream_t);
}  // namespace fa
