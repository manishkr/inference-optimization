#pragma once
#include "params.h"
#include <cuda_runtime.h>
void portable(Args, int, int, cudaStream_t);
void starter(Args, int, int, cudaStream_t);
void fast(Args, int, int, cudaStream_t);
void merge(Args, int, int, cudaStream_t);
