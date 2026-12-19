#pragma once
#include <cstdint>

namespace fa {
constexpr int D = 256;
constexpr int LD = D + 8;  // 16-byte padding between shared rows for ldmatrix
constexpr float SCALE = 1.f / 16;

struct Shape {
  int B, R, Hq, Hkv, P, S;
};

struct Part {
  int nparts, part_len, TR, tpb, rows_pad;
};

struct Params {
  Shape shape;
  Part part;
  const void *q, *sk, *sv, *bk, *bv;
  void* out;
  float *numerator, *maximum, *denominator;
};
}  // namespace fa
