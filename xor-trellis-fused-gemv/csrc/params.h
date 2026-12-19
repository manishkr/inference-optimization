#pragma once
#include <cstdint>
struct Args {
  const uint32_t *pw; // [N/16][K/16][16] words
  const uint8_t *sc;  // [N][K/32]
  const uint16_t *x;  // [B][K] bf16 bits
  uint16_t *y;        // [B][N] bf16 bits
  int N, K, B;
  float *partial;
};
