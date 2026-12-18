#ifndef CPUINFER_QUANT_HPP_
#define CPUINFER_QUANT_HPP_

#include <bit>
#include <cstdint>

namespace cpuinfer {

// Q8_0 (GGML's format): weights in blocks of 32 that share one scale.
//   weight[i] ~= d * qs[i]
// 34 bytes per 32 weights instead of 128 for F32, so each decode step reads
// ~3.8x fewer bytes.
inline constexpr int kQ8BlockSize = 32;

struct BlockQ8_0 {
  uint16_t d; // scale, stored as an IEEE fp16 bit pattern
  int8_t qs[kQ8BlockSize];
};
static_assert(sizeof(BlockQ8_0) == 34, "must match GGML's block_q8_0 layout");

inline float Fp16ToF32(uint16_t bits) {
  return static_cast<float>(std::bit_cast<__fp16>(bits));
}

// weight row (n floats) <- n / 32 Q8_0 blocks
inline void DequantizeRowQ8_0(const BlockQ8_0 *blocks, float *out, int64_t n) {
  for (int64_t b = 0; b < n / kQ8BlockSize; ++b) {
    const float d = Fp16ToF32(blocks[b].d);
    for (int i = 0; i < kQ8BlockSize; ++i) {
      out[b * kQ8BlockSize + i] = d * static_cast<float>(blocks[b].qs[i]);
    }
  }
}

} // namespace cpuinfer

#endif // CPUINFER_QUANT_HPP_
