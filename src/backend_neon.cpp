#include <arm_neon.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

#include "cpuinfer/backend.hpp"

namespace cpuinfer {

namespace {

// Dot product of two float arrays using NEON.
//
// One vfmaq_f32 does 4 multiply-adds at once (one per lane). A single running
// sum would make every instruction wait ~4 cycles for the previous one, so we
// keep 4 independent sums (16 multiply-adds in flight) and combine them at the
// end. The compiler can't do this on its own: it changes the order the floats
// are added in, which it is not allowed to do without -ffast-math.
inline float DotNeon(const float *a, const float *b, int32_t n) {
  float32x4_t sum0 = vdupq_n_f32(0.0f);
  float32x4_t sum1 = vdupq_n_f32(0.0f);
  float32x4_t sum2 = vdupq_n_f32(0.0f);
  float32x4_t sum3 = vdupq_n_f32(0.0f);

  int32_t k = 0;
  for (; k + 16 <= n; k += 16) {
    sum0 = vfmaq_f32(sum0, vld1q_f32(a + k), vld1q_f32(b + k));
    sum1 = vfmaq_f32(sum1, vld1q_f32(a + k + 4), vld1q_f32(b + k + 4));
    sum2 = vfmaq_f32(sum2, vld1q_f32(a + k + 8), vld1q_f32(b + k + 8));
    sum3 = vfmaq_f32(sum3, vld1q_f32(a + k + 12), vld1q_f32(b + k + 12));
  }
  for (; k + 4 <= n; k += 4) {
    sum0 = vfmaq_f32(sum0, vld1q_f32(a + k), vld1q_f32(b + k));
  }

  float total =
      vaddvq_f32(vaddq_f32(vaddq_f32(sum0, sum1), vaddq_f32(sum2, sum3)));
  for (; k < n; ++k) { // leftovers when n is not a multiple of 4
    total += a[k] * b[k];
  }
  return total;
}

void neon_linear(float *out, const float *activations,
                 const TensorView &weights, int32_t num_tokens,
                 int32_t out_dim, int32_t in_dim, ThreadPool *pool) {
  if (weights.type != GgmlType::F32) {
    throw std::runtime_error(
        std::string("neon_f32 backend only supports F32 weights, got ") +
        GgmlTypeName(weights.type));
  }
  const float *w_f32 = weights.f32();

  // Each call handles a block of output rows (weight rows). The token loop is
  // inside, so with several tokens (prefill) a weight row is read from memory
  // once and reused from cache for every token.
  auto rows = [&](int64_t row_begin, int64_t row_end) {
    for (int64_t row = row_begin; row < row_end; ++row) {
      const float *w_row = w_f32 + static_cast<size_t>(row) * in_dim;
      for (int32_t tok = 0; tok < num_tokens; ++tok) {
        out[static_cast<size_t>(tok) * out_dim + row] = DotNeon(
            activations + static_cast<size_t>(tok) * in_dim, w_row, in_dim);
      }
    }
  };

  if (pool == nullptr || pool->size() == 1) {
    rows(0, out_dim);
    return;
  }
  // About 8 chunks per thread: small enough that faster cores can take more
  // of them, large enough that grabbing a chunk costs little.
  const int64_t chunk =
      std::max<int64_t>(16, out_dim / (static_cast<int64_t>(pool->size()) * 8));
  pool->ParallelFor(out_dim, chunk, rows);
}

} // namespace

BackendOps MakeNeonBackend(int num_threads) {
  // Everything except the matmul is <3% of the time, so reuse the scalar ops.
  BackendOps ops = MakeScalarBackend();
  ops.name = "neon_f32";
  ops.linear = neon_linear;
  ops.pool = std::make_shared<ThreadPool>(num_threads);
  return ops;
}

} // namespace cpuinfer
