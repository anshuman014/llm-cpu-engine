#include <arm_neon.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "cpuinfer/backend.hpp"
#include "cpuinfer/quant.hpp"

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

// Activations quantized for one matmul call. Same idea as Q8_0, but the scale
// stays a float: it costs nothing to keep and avoids extra rounding.
struct BlockQ8Act {
  float d;
  int8_t qs[kQ8BlockSize];
};

// x (n floats) -> n / 32 blocks with d = max|x| / 127, qs = round(x / d).
void QuantizeRowQ8Act(const float *x, BlockQ8Act *out, int64_t n) {
  for (int64_t b = 0; b < n / kQ8BlockSize; ++b) {
    const float *src = x + b * kQ8BlockSize;
    float32x4_t v[8];
    float32x4_t amax = vdupq_n_f32(0.0f);
    for (int i = 0; i < 8; ++i) {
      v[i] = vld1q_f32(src + 4 * i);
      amax = vmaxq_f32(amax, vabsq_f32(v[i]));
    }
    const float d = vmaxvq_f32(amax) / 127.0f;
    const float inv_d = d > 0.0f ? 1.0f / d : 0.0f;
    out[b].d = d;
    for (int i = 0; i < 8; i += 2) {
      // round to nearest, then narrow 32 -> 16 -> 8 bits (|q| <= 127 fits)
      const int32x4_t q0 = vcvtnq_s32_f32(vmulq_n_f32(v[i], inv_d));
      const int32x4_t q1 = vcvtnq_s32_f32(vmulq_n_f32(v[i + 1], inv_d));
      const int16x8_t q16 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
      vst1_s8(out[b].qs + 4 * i, vqmovn_s16(q16));
    }
  }
}

// One weight row (Q8_0) dotted with one activation row (int8 + float scale).
// vdotq_s32 (SDOT) multiplies 16 int8 pairs and adds them into 4 int32 lanes
// in one instruction. Each block gives an exact integer sum, which is then
// scaled by d_weight * d_activation. Two blocks per step keeps two
// independent float sums in flight.
inline float DotQ8(const BlockQ8_0 *w, const BlockQ8Act *a, int64_t blocks) {
  float32x4_t sum0 = vdupq_n_f32(0.0f);
  float32x4_t sum1 = vdupq_n_f32(0.0f);
  const int32x4_t zero = vdupq_n_s32(0);

  int64_t b = 0;
  for (; b + 2 <= blocks; b += 2) {
    const BlockQ8_0 &w0 = w[b], &w1 = w[b + 1];
    const BlockQ8Act &a0 = a[b], &a1 = a[b + 1];
    int32x4_t p0 = vdotq_s32(zero, vld1q_s8(w0.qs), vld1q_s8(a0.qs));
    p0 = vdotq_s32(p0, vld1q_s8(w0.qs + 16), vld1q_s8(a0.qs + 16));
    int32x4_t p1 = vdotq_s32(zero, vld1q_s8(w1.qs), vld1q_s8(a1.qs));
    p1 = vdotq_s32(p1, vld1q_s8(w1.qs + 16), vld1q_s8(a1.qs + 16));
    sum0 = vmlaq_n_f32(sum0, vcvtq_f32_s32(p0), Fp16ToF32(w0.d) * a0.d);
    sum1 = vmlaq_n_f32(sum1, vcvtq_f32_s32(p1), Fp16ToF32(w1.d) * a1.d);
  }
  if (b < blocks) {
    int32x4_t p = vdotq_s32(zero, vld1q_s8(w[b].qs), vld1q_s8(a[b].qs));
    p = vdotq_s32(p, vld1q_s8(w[b].qs + 16), vld1q_s8(a[b].qs + 16));
    sum0 = vmlaq_n_f32(sum0, vcvtq_f32_s32(p), Fp16ToF32(w[b].d) * a[b].d);
  }
  return vaddvq_f32(vaddq_f32(sum0, sum1));
}

// One weight row (Q8_0) dotted with float activations: no activation rounding.
// Each block's int8 weights are widened to float (8 -> 16 -> 32 bit, then
// convert) and multiplied with vfmaq_f32; the block sum is scaled by d. More
// instructions per weight than DotQ8, but exactly as accurate as dequantizing
// the weights and doing float math.
inline float DotQ8F32(const BlockQ8_0 *w, const float *a, int64_t blocks) {
  float32x4_t sum0 = vdupq_n_f32(0.0f);
  float32x4_t sum1 = vdupq_n_f32(0.0f);
  for (int64_t b = 0; b < blocks; ++b) {
    const float *ab = a + b * kQ8BlockSize;
    const int8x16_t q_lo = vld1q_s8(w[b].qs);
    const int8x16_t q_hi = vld1q_s8(w[b].qs + 16);
    const int16x8_t h0 = vmovl_s8(vget_low_s8(q_lo));
    const int16x8_t h1 = vmovl_high_s8(q_lo);
    const int16x8_t h2 = vmovl_s8(vget_low_s8(q_hi));
    const int16x8_t h3 = vmovl_high_s8(q_hi);
    float32x4_t acc0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))), vld1q_f32(ab));
    float32x4_t acc1 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(h0)), vld1q_f32(ab + 4));
    acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))), vld1q_f32(ab + 8));
    acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_high_s16(h1)), vld1q_f32(ab + 12));
    acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h2))), vld1q_f32(ab + 16));
    acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_high_s16(h2)), vld1q_f32(ab + 20));
    acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h3))), vld1q_f32(ab + 24));
    acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_high_s16(h3)), vld1q_f32(ab + 28));
    const float d = Fp16ToF32(w[b].d);
    if (b & 1) {
      sum1 = vfmaq_n_f32(sum1, vaddq_f32(acc0, acc1), d);
    } else {
      sum0 = vfmaq_n_f32(sum0, vaddq_f32(acc0, acc1), d);
    }
  }
  return vaddvq_f32(vaddq_f32(sum0, sum1));
}

// Runs rows(begin, end) over [0, out_dim), on the pool when there is one.
template <typename Rows>
void ForEachRowBlock(int32_t out_dim, ThreadPool *pool, Rows &&rows) {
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

// Shared by both neon_linear variants. kFloatActivations picks the Q8_0
// kernel: false = round activations to int8 and use SDOT (fast), true = keep
// activations in float and widen the weights (slower, more accurate).
template <bool kFloatActivations>
void NeonLinear(float *out, const float *activations, const TensorView &weights,
                int32_t num_tokens, int32_t out_dim, int32_t in_dim,
                ThreadPool *pool) {
  // Each task handles a block of output rows (weight rows) and loops over
  // tokens inside, so with several tokens (prefill) a weight row is read from
  // memory once and reused from cache for every token.
  if (weights.type == GgmlType::F32) {
    const float *w_f32 = weights.f32();
    ForEachRowBlock(out_dim, pool, [&](int64_t row_begin, int64_t row_end) {
      for (int64_t row = row_begin; row < row_end; ++row) {
        const float *w_row = w_f32 + static_cast<size_t>(row) * in_dim;
        for (int32_t tok = 0; tok < num_tokens; ++tok) {
          out[static_cast<size_t>(tok) * out_dim + row] = DotNeon(
              activations + static_cast<size_t>(tok) * in_dim, w_row, in_dim);
        }
      }
    });
    return;
  }

  if (weights.type != GgmlType::Q8_0) {
    throw std::runtime_error(
        std::string("neon backend supports F32 and Q8_0 weights, got ") +
        GgmlTypeName(weights.type));
  }

  const int64_t blocks = in_dim / kQ8BlockSize;
  const auto *w_q8 = static_cast<const BlockQ8_0 *>(weights.data);

  if constexpr (kFloatActivations) {
    ForEachRowBlock(out_dim, pool, [&](int64_t row_begin, int64_t row_end) {
      for (int64_t row = row_begin; row < row_end; ++row) {
        const BlockQ8_0 *w_row = w_q8 + row * blocks;
        for (int32_t tok = 0; tok < num_tokens; ++tok) {
          out[static_cast<size_t>(tok) * out_dim + row] = DotQ8F32(
              w_row, activations + static_cast<size_t>(tok) * in_dim, blocks);
        }
      }
    });
  } else {
    // Quantize the activations once per call, on the calling thread; every
    // weight row then reuses them. thread_local avoids a malloc per call.
    thread_local std::vector<BlockQ8Act> act_q;
    act_q.resize(static_cast<size_t>(num_tokens * blocks));
    for (int32_t tok = 0; tok < num_tokens; ++tok) {
      QuantizeRowQ8Act(activations + static_cast<size_t>(tok) * in_dim,
                       act_q.data() + tok * blocks, in_dim);
    }
    const BlockQ8Act *a_q8 = act_q.data();
    ForEachRowBlock(out_dim, pool, [&](int64_t row_begin, int64_t row_end) {
      for (int64_t row = row_begin; row < row_end; ++row) {
        const BlockQ8_0 *w_row = w_q8 + row * blocks;
        for (int32_t tok = 0; tok < num_tokens; ++tok) {
          out[static_cast<size_t>(tok) * out_dim + row] =
              DotQ8(w_row, a_q8 + tok * blocks, blocks);
        }
      }
    });
  }
}

} // namespace

BackendOps MakeNeonBackend(int num_threads, bool q8_float_activations) {
  // Everything except the matmul is <3% of the time, so reuse the scalar ops.
  BackendOps ops = MakeScalarBackend();
  ops.name = q8_float_activations ? "neon (q8 float activations)"
                                  : "neon (q8 int8 activations)";
  ops.linear = q8_float_activations ? NeonLinear<true> : NeonLinear<false>;
  ops.pool = std::make_shared<ThreadPool>(num_threads);
  return ops;
}

} // namespace cpuinfer
