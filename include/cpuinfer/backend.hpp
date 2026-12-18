#ifndef CPUINFER_BACKEND_HPP_
#define CPUINFER_BACKEND_HPP_

#include <cstdint>
#include <memory>
#include <vector>

#include "cpuinfer/model.hpp"
#include "cpuinfer/thread_pool.hpp"

namespace cpuinfer {

// Precomputed RoPE rotation angles: cos/sin of (pos * theta^(-2i/head_dim)) for
// every position and pair i.
struct RopeTable {
  int32_t half_dim = 0;
  std::vector<float> cos_table; // [max_pos][half_dim]
  std::vector<float> sin_table; // [max_pos][half_dim]

  static RopeTable build(int32_t max_pos, int32_t head_dim, float theta);
};

struct BackendOps {
  const char *name = "scalar";

  // out[r] = input[r] / rms(input[r]) * weight
  void (*rmsnorm)(float *out, const float *input, const float *weight,
                  int32_t num_rows, int32_t dim, float eps) = nullptr;

  void (*rope)(float *vecs, int32_t num_tokens, int32_t num_heads,
               int32_t head_dim, const int32_t *positions,
               const RopeTable &table, RopeType type) = nullptr;

  // out[num_tokens][out_dim] = activations[num_tokens][in_dim] @ weights^T
  // pool may be null (single-threaded).
  void (*linear)(float *out, const float *activations,
                 const TensorView &weights, int32_t num_tokens, int32_t out_dim,
                 int32_t in_dim, ThreadPool *pool) = nullptr;

  // out[i] = silu(gate[i]) * up[i]
  void (*swiglu)(float *out, const float *gate, const float *up,
                 int64_t count) = nullptr;

  // out[t] = token_embd[tokens[t]]
  void (*embed_lookup)(float *out, const TensorView &token_embd,
                       const int32_t *tokens, int32_t num_tokens,
                       int32_t hidden_dim) = nullptr;

  // q holds the num_new newest tokens. k_cache/v_cache hold n_past + num_new
  // positions; new token t attends to positions 0 .. n_past + t.
  void (*causal_attention)(float *out, const float *q, const float *k_cache,
                           const float *v_cache, int32_t num_new,
                           int32_t n_past, int32_t num_q_heads,
                           int32_t num_kv_heads, int32_t head_dim,
                           float scale) = nullptr;

  // Worker threads used by linear. Shared so copies of BackendOps share it.
  std::shared_ptr<ThreadPool> pool;
};

BackendOps MakeScalarBackend();
// ARM NEON matmul spread over num_threads threads; other ops from scalar.
// For Q8_0 weights, q8_float_activations keeps activations in float (more
// accurate, slower) instead of rounding them to int8 for SDOT.
BackendOps MakeNeonBackend(int num_threads, bool q8_float_activations = false);

} // namespace cpuinfer

#endif // CPUINFER_BACKEND_HPP_
