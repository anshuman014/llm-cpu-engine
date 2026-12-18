#ifndef CPUINFER_ENGINE_HPP_
#define CPUINFER_ENGINE_HPP_

#include <cstdint>
#include <span>
#include <vector>

#include "cpuinfer/backend.hpp"
#include "cpuinfer/model.hpp"
#include "cpuinfer/profiler.hpp"

namespace cpuinfer {

class Engine {
public:
  Engine(const ModelWeights &weights, BackendOps backend,
         int32_t max_seq_len = 2048);

  // Runs only the new tokens. Tokens from earlier calls are read from the KV
  // cache, so pass the whole prompt once (prefill), then one token at a time
  // (decode). Returns the logits of the last new token.
  std::span<const float> Forward(std::span<const int32_t> new_tokens,
                                 Profiler *prof = nullptr);

  // Forget every cached token, to start a new sequence.
  void Reset() { n_past_ = 0; }

  int32_t n_past() const { return n_past_; }
  size_t kv_cache_bytes() const {
    return (k_cache_.size() + v_cache_.size()) * sizeof(float);
  }
  const ModelConfig &config() const { return weights_.cfg; }

private:
  const ModelWeights &weights_;
  BackendOps ops_;
  int32_t max_seq_len_;
  RopeTable rope_table_;

  // Keys and values of every token seen so far.
  // Layout: [layer][position][kv_heads][head_dim]
  std::vector<float> k_cache_;
  std::vector<float> v_cache_;
  int32_t n_past_ = 0; // tokens already in the cache

  std::vector<float> hidden_; // residual stream      [tokens][hidden_dim]
  std::vector<float> normed_hidden_; // RMSNorm output [tokens][hidden_dim]
  std::vector<float> query_;         //                      [tokens][q_dim]
  std::vector<float> attn_out_;      //                      [tokens][q_dim]
  std::vector<float> gate_;          //                      [tokens][ffn_dim]
  std::vector<float> up_;            //                      [tokens][ffn_dim]
  std::vector<float> ffn_hidden_;    // SwiGLU output        [tokens][ffn_dim]
  std::vector<float> logits_;        // last-token logits    [vocab]
  std::vector<int32_t> positions_;   // RoPE position per token

  void ensure_activation_buffers(int32_t num_tokens);
  void Linear(float *out, const float *in, const TensorView &w,
              int32_t num_tokens, int32_t out_dim, int32_t in_dim) {
    ops_.linear(out, in, w, num_tokens, out_dim, in_dim, ops_.pool.get());
  }
};

} // namespace cpuinfer

#endif // CPUINFER_ENGINE_HPP_
