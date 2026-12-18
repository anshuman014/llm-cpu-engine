#ifndef CPUINFER_MODEL_HPP_
#define CPUINFER_MODEL_HPP_

#include <cstdint>
#include <vector>

#include "cpuinfer/gguf.hpp"

namespace cpuinfer {

enum class RopeType {
  NEOX = 0, // split-half pairs (j, j + head_dim/2): Qwen3, GPT-NeoX
  NORM = 1, // adjacent pairs (2j, 2j+1): Llama GGUF
};

struct ModelConfig {
  int32_t vocab_size = 0;
  int32_t hidden_dim = 0;
  int32_t ffn_dim = 0;
  int32_t num_layers = 0;
  int32_t num_q_heads = 0;
  int32_t num_kv_heads = 0;
  int32_t head_dim = 0;
  float rope_theta = 10000.0f;
  float rms_norm_eps = 1e-6f;
  RopeType rope_type = RopeType::NEOX;
  bool has_qk_norm = false;

  int32_t q_dim() const { return num_q_heads * head_dim; }
  int32_t kv_dim() const { return num_kv_heads * head_dim; }
};

struct TensorView {
  const void *data = nullptr;
  GgmlType type = GgmlType::F32;
  int64_t in_dim = 0;
  int64_t out_dim = 0;
  size_t nbytes = 0;

  const float *f32() const { return static_cast<const float *>(data); }
};

struct LayerWeights {
  TensorView attn_norm; // [hidden_dim]
  TensorView w_q;       // [q_dim, hidden_dim]
  TensorView w_k;       // [kv_dim, hidden_dim]
  TensorView w_v;       // [kv_dim, hidden_dim]
  TensorView w_o;       // [hidden_dim, q_dim]
  TensorView q_norm;    // [head_dim] (optional: Qwen3)
  TensorView k_norm;    // [head_dim] (optional: Qwen3)
  TensorView ffn_norm;  // [hidden_dim]
  TensorView w_gate;    // [ffn_dim, hidden_dim]
  TensorView w_up;      // [ffn_dim, hidden_dim]
  TensorView w_down;    // [hidden_dim, ffn_dim]
};

struct ModelWeights {
  ModelConfig cfg;
  TensorView token_embd;  // [vocab_size, hidden_dim]
  TensorView output_norm; // [hidden_dim]
  TensorView lm_head;     // [vocab_size, hidden_dim] (token_embd when tied)
  std::vector<LayerWeights> layers;

  static ModelWeights LoadFromGguf(const GgufFile &gguf);
};

} // namespace cpuinfer

#endif // CPUINFER_MODEL_HPP_
