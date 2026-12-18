#include "cpuinfer/model.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>

namespace cpuinfer {

namespace {

TensorView ToTensorView(const GgufTensorInfo &info) {
  TensorView view;
  view.data = info.data;
  view.type = info.type;
  view.in_dim = info.dimensions[0];
  view.out_dim = info.dimensions[1];
  view.nbytes = info.nbytes;
  return view;
}

void CheckMatrixShape(const TensorView &view, int64_t expected_in_dim,
                      int64_t expected_out_dim, const std::string &name) {
  constexpr std::array supported = {GgmlType::F32,  GgmlType::F16,
                                    GgmlType::Q4_0, GgmlType::Q8_0,
                                    GgmlType::Q4_K, GgmlType::Q6_K};
  if (std::ranges::find(supported, view.type) == supported.end()) {
    throw std::runtime_error("Unsupported weight format in " + name);
  }
  if (view.type == GgmlType::Q8_0 && view.in_dim % 32 != 0) {
    throw std::runtime_error("Q8_0 rows must be a multiple of 32 in " + name);
  }

  if (view.in_dim != expected_in_dim || view.out_dim != expected_out_dim) {
    throw std::runtime_error("Tensor shape mismatch for " + name + ": got [" +
                             std::to_string(view.in_dim) + "," +
                             std::to_string(view.out_dim) + "], expected [" +
                             std::to_string(expected_in_dim) + "," +
                             std::to_string(expected_out_dim) + "]");
  }
}

void CheckNormVector(const TensorView &view, int64_t expected_dim,
                     const std::string &name) {
  if (view.type != GgmlType::F32) {
    throw std::runtime_error("Norm tensor must be F32: " + name);
  }
  if (view.in_dim != expected_dim || view.out_dim != 1) {
    throw std::runtime_error("Norm tensor shape mismatch for " + name);
  }
}

} // namespace

ModelWeights ModelWeights::LoadFromGguf(const GgufFile &gguf) {
  ModelWeights weights;
  auto &cfg = weights.cfg;

  const std::string arch = gguf.GetString("general.architecture", "llama");
  auto arch_key = [&](const std::string &suffix) {
    return arch + "." + suffix;
  };

  cfg.hidden_dim =
      static_cast<int32_t>(gguf.GetUnsigned(arch_key("embedding_length"), 0));
  cfg.ffn_dim = static_cast<int32_t>(
      gguf.GetUnsigned(arch_key("feed_forward_length"), 0));
  cfg.num_layers =
      static_cast<int32_t>(gguf.GetUnsigned(arch_key("block_count"), 0));
  cfg.num_q_heads = static_cast<int32_t>(
      gguf.GetUnsigned(arch_key("attention.head_count"), 0));
  cfg.num_kv_heads = static_cast<int32_t>(
      gguf.GetUnsigned(arch_key("attention.head_count_kv"), cfg.num_q_heads));

  cfg.head_dim = static_cast<int32_t>(gguf.GetUnsigned(
      arch_key("attention.key_length"),
      cfg.num_q_heads > 0 ? cfg.hidden_dim / cfg.num_q_heads : 0));
  const int32_t rope_dims = static_cast<int32_t>(
      gguf.GetUnsigned(arch_key("rope.dimension_count"), cfg.head_dim));
  cfg.rope_theta = gguf.GetFloat(arch_key("rope.freq_base"), 10000.0f);
  cfg.rms_norm_eps =
      gguf.GetFloat(arch_key("attention.layer_norm_rms_epsilon"), 1e-6f);

  if (cfg.hidden_dim <= 0 || cfg.ffn_dim <= 0 || cfg.num_layers <= 0 ||
      cfg.num_q_heads <= 0 || cfg.num_kv_heads <= 0 || cfg.head_dim <= 0 ||
      (cfg.head_dim % 2 != 0) || (cfg.num_q_heads % cfg.num_kv_heads != 0)) {
    throw std::runtime_error("Invalid model hyperparameters in GGUF");
  }

  if (rope_dims != cfg.head_dim) {
    throw std::runtime_error(
        "Partial RoPE (rope_dims != head_dim) is not yet supported");
  }
  if (gguf.FindTensor("blk.0.attn_q.bias")) {
    throw std::runtime_error(
        "Models with Q/K/V attention biases (e.g. Qwen2) are not yet "
        "supported");
  }

  cfg.rope_type = (arch == "qwen3") ? RopeType::NEOX : RopeType::NORM;

  weights.token_embd = ToTensorView(gguf.RequireTensor("token_embd.weight"));
  cfg.vocab_size = static_cast<int32_t>(weights.token_embd.out_dim);
  if (cfg.vocab_size <= 0) {
    throw std::runtime_error("Invalid vocab size in token_embd.weight");
  }
  CheckMatrixShape(weights.token_embd, cfg.hidden_dim, cfg.vocab_size,
                   "token_embd.weight");

  weights.output_norm = ToTensorView(gguf.RequireTensor("output_norm.weight"));
  CheckNormVector(weights.output_norm, cfg.hidden_dim, "output_norm.weight");

  if (const auto output_tensor = gguf.FindTensor("output.weight")) {
    weights.lm_head = ToTensorView(*output_tensor);
    CheckMatrixShape(weights.lm_head, cfg.hidden_dim, cfg.vocab_size,
                     "output.weight");
  } else {
    weights.lm_head = weights.token_embd;
  }

  cfg.has_qk_norm = gguf.FindTensor("blk.0.attn_q_norm.weight").has_value();

  weights.layers.resize(static_cast<size_t>(cfg.num_layers));
  for (int32_t layer_idx = 0; layer_idx < cfg.num_layers; ++layer_idx) {
    const std::string prefix = "blk." + std::to_string(layer_idx) + ".";
    auto &layer = weights.layers[static_cast<size_t>(layer_idx)];

    auto matrix = [&](const char *suffix, int64_t in, int64_t out) {
      const std::string name = prefix + suffix;
      const TensorView view = ToTensorView(gguf.RequireTensor(name));
      CheckMatrixShape(view, in, out, name);
      return view;
    };
    auto norm = [&](const char *suffix, int64_t dim) {
      const std::string name = prefix + suffix;
      const TensorView view = ToTensorView(gguf.RequireTensor(name));
      CheckNormVector(view, dim, name);
      return view;
    };

    layer.attn_norm = norm("attn_norm.weight", cfg.hidden_dim);
    layer.w_q = matrix("attn_q.weight", cfg.hidden_dim, cfg.q_dim());
    layer.w_k = matrix("attn_k.weight", cfg.hidden_dim, cfg.kv_dim());
    layer.w_v = matrix("attn_v.weight", cfg.hidden_dim, cfg.kv_dim());
    layer.w_o = matrix("attn_output.weight", cfg.q_dim(), cfg.hidden_dim);
    if (cfg.has_qk_norm) {
      layer.q_norm = norm("attn_q_norm.weight", cfg.head_dim);
      layer.k_norm = norm("attn_k_norm.weight", cfg.head_dim);
    }
    layer.ffn_norm = norm("ffn_norm.weight", cfg.hidden_dim);
    layer.w_gate = matrix("ffn_gate.weight", cfg.hidden_dim, cfg.ffn_dim);
    layer.w_up = matrix("ffn_up.weight", cfg.hidden_dim, cfg.ffn_dim);
    layer.w_down = matrix("ffn_down.weight", cfg.ffn_dim, cfg.hidden_dim);
  }

  return weights;
}

} // namespace cpuinfer
