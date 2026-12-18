#include "cpuinfer/engine.hpp"

#include <cmath>
#include <numeric>
#include <stdexcept>

namespace cpuinfer {

Engine::Engine(const ModelWeights &weights, BackendOps backend,
               int32_t max_seq_len)
    : weights_(weights), ops_(backend), max_seq_len_(max_seq_len),
      rope_table_(RopeTable::build(max_seq_len, weights.cfg.head_dim,
                                   weights.cfg.rope_theta)) {
  logits_.resize(static_cast<size_t>(weights.cfg.vocab_size));
  const size_t cache_floats = static_cast<size_t>(weights.cfg.num_layers) *
                              static_cast<size_t>(max_seq_len) *
                              static_cast<size_t>(weights.cfg.kv_dim());
  k_cache_.resize(cache_floats);
  v_cache_.resize(cache_floats);
}

void Engine::ensure_activation_buffers(int32_t num_tokens) {
  const auto &cfg = weights_.cfg;
  const size_t n = static_cast<size_t>(num_tokens);
  auto grow = [](std::vector<float> &buf, size_t need) {
    if (buf.size() < need) {
      buf.resize(need);
    }
  };
  grow(hidden_, n * cfg.hidden_dim);
  grow(normed_hidden_, n * cfg.hidden_dim);
  grow(query_, n * cfg.q_dim());
  grow(attn_out_, n * cfg.q_dim());
  grow(gate_, n * cfg.ffn_dim);
  grow(up_, n * cfg.ffn_dim);
  grow(ffn_hidden_, n * cfg.ffn_dim);
  if (positions_.size() < n) {
    positions_.resize(n);
  }
}

std::span<const float> Engine::Forward(std::span<const int32_t> tokens,
                                       Profiler *prof) {
  const auto &cfg = weights_.cfg;
  const int32_t n = static_cast<int32_t>(tokens.size());
  if (n == 0 || n > max_seq_len_ - n_past_) {
    throw std::runtime_error("Token count is zero or the KV cache is full");
  }
  ensure_activation_buffers(n);
  // New tokens continue after the cached ones, so RoPE sees their real
  // positions.
  std::iota(positions_.begin(), positions_.begin() + n, n_past_);
  const size_t kv_dim = static_cast<size_t>(cfg.kv_dim());
  const size_t layer_cache_floats = static_cast<size_t>(max_seq_len_) * kv_dim;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
  const size_t hidden_count = static_cast<size_t>(n) * cfg.hidden_dim;

  {
    ScopedOpTimer timer(prof, OpKind::Embed);
    ops_.embed_lookup(hidden_.data(), weights_.token_embd, tokens.data(), n,
                      cfg.hidden_dim);
  }

  for (int32_t layer = 0; layer < cfg.num_layers; ++layer) {
    const auto &w = weights_.layers[static_cast<size_t>(layer)];

    // This layer's slice of the cache, and the slots for the new tokens.
    float *k_layer = k_cache_.data() + static_cast<size_t>(layer) * layer_cache_floats;
    float *v_layer = v_cache_.data() + static_cast<size_t>(layer) * layer_cache_floats;
    float *k_new = k_layer + static_cast<size_t>(n_past_) * kv_dim;
    float *v_new = v_layer + static_cast<size_t>(n_past_) * kv_dim;

    // Attention block: hidden += W_o * Attention(RMSNorm(hidden))
    {
      ScopedOpTimer timer(prof, OpKind::RmsNorm);
      ops_.rmsnorm(normed_hidden_.data(), hidden_.data(), w.attn_norm.f32(), n,
                   cfg.hidden_dim, cfg.rms_norm_eps);
    }

    // K and V go straight into the cache; only Q is temporary.
    {
      ScopedOpTimer timer(prof, OpKind::QkvProj);
      ops_.linear(query_.data(), normed_hidden_.data(), w.w_q, n, cfg.q_dim(),
                  cfg.hidden_dim);
      ops_.linear(k_new, normed_hidden_.data(), w.w_k, n, cfg.kv_dim(),
                  cfg.hidden_dim);
      ops_.linear(v_new, normed_hidden_.data(), w.w_v, n, cfg.kv_dim(),
                  cfg.hidden_dim);
    }

    if (cfg.has_qk_norm) {
      ScopedOpTimer timer(prof, OpKind::QkNorm);
      ops_.rmsnorm(query_.data(), query_.data(), w.q_norm.f32(),
                   n * cfg.num_q_heads, cfg.head_dim, cfg.rms_norm_eps);
      ops_.rmsnorm(k_new, k_new, w.k_norm.f32(), n * cfg.num_kv_heads,
                   cfg.head_dim, cfg.rms_norm_eps);
    }

    {
      ScopedOpTimer timer(prof, OpKind::Rope);
      ops_.rope(query_.data(), n, cfg.num_q_heads, cfg.head_dim,
                positions_.data(), rope_table_, cfg.rope_type);
      ops_.rope(k_new, n, cfg.num_kv_heads, cfg.head_dim, positions_.data(),
                rope_table_, cfg.rope_type);
    }

    // The new queries attend over every cached position, old and new.
    {
      ScopedOpTimer timer(prof, OpKind::Attention);
      ops_.causal_attention(attn_out_.data(), query_.data(), k_layer, v_layer,
                            n, n_past_, cfg.num_q_heads, cfg.num_kv_heads,
                            cfg.head_dim, attn_scale);
    }

    {
      ScopedOpTimer timer(prof, OpKind::OProj);
      ops_.linear(normed_hidden_.data(), attn_out_.data(), w.w_o, n,
                  cfg.hidden_dim, cfg.q_dim());
    }
    for (size_t i = 0; i < hidden_count; ++i) {
      hidden_[i] += normed_hidden_[i];
    }

    // MLP block: hidden += W_down * SwiGLU(RMSNorm(hidden))
    {
      ScopedOpTimer timer(prof, OpKind::RmsNorm);
      ops_.rmsnorm(normed_hidden_.data(), hidden_.data(), w.ffn_norm.f32(), n,
                   cfg.hidden_dim, cfg.rms_norm_eps);
    }
    {
      ScopedOpTimer timer(prof, OpKind::MlpGateUp);
      ops_.linear(gate_.data(), normed_hidden_.data(), w.w_gate, n, cfg.ffn_dim,
                  cfg.hidden_dim);
      ops_.linear(up_.data(), normed_hidden_.data(), w.w_up, n, cfg.ffn_dim,
                  cfg.hidden_dim);
      ops_.swiglu(ffn_hidden_.data(), gate_.data(), up_.data(),
                  static_cast<int64_t>(n) * cfg.ffn_dim);
    }
    {
      ScopedOpTimer timer(prof, OpKind::MlpDown);
      ops_.linear(normed_hidden_.data(), ffn_hidden_.data(), w.w_down, n,
                  cfg.hidden_dim, cfg.ffn_dim);
    }
    for (size_t i = 0; i < hidden_count; ++i) {
      hidden_[i] += normed_hidden_[i];
    }
  }

  // Only the last token's vector predicts the next token
  const float *last_hidden =
      hidden_.data() + static_cast<size_t>(n - 1) * cfg.hidden_dim;
  {
    ScopedOpTimer timer(prof, OpKind::RmsNorm);
    ops_.rmsnorm(normed_hidden_.data(), last_hidden, weights_.output_norm.f32(),
                 1, cfg.hidden_dim, cfg.rms_norm_eps);
  }
  {
    ScopedOpTimer timer(prof, OpKind::LmHead);
    ops_.linear(logits_.data(), normed_hidden_.data(), weights_.lm_head, 1,
                cfg.vocab_size, cfg.hidden_dim);
  }
  n_past_ += n;
  return logits_;
}

} // namespace cpuinfer
