#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "cpuinfer/backend.hpp"
#include "cpuinfer/quant.hpp"

namespace cpuinfer {

RopeTable RopeTable::build(int32_t max_pos, int32_t head_dim, float theta) {
  RopeTable table;
  table.half_dim = head_dim / 2;
  table.cos_table.resize(static_cast<size_t>(max_pos) * table.half_dim);
  table.sin_table.resize(static_cast<size_t>(max_pos) * table.half_dim);

  std::vector<double> inv_freq(table.half_dim);
  for (int32_t pair = 0; pair < table.half_dim; ++pair) {
    const double exponent =
        (2.0 * static_cast<double>(pair)) / static_cast<double>(head_dim);
    inv_freq[pair] = 1.0 / std::pow(static_cast<double>(theta), exponent);
  }

  for (int32_t pos = 0; pos < max_pos; ++pos) {
    const size_t row_base = static_cast<size_t>(pos) * table.half_dim;
    for (int32_t pair = 0; pair < table.half_dim; ++pair) {
      const double angle = static_cast<double>(pos) * inv_freq[pair];
      table.cos_table[row_base + pair] = static_cast<float>(std::cos(angle));
      table.sin_table[row_base + pair] = static_cast<float>(std::sin(angle));
    }
  }
  return table;
}

namespace {

void scalar_rmsnorm(float *out, const float *input, const float *weight,
                    int32_t num_rows, int32_t dim, float eps) {
  for (int32_t row = 0; row < num_rows; ++row) {
    const float *in_row = input + static_cast<size_t>(row) * dim;
    float *out_row = out + static_cast<size_t>(row) * dim;

    double sum_sq = 0.0;
    for (int32_t i = 0; i < dim; ++i) {
      const double val = static_cast<double>(in_row[i]);
      sum_sq += val * val;
    }

    const float inv_rms =
        static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(dim) +
                                           static_cast<double>(eps)));
    for (int32_t i = 0; i < dim; ++i) {
      out_row[i] = in_row[i] * inv_rms * weight[i];
    }
  }
}

void scalar_rope(float *vecs, int32_t num_tokens, int32_t num_heads,
                 int32_t head_dim, const int32_t *positions,
                 const RopeTable &table, RopeType type) {
  const int32_t half_dim = head_dim / 2;
  for (int32_t tok = 0; tok < num_tokens; ++tok) {
    const int32_t pos = positions[tok];
    const float *cos_row =
        table.cos_table.data() + static_cast<size_t>(pos) * half_dim;
    const float *sin_row =
        table.sin_table.data() + static_cast<size_t>(pos) * half_dim;

    for (int32_t head = 0; head < num_heads; ++head) {
      float *head_vec =
          vecs + (static_cast<size_t>(tok) * num_heads + head) * head_dim;

      if (type == RopeType::NEOX) {
        for (int32_t pair = 0; pair < half_dim; ++pair) {
          const float x0 = head_vec[pair];
          const float x1 = head_vec[pair + half_dim];
          head_vec[pair] = x0 * cos_row[pair] - x1 * sin_row[pair];
          head_vec[pair + half_dim] = x0 * sin_row[pair] + x1 * cos_row[pair];
        }

      } else {
        for (int32_t pair = 0; pair < half_dim; ++pair) {
          const float x0 = head_vec[2 * pair];
          const float x1 = head_vec[2 * pair + 1];
          head_vec[2 * pair] = x0 * cos_row[pair] - x1 * sin_row[pair];
          head_vec[2 * pair + 1] = x0 * sin_row[pair] + x1 * cos_row[pair];
        }
      }
    }
  }
}

void scalar_linear(float *out, const float *activations,
                   const TensorView &weights, int32_t num_tokens,
                   int32_t out_dim, int32_t in_dim, ThreadPool * /*pool*/) {
  // Reference path: Q8_0 rows are expanded back to floats, then everything is
  // plain float math. Slow, but it shows what the fast kernels should produce.
  std::vector<float> row_buf;
  if (weights.type == GgmlType::Q8_0) {
    row_buf.resize(static_cast<size_t>(in_dim));
  } else if (weights.type != GgmlType::F32) {
    throw std::runtime_error(
        std::string("scalar backend supports F32 and Q8_0 weights, got ") +
        GgmlTypeName(weights.type));
  }
  const size_t blocks_per_row = static_cast<size_t>(in_dim) / kQ8BlockSize;

  for (int32_t col = 0; col < out_dim; ++col) {
    const float *w_row;
    if (weights.type == GgmlType::Q8_0) {
      DequantizeRowQ8_0(static_cast<const BlockQ8_0 *>(weights.data) +
                            static_cast<size_t>(col) * blocks_per_row,
                        row_buf.data(), in_dim);
      w_row = row_buf.data();
    } else {
      w_row = weights.f32() + static_cast<size_t>(col) * in_dim;
    }
    for (int32_t tok = 0; tok < num_tokens; ++tok) {
      const float *act_row = activations + static_cast<size_t>(tok) * in_dim;
      float acc = 0.0f;
      for (int32_t k = 0; k < in_dim; ++k) {
        acc += act_row[k] * w_row[k];
      }
      out[static_cast<size_t>(tok) * out_dim + col] = acc;
    }
  }
}

// out = silu(gate) * up, where silu(x) = x / (1 + exp(-x))
void scalar_swiglu(float *out, const float *gate, const float *up,
                   int64_t count) {
  for (int64_t i = 0; i < count; ++i) {
    out[i] = (gate[i] / (1.0f + std::exp(-gate[i]))) * up[i];
  }
}

void scalar_embed_lookup(float *out, const TensorView &token_embd,
                         const int32_t *tokens, int32_t num_tokens,
                         int32_t hidden_dim) {
  for (int32_t tok = 0; tok < num_tokens; ++tok) {
    const size_t row = static_cast<size_t>(tokens[tok]);
    float *dst = out + static_cast<size_t>(tok) * hidden_dim;
    if (token_embd.type == GgmlType::F32) {
      std::memcpy(dst, token_embd.f32() + row * hidden_dim,
                  static_cast<size_t>(hidden_dim) * sizeof(float));
    } else if (token_embd.type == GgmlType::Q8_0) {
      const size_t blocks_per_row = static_cast<size_t>(hidden_dim) / kQ8BlockSize;
      DequantizeRowQ8_0(static_cast<const BlockQ8_0 *>(token_embd.data) +
                            row * blocks_per_row,
                        dst, hidden_dim);
    } else {
      throw std::runtime_error(
          std::string("embed_lookup supports F32 and Q8_0, got ") +
          GgmlTypeName(token_embd.type));
    }
  }
}

void scalar_causal_attention(float *out, const float *q, const float *k,
                             const float *v, int32_t num_new, int32_t n_past,
                             int32_t num_q_heads, int32_t num_kv_heads,
                             int32_t head_dim, float scale) {
  const int32_t gqa_group = num_q_heads / num_kv_heads;
  std::vector<float> scores(static_cast<size_t>(n_past + num_new));

  for (int32_t kv_head = 0; kv_head < num_kv_heads; ++kv_head) {
    for (int32_t g = 0; g < gqa_group; ++g) {
      const int32_t q_head = kv_head * gqa_group + g;

      for (int32_t tok = 0; tok < num_new; ++tok) {
        const float *q_vec =
            q + (static_cast<size_t>(tok) * num_q_heads + q_head) * head_dim;
        // This token sits at position n_past + tok and sees everything up to
        // and including itself.
        const int32_t last_pos = n_past + tok;

        // 1. Score every position up to and including this one.
        float max_score = -std::numeric_limits<float>::infinity();
        for (int32_t k_pos = 0; k_pos <= last_pos; ++k_pos) {
          const float *k_vec =
              k +
              (static_cast<size_t>(k_pos) * num_kv_heads + kv_head) * head_dim;
          float dot = 0.0f;
          for (int32_t d = 0; d < head_dim; ++d) {
            dot += q_vec[d] * k_vec[d];
          }
          const float score = dot * scale;
          scores[static_cast<size_t>(k_pos)] = score;
          if (score > max_score) {
            max_score = score;
          }
        }

        // 2. Softmax: positive weights that add up to 1.
        double sum_exp = 0.0;
        for (int32_t k_pos = 0; k_pos <= last_pos; ++k_pos) {
          const float weight =
              std::exp(scores[static_cast<size_t>(k_pos)] - max_score);
          scores[static_cast<size_t>(k_pos)] = weight;
          sum_exp += static_cast<double>(weight);
        }
        const float inv_sum = static_cast<float>(1.0 / sum_exp);
        for (int32_t k_pos = 0; k_pos <= last_pos; ++k_pos) {
          scores[static_cast<size_t>(k_pos)] *= inv_sum;
        }

        // 3. Output: the weighted average of the value vectors.
        float *out_vec =
            out + (static_cast<size_t>(tok) * num_q_heads + q_head) * head_dim;
        std::memset(out_vec, 0, static_cast<size_t>(head_dim) * sizeof(float));
        for (int32_t k_pos = 0; k_pos <= last_pos; ++k_pos) {
          const float *v_vec =
              v +
              (static_cast<size_t>(k_pos) * num_kv_heads + kv_head) * head_dim;
          const float prob = scores[static_cast<size_t>(k_pos)];
          for (int32_t d = 0; d < head_dim; ++d) {
            out_vec[d] += prob * v_vec[d];
          }
        }
      }
    }
  }
}

} // namespace

BackendOps MakeScalarBackend() {
  BackendOps ops;
  ops.name = "scalar";
  ops.rmsnorm = scalar_rmsnorm;
  ops.rope = scalar_rope;
  ops.linear = scalar_linear;
  ops.swiglu = scalar_swiglu;
  ops.embed_lookup = scalar_embed_lookup;
  ops.causal_attention = scalar_causal_attention;
  return ops;
}

} // namespace cpuinfer
