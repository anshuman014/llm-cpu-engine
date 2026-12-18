#include "cpuinfer/tokenizer.hpp"

#include <array>
#include <limits>
#include <stdexcept>
#include <utility>

#include "cpuinfer/gguf.hpp"
#include "llama.h"

namespace cpuinfer {

void Tokenizer::FreeModel::operator()(llama_model *model) const noexcept {
  llama_model_free(model);
}

Tokenizer::Tokenizer(std::unique_ptr<llama_model, FreeModel> model)
    : model_(std::move(model)) {
  const auto end_of_text = Encode("<|endoftext|>");
  if (end_of_text.size() == 1) {
    end_of_text_id_ = end_of_text.front();
  }
  const auto im_end = Encode("<|im_end|>");
  if (im_end.size() == 1) {
    im_end_id_ = im_end.front();
  }
}

Tokenizer Tokenizer::FromGguf(const GgufFile &file) {
  auto params = llama_model_default_params();
  params.vocab_only = true;
  params.n_gpu_layers = 0;

  std::unique_ptr<llama_model, FreeModel> model(llama_model_init_from_user(
      file.metadata_.get(), nullptr, nullptr, params));
  if (!model) {
    throw std::runtime_error("Cannot load GGUF vocabulary: " + file.path_);
  }
  return Tokenizer(std::move(model));
}

const llama_vocab *Tokenizer::vocab() const {
  return llama_model_get_vocab(model_.get());
}

std::vector<int32_t> Tokenizer::Encode(std::string_view text) const {
  if (text.empty()) {
    return {};
  }
  if (text.size() > std::numeric_limits<int32_t>::max()) {
    throw std::length_error("Prompt is too large to tokenize");
  }
  const int32_t length = static_cast<int32_t>(text.size());

  std::vector<int32_t> tokens(text.size());
  auto tokenize = [&] {
    return llama_tokenize(vocab(), text.data(), length, tokens.data(),
                          static_cast<int32_t>(tokens.size()),
                          /*add_special=*/false, /*parse_special=*/true);
  };

  int32_t count = tokenize();
  if (count == std::numeric_limits<int32_t>::min()) {
    throw std::length_error("Prompt has too many tokens");
  }
  if (count < 0) {
    tokens.resize(static_cast<size_t>(-count));
    count = tokenize();
  }
  if (count < 0) {
    throw std::runtime_error("Could not tokenize prompt");
  }
  tokens.resize(static_cast<size_t>(count));
  return tokens;
}

std::string Tokenizer::DecodeToken(int32_t id) const {
  if (id < 0 || id >= llama_vocab_n_tokens(vocab())) {
    return {};
  }

  std::array<char, 64> buffer;
  const int32_t length = llama_token_to_piece(
      vocab(), id, buffer.data(), static_cast<int32_t>(buffer.size()),
      /*lstrip=*/0, /*special=*/true);
  if (length >= 0) {
    return std::string(buffer.data(), static_cast<size_t>(length));
  }

  // The return value gives the exact byte count for a piece that did not fit.
  std::string piece(static_cast<size_t>(-length), '\0');
  if (llama_token_to_piece(vocab(), id, piece.data(), -length, 0, true) !=
      -length) {
    throw std::runtime_error("Could not decode vocabulary piece");
  }
  return piece;
}

bool Tokenizer::IsEos(int32_t id) const {
  return id >= 0 && (id == llama_vocab_eos(vocab()) || id == end_of_text_id_ ||
                     id == im_end_id_);
}

} // namespace cpuinfer