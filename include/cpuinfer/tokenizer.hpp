#ifndef CPUINFER_TOKENIZER_HPP_
#define CPUINFER_TOKENIZER_HPP_

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

struct llama_model;
struct llama_vocab;

namespace cpuinfer {

class GgufFile;

class Tokenizer {
public:
  static Tokenizer FromGguf(const GgufFile &file);

  std::vector<int32_t> Encode(std::string_view text) const;
  std::string DecodeToken(int32_t id) const;
  bool IsEos(int32_t id) const;

private:
  struct FreeModel {
    void operator()(llama_model *model) const noexcept;
  };

  explicit Tokenizer(std::unique_ptr<llama_model, FreeModel> model);
  const llama_vocab *vocab() const;

  std::unique_ptr<llama_model, FreeModel> model_;
  int32_t end_of_text_id_ = -1;
  int32_t im_end_id_ = -1;
};

} // namespace cpuinfer

#endif // CPUINFER_TOKENIZER_HPP_