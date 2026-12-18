#ifndef CPUINFER_GGUF_HPP_
#define CPUINFER_GGUF_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "cpuinfer/mapped_bytes.hpp"

struct gguf_context;

namespace cpuinfer {

enum class GgmlType : uint32_t {
  F32 = 0,
  F16 = 1,
  Q4_0 = 2,
  Q8_0 = 8,
  Q4_K = 12,
  Q6_K = 14,
};

const char *GgmlTypeName(GgmlType type);

struct GgufTensorInfo {
  // GGUF stores the contiguous axis first. Missing axes have extent one.
  std::array<int64_t, 4> dimensions;
  GgmlType type;
  const void *data;
  size_t nbytes;
};

class GgufFile {
public:
  static GgufFile Open(const std::string &path);

  std::string GetString(const std::string &key,
                        const std::string &fallback = "") const;

  uint64_t GetUnsigned(const std::string &key, uint64_t fallback = 0) const;
  float GetFloat(const std::string &key, float fallback = 0) const;

  std::optional<GgufTensorInfo> FindTensor(const std::string &name) const;
  GgufTensorInfo RequireTensor(const std::string &name) const;

private:
  friend class Tokenizer;

  struct FreeMetadata {
    void operator()(gguf_context *metadata) const noexcept;
  };

  GgufFile() = default;

  std::string path_;
  MappedBytes mapping_;
  std::unique_ptr<gguf_context, FreeMetadata> metadata_;
};

} // namespace cpuinfer

#endif // CPUINFER_GGUF_HPP_