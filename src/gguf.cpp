#include "cpuinfer/gguf.hpp"

#include <sys/mman.h>
#include <sys/stat.h>

#include <cstdio>
#include <stdexcept>
#include <type_traits>

#include "ggml.h"
#include "gguf.h"

namespace cpuinfer {
namespace {

template <typename T>
T ReadNumber(const gguf_context *metadata, const std::string &key, T fallback) {
  const int64_t id = gguf_find_key(metadata, key.c_str());
  if (id < 0) {
    return fallback;
  }

  switch (gguf_get_kv_type(metadata, id)) {
  case GGUF_TYPE_UINT8:
    return static_cast<T>(gguf_get_val_u8(metadata, id));
  case GGUF_TYPE_INT8:
    return static_cast<T>(gguf_get_val_i8(metadata, id));
  case GGUF_TYPE_UINT16:
    return static_cast<T>(gguf_get_val_u16(metadata, id));
  case GGUF_TYPE_INT16:
    return static_cast<T>(gguf_get_val_i16(metadata, id));
  case GGUF_TYPE_UINT32:
    return static_cast<T>(gguf_get_val_u32(metadata, id));
  case GGUF_TYPE_INT32:
    return static_cast<T>(gguf_get_val_i32(metadata, id));
  case GGUF_TYPE_UINT64:
    return static_cast<T>(gguf_get_val_u64(metadata, id));
  case GGUF_TYPE_INT64:
    return static_cast<T>(gguf_get_val_i64(metadata, id));

  case GGUF_TYPE_FLOAT32:
    if constexpr (std::is_same_v<T, float>) {
      return gguf_get_val_f32(metadata, id);
    }
    return fallback;
  case GGUF_TYPE_FLOAT64:
    if constexpr (std::is_same_v<T, float>) {
      return static_cast<float>(gguf_get_val_f64(metadata, id));
    }
    return fallback;
  default:
    return fallback;
  }
}

} // namespace

const char *GgmlTypeName(GgmlType type) {
  return ::ggml_type_name(static_cast<ggml_type>(type));
}

void GgufFile::FreeMetadata::operator()(gguf_context *metadata) const noexcept {
  gguf_free(metadata);
}

GgufFile GgufFile::Open(const std::string &path) {
  const std::unique_ptr<std::FILE, decltype(&std::fclose)> file(
      std::fopen(path.c_str(), "rb"), std::fclose);

  if (!file) {
    throw std::runtime_error("Cannot open GGUF: " + path);
  }

  struct stat info{};
  const int descriptor = fileno(file.get());

  if (fstat(descriptor, &info) != 0 || !S_ISREG(info.st_mode) ||
      info.st_size <= 0) {
    throw std::runtime_error("Expected a nonempty regular GGUF file: " + path);
  }

  GgufFile result;
  const auto size = static_cast<size_t>(info.st_size);

  void *mapping = mmap(nullptr, size, PROT_READ, MAP_SHARED, descriptor, 0);

  if (mapping == MAP_FAILED) {
    throw std::runtime_error("Cannot map GGUF: " + path);
  }

  result.mapping_ = MappedBytes(static_cast<uint8_t *>(mapping), Unmap{size});

  madvise(mapping, size, MADV_SEQUENTIAL);

  result.metadata_.reset(gguf_init_from_buffer(
      mapping, size, gguf_init_params{.no_alloc = true, .ctx = nullptr}));

  if (!result.metadata_) {
    throw std::runtime_error("Cannot read GGUF metadata: " + path);
  }

  // GGML validates increasing, contiguous tensor offsets. Check that the final
  // tensor's bytes actually fit in the mapping even in metadata-only mode.
  const int64_t count = gguf_get_n_tensors(result.metadata_.get());
  const auto *metadata = result.metadata_.get();
  const size_t data_offset = gguf_get_data_offset(metadata);

  if (count > 0) {
    const size_t last = gguf_get_tensor_offset(metadata, count - 1);
    const size_t bytes = gguf_get_tensor_size(metadata, count - 1);

    if (data_offset > size || last > size - data_offset ||
        bytes > size - data_offset - last) {
      throw std::runtime_error("GGUF tensor data extends past end of file: " +
                               path);
    }
  }

  result.path_ = path;
  return result;
}

std::string GgufFile::GetString(const std::string &key,
                                const std::string &fallback) const {
  const int64_t id = gguf_find_key(metadata_.get(), key.c_str());

  if (id < 0 || gguf_get_kv_type(metadata_.get(), id) != GGUF_TYPE_STRING) {
    return fallback;
  }

  return gguf_get_val_str(metadata_.get(), id);
}

uint64_t GgufFile::GetUnsigned(const std::string &key,
                               uint64_t fallback) const {
  return ReadNumber(metadata_.get(), key, fallback);
}

float GgufFile::GetFloat(const std::string &key, float fallback) const {
  return ReadNumber(metadata_.get(), key, fallback);
}

std::optional<GgufTensorInfo>
GgufFile::FindTensor(const std::string &name) const {

  const gguf_context *metadata = metadata_.get();
  const int64_t id = gguf_find_tensor(metadata, name.c_str());

  if (id < 0) {
    return std::nullopt;
  }

  const int64_t *shape = gguf_get_tensor_ne(metadata, id);
  static_assert(GGML_MAX_DIMS == 4);

  return GgufTensorInfo{
      .dimensions = {shape[0], shape[1], shape[2], shape[3]},
      .type = static_cast<GgmlType>(gguf_get_tensor_type(metadata, id)),
      .data = mapping_.get() + gguf_get_data_offset(metadata) +
              gguf_get_tensor_offset(metadata, id),
      .nbytes = gguf_get_tensor_size(metadata, id),
  };
}

GgufTensorInfo GgufFile::RequireTensor(const std::string &name) const {
  if (auto tensor = FindTensor(name)) {
    return *tensor;
  }

  throw std::runtime_error("Missing GGUF tensor: " + name);
}

} // namespace cpuinfer