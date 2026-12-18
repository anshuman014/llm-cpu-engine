// KV cache consistency check.
//
// Feeding a prompt all at once, in uneven chunks, or one token at a time must
// give bit-identical logits for the last token: each token's math does not
// depend on which call it arrives in. This exercises the path main never takes
// on its own: several new tokens while the cache already holds some.
//
// Usage: llm-cpu-engine-check --model <gguf> [--backend scalar|neon]

#include <cstdio>
#include <cstring>
#include <span>
#include <string>
#include <vector>

#include "CLI/CLI.hpp"
#include "cpuinfer/backend.hpp"
#include "cpuinfer/engine.hpp"
#include "cpuinfer/gguf.hpp"
#include "cpuinfer/model.hpp"
#include "cpuinfer/tokenizer.hpp"
#include "llama.h"

using namespace cpuinfer;

namespace {

// Runs the tokens through a fresh sequence, split into calls of the given
// sizes (cycled), and returns the last token's logits.
std::vector<float> RunInChunks(Engine &engine, std::span<const int32_t> tokens,
                               const std::vector<int> &chunk_sizes) {
  engine.Reset();
  std::span<const float> logits;
  size_t pos = 0;
  for (size_t i = 0; pos < tokens.size(); ++i) {
    const size_t want = static_cast<size_t>(chunk_sizes[i % chunk_sizes.size()]);
    const size_t take = std::min(want, tokens.size() - pos);
    logits = engine.Forward(tokens.subspan(pos, take));
    pos += take;
  }
  return {logits.begin(), logits.end()};
}

} // namespace

int main(int argc, char **argv) {
  CLI::App cli{"Check that chunked and token-by-token prefill match"};
  std::string model_path;
  std::string backend_name = "neon";
  cli.add_option("--model", model_path, "Path to a GGUF file")->required();
  cli.add_option("--backend", backend_name, "Matmul kernels to use")
      ->check(CLI::IsMember({"scalar", "neon"}));
  CLI11_PARSE(cli, argc, argv);
  llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);

  const GgufFile file = GgufFile::Open(model_path);
  const Tokenizer tokenizer = Tokenizer::FromGguf(file);
  const ModelWeights weights = ModelWeights::LoadFromGguf(file);
  Engine engine(weights, backend_name == "scalar"
                             ? MakeScalarBackend()
                             : MakeNeonBackend(ThreadPool::DefaultThreadCount()));

  const std::vector<int32_t> tokens = tokenizer.Encode(
      "The quick brown fox jumps over the lazy dog. A KV cache stores the keys "
      "and values of earlier tokens so that each new token is cheap.");
  std::printf("prompt: %zu tokens, backend: %s\n", tokens.size(),
              backend_name.c_str());

  const std::vector<float> whole = RunInChunks(engine, tokens, {1 << 30});
  const struct {
    const char *name;
    std::vector<int> sizes;
  } cases[] = {
      {"chunks of 5", {5}},
      {"uneven chunks 3,1,7,2", {3, 1, 7, 2}},
      {"one token at a time", {1}},
  };

  int failures = 0;
  for (const auto &c : cases) {
    const std::vector<float> got = RunInChunks(engine, tokens, c.sizes);
    const bool same =
        std::memcmp(got.data(), whole.data(), got.size() * sizeof(float)) == 0;
    std::printf("  %-24s %s\n", c.name, same ? "identical" : "MISMATCH");
    failures += same ? 0 : 1;
  }
  std::printf(failures == 0 ? "PASS\n" : "FAIL\n");
  return failures == 0 ? 0 : 1;
}
