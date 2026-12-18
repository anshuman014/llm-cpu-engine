#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "CLI/CLI.hpp"
#include "cpuinfer/backend.hpp"
#include "cpuinfer/engine.hpp"
#include "cpuinfer/gguf.hpp"
#include "cpuinfer/model.hpp"
#include "cpuinfer/profiler.hpp"
#include "cpuinfer/tokenizer.hpp"
#include "llama.h"

using namespace cpuinfer;

namespace {

int32_t Argmax(std::span<const float> logits) {
  int32_t best = 0;
  for (int32_t i = 1; i < static_cast<int32_t>(logits.size()); ++i) {
    if (logits[i] > logits[best]) {
      best = i;
    }
  }
  return best;
}

void WriteText(const std::string &text) {
  std::fwrite(text.data(), 1, text.size(), stdout);
  std::fflush(stdout);
}

} // namespace

int main(int argc, char **argv) {
  CLI::App cli{"Run a language model on the CPU"};
  std::string model_path;
  std::string prompt = "The capital of France is";
  int32_t max_tokens = 16;
  bool profile = false;
  std::string dump_logits_path;
  std::string backend_name = "neon";
  cli.add_option("--backend", backend_name, "Matmul kernels to use")
      ->check(CLI::IsMember({"scalar", "neon"}));
  int32_t num_threads = ThreadPool::DefaultThreadCount();
  cli.add_option("--threads", num_threads,
                 "Threads for the neon backend (default: all cores)")
      ->check(CLI::Range(1, 64));
  std::string q8_act = "int8";
  cli.add_option("--q8-act", q8_act,
                 "Q8_0 matmul: int8 (round activations, faster) or float "
                 "(keep activations in float, more accurate)")
      ->check(CLI::IsMember({"int8", "float"}));
  cli.add_option("--model", model_path, "Path to a GGUF file")->required();
  cli.add_option("--prompt", prompt, "Text to continue");
  cli.add_option("--max-tokens", max_tokens, "How many tokens to generate");
  cli.add_flag("--profile", profile, "Print where the time went");
  cli.add_option("--dump-logits", dump_logits_path,
                 "Write the first step's scores to this file");
  CLI11_PARSE(cli, argc, argv);

  llama_log_set(
      [](ggml_log_level level, const char *message, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) {
          std::fputs(message, stderr);
        }
      },
      nullptr);

  const GgufFile file = GgufFile::Open(model_path);
  const Tokenizer tokenizer = Tokenizer::FromGguf(file);
  const ModelWeights weights = ModelWeights::LoadFromGguf(file);
  const BackendOps backend =
      backend_name == "scalar" ? MakeScalarBackend() : MakeNeonBackend(num_threads, q8_act == "float");
  Engine engine(weights, backend);

  const std::vector<int32_t> prompt_tokens = tokenizer.Encode(prompt);
  WriteText(prompt);

  using Clock = std::chrono::steady_clock;
  auto seconds_since = [](Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
  };

  Profiler prefill_prof;
  Profiler decode_prof;
  engine.Reset();

  // Prefill: the whole prompt in one pass fills the KV cache and gives the
  // scores for the first new token.
  const auto start = Clock::now();
  std::span<const float> logits =
      engine.Forward(prompt_tokens, profile ? &prefill_prof : nullptr);
  const double prefill_seconds = seconds_since(start);

  if (!dump_logits_path.empty()) {
    std::ofstream out(dump_logits_path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(logits.data()),
              static_cast<std::streamsize>(logits.size_bytes()));
  }

  // Decode: one token per pass; everything before it comes from the cache.
  const auto decode_start = Clock::now();
  int32_t generated = 0;
  int32_t decode_steps = 0;
  while (generated < max_tokens) {
    const int32_t next = Argmax(logits);
    if (tokenizer.IsEos(next)) {
      break;
    }
    WriteText(tokenizer.DecodeToken(next));
    ++generated;
    if (generated == max_tokens) {
      break; // no need to score a token we will not print
    }
    logits = engine.Forward({&next, 1}, profile ? &decode_prof : nullptr);
    ++decode_steps;
  }
  const double decode_seconds = seconds_since(decode_start);
  const double total_seconds = seconds_since(start);

  std::printf("\n\n");
  std::printf("prefill: %zu tokens in %.3f s (time to first token)\n",
              prompt_tokens.size(), prefill_seconds);
  std::printf("decode : %d steps in %.3f s = %.3f tok/s (%.1f ms/token)\n",
              decode_steps, decode_seconds,
              decode_steps > 0 ? decode_steps / decode_seconds : 0.0,
              decode_steps > 0 ? 1e3 * decode_seconds / decode_steps : 0.0);
  std::printf("total  : %d tokens in %.2f s = %.3f tok/s\n", generated,
              total_seconds, generated / total_seconds);
  std::printf("kv cache: %.1f MB\n", engine.kv_cache_bytes() / (1024.0 * 1024.0));
  std::printf("backend: %s, %d thread(s)\n", backend.name,
              backend.pool ? backend.pool->size() : 1);
  if (profile) {
    prefill_prof.print_report("prefill");
    decode_prof.print_report("decode");
  }
  return 0;
}
