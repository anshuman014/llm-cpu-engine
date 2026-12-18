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
  Engine engine(weights, MakeScalarBackend());

  std::vector<int32_t> tokens = tokenizer.Encode(prompt);
  WriteText(prompt);

  Profiler prof;
  Profiler *prof_ptr = profile ? &prof : nullptr;
  const auto start = std::chrono::steady_clock::now();
  int32_t generated = 0;
  for (; generated < max_tokens; ++generated) {
    const std::span<const float> logits = engine.Forward(tokens, prof_ptr);

    if (generated == 0 && !dump_logits_path.empty()) {
      std::ofstream out(dump_logits_path, std::ios::binary);
      out.write(reinterpret_cast<const char *>(logits.data()),
                static_cast<std::streamsize>(logits.size_bytes()));
    }

    const int32_t next = Argmax(logits);
    if (tokenizer.IsEos(next)) {
      break;
    }
    WriteText(tokenizer.DecodeToken(next));
    tokens.push_back(next);
  }

  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  std::printf("\n\n%d tokens in %.2f s = %.3f tok/s\n", generated, seconds,
              generated / seconds);
  if (profile) {
    prof.print_report("all forward passes");
  }
  return 0;
}
