#ifndef CPUINFER_PROFILER_HPP_
#define CPUINFER_PROFILER_HPP_

#include <sys/resource.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>

namespace cpuinfer {

enum class OpKind : size_t {
  Embed = 0,
  RmsNorm,
  QkvProj,
  QkNorm,
  Rope,
  Attention,
  OProj,
  MlpGateUp,
  MlpDown,
  LmHead,
  Count
};

struct Profiler {
  uint64_t ns[static_cast<size_t>(OpKind::Count)] = {};
  uint64_t calls[static_cast<size_t>(OpKind::Count)] = {};

  static uint64_t now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
  }

  static double peak_rss_mb() {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
  }

  void print_report(const char *title) const {
    static constexpr std::array names{
        "embed",     "rmsnorm", "qkv_proj",           "qk_norm",  "rope",
        "attention", "o_proj",  "mlp_gate_up_swiglu", "mlp_down", "lm_head"};
    static_assert(names.size() == static_cast<size_t>(OpKind::Count));

    uint64_t total = 0;
    for (size_t i = 0; i < static_cast<size_t>(OpKind::Count); ++i) {
      total += ns[i];
    }
    std::fprintf(stderr,
                 "\n=== PROFILER: %s (total=%.2f ms, peak_rss=%.1f MB) ===\n",
                 title, total / 1e6, peak_rss_mb());
    for (size_t i = 0; i < static_cast<size_t>(OpKind::Count); ++i) {
      if (calls[i] == 0) {
        continue;
      }
      double ms = ns[i] / 1e6;
      double pct = total > 0 ? (100.0 * ns[i] / total) : 0.0;
      std::fprintf(stderr,
                   "  %-14s : %9.2f ms (%5.1f%%)  [%llu calls, %.1f us/call]\n",
                   names[i], ms, pct, (unsigned long long)calls[i],
                   (ns[i] / 1e3) / calls[i]);
    }
  }
};

struct ScopedOpTimer {
  Profiler *profiler;
  OpKind kind;
  uint64_t start_ns;

  ScopedOpTimer(Profiler *prof, OpKind op_kind)
      : profiler(prof), kind(op_kind), start_ns(0) {
    if (profiler) {
      start_ns = Profiler::now_ns();
    }
  }
  ~ScopedOpTimer() {
    if (profiler) {
      const uint64_t elapsed_ns = Profiler::now_ns() - start_ns;
      profiler->ns[static_cast<size_t>(kind)] += elapsed_ns;
      profiler->calls[static_cast<size_t>(kind)] += 1;
    }
  }
};

} // namespace cpuinfer

#endif // CPUINFER_PROFILER_HPP_