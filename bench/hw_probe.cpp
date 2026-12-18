// Actual Probe that does a lot more

#include <arm_neon.h>
#include <pthread.h>
#include <pthread/qos.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

#include "../include/cpuinfer/amx.hpp"

namespace {

using Clock = std::chrono::steady_clock;
static double now_sec() {
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}
static void set_qos(qos_class_t qos) { pthread_set_qos_class_self_np(qos, 0); }

static void *aligned_alloc_page(size_t bytes) {
  void *p = nullptr;
  size_t sz = (bytes + 16383) & ~size_t(16383);
  if (posix_memalign(&p, 16384, sz) != 0) {
    std::perror("posix_memalign");
    std::exit(1);
  }
  return p;
}

// Independent dependency chains expose throughput rather than latency.
template <int updates, typename Seed, typename Step>
[[clang::noinline]] auto NeonThroughput(uint64_t iters, Seed seed, Step step) {
  std::array<decltype(seed(0)), 16> acc;
#pragma clang loop unroll(full)
  for (int lane = 0; lane < 16; ++lane) {
    acc[lane] = seed(lane);
    // Keep equal starting values in separate registers.
    asm volatile("" : "+w"(acc[lane]));
  }
  for (uint64_t i = 0; i < iters; ++i) {
#pragma clang loop unroll(full)
    for (int j = 0; j < updates; ++j) {
#pragma clang loop unroll(full)
      for (int lane = 0; lane < 16; ++lane) {
        acc[lane] = step(acc[lane]);
      }
    }
  }
  // The sum keeps every dependency chain live.
  return std::reduce(acc.begin(), acc.end(), decltype(seed(0)){});
}

float kernel_neon_fp32(uint64_t iters) {
  const auto result = NeonThroughput<2>(
      iters, [](int i) { return vdupq_n_f32(1.0f + 0.1f * i); },
      [](float32x4_t a) {
        return vfmaq_f32(a, vdupq_n_f32(0.9999f), vdupq_n_f32(0.0001f));
      });
  return vaddvq_f32(result);
}

float kernel_neon_fp16(uint64_t iters) {
  const auto result = NeonThroughput<2>(
      iters, [](int) { return vdupq_n_f16(1.0f); },
      [](float16x8_t a) {
        return vfmaq_f16(a, vdupq_n_f16(0.5f), vdupq_n_f16(0.001f));
      });
  return vgetq_lane_f16(result, 0);
}

int32_t kernel_neon_sdot(uint64_t iters) {
  const auto result = NeonThroughput<2>(
      iters, [](int) { return vdupq_n_u32(0); },
      [](uint32x4_t a) {
        return vreinterpretq_u32_s32(
            vdotq_s32(vreinterpretq_s32_u32(a), vdupq_n_s8(1), vdupq_n_s8(2)));
      });
  return static_cast<int32_t>(vaddvq_u32(result));
}

uint8_t kernel_neon_tbl1(uint64_t iters) {
  constexpr uint8x16_t lut = {0, 1, 2,  3,  4,  5,  6,  7,
                              8, 9, 10, 11, 12, 13, 14, 15};
  const auto result = NeonThroughput<1>(
      iters, [](int i) { return vdupq_n_u8(i); },
      [](uint8x16_t a) { return vqtbl1q_u8(lut, a); });
  return vaddvq_u8(result);
}

template <int banks, typename Step>
[[clang::noinline]] void AmxThroughput(uint64_t iters, Step step) {
  const cpuinfer::amx::ScopeGuard amx;
  for (uint64_t i = 0; i < iters; ++i) {
#pragma clang loop unroll(full)
    for (int op = 0; op < 8; ++op) {
      step(op % banks);
    }
  }
}

void kernel_amx_fma32(uint64_t iters) {
  AmxThroughput<4>(
      iters, [](int bank) { cpuinfer::amx::outer_fma_f32(bank, 0, 0, false); });
}

void kernel_amx_fma16(uint64_t iters) {
  AmxThroughput<2>(iters, [](int bank) {
    cpuinfer::amx::outer_fma_f16_to_f16(bank, 0, 0, false);
  });
}

void kernel_amx_mac16_i8i32(uint64_t iters) {
  AmxThroughput<1>(iters, [](int) { CPUINFER_AMX_OP_GPR(14, 7ULL << 60); });
}

template <typename Work>
double RunConcurrent(int threads, qos_class_t qos_first4, qos_class_t qos_rest,
                     Work work) {
  std::atomic<int> ready{0};
  std::atomic<bool> go{false};
  std::vector<std::jthread> workers;
  workers.reserve(threads);
  for (int i = 0; i < threads; ++i) {
    workers.emplace_back([&, i](std::stop_token stop) {
      set_qos(i < 4 ? qos_first4 : qos_rest);
      ready.fetch_add(1, std::memory_order_acq_rel);
      while (!go.load(std::memory_order_acquire)) {
        if (stop.stop_requested()) {
          return;
        }
      }
      work(i);
    });
  }
  while (ready.load(std::memory_order_acquire) < threads) {
  }
  const double start = now_sec();
  go.store(true, std::memory_order_release);
  for (auto &worker : workers) {
    worker.join();
  }
  return now_sec() - start;
}

template <typename Fn>
double run_compute_threads(int threads, qos_class_t qos_first4,
                           qos_class_t qos_rest, double ops_per_iter,
                           uint64_t iters, Fn fn,
                           double *out_fast_core = nullptr,
                           double *out_slow_core = nullptr) {
  std::vector<double> per_thread(threads);
  const double wall = RunConcurrent(threads, qos_first4, qos_rest, [&](int i) {
    const double start = now_sec();
    const double result = fn(iters);
    const double elapsed = now_sec() - start;
    asm volatile("" : : "w"(result));
    per_thread[i] = ops_per_iter * iters / (elapsed * 1e9);
  });
  const auto [slowest, fastest] = std::ranges::minmax(per_thread);
  if (out_slow_core) {
    *out_slow_core = slowest;
  }
  if (out_fast_core) {
    *out_fast_core = fastest;
  }
  return ops_per_iter * iters * threads / (wall * 1e9);
}

// Read bandwidth with 12 independent accumulators.
static double bench_stream_read(size_t total_bytes, int nthreads,
                                qos_class_t qos0, qos_class_t qos1, int reps) {
  float *buf = (float *)aligned_alloc_page(total_bytes);
  size_t n = total_bytes / sizeof(float);
  for (size_t i = 0; i < n; ++i) {
    buf[i] = (float)(i & 15) * 0.01f;
  }

  const size_t chunk_floats = ((n / nthreads) / 48) * 48;
  const double wall = RunConcurrent(nthreads, qos0, qos1, [&](int thread) {
    const float *p = buf + thread * chunk_floats;
    std::array<float32x4_t, 12> sums{};
    for (int r = 0; r < reps; ++r) {
      for (size_t i = 0; i < chunk_floats; i += 48) {
#pragma clang loop unroll(full)
        for (size_t lane = 0; lane < sums.size(); ++lane) {
          sums[lane] = vaddq_f32(sums[lane], vld1q_f32(p + i + 4 * lane));
        }
      }
    }
    const auto sum = std::reduce(sums.begin(), sums.end(), vdupq_n_f32(0));
    asm volatile("" : : "w"(sum));
  });
  free(buf);
  // Account for actual bytes read (exact multiple of 48 floats per thread)
  size_t actual_floats = chunk_floats * nthreads;
  return ((double)actual_floats * sizeof(float) * reps / wall) / 1e9;
}

static double bench_stream_triad(size_t total_bytes_per_arr, int nthreads,
                                 qos_class_t qos0, qos_class_t qos1, int reps) {
  float *a = (float *)aligned_alloc_page(total_bytes_per_arr);
  float *b = (float *)aligned_alloc_page(total_bytes_per_arr);
  float *c = (float *)aligned_alloc_page(total_bytes_per_arr);
  size_t n = total_bytes_per_arr / sizeof(float);
  for (size_t i = 0; i < n; ++i) {
    a[i] = 0.0f;
    b[i] = 1.0f;
    c[i] = 2.0f;
  }

  const size_t chunk = (n / nthreads) & ~size_t(15);
  const float32x4_t scalar = vdupq_n_f32(3.0f);
  const double wall = RunConcurrent(nthreads, qos0, qos1, [&](int thread) {
    const size_t start = thread * chunk;
    for (int r = 0; r < reps; ++r) {
      for (size_t i = start; i < start + chunk; i += 16) {
#pragma clang loop unroll(full)
        for (size_t lane = 0; lane < 16; lane += 4) {
          const size_t offset = i + lane;
          vst1q_f32(a + offset, vfmaq_f32(vld1q_f32(b + offset), scalar,
                                          vld1q_f32(c + offset)));
        }
      }
    }
  });
  free(a);
  free(b);
  free(c);
  return (3.0 * chunk * nthreads * sizeof(float) * reps / wall) / 1e9;
}

// ---------- 3. L1D ASSOCIATIVITY CONFLICT (16 KiB stride vs 16 KiB + 128 B)
static double bench_strided_access(size_t stride_bytes, size_t n_ways,
                                   uint64_t reps) {
  set_qos(QOS_CLASS_USER_INTERACTIVE);
  size_t total = stride_bytes * n_ways + 4096;
  uint64_t *mem = (uint64_t *)aligned_alloc_page(total);
  std::memset(mem, 0, total);
  size_t stride_u64 = stride_bytes / sizeof(uint64_t);
  for (size_t i = 0; i < n_ways; ++i) {
    mem[i * stride_u64] = ((i + 1) % n_ways) * stride_u64;
  }
  uint64_t idx = 0;
  for (uint64_t r = 0; r < 10000; ++r) {
    idx = mem[idx];
  }
  double t0 = now_sec();
  for (uint64_t r = 0; r < reps; ++r) {
    idx = mem[idx];
  }
  double t1 = now_sec();
  volatile uint64_t sink = idx;
  (void)sink;
  free(mem);
  return (t1 - t0) * 1e9 / (double)reps;
}

// POINTER CHASE LATENCY
static double bench_pointer_chase(size_t bytes, uint64_t steps) {
  set_qos(QOS_CLASS_USER_INTERACTIVE);
  constexpr size_t STRIDE = 128;
  size_t n = std::max<size_t>(2, bytes / STRIDE);
  uint64_t *mem = (uint64_t *)aligned_alloc_page(n * STRIDE);
  std::vector<size_t> perm(n);
  std::iota(perm.begin(), perm.end(), 0);
  std::mt19937_64 rng(42);
  for (size_t i = n - 1; i > 0; --i) {
    std::swap(perm[i], perm[rng() % i]);
  }
  for (size_t i = 0; i < n; ++i) {
    mem[i * (STRIDE / 8)] = perm[i] * (STRIDE / 8);
  }
  uint64_t idx = 0;
  for (size_t i = 0; i < std::min<size_t>(n * 2, 100000); ++i) {
    idx = mem[idx];
  }
  double t0 = now_sec();
  for (uint64_t s = 0; s < steps; ++s) {
    idx = mem[idx];
  }
  double t1 = now_sec();
  volatile uint64_t sink = idx;
  (void)sink;
  free(mem);
  return (t1 - t0) * 1e9 / (double)steps;
}

// FALSE SHARING
static double bench_false_sharing(size_t stride_bytes, int nthreads,
                                  qos_class_t q0, qos_class_t q1,
                                  uint64_t iters) {
  uint8_t *buf = (uint8_t *)aligned_alloc_page(stride_bytes * nthreads + 512);
  std::memset(buf, 0, stride_bytes * nthreads + 512);
  const double wall = RunConcurrent(nthreads, q0, q1, [&](int thread) {
    std::atomic_ref counter(
        *reinterpret_cast<uint64_t *>(buf + thread * stride_bytes));
    for (uint64_t i = 0; i < iters; ++i) {
      counter.fetch_add(1, std::memory_order_relaxed);
    }
  });
  free(buf);
  return wall * 1e3;
}

// BARRIER LATENCY
static double bench_barrier_spin(int nthreads, int rounds) {
  alignas(128) std::atomic<int> gen{0};
  alignas(128) std::atomic<int> arrived{0};
  alignas(128) std::atomic<bool> stop{false};
  std::vector<std::thread> workers;
  for (int t = 1; t < nthreads; ++t) {
    workers.emplace_back([&, t]() {
      set_qos(t < 4 ? QOS_CLASS_USER_INTERACTIVE : QOS_CLASS_BACKGROUND);
      int my_gen = 0;
      while (true) {
        while (gen.load(std::memory_order_acquire) == my_gen) {
          if (stop.load(std::memory_order_relaxed)) {
            return;
          }
          __asm__ volatile("isb");
        }
        my_gen = gen.load(std::memory_order_relaxed);
        arrived.fetch_add(1, std::memory_order_release);
      }
    });
  }
  set_qos(QOS_CLASS_USER_INTERACTIVE);
  auto round = [&] {
    arrived.store(0, std::memory_order_relaxed);
    gen.fetch_add(1, std::memory_order_release);
    while (arrived.load(std::memory_order_acquire) < nthreads - 1) {
      __asm__ volatile("isb");
    }
  };
  for (int r = 0; r < 100; ++r) {
    round();
  }
  const double t0 = now_sec();
  for (int r = 0; r < rounds; ++r) {
    round();
  }
  double t1 = now_sec();
  stop.store(true, std::memory_order_release);
  for (auto &w : workers) {
    w.join();
  }
  return (t1 - t0) * 1e6 / rounds;
}

static double bench_barrier_atomic_wait(int nthreads, int rounds) {
  alignas(128) std::atomic<uint32_t> gen{0};
  alignas(128) std::atomic<uint32_t> done{0};
  alignas(128) std::atomic<bool> stop{false};
  std::vector<std::thread> workers;
  for (int t = 1; t < nthreads; ++t) {
    workers.emplace_back([&, t]() {
      set_qos(t < 4 ? QOS_CLASS_USER_INTERACTIVE : QOS_CLASS_BACKGROUND);
      uint32_t my_gen = 0;
      while (true) {
        gen.wait(my_gen, std::memory_order_acquire);
        if (stop.load(std::memory_order_relaxed)) {
          return;
        }
        my_gen = gen.load(std::memory_order_relaxed);
        if (done.fetch_add(1, std::memory_order_acq_rel) + 1 ==
            (uint32_t)(nthreads - 1)) {
          done.notify_one();
        }
      }
    });
  }
  set_qos(QOS_CLASS_USER_INTERACTIVE);
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  double t0 = now_sec();
  for (int r = 0; r < rounds; ++r) {
    done.store(0, std::memory_order_relaxed);
    gen.fetch_add(1, std::memory_order_release);
    gen.notify_all();
    uint32_t d = done.load(std::memory_order_acquire);
    while (d < (uint32_t)(nthreads - 1)) {
      done.wait(d, std::memory_order_acquire);
      d = done.load(std::memory_order_acquire);
    }
  }
  double t1 = now_sec();
  stop.store(true, std::memory_order_release);
  gen.fetch_add(1, std::memory_order_release);
  gen.notify_all();
  for (auto &w : workers) {
    w.join();
  }
  return (t1 - t0) * 1e6 / rounds;
}

static double bench_barrier_condvar(int nthreads, int rounds) {
  pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
  pthread_cond_t cv_go = PTHREAD_COND_INITIALIZER;
  pthread_cond_t cv_done = PTHREAD_COND_INITIALIZER;
  int gen = 0, arrived = 0;
  bool stop = false;
  std::vector<std::thread> workers;
  for (int t = 1; t < nthreads; ++t) {
    workers.emplace_back([&, t]() {
      set_qos(t < 4 ? QOS_CLASS_USER_INTERACTIVE : QOS_CLASS_BACKGROUND);
      int my_gen = 0;
      pthread_mutex_lock(&mu);
      while (true) {
        while (gen == my_gen && !stop) {
          pthread_cond_wait(&cv_go, &mu);
        }
        if (stop) {
          pthread_mutex_unlock(&mu);
          return;
        }
        my_gen = gen;
        if (++arrived == nthreads - 1) {
          pthread_cond_signal(&cv_done);
        }
      }
    });
  }
  set_qos(QOS_CLASS_USER_INTERACTIVE);
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  double t0 = now_sec();
  pthread_mutex_lock(&mu);
  for (int r = 0; r < rounds; ++r) {
    arrived = 0;
    gen++;
    pthread_cond_broadcast(&cv_go);
    while (arrived < nthreads - 1) {
      pthread_cond_wait(&cv_done, &mu);
    }
  }
  double t1 = now_sec();
  stop = true;
  pthread_cond_broadcast(&cv_go);
  pthread_mutex_unlock(&mu);
  for (auto &w : workers) {
    w.join();
  }
  return (t1 - t0) * 1e6 / rounds;
}

} // namespace

int main() {
  set_qos(QOS_CLASS_USER_INTERACTIVE);
  std::printf(
      "=== APPLE M1 AIR HARDWARE GROUND-TRUTH PROBE (v2: 16-acc saturated) "
      "===\n\n");

  // 1. Compute ceilings (32 ops/iter for NEON: 32*4*2=256 FP32, 32*8*2=512
  // FP16, 32*16*2=1024 SDOT)
  std::printf(
      "[1] COMPUTE CEILINGS (Peak Throughput, 16 Independent Accumulators)\n");
  double fp32_1p = run_compute_threads(1, QOS_CLASS_USER_INTERACTIVE,
                                       QOS_CLASS_USER_INTERACTIVE, 256.0,
                                       20000000ULL, kernel_neon_fp32);
  double fp32_4p = run_compute_threads(4, QOS_CLASS_USER_INTERACTIVE,
                                       QOS_CLASS_USER_INTERACTIVE, 256.0,
                                       20000000ULL, kernel_neon_fp32);
  double fp32_fast8 = 0, fp32_slow8 = 0;
  double fp32_8 = run_compute_threads(
      8, QOS_CLASS_USER_INTERACTIVE, QOS_CLASS_BACKGROUND, 256.0, 10000000ULL,
      kernel_neon_fp32, &fp32_fast8, &fp32_slow8);
  std::printf("  NEON FP32 FMA : 1P=%.1f | 4P=%.1f | 8T-eq=%.1f (P-thr=%.1f, "
              "E-thr=%.1f, P/E=%.2fx, 4P+4E-ideal=%.1f) GFLOP/s\n",
              fp32_1p, fp32_4p, fp32_8, fp32_fast8, fp32_slow8,
              fp32_fast8 / fp32_slow8, fp32_4p + 4.0 * fp32_slow8);

  double fp16_1p = run_compute_threads(1, QOS_CLASS_USER_INTERACTIVE,
                                       QOS_CLASS_USER_INTERACTIVE, 512.0,
                                       20000000ULL, kernel_neon_fp16);
  double fp16_4p = run_compute_threads(4, QOS_CLASS_USER_INTERACTIVE,
                                       QOS_CLASS_USER_INTERACTIVE, 512.0,
                                       20000000ULL, kernel_neon_fp16);
  std::printf("  NEON FP16 FMA : 1P=%.1f | 4P=%.1f GFLOP/s\n", fp16_1p,
              fp16_4p);

  double sdot_1p = run_compute_threads(
      1, QOS_CLASS_USER_INTERACTIVE, QOS_CLASS_USER_INTERACTIVE, 1024.0,
      20000000ULL, [](uint64_t n) { return (double)kernel_neon_sdot(n); });
  double sdot_4p = run_compute_threads(
      4, QOS_CLASS_USER_INTERACTIVE, QOS_CLASS_USER_INTERACTIVE, 1024.0,
      20000000ULL, [](uint64_t n) { return (double)kernel_neon_sdot(n); });
  double sdot_fast8 = 0, sdot_slow8 = 0;
  double sdot_8 = run_compute_threads(
      8, QOS_CLASS_USER_INTERACTIVE, QOS_CLASS_BACKGROUND, 1024.0, 10000000ULL,
      [](uint64_t n) { return (double)kernel_neon_sdot(n); }, &sdot_fast8,
      &sdot_slow8);
  std::printf("  NEON INT8 SDOT: 1P=%.1f | 4P=%.1f | 8T-eq=%.1f (P-thr=%.1f, "
              "E-thr=%.1f, P/E=%.2fx) GOPS\n",
              sdot_1p, sdot_4p, sdot_8, sdot_fast8, sdot_slow8,
              sdot_fast8 / sdot_slow8);

  double tbl_1p = run_compute_threads(
      1, QOS_CLASS_USER_INTERACTIVE, QOS_CLASS_USER_INTERACTIVE, 256.0,
      20000000ULL, [](uint64_t n) { return (double)kernel_neon_tbl1(n); });
  double tbl_4p = run_compute_threads(
      4, QOS_CLASS_USER_INTERACTIVE, QOS_CLASS_USER_INTERACTIVE, 256.0,
      20000000ULL, [](uint64_t n) { return (double)kernel_neon_tbl1(n); });
  std::printf("  NEON TBL1 LUT : 1P=%.1f | 4P=%.1f G-lookups/s\n", tbl_1p,
              tbl_4p);

  // AMX: 1P (P-cluster AMX), 4P (shared P-cluster AMX), 8T (P-cluster +
  // E-cluster AMX!)
  double amx32_1p = run_compute_threads(1, QOS_CLASS_USER_INTERACTIVE,
                                        QOS_CLASS_USER_INTERACTIVE, 4096.0,
                                        25000000ULL, [](uint64_t n) {
                                          kernel_amx_fma32(n);
                                          return 0.0;
                                        });
  double amx32_4p = run_compute_threads(4, QOS_CLASS_USER_INTERACTIVE,
                                        QOS_CLASS_USER_INTERACTIVE, 4096.0,
                                        10000000ULL, [](uint64_t n) {
                                          kernel_amx_fma32(n);
                                          return 0.0;
                                        });
  double amx32_fast8 = 0, amx32_slow8 = 0;
  double amx32_8 = run_compute_threads(
      8, QOS_CLASS_USER_INTERACTIVE, QOS_CLASS_BACKGROUND, 4096.0, 8000000ULL,
      [](uint64_t n) {
        kernel_amx_fma32(n);
        return 0.0;
      },
      &amx32_fast8, &amx32_slow8);
  double amx16_1p = run_compute_threads(1, QOS_CLASS_USER_INTERACTIVE,
                                        QOS_CLASS_USER_INTERACTIVE, 16384.0,
                                        15000000ULL, [](uint64_t n) {
                                          kernel_amx_fma16(n);
                                          return 0.0;
                                        });
  double amx16_4p = run_compute_threads(4, QOS_CLASS_USER_INTERACTIVE,
                                        QOS_CLASS_USER_INTERACTIVE, 16384.0,
                                        6000000ULL, [](uint64_t n) {
                                          kernel_amx_fma16(n);
                                          return 0.0;
                                        });
  double amxi8_1p = run_compute_threads(1, QOS_CLASS_USER_INTERACTIVE,
                                        QOS_CLASS_USER_INTERACTIVE, 16384.0,
                                        15000000ULL, [](uint64_t n) {
                                          kernel_amx_mac16_i8i32(n);
                                          return 0.0;
                                        });
  std::printf("  AMX FMA32     : 1P=%.1f | 4P=%.1f | 8T(P+E)=%.1f (fast=%.1f, "
              "slow=%.1f) GFLOP/s\n",
              amx32_1p, amx32_4p, amx32_8, amx32_fast8, amx32_slow8);
  std::printf("  AMX FMA16     : 1P=%.1f | 4P=%.1f GFLOP/s\n", amx16_1p,
              amx16_4p);
  std::printf("  AMX MAC16 i8  : 1P=%.1f GOPS\n\n", amxi8_1p);
  double amx32_1e =
      4.0 * amx32_slow8; // aggregate E-cluster AMX when 4 E-cores share it

  // 2. Memory Bandwidth
  std::printf("[2] MEMORY HIERARCHY BANDWIDTH (GB/s, 12-stream NEON read)\n");
  std::printf("  L1D Read (64 KB/thr) : 1P=%.1f | 4P=%.1f GB/s\n",
              bench_stream_read(64 * 1024, 1, QOS_CLASS_USER_INTERACTIVE,
                                QOS_CLASS_USER_INTERACTIVE, 20000),
              bench_stream_read(256 * 1024, 4, QOS_CLASS_USER_INTERACTIVE,
                                QOS_CLASS_USER_INTERACTIVE, 20000));
  std::printf("  L2  Read (4 MB tot)  : 1P=%.1f | 4P=%.1f GB/s\n",
              bench_stream_read(4 * 1024 * 1024, 1, QOS_CLASS_USER_INTERACTIVE,
                                QOS_CLASS_USER_INTERACTIVE, 200),
              bench_stream_read(4 * 1024 * 1024, 4, QOS_CLASS_USER_INTERACTIVE,
                                QOS_CLASS_USER_INTERACTIVE, 200));
  double dram_r1 =
      bench_stream_read(256ULL * 1024 * 1024, 1, QOS_CLASS_USER_INTERACTIVE,
                        QOS_CLASS_USER_INTERACTIVE, 8);
  double dram_r2 =
      bench_stream_read(256ULL * 1024 * 1024, 2, QOS_CLASS_USER_INTERACTIVE,
                        QOS_CLASS_USER_INTERACTIVE, 8);
  double dram_r4 =
      bench_stream_read(256ULL * 1024 * 1024, 4, QOS_CLASS_USER_INTERACTIVE,
                        QOS_CLASS_USER_INTERACTIVE, 8);
  double dram_r8 =
      bench_stream_read(256ULL * 1024 * 1024, 8, QOS_CLASS_USER_INTERACTIVE,
                        QOS_CLASS_BACKGROUND, 8);
  std::printf(
      "  DRAM Read (256 MB)   : 1P=%.2f | 2P=%.2f | 4P=%.2f | 4P+4E=%.2f "
      "GB/s\n",
      dram_r1, dram_r2, dram_r4, dram_r8);
  double triad_1 =
      bench_stream_triad(128ULL * 1024 * 1024, 1, QOS_CLASS_USER_INTERACTIVE,
                         QOS_CLASS_USER_INTERACTIVE, 4);
  double triad_4 =
      bench_stream_triad(128ULL * 1024 * 1024, 4, QOS_CLASS_USER_INTERACTIVE,
                         QOS_CLASS_USER_INTERACTIVE, 4);
  std::printf("  DRAM STREAM Triad    : 1P=%.2f | 4P=%.2f GB/s\n\n", triad_1,
              triad_4);

  // 3. L1D Associativity conflict (16 KiB alias stride on 128 KiB 8-way L1D!)
  std::printf(
      "[3] L1D 8-WAY SET-ASSOCIATIVITY CONFLICT TEST (12 pointers in 128 KiB "
      "L1D)\n");
  std::printf("  stride=16384 B (exact L1D alias): %.2f ns/load\n",
              bench_strided_access(16384, 12, 20000000ULL));
  std::printf("  stride=16512 B (+128 B odd pad) : %.2f ns/load\n\n",
              bench_strided_access(16512, 12, 20000000ULL));

  // 4. Pointer chase latency
  std::printf(
      "[4] MEMORY LATENCY CURVE (128B-strided Sattolo Random Pointer Chase)\n");
  const size_t sizes[] = {16 * 1024,        64 * 1024,        128 * 1024,
                          256 * 1024,       1024 * 1024,      4 * 1024 * 1024,
                          12 * 1024 * 1024, 16 * 1024 * 1024, 32 * 1024 * 1024,
                          128 * 1024 * 1024};
  for (size_t sz : sizes) {
    uint64_t steps = (sz <= 1024 * 1024)
                         ? 20000000ULL
                         : (sz <= 16 * 1024 * 1024 ? 5000000ULL : 2000000ULL);
    double ns = bench_pointer_chase(sz, steps);
    if (sz < 1024 * 1024) {
      std::printf("  %6zu KiB : %6.2f ns\n", sz / 1024, ns);
    } else {
      std::printf("  %6zu MiB : %6.2f ns\n", sz / (1024 * 1024), ns);
    }
  }
  std::printf("\n");

  // 5. False sharing (4P intra-cluster vs 8-core cross-cluster!)
  std::printf("[5] FALSE SHARING (20M relaxed atomic increments/thread)\n");
  std::printf(
      "  4P (intra-cluster) : 8B=%.1f ms | 64B=%.1f ms | 128B=%.1f ms\n",
      bench_false_sharing(8, 4, QOS_CLASS_USER_INTERACTIVE,
                          QOS_CLASS_USER_INTERACTIVE, 20000000ULL),
      bench_false_sharing(64, 4, QOS_CLASS_USER_INTERACTIVE,
                          QOS_CLASS_USER_INTERACTIVE, 20000000ULL),
      bench_false_sharing(128, 4, QOS_CLASS_USER_INTERACTIVE,
                          QOS_CLASS_USER_INTERACTIVE, 20000000ULL));
  std::printf(
      "  8T (P+E cross-clus): 8B=%.1f ms | 64B=%.1f ms | 128B=%.1f ms\n\n",
      bench_false_sharing(8, 8, QOS_CLASS_USER_INTERACTIVE,
                          QOS_CLASS_BACKGROUND, 5000000ULL),
      bench_false_sharing(64, 8, QOS_CLASS_USER_INTERACTIVE,
                          QOS_CLASS_BACKGROUND, 5000000ULL),
      bench_false_sharing(128, 8, QOS_CLASS_USER_INTERACTIVE,
                          QOS_CLASS_BACKGROUND, 5000000ULL));

  // 6. Barrier latency
  std::printf("[6] THREAD BARRIER ROUND-TRIP LATENCY (us/barrier)\n");
  std::printf("  4 P-cores : spin(isb)=%.2f us | atomic::wait=%.2f us | "
              "pthread_cond=%.2f us\n",
              bench_barrier_spin(4, 20000), bench_barrier_atomic_wait(4, 5000),
              bench_barrier_condvar(4, 5000));
  std::printf("  8 cores   : spin(isb)=%.2f us | atomic::wait=%.2f us | "
              "pthread_cond=%.2f us\n\n",
              bench_barrier_spin(8, 5000), bench_barrier_atomic_wait(8, 2000),
              bench_barrier_condvar(8, 2000));

  // 7. Measured Roofline Ridge Points
  double bw = std::max(dram_r4, dram_r2);
  std::printf(
      "[7] MEASURED ROOFLINE RIDGE POINTS (Peak DRAM Read = %.2f GB/s)\n", bw);
  std::printf(
      "  NEON FP32 (4P)   : %.1f / %.2f = %.2f FLOP/B  (Q4_0 B_ridge=%.2f, "
      "FP32 B_ridge=%.2f)\n",
      fp32_4p, bw, fp32_4p / bw, (fp32_4p / bw) * 0.5625 / 2.0,
      (fp32_4p / bw) * 4.0 / 2.0);
  std::printf(
      "  NEON FP16 (4P)   : %.1f / %.2f = %.2f FLOP/B  (FP16 B_ridge=%.2f)\n",
      fp16_4p, bw, fp16_4p / bw, (fp16_4p / bw) * 2.0 / 2.0);
  std::printf(
      "  NEON SDOT (4P)   : %.1f / %.2f = %.2f OP/B    (Q4_0 B_ridge=%.2f, "
      "Q8_0 B_ridge=%.2f)\n",
      sdot_4p, bw, sdot_4p / bw, (sdot_4p / bw) * 0.5625 / 2.0,
      (sdot_4p / bw) * 1.0625 / 2.0);
  std::printf(
      "  AMX FMA32 (P+E)  : %.1f / %.2f = %.2f FLOP/B  (Q4_0 B_ridge=%.2f, "
      "FP32 B_ridge=%.2f)\n",
      amx32_1p + amx32_1e, bw, (amx32_1p + amx32_1e) / bw,
      ((amx32_1p + amx32_1e) / bw) * 0.5625 / 2.0,
      ((amx32_1p + amx32_1e) / bw) * 4.0 / 2.0);
  std::printf(
      "  AMX FMA16 (1P)   : %.1f / %.2f = %.2f FLOP/B  (Q4_0 B_ridge=%.2f)\n",
      amx16_1p, bw, amx16_1p / bw, (amx16_1p / bw) * 0.5625 / 2.0);
  return 0;
}
