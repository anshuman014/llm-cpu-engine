#include "cpuinfer/thread_pool.hpp"

#include <algorithm>

#if defined(__APPLE__)
#include <pthread.h>
#include <sys/qos.h>
#endif

namespace cpuinfer {

namespace {

// How long an idle worker spins before going to sleep. A decode step issues
// matmuls back to back, so workers almost never reach this; between runs they
// sleep instead of burning a core.
constexpr int kSpinsBeforeSleep = 1 << 16;

inline void CpuRelax() {
#if defined(__aarch64__)
  asm volatile("yield");
#endif
}

// Ask macOS to schedule this thread on performance cores when it can.
void PreferPerformanceCores() {
#if defined(__APPLE__)
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

} // namespace

int ThreadPool::DefaultThreadCount() {
  // All cores. Decode is limited by memory bandwidth, and on Apple Silicon the
  // efficiency cores reach memory through their own path, so using them too
  // raises the bandwidth we can pull (M5: ~84 GB/s on the 4 P-cores alone,
  // ~130 GB/s with all 10).
  return std::max(1u, std::thread::hardware_concurrency());
}

ThreadPool::ThreadPool(int num_threads) {
  PreferPerformanceCores();
  const int workers = std::max(1, num_threads) - 1;
  workers_.reserve(static_cast<size_t>(workers));
  for (int i = 0; i < workers; ++i) {
    workers_.emplace_back([this] { WorkerLoop(); });
  }
}

ThreadPool::~ThreadPool() {
  stop_.store(true, std::memory_order_relaxed);
  generation_.fetch_add(1, std::memory_order_release);
  generation_.notify_all();
  for (auto &worker : workers_) {
    worker.join();
  }
}

void ThreadPool::DoChunks() {
  for (;;) {
    const int64_t begin = next_.fetch_add(chunk_, std::memory_order_relaxed);
    if (begin >= n_) {
      return;
    }
    fn_(ctx_, begin, std::min(begin + chunk_, n_));
  }
}

void ThreadPool::Run(int64_t n, int64_t chunk, ChunkFn fn, const void *ctx) {
  if (n <= 0) {
    return;
  }
  chunk = std::max<int64_t>(1, chunk);
  if (workers_.empty() || n <= chunk) {
    fn(ctx, 0, n); // not worth waking anyone
    return;
  }

  fn_ = fn;
  ctx_ = ctx;
  n_ = n;
  chunk_ = chunk;
  next_.store(0, std::memory_order_relaxed);
  finished_.store(0, std::memory_order_relaxed);

  // Publish the job: workers that see the new generation also see the fields
  // written above. seq_cst (here and around sleeping_) guarantees that either
  // we see a worker as sleeping and wake it, or it sees the new generation
  // before it goes to sleep.
  generation_.fetch_add(1, std::memory_order_seq_cst);
  if (sleeping_.load(std::memory_order_seq_cst) > 0) {
    generation_.notify_all();
  }

  DoChunks(); // the caller works too

  const int workers = static_cast<int>(workers_.size());
  while (finished_.load(std::memory_order_acquire) < workers) {
    CpuRelax();
  }
}

void ThreadPool::WorkerLoop() {
  PreferPerformanceCores();
  uint64_t seen = generation_.load(std::memory_order_acquire);
  for (;;) {
    // Wait for a new job: spin first, then sleep.
    uint64_t current = generation_.load(std::memory_order_acquire);
    for (int spin = 0; current == seen && spin < kSpinsBeforeSleep; ++spin) {
      CpuRelax();
      current = generation_.load(std::memory_order_acquire);
    }
    while (current == seen) {
      sleeping_.fetch_add(1, std::memory_order_seq_cst);
      generation_.wait(seen, std::memory_order_seq_cst);
      sleeping_.fetch_sub(1, std::memory_order_seq_cst);
      current = generation_.load(std::memory_order_acquire);
    }
    seen = current;

    if (stop_.load(std::memory_order_relaxed)) {
      return;
    }
    DoChunks();
    finished_.fetch_add(1, std::memory_order_release);
  }
}

} // namespace cpuinfer
