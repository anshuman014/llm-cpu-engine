#ifndef CPUINFER_THREAD_POOL_HPP_
#define CPUINFER_THREAD_POOL_HPP_

#include <atomic>
#include <cstdint>
#include <thread>
#include <type_traits>
#include <vector>

namespace cpuinfer {

// A fixed set of worker threads that stay alive for the whole run.
//
// A decode step makes ~200 small matmul calls (~100-400 us each), so starting
// threads per call, or waking sleeping ones through the OS, would cost a large
// share of each call. Workers instead spin briefly waiting for the next job and
// only sleep after being idle for a while.
class ThreadPool {
public:
  // num_threads counts the calling thread, which also does work.
  explicit ThreadPool(int num_threads);
  ~ThreadPool();

  ThreadPool(const ThreadPool &) = delete;
  ThreadPool &operator=(const ThreadPool &) = delete;

  int size() const { return static_cast<int>(workers_.size()) + 1; }

  // Splits [0, n) into chunks of `chunk` items and calls fn(begin, end) on
  // each, spread over all threads. Threads grab the next chunk when they finish
  // one, so faster cores (P-cores) simply take more chunks. Returns when every
  // chunk is done.
  template <typename Fn> void ParallelFor(int64_t n, int64_t chunk, Fn &&fn) {
    using F = std::remove_reference_t<Fn>;
    auto call = [](const void *ctx, int64_t begin, int64_t end) {
      (*static_cast<const F *>(ctx))(begin, end);
    };
    Run(n, chunk, call, &fn);
  }

  // Every hardware thread (see thread_pool.cpp for why).
  static int DefaultThreadCount();

private:
  using ChunkFn = void (*)(const void *ctx, int64_t begin, int64_t end);

  void Run(int64_t n, int64_t chunk, ChunkFn fn, const void *ctx);
  void WorkerLoop();
  void DoChunks();

  std::vector<std::thread> workers_;

  // The current job. Written by the caller before generation_ is bumped.
  ChunkFn fn_ = nullptr;
  const void *ctx_ = nullptr;
  int64_t n_ = 0;
  int64_t chunk_ = 1;
  std::atomic<int64_t> next_{0}; // first item not yet claimed

  std::atomic<uint64_t> generation_{0}; // bumped once per job
  std::atomic<int> finished_{0};        // workers done with the current job
  std::atomic<int> sleeping_{0};        // workers blocked in generation_.wait
  std::atomic<bool> stop_{false};
};

} // namespace cpuinfer

#endif // CPUINFER_THREAD_POOL_HPP_
